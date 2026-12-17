from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from common import CLASSES, AudioCNN, load_audio, log_mel

def locate_dataset(root: str) -> tuple[Path, Path]:
    csv = next(Path(root).rglob("UrbanSound8K.csv"), None)
    if csv is None:
        raise FileNotFoundError(f"UrbanSound8K.csv не найден в {root}")
    base = csv.parent
    for cand in (base / "audio", base.parent / "audio", base):
        if (cand / "fold1").is_dir():
            return csv, cand
    raise FileNotFoundError("Папка fold1 не найдена рядом с UrbanSound8K.csv")


def _extract(path: str) -> np.ndarray:
    return log_mel(load_audio(path)).astype(np.float16)


def build_features(meta: pd.DataFrame, audio_dir: Path, cache: Path, jobs: int) -> np.ndarray:
    if cache.exists():
        X = np.load(cache)
        if len(X) == len(meta):
            return X
    paths = [str(audio_dir / f"fold{f}" / n) for f, n in zip(meta["fold"], meta["slice_file_name"])]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        feats = list(tqdm(ex.map(_extract, paths, chunksize=16), total=len(paths), desc="features"))
    X = np.stack(feats)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    return X

def augment(x: torch.Tensor, n_freq: int = 2, max_f: int = 16, n_time: int = 2,
            max_t: int = 24, max_shift: float = 0.2) -> torch.Tensor:
    x = x.clone()
    _, _, n_bins, n_frames = x.shape
    for b in range(x.shape[0]):
        shift = random.randint(-int(n_frames * max_shift), int(n_frames * max_shift))
        x[b] = torch.roll(x[b], shifts=shift, dims=-1)
        fill = x[b].mean()
        for _ in range(n_freq):
            f = random.randint(0, max_f)
            f0 = random.randint(0, n_bins - f)
            x[b, :, f0:f0 + f, :] = fill
        for _ in range(n_time):
            t = random.randint(0, max_t)
            t0 = random.randint(0, n_frames - t)
            x[b, :, :, t0:t0 + t] = fill
    return x

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device, bs: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs].astype(np.float32)).unsqueeze(1).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu())
    return torch.cat(out).numpy()


def train_fold(fold, X, y, folds, meta, args, device, run_dir: Path):
    seed_all(args.seed + fold)
    tr_idx = np.where(folds != fold)[0]
    te_idx = np.where(folds == fold)[0]

    model = AudioCNN(dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    y_t = torch.from_numpy(y)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(tr_idx)
        loss_sum, correct, seen = 0.0, 0, 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            if len(idx) < 2:
                continue
            xb = augment(torch.from_numpy(X[idx].astype(np.float32)).unsqueeze(1)).to(device)
            yb = y_t[idx].to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += len(idx)
        sched.step()
        
        te_acc = accuracy_score(y[te_idx], predict_proba(model, X[te_idx], device).argmax(1))
        history.append({"epoch": epoch, "train_loss": loss_sum / seen,
                        "train_acc": correct / seen, "test_acc": te_acc})
        print(f"fold {fold} epoch {epoch:3d}/{args.epochs} loss {loss_sum / seen:.4f} "
              f"train_acc {correct / seen:.3f} test_acc {te_acc:.3f}", flush=True)

    pd.DataFrame(history).to_csv(run_dir / f"history_fold{fold}.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "fold": fold, "dropout": args.dropout},
               run_dir / f"fold{fold}.pt")

    probs = predict_proba(model, X[te_idx], device)
    pred = probs.argmax(1)
    result = {"accuracy": float(accuracy_score(y[te_idx], pred)),
              "macro_f1": float(f1_score(y[te_idx], pred, average="macro"))}
    top3 = np.argsort(-probs, axis=1)[:, :3]
    rows = pd.DataFrame({
        "slice_file_name": meta["slice_file_name"].values[te_idx],
        "fold": fold,
        "true": y[te_idx],
        "pred": pred,
        "conf": probs.max(1),
        "top3": [" ".join(CLASSES[c] for c in row) for row in top3],
    })
    return result, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="папка с распакованным UrbanSound8K")
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--cache", default="cache/logmel.npy")
    ap.add_argument("--folds", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=4, help="процессов для извлечения признаков")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)
    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    csv, audio_dir = locate_dataset(args.data_dir)
    meta = pd.read_csv(csv)
    X = build_features(meta, audio_dir, Path(args.cache), args.jobs)
    y = meta["classID"].values.astype(np.int64)
    folds = meta["fold"].values

    per_fold, all_rows = {}, []
    t0 = time.time()
    for fold in [int(f) for f in args.folds.split(",")]:
        result, rows = train_fold(fold, X, y, folds, meta, args, device, run_dir)
        per_fold[str(fold)] = result
        all_rows.append(rows)
        print(f"== fold {fold}: acc {result['accuracy']:.4f}, macro-F1 {result['macro_f1']:.4f}", flush=True)

    acc = [r["accuracy"] for r in per_fold.values()]
    f1 = [r["macro_f1"] for r in per_fold.values()]
    summary = {"folds": per_fold,
               "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
               "macro_f1_mean": float(np.mean(f1)), "macro_f1_std": float(np.std(f1)),
               "train_seconds": time.time() - t0}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    pd.concat(all_rows).to_csv(run_dir / "predictions.csv", index=False)
    print(f"accuracy {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}; "
          f"macro-F1 {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}")


if __name__ == "__main__":
    main()
