from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from common import CLASSES, N_SAMPLES, SR, AudioCNN, load_audio, log_mel


def load_models(ckpt_dir: str, device: torch.device) -> list[AudioCNN]:
    paths = sorted(Path(ckpt_dir).glob("fold*.pt"))
    if not paths:
        raise SystemExit(f"В {ckpt_dir} нет файлов fold*.pt: сначала запустите train.py")
    models = []
    for p in paths:
        ck = torch.load(p, map_location=device)
        model = AudioCNN(dropout=ck.get("dropout", 0.3)).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        models.append(model)
    return models

@torch.no_grad()
def classify(path: str, models: list[AudioCNN], device: torch.device) -> np.ndarray:
    y = load_audio(path)
    windows = [y[s:s + N_SAMPLES] for s in range(0, len(y), N_SAMPLES)]
    windows = [w for w in windows if len(w) >= SR] or [y]  # хвост короче 1 с отбрасываем
    x = torch.from_numpy(np.stack([log_mel(w) for w in windows])).unsqueeze(1).to(device)
    probs = torch.stack([torch.softmax(m(x), dim=1) for m in models])  # (модели, окна, классы)
    return probs.mean(dim=(0, 1)).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="аудиофайлы (wav, flac, ogg, mp3)")
    ap.add_argument("--ckpt-dir", default="runs/exp1")
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(args.ckpt_dir, device)
    for f in args.files:
        probs = classify(f, models, device)
        print(f"\n{f}")
        for c in np.argsort(-probs)[:args.top_k]:
            print(f"  {CLASSES[c]:<18} {probs[c]:.3f}")


if __name__ == "__main__":
    main()
