from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from common import CLASSES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-examples", type=int, default=8)
    args = ap.parse_args()
    run = Path(args.run)

    metrics = json.loads((run / "metrics.json").read_text())
    pred = pd.read_csv(run / "predictions.csv")
    lines = ["# Результаты", ""]

    # --- таблица по фолдам
    lines += ["## Метрики по фолдам", "", "| Фолд | Accuracy | Macro-F1 |", "| --- | --- | --- |"]
    for k, r in sorted(metrics["folds"].items(), key=lambda kv: int(kv[0])):
        lines.append(f"| {k} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
    lines.append(f"| **Среднее ± std** | **{metrics['accuracy_mean']:.4f} ± {metrics['accuracy_std']:.4f}** "
                 f"| **{metrics['macro_f1_mean']:.4f} ± {metrics['macro_f1_std']:.4f}** |")

    # --- метрики по классам
    rep = classification_report(pred["true"], pred["pred"], labels=range(10),
                                target_names=CLASSES, output_dict=True, zero_division=0)
    lines += ["", "## Метрики по классам (все фолды вместе)", "",
              "| Класс | Precision | Recall | F1 | Support |", "| --- | --- | --- | --- | --- |"]
    for c in CLASSES:
        r = rep[c]
        lines.append(f"| {c} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {int(r['support'])} |")

    # --- матрица ошибок (нормировка по строкам)
    cm = confusion_matrix(pred["true"], pred["pred"], labels=range(10))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истинный класс")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(run / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --- кривые обучения
    hist = [pd.read_csv(p) for p in sorted(run.glob("history_fold*.csv"))]
    if hist:
        mean = sum(h.set_index("epoch") for h in hist) / len(hist)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.plot(mean.index, mean["train_loss"])
        a1.set_xlabel("Эпоха")
        a1.set_ylabel("Train loss")
        a2.plot(mean.index, mean["train_acc"], label="train (с аугментациями)")
        a2.plot(mean.index, mean["test_acc"], label="тестовый фолд")
        a2.set_xlabel("Эпоха")
        a2.set_ylabel("Accuracy")
        a2.legend()
        fig.tight_layout()
        fig.savefig(run / "training_curves.png", dpi=150)
        plt.close(fig)

    # --- примеры предсказаний
    pred["true_name"] = pred["true"].map(dict(enumerate(CLASSES)))
    pred["pred_name"] = pred["pred"].map(dict(enumerate(CLASSES)))
    ok = pred[pred["true"] == pred["pred"]].sample(args.n_examples, random_state=0)
    bad = pred[pred["true"] != pred["pred"]].sample(min(args.n_examples, int((pred["true"] != pred["pred"]).sum())),
                                                    random_state=0)
    for title, df in (("Верные предсказания", ok), ("Ошибки", bad)):
        lines += ["", f"## {title} (случайная выборка)", "",
                  "| Файл | Истинный класс | Предсказание | Уверенность | Top-3 |", "| --- | --- | --- | --- | --- |"]
        for _, r in df.iterrows():
            lines.append(f"| {r.slice_file_name} | {r.true_name} | {r.pred_name} | {r.conf:.2f} | {r.top3} |")

    (run / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Готово: {run / 'report.md'}")


if __name__ == "__main__":
    main()
