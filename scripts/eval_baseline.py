"""Held-out TEST eval for the CNN tomato baseline (test split never touched in training).

Loads runs/run_baseline_tomato/best.pt + data/plantvillage/leaf_splits.json,
reports accuracy / macro-P/R/F1 / confusion on the 2,734 test images.
Writes runs/run_baseline_tomato/test_metrics.json. No training, no grad.

Run: ~/.venvs/neurocrop/bin/python scripts/eval_baseline.py --run runs/run_baseline_tomato
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline import SplitListDataset  # noqa: E402
from torchvision import models

BASE = Path(__file__).resolve().parent.parent


def prf1(conf):
    n = len(conf)
    out = []
    for c in range(n):
        tp = conf[c][c]
        prec = tp / max(1, sum(conf[r][c] for r in range(n)))
        rec = tp / max(1, sum(conf[c]))
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        out.append({"precision": prec, "recall": rec, "f1": f1,
                    "support": sum(conf[c])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="CNN held-out test eval.")
    ap.add_argument("--splits", type=Path, default=BASE / "data/plantvillage/leaf_splits.json")
    ap.add_argument("--images", type=Path, default=BASE / "data/plantvillage/images")
    ap.add_argument("--run", type=Path, default=BASE / "runs/run_baseline_tomato")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    splits = json.loads(a.splits.read_text(encoding="utf-8"))["splits"]
    te = sorted(splits[a.split])
    keep = [p for p in te if "/Tomato" in p]
    tr = sorted(p for p in splits["train"] if "/Tomato" in p)
    va = sorted(p for p in splits["val"] if "/Tomato" in p)
    al = sorted(p for p in splits["test"] if "/Tomato" in p)
    labels = sorted({p.split("raw/color/")[1].split("/")[0] for p in tr + va + al})
    l2i = {lb: i for i, lb in enumerate(labels)}
    print(f"{a.split}_n={len(keep)} classes={len(labels)}", flush=True)

    dl = DataLoader(SplitListDataset(a.images, keep, l2i, False),
                    batch_size=a.batch, shuffle=False, num_workers=a.workers)
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(labels))
    model.load_state_dict(torch.load(a.run / "best.pt", map_location="cpu"))
    model.eval()
    conf = [[0] * len(labels) for _ in labels]
    ok = n = 0
    with torch.no_grad():
        for x, y in dl:
            pred = model(x).argmax(1)
            for t, p in zip(y.tolist(), pred.tolist()):
                conf[t][p] += 1
                ok += t == p
                n += 1
    per_class = prf1(conf)
    metrics = {"model": "efficientnet-b0", "split": a.split, "n": n,
               "test_accuracy": ok / max(1, n),
               "macro_precision": sum(c["precision"] for c in per_class) / len(per_class),
               "macro_recall": sum(c["recall"] for c in per_class) / len(per_class),
               "macro_f1": sum(c["f1"] for c in per_class) / len(per_class),
               "labels": labels, "per_class": per_class, "confusion": conf}
    (a.run / f"{a.split}_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"{a.split}_acc={metrics['test_accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {a.run}", flush=True)


if __name__ == "__main__":
    main()
