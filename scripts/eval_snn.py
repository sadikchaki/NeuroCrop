"""Held-out TEST eval for the SNN tomato run (test split never touched in training).

Loads runs/run_snn_tomato/best_snn.pt + data/plantvillage/leaf_splits.json,
reports accuracy / macro-P/R/F1 / confusion on the 2,734 test images.
Writes runs/run_snn_tomato/test_metrics.json. No training, no grad.

Run: ~/.venvs/neurocrop/bin/python scripts/eval_snn.py --out runs/run_snn_tomato
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_snn import SplitListDataset, SpikingCNN  # noqa: E402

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
    ap = argparse.ArgumentParser(description="SNN held-out test eval.")
    ap.add_argument("--splits", type=Path, default=BASE / "data/plantvillage/leaf_splits.json")
    ap.add_argument("--images", type=Path, default=BASE / "data/plantvillage/images")
    ap.add_argument("--run", type=Path, default=BASE / "runs/run_snn_tomato")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--gap", action="store_true", help="GAP-head weights")
    ap.add_argument("--timesteps", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    splits = json.loads(a.splits.read_text(encoding="utf-8"))["splits"]
    te = sorted(p for p in splits[a.split] if "/Tomato" in p)
    tr = sorted(p for p in splits["train"] if "/Tomato" in p)
    va = sorted(p for p in splits["val"] if "/Tomato" in p)
    labels = sorted({p.split("raw/color/")[1].split("/")[0] for p in tr + va + te})
    l2i = {lb: i for i, lb in enumerate(labels)}
    print(f"test_n={len(te)} classes={len(labels)} steps={a.timesteps}", flush=True)

    dl = DataLoader(SplitListDataset(a.images, te, l2i, a.img),
                    batch_size=a.batch, shuffle=False, num_workers=a.workers)
    net = SpikingCNN(len(labels), img=a.img, gap=a.gap)
    net.load_state_dict(torch.load(a.run / "best_snn.pt", map_location="cpu"))
    net.eval()
    conf = [[0] * len(labels) for _ in labels]
    ok = n = 0
    scored = []  # (softmax confidence, correct) for the uncertain-cutoff table
    with torch.no_grad():
        for x, y in dl:
            c, pred = torch.softmax(net(x, a.timesteps)[0], 1).max(1)
            for t, p, cc in zip(y.tolist(), pred.tolist(), c.tolist()):
                conf[t][p] += 1
                ok += t == p
                n += 1
                scored.append((cc, t == p))
    selective = {str(th): {"coverage": sum(c >= th for c, _ in scored) / max(1, n),
                           "accuracy": sum(k for c, k in scored if c >= th)
                           / max(1, sum(c >= th for c, _ in scored))}
                 for th in (0.5, 0.6, 0.7, 0.8, 0.9)}
    per_class = prf1(conf)
    metrics = {"model": "spiking-cnn-lif", "split": a.split, "n": n,
               "test_accuracy": ok / max(1, n),
               "macro_precision": sum(c["precision"] for c in per_class) / len(per_class),
               "macro_recall": sum(c["recall"] for c in per_class) / len(per_class),
               "macro_f1": sum(c["f1"] for c in per_class) / len(per_class),
               "labels": labels, "per_class": per_class, "confusion": conf,
               "selective_by_confidence": selective}
    (a.run / f"{a.split}_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(f"test_acc={metrics['test_accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {a.run}", flush=True)


if __name__ == "__main__":
    main()
