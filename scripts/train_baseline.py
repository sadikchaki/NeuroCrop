"""Proposal Phase-1 CNN baseline: EfficientNet-B0 on PlantVillage leaf splits.

Uses data/plantvillage/leaf_splits.json (leaf-grouped, no same-leaf leakage).
Tomato subset (10 classes, 18,160 imgs) matches our sensor demo crop; --subset all
uses all 38 classes. Saves best.pt + metrics.json (accuracy/precision/recall/F1,
confusion matrix) for the future SNN comparison (H0/H1).

Run smoke:  --subset tomato --epochs 1 --batch 8 --max-train 64 --max-val 32 --out runs/run_baseline_smoke
Run real:   --subset tomato --epochs 5 --batch 32 --out runs/run_baseline_tomato
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BASE = Path(__file__).resolve().parent.parent
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SplitListDataset(Dataset):
    def __init__(self, root: Path, paths: list[str], label_to_idx: dict[str, int], train: bool):
        self.root = root
        self.paths = paths
        self.label_to_idx = label_to_idx
        aug = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()] if train \
            else [transforms.Resize(256), transforms.CenterCrop(224)]
        self.tf = transforms.Compose(aug + [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rel = self.paths[i]
        label = rel.split("raw/color/")[1].split("/")[0]
        img = Image.open(self.root / rel).convert("RGB")
        return self.tf(img), self.label_to_idx[label]


def split_subset(splits: dict, subset: str, max_train: int, max_val: int):
    def keep(p):
        return True if subset == "all" else "/Tomato" in p
    tr = sorted(p for p in splits["train"] if keep(p))
    va = sorted(p for p in splits["val"] if keep(p))
    te = sorted(p for p in splits["test"] if keep(p))
    rng = random.Random(0)
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr[:max_train or len(tr)], va[:max_val or len(va)], te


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
    ap = argparse.ArgumentParser(description="EfficientNet-B0 PlantVillage baseline.")
    ap.add_argument("--splits", type=Path, default=BASE / "data/plantvillage/leaf_splits.json")
    ap.add_argument("--images", type=Path, default=BASE / "data/plantvillage/images")
    ap.add_argument("--subset", choices=["tomato", "all"], default="tomato")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=BASE / "runs/run_baseline_tomato")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    splits = json.loads(a.splits.read_text(encoding="utf-8"))["splits"]
    tr_paths, va_paths, te_paths = split_subset(splits, a.subset, a.max_train, a.max_val)
    labels = sorted({p.split("raw/color/")[1].split("/")[0]
                     for p in tr_paths + va_paths + te_paths})
    l2i = {lb: i for i, lb in enumerate(labels)}
    print(f"subset={a.subset} classes={len(labels)} train={len(tr_paths)} val={len(va_paths)} test={len(te_paths)}", flush=True)
    dl = lambda paths, train: DataLoader(
        SplitListDataset(a.images, paths, l2i, train), batch_size=a.batch,
        shuffle=train, num_workers=a.workers, pin_memory=False)
    train_dl, val_dl = dl(tr_paths, True), dl(va_paths, False)

    device = torch.device("cpu")
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(labels))
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    a.out.mkdir(parents=True, exist_ok=True)
    best_acc, best_state, history = 0.0, None, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss, tot_ok, tot_n = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            tot_ok += (out.argmax(1) == y).sum().item()
            tot_n += len(y)
        model.eval()
        conf = [[0] * len(labels) for _ in labels]
        ok = n = 0
        with torch.no_grad():
            for x, y in val_dl:
                pred = model(x.to(device)).argmax(1).cpu()
                for t, p in zip(y.tolist(), pred.tolist()):
                    conf[t][p] += 1
                    ok += t == p
                    n += 1
        acc = ok / max(1, n)
        history.append({"epoch": ep, "train_loss": tot_loss / max(1, tot_n),
                        "train_acc": tot_ok / max(1, tot_n), "val_acc": acc,
                        "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep}/{a.epochs} loss={history[-1]['train_loss']:.3f} "
              f"train_acc={history[-1]['train_acc']:.3f} val_acc={acc:.3f} "
              f"({history[-1]['minutes']:.1f} min)", flush=True)
        if acc > best_acc:
            # clone: v.cpu() alone aliases live params (same bug lost SNN best 2026-09-11)
            best_acc, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(best_state, a.out / "best.pt")
    per_class = prf1(conf)
    metrics = {"subset": a.subset, "labels": labels, "epochs": a.epochs,
               "val_accuracy": best_acc,
               "macro_precision": sum(c["precision"] for c in per_class) / len(per_class),
               "macro_recall": sum(c["recall"] for c in per_class) / len(per_class),
               "macro_f1": sum(c["f1"] for c in per_class) / len(per_class),
               "per_class": per_class, "confusion": conf,
               "heldout_test_n": len(te_paths),
               "history": history,
               "note": "Leaf-grouped splits; test split held out untouched for SNN comparison."}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"best val_acc={best_acc:.4f} macro_f1={metrics['macro_f1']:.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
