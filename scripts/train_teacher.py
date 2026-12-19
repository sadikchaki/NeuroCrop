"""Conversion-clean teacher: ResNet-18 (ReLU, ImageNet-pretrained) fine-tuned
on tomato leaf splits + D5 clean extension (train-only).

Why ResNet-18: ReLU + avgpool-friendly = SpikingJelly ann2snn convertible;
EfficientNet-B0 (SiLU/SE/depthwise) is not. Same leaf splits + same 10
tomato labels as every baseline; PlantVillage test touched ONLY for the
final read-only eval. D5 paths never overlap any split (verified).

Run teacher: ~/.venvs/neurocrop-cu126/bin/python scripts/train_teacher.py --epochs 8 --batch 64 --out runs/run_teacher_tomato
Saves best_rn18.pt + metrics_teacher.json (val + test acc/P/R/F1/confusion).
Gate: test >= 0.96 or stop before conversion.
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


class ImgListDataset(Dataset):
    """(root, [(relpath, label)]) with train/val transforms. No leakage logic
    here: callers pass pre-vetted path lists (splits + D5-clean only)."""

    def __init__(self, root: Path, items: list[tuple[str, str]],
                 label_to_idx: dict[str, int], train: bool):
        self.root = root
        self.items = items
        self.label_to_idx = label_to_idx
        aug = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()] if train \
            else [transforms.Resize(256), transforms.CenterCrop(224)]
        self.tf = transforms.Compose(aug + [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel, label = self.items[i]
        img = Image.open(self.root / rel).convert("RGB")
        return self.tf(img), label  # items already carry int indices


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
    ap = argparse.ArgumentParser(description="ResNet-18 tomato teacher (conversion-clean).")
    ap.add_argument("--splits", type=Path, default=BASE / "data/plantvillage/leaf_splits.json")
    ap.add_argument("--images", type=Path, default=BASE / "data/plantvillage/images")
    ap.add_argument("--extra", type=Path, default=BASE / "data/tomato-field/clean_train_extra.json")
    ap.add_argument("--no-extra", action="store_true", help="skip D5 merge (ablation)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--avgpool", action="store_true",
                    help="AvgPool instead of MaxPool (for later ANN2SNN conversion)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=BASE / "runs/run_teacher_tomato")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable")
    device = torch.device(a.device)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    splits = json.loads(a.splits.read_text(encoding="utf-8"))["splits"]
    pv = lambda p: p.split("raw/color/")[1].split("/")[0]
    pre = "data/plantvillage/images/"
    tr = [(pre + p, pv(p)) for p in sorted(s for s in splits["train"] if "/Tomato" in s)]
    va = [(pre + p, pv(p)) for p in sorted(s for s in splits["val"] if "/Tomato" in s)]
    te = [(pre + p, pv(p)) for p in sorted(s for s in splits["test"] if "/Tomato" in s)]
    rng = random.Random(0)
    rng.shuffle(tr)
    rng.shuffle(va)
    n_d5 = 0
    if not a.no_extra:
        d5 = json.loads(a.extra.read_text(encoding="utf-8"))
        extra = [("data/" + rel, lb) for lb, rels in d5["paths"].items() for rel in rels]
        rng.shuffle(extra)
        tr = tr + extra
        rng.shuffle(tr)
        n_d5 = len(extra)
    tr = tr[:a.max_train or len(tr)]
    va = va[:a.max_val or len(va)]
    labels = sorted({lb for _, lb in tr + va + te})
    assert len(labels) == 10, labels
    l2i = {lb: i for i, lb in enumerate(labels)}
    tr = [(p, l2i[lb]) if isinstance(lb, str) else (p, lb) for p, lb in tr]
    va = [(p, l2i[lb]) if isinstance(lb, str) else (p, lb) for p, lb in va]
    te = [(p, l2i[lb]) if isinstance(lb, str) else (p, lb) for p, lb in te]
    print(f"train={len(tr)} (+{n_d5} D5) val={len(va)} test={len(te)} device={a.device}",
          flush=True)
    dl = lambda items, train: DataLoader(
        ImgListDataset(BASE, items, l2i, train),
        batch_size=a.batch, shuffle=train, num_workers=a.workers, pin_memory=False)
    train_dl, val_dl = dl(tr, True), dl(va, False)

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(model.fc.in_features, len(labels))
    if a.avgpool:
        model.maxpool = torch.nn.AvgPool2d(3, stride=2, padding=1)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    a.out.mkdir(parents=True, exist_ok=True)

    def run_split(loader, train_mode):
        model.train(train_mode)
        conf = [[0] * len(labels) for _ in labels]
        tot_loss, ok, n = 0.0, 0, 0
        ctx = torch.enable_grad() if train_mode else torch.no_grad()
        with ctx:
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                if train_mode:
                    opt.zero_grad()
                out = model(x)
                loss = loss_fn(out, y)
                if train_mode:
                    loss.backward()
                    opt.step()
                tot_loss += loss.item() * len(y)
                pred = out.argmax(1)
                for t, p in zip(y.tolist(), pred.tolist()):
                    conf[t][p] += 1
                    ok += t == p
                    n += 1
        return tot_loss / max(1, n), ok / max(1, n), conf

    best_acc, best_state, history = 0.0, None, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, _, _ = run_split(train_dl, True)
        _, acc, conf = run_split(val_dl, False)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_acc": acc,
                        "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep}/{a.epochs} loss={tr_loss:.3f} val_acc={acc:.4f} "
              f"({history[-1]['minutes']:.1f} min)", flush=True)
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.detach().cpu().clone()
                                         for k, v in model.state_dict().items()}
            torch.save(best_state, a.out / "best_rn18.pt")
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_state, a.out / "best_rn18.pt")
    # final read-only held-out test on best weights
    model.load_state_dict(best_state)
    te_dl = DataLoader(ImgListDataset(BASE, te, l2i, False), batch_size=a.batch,
                       shuffle=False, num_workers=a.workers)
    _, test_acc, test_conf = run_split(te_dl, False)
    per_class = prf1(test_conf)
    metrics = {"model": "resnet18-teacher", "labels": labels, "epochs": a.epochs,
               "device": str(device), "d5_extra": n_d5, "avgpool": a.avgpool,
               "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
               if device.type == "cuda" else 0.0,
               "val_accuracy": best_acc, "test_accuracy": test_acc,
               "macro_precision": sum(c["precision"] for c in per_class) / len(per_class),
               "macro_recall": sum(c["recall"] for c in per_class) / len(per_class),
               "macro_f1": sum(c["f1"] for c in per_class) / len(per_class),
               "per_class": per_class, "confusion": test_conf,
               "history": history,
               "note": "Conversion-clean ReLU teacher; D5 train-only; test read-only."}
    (a.out / "metrics_teacher.json").write_text(json.dumps(metrics, indent=1))
    print(f"best val={best_acc:.4f} TEST={test_acc:.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
