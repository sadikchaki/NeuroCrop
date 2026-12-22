"""Field adaptation of the GAP spiking CNN (Obj-3: lab -> field photos).

Start: runs/run_snn_gap/best_snn.pt (PlantVillage lab images). Each epoch trains on
  field:  PlantDoc tomato-train (90% split) [+ TOM2024 train with --tom]
  replay: an equal number of fresh PlantVillage train images (keeps lab accuracy)
with strong photo augmentation (random crops/scale, flips, rotation, colour,
blur) to mimic phone photos. Checkpoint = best mean accuracy on the FIELD
validation sets (PlantDoc val [+ TOM2024 val]); test sets are never used here
(scripts/eval_field.py does that).

--arch rn18 fine-tunes the ImageNet-pretrained ResNet-18 teacher (avgpool,
conversion-clean, runs/run_teacher_avgpool) the same way, at 224 px; it is later
converted to a spiking network (scripts/eval_field.py --arch converted).

Run (WSL GPU venv):
  python scripts/finetune_field.py --tom --epochs 20 --out runs/run_field_gap_tom
  python scripts/finetune_field.py --epochs 20 --out runs/run_field_gap_pdonly     # ablation
  python scripts/finetune_field.py --arch rn18 --tom --epochs 12 --out runs/run_field_rn18_tom
  python scripts/finetune_field.py --arch rn18 --tom --epochs 12 --light-aug --out runs/run_field_rn18_tom_light
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_data import plantdoc, plantvillage, tom2024  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
STEPS = 15
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Items(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        load, y = self.items[i]
        return self.tf(load()), y


def build(arch: str):
    if arch == "gap":
        from train_snn import SpikingCNN
        return SpikingCNN(10, img=128, gap=True)
    from torchvision import models
    net = models.resnet18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, 10)
    net.maxpool = torch.nn.AvgPool2d(3, stride=2, padding=1)  # conversion-clean, weight-free
    return net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["gap", "rn18"], default="gap")
    ap.add_argument("--tom", action="store_true", help="add TOM2024 field photos")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--light-aug", action="store_true",
                    help="wider exposure range for phone photos: brightness x0.5-x2 (+-1 camera stop), contrast 0.5")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from torchvision import transforms as T
    random.seed(a.seed)
    IMG = 128 if a.arch == "gap" else 224
    init = a.init or BASE / ("runs/run_snn_gap/best_snn.pt" if a.arch == "gap" else "runs/run_teacher_avgpool/best_rn18.pt")
    ckpt = "best_snn.pt" if a.arch == "gap" else "best_rn18.pt"
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.35, 1.0)), T.RandomHorizontalFlip(),
                          T.RandomVerticalFlip(), T.RandomRotation(20),
                          (T.ColorJitter((0.5, 2.0), 0.5, 0.3, 0.05) if a.light_aug else T.ColorJitter(0.3, 0.3, 0.3, 0.05)), T.RandomApply([T.GaussianBlur(5)], p=0.2),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])

    field_tr = plantdoc("train", a.seed) + (tom2024("train") if a.tom else [])
    vals = {"plantdoc_val": plantdoc("val", a.seed)}
    if a.tom:
        vals["tom2024_val"] = tom2024("val")
    print(f"field train={len(field_tr)} " + " ".join(f"{k}={len(v)}" for k, v in vals.items()) +
          f" device={device}", flush=True)

    net = build(a.arch)
    net.load_state_dict(torch.load(init, map_location="cpu"))
    net.to(device)
    fwd = (lambda x: net(x, STEPS)[0]) if a.arch == "gap" else net
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    ce = torch.nn.CrossEntropyLoss()

    def evaluate(items):
        net.eval()
        ok = 0
        with torch.no_grad():
            for x, y in DataLoader(Items(items, eval_tf), batch_size=64, num_workers=a.workers):
                ok += int((fwd(x.to(device)).argmax(1).cpu() == y).sum())
        return ok / max(1, len(items))

    a.out.mkdir(parents=True, exist_ok=True)
    start = {k: evaluate(v) for k, v in vals.items()}
    best, history = sum(start.values()) / len(start), [{"epoch": 0, **start}]
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, a.out / ckpt)
    print(f"epoch 0 (start) {start}", flush=True)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        items = field_tr + plantvillage("train", n=len(field_tr), seed=a.seed * 1000 + ep)
        net.train()
        tot, n = 0.0, 0
        for x, y in DataLoader(Items(items, train_tf), batch_size=a.batch, shuffle=True,
                               num_workers=a.workers, drop_last=True):
            opt.zero_grad()
            loss = ce(fwd(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        acc = {k: evaluate(v) for k, v in vals.items()}
        score = sum(acc.values()) / len(acc)
        history.append({"epoch": ep, "train_loss": tot / max(1, n), **acc, "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep}/{a.epochs} loss={tot / max(1, n):.3f} {acc} ({history[-1]['minutes']:.1f} min)", flush=True)
        if score > best:
            best = score
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, a.out / ckpt)
    (a.out / "metrics_field.json").write_text(json.dumps(
        {"arch": a.arch, "init": str(init), "tom2024": a.tom, "light_aug": a.light_aug, "epochs": a.epochs, "lr": a.lr, "field_train_n": len(field_tr),
         "val_sets": {k: len(v) for k, v in vals.items()}, "best_mean_field_val": best,
         "selection": "best mean field-val accuracy (epoch 0 = unchanged start weights)",
         "history": history}, indent=1), encoding="utf-8")
    print(f"best mean field val={best:.3f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
