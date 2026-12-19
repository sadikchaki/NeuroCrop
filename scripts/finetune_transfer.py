"""RQ2 second number: fine-tune PlantVillage-trained models on PlantDoc
tomato-train rows (upstream train only), best picked on a seeded 90/10
stratified val split. Test split NEVER touched (eval via eval_transfer.py).

Heavy deps (torch, datasets) import lazily inside main() so `--help` works
with system python. Run:
  ~/.venvs/neurocrop/bin/python scripts/finetune_transfer.py --model cnn --epochs 10 --out runs/run_finetune_cnn
  ~/.venvs/neurocrop/bin/python scripts/finetune_transfer.py --model snn --epochs 10 --out runs/run_finetune_snn
Saves best_ft.pt + metrics_ft.json. No test data used.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tomato_labels import PD2PV, PV_TOMATO_10  # noqa: E402  (stdlib only)

BASE = Path(__file__).resolve().parent.parent
L2I = {lb: i for i, lb in enumerate(PV_TOMATO_10)}


def strat_split(rows, seed=42):
    by_label: dict[str, list] = defaultdict(list)
    for r in rows:
        by_label[r["class_label"]].append(r)
    rng = random.Random(seed)
    tr, va = [], []
    for lb in sorted(by_label):
        items = sorted(by_label[lb], key=lambda r: r["filename"])
        rng.shuffle(items)
        n_val = max(1, int(len(items) * 0.10))
        va.extend(items[:n_val])
        tr.extend(items[n_val:])
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr, va


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune on PlantDoc tomato-train.")
    ap.add_argument("--model", choices=["cnn", "snn"], required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--timesteps", type=int, default=15)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init-pt", type=Path, default=None,
                    help="resume from these weights instead of base best "
                         "(survives host reboots: point at best_ft.pt)")
    a = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset

    lr = a.lr or (1e-4 if a.model == "cnn" else 5e-5)
    batch = a.batch or (32 if a.model == "cnn" else 16)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    class PlantDocRows(Dataset):
        def __init__(self, rows, tf):
            self.rows = rows
            self.tf = tf

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            return self.tf(r["image"].convert("RGB")), L2I[PD2PV[r["class_label"]]]

    from datasets import load_dataset
    ds = load_dataset("geraldmc/plantdoc-full", revision="v0.1.0", split="train")
    rows = [r for r in ds if r["split"] == "train" and r["host"] == "Tomato"
            and r["class_label"] in PD2PV]
    tr, va = strat_split(rows, a.seed)
    if a.max_train:
        tr = tr[:a.max_train]
    print(f"model={a.model} train={len(tr)} val={len(va)} lr={lr}", flush=True)

    from torchvision import transforms
    if a.model == "cnn":
        from torchvision import models
        from train_baseline import IMAGENET_MEAN, IMAGENET_STD
        tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                 transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        net = models.efficientnet_b0(weights=None)
        net.classifier[1] = torch.nn.Linear(net.classifier[1].in_features, 10)
        net.load_state_dict(torch.load(
            a.init_pt or BASE / "runs/run_baseline_tomato/best.pt", map_location="cpu"))
        loss_of = lambda out, y: torch.nn.CrossEntropyLoss()(out, y)
    else:
        from train_snn import SpikingCNN, IMAGENET_MEAN, IMAGENET_STD
        tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        net = SpikingCNN(10, img=128)
        net.load_state_dict(torch.load(
            a.init_pt or BASE / "runs/run_snn_tomato/best_snn.pt", map_location="cpu"))
        ce = torch.nn.CrossEntropyLoss()
        loss_of = lambda out, y: ce(out, y)

    train_dl = DataLoader(PlantDocRows(tr, tf), batch_size=batch, shuffle=True,
                          num_workers=a.workers)
    val_dl = DataLoader(PlantDocRows(va, tf), batch_size=batch, shuffle=False,
                        num_workers=a.workers)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    a.out.mkdir(parents=True, exist_ok=True)

    def evaluate():
        net.eval()
        ok = n = 0
        with torch.no_grad():
            for x, y in val_dl:
                out = net(x, a.timesteps)[0] if a.model == "snn" else net(x)
                pred = out.argmax(1)
                ok += (pred == y).sum().item()
                n += len(y)
        return ok / max(1, n)

    best_acc, best_state, history = 0.0, None, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        net.train()
        tot_loss, tot_n = 0.0, 0
        for x, y in train_dl:
            opt.zero_grad()
            out = net(x, a.timesteps)[0] if a.model == "snn" else net(x)
            loss = loss_of(out, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            tot_n += len(y)
        acc = evaluate()
        history.append({"epoch": ep, "train_loss": tot_loss / max(1, tot_n),
                        "val_acc": acc, "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep}/{a.epochs} loss={history[-1]['train_loss']:.3f} "
              f"val_acc={acc:.3f} ({history[-1]['minutes']:.1f} min)", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            torch.save(best_state, a.out / "best_ft.pt")
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        torch.save(best_state, a.out / "best_ft.pt")
    metrics = {"model": a.model, "lr": lr, "epochs": a.epochs,
               "train_n": len(tr), "val_n": len(va), "best_val_acc": best_acc,
               "history": history,
               "note": "PlantDoc-train only; upstream test untouched."}
    (a.out / "metrics_ft.json").write_text(json.dumps(metrics, indent=1))
    print(f"best val_acc={best_acc:.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
