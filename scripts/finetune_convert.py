"""Converted-SNN low-T recovery: 99.9% conversion of the avgpool teacher,
then surrogate-gradient fine-tuning on PlantDoc tomato-train at low T.

Upstream test NEVER touched in training (final read-only transfer eval).
Saves best_ft_convert.pt + metrics_ft_convert.json (val curve + transfer).
Run: ~/.venvs/neurocrop-cu126/bin/python scripts/finetune_convert.py --epochs 10 --out runs/run_convert_ft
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
from finetune_transfer import strat_split  # noqa: E402 (light: stdlib+path only at import? torch needed - inside main below is safer, but tests import module; keep top-level like siblings)
from tomato_labels import PD2PV, PV_TOMATO_10  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
L2I = {lb: i for i, lb in enumerate(PV_TOMATO_10)}


class PlantDocDS(Dataset):
    def __init__(self, rows, tf):
        self.rows = rows
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(r["image"].convert("RGB")), L2I[PD2PV[r["class_label"]]]


def run_net(net, x, steps):
    for m in net.modules():
        if hasattr(m, "reset"):
            m.reset()
    out = None
    for _ in range(steps):
        out = net(x) if out is None else out + net(x)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune converted SNN at low T.")
    ap.add_argument("--teacher-weights", type=Path,
                    default=BASE / "runs/run_teacher_avgpool/best_rn18.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--timesteps", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable")
    device = torch.device(a.device)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    from datasets import load_dataset
    from torchvision import models, transforms
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    ds = load_dataset("geraldmc/plantdoc-full", revision="v0.1.0", split="train")
    rows = [r for r in ds if r["split"] == "train" and r["host"] == "Tomato"
            and r["class_label"] in PD2PV]
    tr, va = strat_split(rows, a.seed)
    if a.max_train:
        tr = tr[:a.max_train]
    te_rows = [r for r in ds if r["split"] == "test" and r["host"] == "Tomato"
               and r["class_label"] in PD2PV]
    print(f"train={len(tr)} val={len(va)} test(held out)={len(te_rows)}", flush=True)
    mk = lambda rr, sh: DataLoader(PlantDocDS(rr, tf), batch_size=a.batch,
                                   shuffle=sh, num_workers=a.workers)
    train_dl, val_dl = mk(tr, True), mk(va, False)

    teacher = models.resnet18(weights=None)
    teacher.fc = torch.nn.Linear(teacher.fc.in_features, 10)
    teacher.load_state_dict(torch.load(a.teacher_weights, map_location="cpu"))
    teacher.maxpool = torch.nn.AvgPool2d(3, stride=2, padding=1)
    teacher.eval()
    from spikingjelly.activation_based import ann2snn
    net = ann2snn.Converter(mode="99.9%", dataloader=train_dl,
                            device=device)(teacher)
    net.to(device)
    n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"trainable params: {n_trainable}", flush=True)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=a.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    a.out.mkdir(parents=True, exist_ok=True)

    def evaluate(loader):
        net.eval()
        ok = n = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                pred = run_net(net, x, a.timesteps).argmax(1)
                ok += (pred == y).sum().item()
                n += len(y)
        net.train()
        return ok / max(1, n)

    best_acc, best_state, history = 0.0, None, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        net.train()
        tot_loss, tot_n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(run_net(net, x, a.timesteps), y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            tot_n += len(y)
        acc = evaluate(val_dl)
        history.append({"epoch": ep, "train_loss": tot_loss / max(1, tot_n),
                        "val_acc": acc, "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep}/{a.epochs} loss={history[-1]['train_loss']:.3f} "
              f"val_acc={acc:.3f} ({history[-1]['minutes']:.1f} min)", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            torch.save(best_state, a.out / "best_ft_convert.pt")
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        torch.save(best_state, a.out / "best_ft_convert.pt")
    # final read-only transfer on best weights
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    te_dl = mk(te_rows, False)
    t_ok = t_n = 0
    net.eval()
    with torch.no_grad():
        for x, y in te_dl:
            x, y = x.to(device), y.to(device)
            pred = run_net(net, x, a.timesteps).argmax(1)
            t_ok += (pred == y).sum().item()
            t_n += len(y)
    metrics = {"model": "resnet18-converted-ft", "timesteps": a.timesteps,
               "lr": a.lr, "epochs": a.epochs, "train_n": len(tr),
               "val_n": len(va), "best_val_acc": best_acc,
               "transfer_accuracy": t_ok / max(1, t_n), "transfer_n": t_n,
               "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
               if device.type == "cuda" else 0.0,
               "history": history,
               "note": "PlantDoc-train only; upstream test read-only at end."}
    (a.out / "metrics_ft_convert.json").write_text(json.dumps(metrics, indent=1))
    print(f"best val={best_acc:.4f} TRANSFER={metrics['transfer_accuracy']:.4f} -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
