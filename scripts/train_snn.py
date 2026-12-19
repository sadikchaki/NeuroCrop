"""Proposal Phase-1 SNN: compact spiking CNN (snnTorch LIF, surrogate gradients)
on the SAME tomato leaf splits as the EfficientNet baseline, for an honest
CNN-vs-SNN comparison (accuracy + latency + size + spike-rate energy proxy).

Why not convert EfficientNet directly: rate-coding a depthwise SiLU net needs
100+ timesteps x 12.7k images on CPU (too slow) and is lossy. A small SNN
trained with surrogate gradients is the standard feasible path and shows real
LIF temporal dynamics for the panel.

Net: 128px -> Conv3-32/LIF/Pool -> Conv32-64/LIF/Pool -> FC(64*32*32,256)/LIF
-> FC(256,10). Static image repeated over T steps (rate-style input);
loss = CE on summed membrane/readout spikes. Saves best_snn.pt + metrics_snn.json.

Smoke: --epochs 1 --timesteps 5 --batch 8 --img 64 --max-train 64 --max-val 32 --out runs/run_snn_smoke
Real:  --epochs 5 --timesteps 25 --batch 32 --img 128 --out runs/run_snn_tomato
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import snntorch as snn
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

BASE = Path(__file__).resolve().parent.parent
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SplitListDataset(Dataset):
    def __init__(self, root: Path, paths: list[str], label_to_idx: dict[str, int], img: int,
                 train: bool = False, augment: bool = False):
        self.root = root
        self.paths = paths
        self.label_to_idx = label_to_idx
        if train and augment:
            aug = [transforms.RandomResizedCrop(img, scale=(0.8, 1.0)),
                   transforms.RandomHorizontalFlip()]
        else:
            aug = [transforms.Resize((img, img))]
        self.tf = transforms.Compose(aug + [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rel = self.paths[i]
        label = rel.split("raw/color/")[1].split("/")[0]
        return self.tf(Image.open(self.root / rel).convert("RGB")), self.label_to_idx[label]


class SpikingCNN(torch.nn.Module):
    def __init__(self, n_classes: int, beta: float = 0.9, img: int = 128,
                 gap: bool = False):
        super().__init__()
        self.gap = gap
        self.conv1 = torch.nn.Conv2d(3, 32, 5, padding=2)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=snn.surrogate.fast_sigmoid())
        self.pool = torch.nn.MaxPool2d(2)
        self.conv2 = torch.nn.Conv2d(32, 64, 5, padding=2)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=snn.surrogate.fast_sigmoid())
        if gap:
            # deployable head: global average pool -> 64-d (kills the 16.7M flat FC)
            self.gapool = torch.nn.AdaptiveAvgPool2d(1)
            self.fc1 = torch.nn.Linear(64, 256)
        else:
            flat = 64 * (img // 4) * (img // 4)  # two 2x pools
            self.fc1 = torch.nn.Linear(flat, 256)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=snn.surrogate.fast_sigmoid())
        self.fc2 = torch.nn.Linear(256, n_classes)
        self.lif_out = snn.Leaky(beta=beta, spike_grad=snn.surrogate.fast_sigmoid(),
                                  reset_mechanism="none")

    def forward(self, x, steps: int):
        for attr in ("lif1", "lif2", "lif3", "lif_out"):
            getattr(self, attr).reset_mem()
        spk_sum = 0
        spikes = 0
        for _ in range(steps):
            spk1, _ = self.lif1(self.conv1(x))
            h = self.pool(spk1)
            spk2, _ = self.lif2(self.conv2(h))
            h = self.pool(spk2)
            h = self.gapool(h).flatten(1) if self.gap else h.flatten(1)
            spk3, _ = self.lif3(self.fc1(h))
            out_spk, out_mem = self.lif_out(self.fc2(spk3))
            spk_sum = spk_sum + out_spk + out_mem
            spikes += out_spk.sum().item()
        total_neurons = x.shape[0] * steps * sum(
            m.shape.numel() if hasattr(m, "shape") else 0 for m in [out_spk])
        return spk_sum, spikes, total_neurons


def main() -> None:
    ap = argparse.ArgumentParser(description="Spiking CNN tomato baseline.")
    ap.add_argument("--splits", type=Path, default=BASE / "data/plantvillage/leaf_splits.json")
    ap.add_argument("--images", type=Path, default=BASE / "data/plantvillage/images")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--timesteps", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=BASE / "runs/run_snn_tomato")
    ap.add_argument("--augment", action="store_true",
                    help="CNN-parity train augmentation (crop+flip)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/checkpoint_last.pt (reboot-proof)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="cuda uses RTX 4050 (watch 4GB cap); cpu default preserves old behavior")
    ap.add_argument("--gap", action="store_true",
                    help="deployable GAP head (~0.14M params instead of 16.8M)")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    splits = json.loads(a.splits.read_text(encoding="utf-8"))["splits"]
    tr = sorted(p for p in splits["train"] if "/Tomato" in p)
    va = sorted(p for p in splits["val"] if "/Tomato" in p)
    te = sorted(p for p in splits["test"] if "/Tomato" in p)
    rng = random.Random(0)
    rng.shuffle(tr)
    rng.shuffle(va)
    tr, va = tr[:a.max_train or len(tr)], va[:a.max_val or len(va)]
    labels = sorted({p.split("raw/color/")[1].split("/")[0] for p in tr + va + te})
    l2i = {lb: i for i, lb in enumerate(labels)}
    print(f"classes={len(labels)} train={len(tr)} val={len(va)} test={len(te)} steps={a.timesteps}", flush=True)
    dl = lambda paths, train: DataLoader(
        SplitListDataset(a.images, paths, l2i, a.img, train, a.augment), batch_size=a.batch,
        shuffle=train, num_workers=a.workers)
    train_dl, val_dl = dl(tr, True), dl(va, False)

    net = SpikingCNN(len(labels), img=a.img, gap=a.gap)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but torch.cuda.is_available() is False")
    device = torch.device(a.device)
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    a.out.mkdir(parents=True, exist_ok=True)
    best_acc, best_state, history, start_ep = 0.0, None, [], 1
    if a.resume and (a.out / "checkpoint_last.pt").exists():
        ck = torch.load(a.out / "checkpoint_last.pt", map_location="cpu")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        best_acc, history = ck["best_acc"], ck["history"]
        start_ep = ck["epoch"] + 1
        if (a.out / "best_snn.pt").exists():
            best_state = torch.load(a.out / "best_snn.pt", map_location="cpu")
        print(f"resumed at epoch {start_ep} (best_acc={best_acc:.4f})", flush=True)

    def evaluate():
        net.eval()
        conf = [[0] * len(labels) for _ in labels]
        ok = n = spk = tot = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                out, s, t = net(x, a.timesteps)
                pred = out.argmax(1).cpu()
                for t_, p_ in zip(y.tolist(), pred.tolist()):
                    conf[t_][p_] += 1
                    ok += t_ == p_
                    n += 1
                spk += s
                tot += t
        return ok / max(1, n), spk / max(1, tot), conf

    if start_ep > a.epochs:
        print(f"nothing to do (checkpoint at epoch {start_ep - 1} >= {a.epochs})", flush=True)
        return
    for ep in range(start_ep, a.epochs + 1):
        t0 = time.time()
        net.train()
        tot_loss, tot_n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out, _, _ = net(x, a.timesteps)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            tot_n += len(y)
        acc, rate, _ = evaluate()
        history.append({"epoch": ep, "train_loss": tot_loss / max(1, tot_n),
                        "val_acc": acc, "spike_rate": rate,
                        "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep}/{a.epochs} loss={history[-1]['train_loss']:.3f} "
              f"val_acc={acc:.3f} spike_rate={rate:.4f} "
              f"({history[-1]['minutes']:.1f} min)", flush=True)
        if acc > best_acc:
            best_acc = acc
            # MUST clone: v.cpu() on CPU tensors returns self (no copy),
            # so without clone best_state silently tracks live params and the
            # final save persists last-epoch weights (lost a 0.35 best to a
            # collapsed 0.055 final on 2026-09-11 — 24/24 tensors identical).
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            torch.save(best_state, a.out / "best_snn.pt")
        # Epoch checkpoint: survives WSL reboot/OOM-kill (killed run lost all progress).
        torch.save({"epoch": ep,
                    "model": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    "opt": opt.state_dict(), "best_acc": best_acc,
                    "history": history}, a.out / "checkpoint_last.pt")
    if best_state is None:  # never improved (e.g. killed before epoch 1 val)
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    torch.save(best_state, a.out / "best_snn.pt")
    params = sum(p.numel() for p in net.parameters())
    metrics = {"model": "spiking-cnn-lif", "labels": labels, "epochs": a.epochs,
               "timesteps": a.timesteps, "augment": a.augment,
               "device": str(device),
               "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
               if device.type == "cuda" else 0.0,
               "val_accuracy": best_acc,
               "mean_spike_rate": history[-1]["spike_rate"] if history else 0.0,
               "params": params, "history": history,
               "heldout_test_n": len(te),
               "note": "Same leaf splits as CNN baseline; test split untouched."}
    (a.out / "metrics_snn.json").write_text(json.dumps(metrics, indent=1))
    print(f"best val_acc={best_acc:.4f} params={params} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
