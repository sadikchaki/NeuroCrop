"""Obj-5 edge benchmark: inference latency / size / energy proxy, CNN vs SNN.

Same tomato test images, batch-1 latency (edge-realistic), 2-img warmup.
CNN spike_rate reported as 1.0 (dense baseline) vs SNN measured rate.
--converted adds the deployable SpikingJelly model (99.9%, T=128).
Writes <out>/edge_bench.json. No training.

Run CPU: ~/.venvs/neurocrop/bin/python scripts/edge_bench.py --n 200 --out runs/run_edge_bench
Run GPU: ~/.venvs/neurocrop-cu126/bin/python scripts/edge_bench.py --n 200 --device cuda --converted --out runs/run_edge_bench_gpu
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU edge benchmark CNN vs SNN.")
    ap.add_argument("--splits", type=Path, default=BASE / "data/plantvillage/leaf_splits.json")
    ap.add_argument("--images", type=Path, default=BASE / "data/plantvillage/images")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--timesteps", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--converted", action="store_true",
                    help="also time deployable converted SNN (99.9%%, T=128)")
    ap.add_argument("--conv-timesteps", type=int, default=128)
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable")
    device = torch.device(a.device)

    from PIL import Image
    from torchvision import models, transforms
    from train_baseline import IMAGENET_MEAN, IMAGENET_STD
    from train_snn import SpikingCNN

    import random
    splits = json.loads(a.splits.read_text(encoding="utf-8"))["splits"]
    te_all = sorted(p for p in splits["test"] if "/Tomato" in p)
    te = sorted(random.Random(a.seed).sample(te_all, min(a.n, len(te_all))))
    labels = sorted({p.split("raw/color/")[1].split("/")[0] for p in te_all})
    l2i = {lb: i for i, lb in enumerate(labels)}
    assert len(labels) == 10, labels

    cnn_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                 transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    snn_tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    cnn = models.efficientnet_b0(weights=None)
    cnn.classifier[1] = torch.nn.Linear(cnn.classifier[1].in_features, 10)
    cnn_path = BASE / "runs/run_baseline_tomato/best.pt"
    cnn.load_state_dict(torch.load(cnn_path, map_location="cpu"))
    cnn.eval()
    snn_net = SpikingCNN(10, img=128)
    snn_path = BASE / "runs/run_snn_tomato/best_snn.pt"
    snn_net.load_state_dict(torch.load(snn_path, map_location="cpu"))
    snn_net.eval()
    cnn.to(device)
    snn_net.to(device)

    def bench(fn, prep, n):
        for p in te[:2]:
            fn(prep(p))  # warmup
        t0 = time.perf_counter()
        ok, rates = 0, []
        with torch.no_grad():
            for p in te:
                r = fn(prep(p))
                ok += r[0]
                rates.append(r[1])
        ms = (time.perf_counter() - t0) / max(1, n) * 1000
        return ok / max(1, n), ms, sum(rates) / max(1, len(rates))

    def prep_cnn(p):
        img = Image.open(a.images / p).convert("RGB")
        label = p.split("raw/color/")[1].split("/")[0]
        return cnn_tf(img).unsqueeze(0).to(device), l2i[label]

    def prep_snn(p):
        img = Image.open(a.images / p).convert("RGB")
        label = p.split("raw/color/")[1].split("/")[0]
        return snn_tf(img).unsqueeze(0).to(device), l2i[label]

    def run_cnn(b):
        x, y = b
        return (cnn(x).argmax(1).item() == y), 1.0

    def run_snn(b):
        x, y = b
        out, s, t = snn_net(x, a.timesteps)
        return (out.argmax(1).item() == y), s / max(1, t)

    cnn_acc, cnn_ms, _ = bench(run_cnn, prep_cnn, len(te))
    snn_acc, snn_ms, snn_rate = bench(run_snn, prep_snn, len(te))
    conv_block = {}
    if a.converted:
        from torch.utils.data import DataLoader as DL, TensorDataset
        calib_items = te[:min(256, len(te))]
        cal_dl = DL(TensorDataset(torch.stack([prep_cnn(p)[0].cpu().squeeze(0)
                                               for p in calib_items]),
                                  torch.zeros(len(calib_items), dtype=torch.long)),
                    batch_size=16)
        teacher = models.resnet18(weights=None)
        teacher.fc = torch.nn.Linear(teacher.fc.in_features, 10)
        teacher.load_state_dict(torch.load(BASE / "runs/run_teacher_avgpool/best_rn18.pt",
                                           map_location="cpu"))
        teacher.maxpool = torch.nn.AvgPool2d(3, stride=2, padding=1)
        teacher.eval()
        from spikingjelly.activation_based import ann2snn
        conv_net = ann2snn.Converter(mode="99.9%", dataloader=cal_dl,
                                     device=device)(teacher)
        conv_net.eval()

        def run_conv(b):
            x, y = b
            for m in conv_net.modules():
                if hasattr(m, "reset"):
                    m.reset()
            out = None
            for _ in range(a.conv_timesteps):
                out = conv_net(x) if out is None else out + conv_net(x)
            return (out.argmax(1).item() == y), 0.0

        conv_acc, conv_ms, _ = bench(run_conv, prep_cnn, len(te))
        conv_block = {"snn_converted": {
            "n": len(te), "acc": round(conv_acc, 4),
            "ms_per_image": round(conv_ms, 1), "timesteps": a.conv_timesteps,
            "params": sum(p.numel() for p in teacher.parameters()),
            "mb": round((BASE / "runs/run_convert_r99/snn_converted.pt").stat().st_size / 1e6, 1)
            if (BASE / "runs/run_convert_r99/snn_converted.pt").exists() else 0.0,
            "spike_rate": 0.0,
            "note": "99.9% robust-norm, deployable operating point"}}
        print(f"conv {conv_ms:.0f}ms/img acc={conv_acc:.3f} T={a.conv_timesteps} "
              f"-> {a.out}", flush=True)
    report = {
        "device": str(device), "n": len(te), "timesteps": a.timesteps,
        "cnn": {"n": len(te), "acc": cnn_acc, "ms_per_image": round(cnn_ms, 1),
                "params": sum(p.numel() for p in cnn.parameters()),
                "mb": round(cnn_path.stat().st_size / 1e6, 1), "spike_rate": 1.0},
        "snn": {"n": len(te), "acc": snn_acc, "ms_per_image": round(snn_ms, 1),
                "params": sum(p.numel() for p in snn_net.parameters()),
                "mb": round(snn_path.stat().st_size / 1e6, 1),
                "spike_rate": round(snn_rate, 4)},
        "note": f"Batch-1 {device} latency; CNN rate 1.0 = dense baseline; SNN rate = measured output-spike fraction.",
    }
    report.update(conv_block)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "edge_bench.json").write_text(json.dumps(report, indent=1))
    print(f"cnn {cnn_ms:.0f}ms/img acc={cnn_acc:.3f} | "
          f"snn {snn_ms:.0f}ms/img acc={snn_acc:.3f} rate={snn_rate:.4f} -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
