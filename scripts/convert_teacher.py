"""SpikingJelly ANN2SNN: ResNet-18 teacher -> IF SNN (Max-norm calibration).

Loads runs/run_teacher_avgpool/best_rn18.pt, calibrates thresholds on a val
subset, evaluates the converted SNN on the held-out PlantVillage test at
the requested timesteps by accumulating outputs (official SJ pattern).
Saves snn_converted.pt + metrics_convert.json. No training, no grad.

Run: ~/.venvs/neurocrop-cu126/bin/python scripts/convert_teacher.py --timesteps 128 --out runs/run_convert_tomato
"""
from __future__ import annotations

import argparse
import json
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
    def __init__(self, root: Path, items, train: bool = False):
        self.root = root
        self.items = items
        aug = [transforms.Resize(256), transforms.CenterCrop(224)]
        self.tf = transforms.Compose(aug + [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel, label = self.items[i]
        return self.tf(Image.open(self.root / rel).convert("RGB")), label


def evaluate(model, loader, device, T=None):
    model.eval().to(device)
    ok = n = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if T is None:
                out = model(x)
            else:
                for m in model.modules():
                    if hasattr(m, "reset"):
                        m.reset()
                for t in range(T):
                    out = model(x) if t == 0 else out + model(x)
            ok += (out.argmax(1) == y).sum().item()
            n += len(y)
    return ok / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert ResNet-18 teacher to SNN.")
    ap.add_argument("--weights", type=Path, default=BASE / "runs/run_teacher_avgpool/best_rn18.pt")
    ap.add_argument("--splits", type=Path, default=BASE / "data/plantvillage/leaf_splits.json")
    ap.add_argument("--images", type=Path, default=BASE / "data/plantvillage/images")
    ap.add_argument("--timesteps", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-calib", type=int, default=1024)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--avgpool", action="store_true",
                    help="replace MaxPool with AvgPool (rate-coding equivalence)")
    ap.add_argument("--mode", default="Max", help="Max | 99.9%% | 0<x<=1 scaling")
    ap.add_argument("--transfer", action="store_true",
                    help="also eval PlantDoc tomato-test (no retraining)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=BASE / "runs/run_convert_snn")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable")
    device = torch.device(a.device)

    import random
    splits = json.loads(a.splits.read_text(encoding="utf-8"))["splits"]
    pv = lambda p: p.split("raw/color/")[1].split("/")[0]
    pre = "data/plantvillage/images/"
    va = [(pre + p, pv(p)) for p in sorted(s for s in splits["val"] if "/Tomato" in s)]
    te = [(pre + p, pv(p)) for p in sorted(s for s in splits["test"] if "/Tomato" in s)]
    labels = sorted({lb for _, lb in va + te})
    assert len(labels) == 10, labels
    l2i = {lb: i for i, lb in enumerate(labels)}
    va = [(p, l2i[lb]) for p, lb in va]
    te = [(p, l2i[lb]) for p, lb in te]
    rng = random.Random(a.seed)
    rng.shuffle(va)
    calib = va[:a.max_calib]
    te = te[:a.max_test or len(te)]
    print(f"calib={len(calib)} test={len(te)} T={a.timesteps}", flush=True)
    mk = lambda items, shuf: DataLoader(ImgListDataset(BASE, items), batch_size=a.batch,
                                        shuffle=shuf, num_workers=a.workers)
    calib_dl, test_dl = mk(calib, False), mk(te, False)

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.eval()
    if a.avgpool:
        # MaxPool breaks rate-coding equivalence; AvgPool preserves it.
        # Surgery is weight-free; ANN sanity number below reflects the swap.
        model.maxpool = torch.nn.AvgPool2d(3, stride=2, padding=1)
    ann_acc = evaluate(model, test_dl, device)
    print(f"ANN test_acc={ann_acc:.4f} (sanity: teacher held-out)", flush=True)

    from spikingjelly.activation_based import ann2snn
    t0 = time.time()
    converter = ann2snn.Converter(mode=a.mode, dataloader=calib_dl, device=device)
    snn_model = converter(model)
    snn_acc = evaluate(snn_model, test_dl, device, T=a.timesteps)
    minutes = (time.time() - t0) / 60
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in snn_model.state_dict().items()},
               a.out / "snn_converted.pt")
    metrics = {"model": "resnet18-converted-if", "timesteps": a.timesteps,
               "mode": a.mode, "avgpool": a.avgpool,
               "ann_test_accuracy": ann_acc, "test_accuracy": snn_acc,
               "conversion_gap": ann_acc - snn_acc,
               "calib_n": len(calib), "test_n": len(te),
               "minutes": round(minutes, 1),
               "note": "Max-norm conversion; test split read-only."}
    (a.out / "metrics_convert.json").write_text(json.dumps(metrics, indent=1))
    print(f"SNN T={a.timesteps} test_acc={snn_acc:.4f} gap={ann_acc - snn_acc:+.4f} "
          f"({minutes:.1f} min) -> {a.out}", flush=True)
    if a.transfer:
        from datasets import load_dataset
        from tomato_labels import PD2PV
        pdd = load_dataset("geraldmc/plantdoc-full", revision="v0.1.0", split="train")
        prows = [r for r in pdd if r["split"] == "test" and r["host"] == "Tomato"
                 and r["class_label"] in PD2PV]
        t2i = {lb: i for i, lb in enumerate(labels)}
        ok = n = 0
        with torch.no_grad():
            for r in prows:
                x = ImgListDataset(BASE, [(None, None)], train=False).tf(r["image"].convert("RGB")).unsqueeze(0)
                t = l2i[PD2PV[r["class_label"]]]
                x, tt = x.to(device), torch.tensor([t]).to(device)
                for m in snn_model.modules():
                    if hasattr(m, "reset"):
                        m.reset()
                out = None
                for _ in range(a.timesteps):
                    out = snn_model(x) if out is None else out + snn_model(x)
                ok += (out.argmax(1) == tt).sum().item()
                n += 1
        tm = {"model": "resnet18-converted-if", "timesteps": a.timesteps,
              "protocol": "plantvillage-train -> plantdoc-test, no retraining",
              "n": n, "accuracy": ok / max(1, n)}
        (a.out / "transfer_metrics_convert.json").write_text(json.dumps(tm, indent=1))
        print(f"transfer_acc={tm['accuracy']:.4f} (n={n})", flush=True)


if __name__ == "__main__":
    main()
