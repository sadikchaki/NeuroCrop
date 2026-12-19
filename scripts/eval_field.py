"""Field-photo evaluation of the GAP spiking CNN (Obj-3).

Test sets (never trained on): PlantDoc tomato test (69 field images),
TOM2024 test split (field phone photos, 4 mapped classes), PlantVillage
tomato test (2,734 lab images, checks that lab accuracy is kept).
Modes: plain (resize 128) and TTA (mean softmax over the full image, its
mirror, and 4 corner + 1 centre 80% crops = 7 views; ~7x inference cost).

Run (WSL GPU venv has `datasets`):
  python scripts/eval_field.py --weights runs/run_snn_gap/best_snn.pt --out runs/run_field_eval_base
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_data import plantdoc, plantvillage, tom2024  # noqa: E402
from tomato_labels import PV_TOMATO_10  # noqa: E402

STEPS = 15
IMG = 128
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def views(img, tta: bool):
    from torchvision import transforms as T
    norm = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])
    if not tta:
        return torch.stack([norm(img)])
    w, h = img.size
    cw, ch = int(w * 0.8), int(h * 0.8)
    crops = [img.crop(b) for b in [(0, 0, cw, ch), (w - cw, 0, w, ch), (0, h - ch, cw, h),
                                   (w - cw, h - ch, w, h), ((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)]]
    return torch.stack([norm(img), norm(T.functional.hflip(img))] + [norm(c) for c in crops])


def predict(fwd, items, device, tta):
    probs, ys = [], []
    with torch.no_grad():
        for load, y in items:
            x = views(load(), tta).to(device)
            p = torch.softmax(fwd(x), 1).mean(0)
            probs.append(p.cpu().numpy())
            ys.append(y)
    return np.array(probs), np.array(ys)


def metrics(probs, ys) -> dict:
    pred = probs.argmax(1)
    conf = probs.max(1)
    present = sorted(set(ys.tolist()))
    f1s = []
    for c in present:
        tp = int(((pred == c) & (ys == c)).sum())
        fp, fn = int(((pred == c) & (ys != c)).sum()), int(((pred != c) & (ys == c)).sum())
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    keep = conf >= 0.6
    return {"n": int(len(ys)), "accuracy": float((pred == ys).mean()), "macro_f1_present_classes": float(np.mean(f1s)),
            "classes_present": [PV_TOMATO_10[c] for c in present],
            "conf>=0.6": {"coverage": float(keep.mean()),
                          "accuracy": float((pred[keep] == ys[keep]).mean()) if keep.any() else None},
            "confusion": [[int(((ys == i) & (pred == j)).sum()) for j in range(10)] for i in range(10)]}


def convert(net, device, T: int, save: Path | None = None, mode: str = "99.9%"):
    """ANN -> spiking IF network (spikingjelly; default robust 99.9%-norm, which this
    project found works at T=128 while max-norm needs ~512), calibrated on lab AND
    field TRAIN images (field photos have other activation ranges). Returns a
    forward that sums T timesteps of output."""
    from spikingjelly.activation_based import ann2snn
    from torch.utils.data import DataLoader
    from torchvision import transforms as T_
    tf = T_.Compose([T_.Resize((224, 224)), T_.ToTensor(), T_.Normalize(MEAN, STD)])
    calib = plantvillage("train", n=512, seed=3) + plantdoc("train")[:256] + tom2024("train")[:256]
    xs = [(tf(load()), y) for load, y in calib]
    snn = ann2snn.Converter(mode=mode, dataloader=DataLoader(xs, batch_size=32), device=device)(net)
    snn.eval()
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(snn.cpu(), save)  # whole module: load with torch.load(weights_only=False) + spikingjelly
        snn.to(device)

    def fwd(x):
        for m in snn.modules():
            if hasattr(m, "reset"):
                m.reset()
        out = 0
        for _ in range(T):
            out = out + snn(x)
        return out / T
    return fwd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--arch", choices=["gap", "rn18", "converted"], default="gap",
                    help="converted = rn18 weights -> spiking IF network (spikingjelly), --timesteps steps")
    ap.add_argument("--timesteps", type=int, default=128)
    ap.add_argument("--save-converted", type=Path, default=None)
    ap.add_argument("--norm", default="99.9%", help="conversion normalisation: 99.9%% | Max")
    ap.add_argument("--sets", nargs="+", default=["plantdoc", "tom2024", "plantvillage"])
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    global IMG
    from finetune_field import build
    device = "cuda" if torch.cuda.is_available() else "cpu"
    IMG = 128 if a.arch == "gap" else 224
    net = build("gap" if a.arch == "gap" else "rn18")
    net.load_state_dict(torch.load(a.weights, map_location="cpu"))
    net.to(device).eval()
    if a.arch == "gap":
        fwd = lambda x: net(x, STEPS)[0]
    elif a.arch == "rn18":
        fwd = net
    else:
        fwd = convert(net, device, a.timesteps, a.save_converted, a.norm)
    loaders = {"plantdoc": lambda: plantdoc("test"), "tom2024": lambda: tom2024("test"),
               "plantvillage": lambda: plantvillage("test")}
    res = {"weights": str(a.weights), "arch": a.arch, "device": device,
           "timesteps": STEPS if a.arch == "gap" else (a.timesteps if a.arch == "converted" else None), "sets": {}}
    for name in a.sets:
        items = loaders[name]()
        if not items:
            print(f"{name}: no data, skipped")
            continue
        for tta in ([False] if a.no_tta or name == "plantvillage" else [False, True]):
            t0 = time.time()
            m = metrics(*predict(fwd, items, device, tta))
            m["seconds"] = time.time() - t0
            res["sets"][f"{name}{'_tta' if tta else ''}"] = m
            print(f"{name}{' TTA' if tta else ''}: n={m['n']} acc={m['accuracy']:.3f} "
                  f"macroF1={m['macro_f1_present_classes']:.3f} conf>=0.6 cov={m['conf>=0.6']['coverage']:.2f} "
                  f"acc={m['conf>=0.6']['accuracy']}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "field_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
