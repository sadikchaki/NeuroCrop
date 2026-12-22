"""Obj-3: how the deployed photo SNN copes with bad phone photos.

Held-out field test photos (TOM2024 234, PlantDoc 69) are degraded the way a
farmer's phone photo can be, then classified by the deployed converted spiking
ResNet-18 (same preprocessing and step count as predict_image.py). Reported per
corruption: accuracy, and accuracy/coverage of the answers given at
confidence >= 0.6 (below that the farmer is told the photo is uncertain).

Run (GPU, WSL venv with spikingjelly):
  python scripts/photo_robustness.py --out runs/run_photo_robustness
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_data import plantdoc, tom2024  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def jpeg(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


CORRUPTIONS = {
    "clean": lambda im: im,
    "blur (shaky hand)": lambda im: im.filter(ImageFilter.GaussianBlur(radius=max(im.size) / 150)),
    "dark (evening)": lambda im: ImageEnhance.Brightness(im).enhance(0.45),
    "overexposed (sun)": lambda im: ImageEnhance.Brightness(im).enhance(1.7),
    "jpeg q15 (messaging app)": lambda im: jpeg(im, 15),
    "low resolution (64 px)": lambda im: im.resize((64, 64)).resize(im.size),
    "rotated 30 deg": lambda im: im.rotate(30, fillcolor=(128, 128, 128)),
    "off-centre crop (60%)": lambda im: im.crop((0, 0, int(im.width * 0.6), int(im.height * 0.6))),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=BASE / "runs/run_field_rn18_tom/snn_converted_p999_T256.pt")
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="val = field validation photos, for choosing between models without touching test")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    snn = torch.load(a.model, map_location="cpu", weights_only=False).to(device).eval()
    res = {"model": str(a.model), "T": a.T, "split": a.split, "sets": {}}
    for set_name, items in ((f"tom2024_{a.split}", tom2024(a.split)), (f"plantdoc_{a.split}", plantdoc(a.split))):
        images = [(load().convert("RGB"), y) for load, y in items]
        res["sets"][set_name] = {}
        for c_name, fn in CORRUPTIONS.items():
            t0, preds, confs = time.time(), [], []
            for i in range(0, len(images), 32):
                x = torch.stack([tf(fn(im)) for im, _ in images[i:i + 32]]).to(device)
                for m in snn.modules():
                    if hasattr(m, "reset"):
                        m.reset()
                with torch.no_grad():
                    out = sum(snn(x) for _ in range(a.T)) / a.T
                p = torch.softmax(out, 1)
                c, k = p.max(1)
                preds += k.cpu().tolist()
                confs += c.cpu().tolist()
            y, pr, cf = np.array([l for _, l in images]), np.array(preds), np.array(confs)
            keep = cf >= 0.6
            res["sets"][set_name][c_name] = {
                "accuracy": float((pr == y).mean()), "coverage_conf>=0.6": float(keep.mean()),
                "accuracy_conf>=0.6": float((pr[keep] == y[keep]).mean()) if keep.any() else None}
            print(set_name, c_name, res["sets"][set_name][c_name], f"{time.time() - t0:.0f}s", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "photo_robustness.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
