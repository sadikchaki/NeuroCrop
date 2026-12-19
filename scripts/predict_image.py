"""Obj-3/6: classify one leaf photo with a spiking network and turn it into a
farmer message, fused with the zone's sensor state.

Model (first available):
  1. converted spiking ResNet-18, field-adapted (runs/run_field_rn18_tom/
     snn_converted_p999_T256.pt; IF neurons, 256 steps, ~8 s/photo on laptop CPU,
     needs spikingjelly). Held-out field tests: TOM2024 0.885, PlantDoc 0.493
     (runs/run_field_eval_conv_p999_T256).
  2. fallback: tiny GAP spiking CNN runs/run_snn_gap/best_snn.pt (lab 0.931 but field
     only 0.20 PlantDoc / 0.06 TOM2024).
Below `uncertain_below` confidence no diagnosis is shown. Photos: one leaf on a
plain background.

Decision-level fusion (transparent rules, not a trained fusion head — no
paired image+sensor+outcome data exists): disease + zone RH >= humid_risk_rh_pct
adds "act soon"; any non-healthy photo in a zone whose sensors show stress adds
the sensor note; a healthy photo in a stressed zone adds the sensor note too.

Run: python scripts/predict_image.py --image leaf.jpg --zone ZONE_1 --lang hi
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tomato_labels import PV_TOMATO_10  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
STEPS = 15
IMG = 128
CONVERTED = BASE / "runs/run_field_rn18_tom/snn_converted_p999_T256.pt"
CONVERTED_T = 256  # 128 steps: ~4 s/photo on laptop CPU but TOM2024 0.816 / PlantDoc 0.362


def load_model(weights: Path = BASE / "runs/run_snn_gap/best_snn.pt", prefer_converted: bool = True) -> dict:
    if prefer_converted and CONVERTED.exists():
        try:
            import spikingjelly  # noqa: F401  (classes inside the saved module)
            net = torch.load(CONVERTED, map_location="cpu", weights_only=False)
            # laptop GPU if this torch has CUDA: ~0.9 s/photo vs ~8-12 s on CPU (runs/run_photo_latency/)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            net.to(device).eval()
            return {"kind": "converted_rn18", "net": net, "img": 224, "steps": CONVERTED_T, "device": device}
        except ImportError:
            print("spikingjelly not installed: using the small GAP spiking CNN (weaker on field photos)")
    from train_snn import SpikingCNN
    net = SpikingCNN(len(PV_TOMATO_10), img=IMG, gap=True)
    net.load_state_dict(torch.load(weights, map_location="cpu"))
    net.eval()
    return {"kind": "gap_snn", "net": net, "img": IMG, "steps": STEPS}


def classify(model: dict, image_path: Path) -> dict:
    from PIL import Image
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((model["img"], model["img"])), transforms.ToTensor(),
                             transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    x = tf(Image.open(image_path).convert("RGB"))[None].to(model.get("device", "cpu"))
    net, spikes = model["net"], None
    t0 = time.perf_counter()
    with torch.no_grad():
        if model["kind"] == "gap_snn":
            scores, spikes, _ = net(x, model["steps"])
        else:
            for m in net.modules():
                if hasattr(m, "reset"):
                    m.reset()
            scores = sum(net(x) for _ in range(model["steps"])) / model["steps"]
    probs = torch.softmax(scores[0].cpu(), dim=0)
    conf, idx = probs.max(0)
    return {"label": PV_TOMATO_10[int(idx)], "confidence": float(conf), "model": model["kind"],
            "timesteps": model["steps"], "output_spikes": int(spikes) if spikes is not None else None,
            "latency_ms": (time.perf_counter() - t0) * 1000}


def assess(result: dict, zone_id: str, lang: str, config: dict,
           zone_rh: float | None = None, zone_stress: bool = False) -> dict:
    """Prediction + zone sensor state -> localized farmer message."""
    ia = config["image_assessment"]
    lang = lang if lang in ia["templates"] else "en"
    tpl = ia["templates"][lang]
    cls = ia["classes"][result["label"]]
    conf = round(100 * result["confidence"])
    kind = cls["kind"] if result["confidence"] >= ia["uncertain_below"] else "uncertain"
    parts = [tpl[kind].format(zone_id=zone_id, name=cls["name"].get(lang, cls["name"]["en"]), conf=conf)]
    problem = kind in ("disease", "virus", "pest")
    humid = problem and zone_rh is not None and zone_rh >= ia["humid_risk_rh_pct"]
    if humid:
        parts.append(tpl["humid_risk"])
    if kind != "uncertain" and zone_stress:
        parts.append(tpl["sensor_stress"])
    urgency = "act soon" if humid else "review soon" if problem or zone_stress else "monitor"
    return {"zone_id": zone_id, "kind": kind, "label": result["label"], "confidence": result["confidence"],
            "lang": lang, "text": " ".join(parts), "urgency": urgency}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(description="Classify one leaf photo (spiking network).")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--zone", default="ZONE_1")
    ap.add_argument("--lang", default="en")
    a = ap.parse_args()
    config = json.loads((BASE / "neurocrop_config.json").read_text(encoding="utf-8"))
    result = classify(load_model(), a.image)
    print(json.dumps({**result, **assess(result, a.zone, a.lang, config)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
