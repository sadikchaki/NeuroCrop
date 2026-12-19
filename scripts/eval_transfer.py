"""PlantDoc field-transfer test (RQ2): PlantVillage-trained models evaluated on
PlantDoc field images with NO retraining — honest field-gap number.

Uses upstream test rows only (split=='test', host=='Tomato'), mapped to the
10 PlantVillage tomato labels. Target_Spot has no PlantDoc equivalent (noted
in output); predictions landing on it count as errors.

Run:
  ~/.venvs/neurocrop/bin/python scripts/eval_transfer.py --model cnn --out runs/run_transfer_cnn
  ~/.venvs/neurocrop/bin/python scripts/eval_transfer.py --model snn --out runs/run_transfer_snn
Writes <out>/transfer_metrics.json. No training, no grad.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = Path(__file__).resolve().parent.parent

# PlantDoc class_label -> PlantVillage tomato label (Target_Spot: no equivalent)
from tomato_labels import PD2PV, PV_TOMATO_10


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
    ap = argparse.ArgumentParser(description="PlantDoc transfer eval (no retraining).")
    ap.add_argument("--model", choices=["cnn", "snn"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=None,
                    help="default: runs/run_baseline_tomato/best.pt or runs/run_snn_tomato/best_snn.pt")
    ap.add_argument("--timesteps", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gap", action="store_true", help="GAP-head SNN weights")
    a = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("geraldmc/plantdoc-full", revision="v0.1.0", split="train")
    rows = [r for r in ds if r["split"] == "test" and r["host"] == "Tomato"
            and r["class_label"] in PD2PV]
    l2i = {lb: i for i, lb in enumerate(PV_TOMATO_10)}
    print(f"plantdoc tomato-test mapped: {len(rows)} imgs", flush=True)

    if a.model == "cnn":
        from torchvision import models, transforms
        from train_baseline import IMAGENET_MEAN, IMAGENET_STD
        tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                 transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        net = models.efficientnet_b0(weights=None)
        net.classifier[1] = torch.nn.Linear(net.classifier[1].in_features, 10)
        net.load_state_dict(torch.load(
            a.weights or BASE / "runs/run_baseline_tomato/best.pt", map_location="cpu"))
        net.eval()

        def infer(imgs):
            with torch.no_grad():
                return net(torch.stack([tf(im.convert("RGB")) for im in imgs])).argmax(1).tolist()
    else:
        from torchvision import transforms
        from train_snn import SpikingCNN, IMAGENET_MEAN, IMAGENET_STD
        tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        net = SpikingCNN(10, img=128, gap=a.gap)
        net.load_state_dict(torch.load(
            a.weights or BASE / "runs/run_snn_tomato/best_snn.pt", map_location="cpu"))
        net.eval()

        def infer(imgs):
            with torch.no_grad():
                x = torch.stack([tf(im.convert("RGB")) for im in imgs])
                return net(x, a.timesteps)[0].argmax(1).tolist()

    conf = [[0] * 10 for _ in range(10)]
    ok = n = 0
    unmapped_pred = 0
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        preds = infer([r["image"] for r in chunk])
        for r, p in zip(chunk, preds):
            t = l2i[PD2PV[r["class_label"]]]
            conf[t][p] += 1
            ok += t == p
            n += 1
            unmapped_pred += (p == l2i["Tomato___Target_Spot"])
    per_class = prf1(conf)
    proto = ("plantdoc-finetuned -> plantdoc-test (finetuned weights, upstream test read-only)"
             if a.weights else "plantvillage-train -> plantdoc-test, no retraining")
    metrics = {"model": a.model, "protocol": proto,
               "n": n, "accuracy": ok / max(1, n),
               "macro_precision": sum(c["precision"] for c in per_class) / len(per_class),
               "macro_recall": sum(c["recall"] for c in per_class) / len(per_class),
               "macro_f1": sum(c["f1"] for c in per_class) / len(per_class),
               "pred_target_spot_no_equivalent": unmapped_pred,
               "labels": PV_TOMATO_10, "per_class": per_class, "confusion": conf,
               "note": "69 imgs, 8 classes; tiny per-class sets -> wide confidence intervals."}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "transfer_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"transfer_acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
          f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
