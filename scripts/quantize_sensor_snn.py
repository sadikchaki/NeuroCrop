"""Obj-5: low-precision weights for the deployed sensor SNN.

Post-training, per-layer symmetric quantisation of weights and biases to 8, 6
and 4 bits (round to the nearest of 2^(b-1)-1 levels per sign; no retraining),
as neuromorphic chips store synapses in a few bits (e.g. Loihi 2: up to 8-bit
weights). Scored exactly like ew_compare (argmax rule + 2-window alert) and with
the live tuned rule, on the simulated held-out week + 10 scenarios.

Run: python scripts/quantize_sensor_snn.py --out runs/run_quantize
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from early_warning import WINDOW, score_fires  # noqa: E402
from ew_compare import test_sets  # noqa: E402
from train_sensor_snn import load_sensor_model, load_series  # noqa: E402

BASE = Path(__file__).resolve().parent.parent


def quantize(net, bits: int):
    q = copy.deepcopy(net)
    levels = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for m in (q.fc1, q.fc2, q.readout):
            for p in (m.weight, m.bias):
                s = p.abs().max() / levels
                p.copy_(torch.round(p / s) * s)
    return q


def score(net, encode, p_min: float, k: int) -> dict:
    warned = events = 0
    leads, fa = [], []
    for _, path, _ in test_sets():
        ts, states, raw = load_series(path)
        W = np.stack([raw[i:i + WINDOW] for i in range(len(raw) - WINDOW + 1)])
        with torch.no_grad():
            p = torch.softmax(net(torch.from_numpy(encode(W)))[0], 1)[:, 1].numpy()
        fires = lambda end: int(p[end - WINDOW + 1] >= p_min)  # noqa: E731
        ls, far = score_fires(ts, states, fires, alert_after=k)
        events += len(ls)
        warned += sum(l["alert_lead_min"] > 0 for l in ls)
        leads += [l["alert_lead_min"] for l in ls]
        fa.append(far["false_alerts_per_week"])
    return {"events": events, "alerted_before_onset": warned, "mean_alert_lead_min": float(np.mean(leads)),
            "false_alerts_per_week": float(np.mean(fa))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=BASE / "runs/run_sensor_snn_sod")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net, encode = load_sensor_model(a.run)
    rule = json.loads((a.run / "alert_rule.json").read_text(encoding="utf-8"))
    n_params = sum(p.numel() for p in net.parameters())
    res = {"params": n_params, "data": "SIMULATED (held-out week + 10 scenarios)", "variants": {}}
    for bits in (32, 8, 6, 4):
        q = net if bits == 32 else quantize(net, bits)
        res["variants"][f"{bits}bit"] = {
            "weight_bytes": n_params * bits // 8,
            "default_rule": score(q, encode, 0.5, 2),
            "tuned_rule": score(q, encode, rule["p_min"], rule["consecutive_windows"])}
        print(bits, res["variants"][f"{bits}bit"], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "quantize.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
