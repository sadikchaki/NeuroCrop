"""Tune the sensor SNN's ALERT RULE (not its weights) on a separate validation
week, then report default vs tuned rule on every held-out test week.

Rule = alert when P(stress) >= p_min for k consecutive windows. Chosen on
data/sim/earlywarn_val.csv only (2000-04-27..30, seed 12, 3 onsets; never a
test week): among settings that warn every validation event, fewest false
alerts, then longest alert lead. Writes <run>/alert_rule.json, which
neurocrop_live.py reads. All data SIMULATED.

Run: python scripts/ew_calibrate.py --run runs/run_sensor_snn_sod --out runs/run_ew_calibrate
"""
from __future__ import annotations

import argparse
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
P_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
K_GRID = [2, 3]


def probs(net, encode, raw) -> dict[int, float]:
    ends = list(range(WINDOW - 1, len(raw)))
    x = torch.from_numpy(np.stack([encode(raw[e - WINDOW + 1:e + 1]) for e in ends]))
    with torch.no_grad():
        p = torch.softmax(net(x)[0], 1)[:, 1].numpy()
    return dict(zip(ends, p.tolist()))


def evaluate(ts, states, pr, p_min, k):
    leads, far = score_fires(ts, states, lambda e: int(pr[e] >= p_min), alert_after=k)
    return {"warned": sum(l["alert_lead_min"] > 0 for l in leads), "events": len(leads),
            "alert_leads": [l["alert_lead_min"] for l in leads],
            "mean_alert_lead_min": float(np.mean([l["alert_lead_min"] for l in leads])) if leads else 0.0,
            "false_alerts_per_week": far["false_alerts_per_week"], "far_rate": far["far_rate"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=BASE / "runs/run_sensor_snn_sod")
    ap.add_argument("--val", type=Path, default=BASE / "data/sim/earlywarn_val.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    net, encode = load_sensor_model(a.run)
    ts, st, raw = load_series(a.val)
    pr = probs(net, encode, raw)
    grid = [{"p_min": p, "k": k, **evaluate(ts, st, pr, p, k)} for p in P_GRID for k in K_GRID]
    ok = [g for g in grid if g["warned"] == g["events"]]
    best = min(ok, key=lambda g: (g["false_alerts_per_week"], -g["mean_alert_lead_min"]))
    rule = {"p_min": best["p_min"], "consecutive_windows": best["k"], "chosen_on": a.val.name}
    (a.run / "alert_rule.json").write_text(json.dumps(rule, indent=1), encoding="utf-8")

    report = {"rule": rule, "validation_grid": grid, "test": {}}
    for name, path, change in test_sets():
        t, s_, r = load_series(path)
        q = probs(net, encode, r)
        report["test"][name] = {"change": change, "default_p0.5_k2": evaluate(t, s_, q, 0.5, 2),
                                "tuned": evaluate(t, s_, q, best["p_min"], best["k"])}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ew_calibrate.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"rule: P>={best['p_min']} for {best['k']} windows (val: {best['warned']}/{best['events']} warned, "
          f"{best['false_alerts_per_week']:.2f} FA/wk)")
    for n, v in report["test"].items():
        d, t_ = v["default_p0.5_k2"], v["tuned"]
        print(f"{n:18} default {d['warned']}/5 {d['mean_alert_lead_min']:5.0f}m {d['false_alerts_per_week']:4.1f}FA/wk"
              f" | tuned {t_['warned']}/5 {t_['mean_alert_lead_min']:5.0f}m {t_['false_alerts_per_week']:4.1f}FA/wk")


if __name__ == "__main__":
    main()
