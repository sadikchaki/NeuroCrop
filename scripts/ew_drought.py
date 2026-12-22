"""Pilot design check: does the LIVE early-warning model notice a slow drought (soil drying only)?

The planned pilot stress is withholding water from Zone 2. That changes soil moisture only, and
slowly (days), whereas the model was trained on the simulator's stress pattern (hot, dry air and
drying soil over hours). Here the live model (runs/run_sensor_snn_resid) is replayed on the 2 unseen
real greenhouse compartments of ew_adapt.py, with soil moisture alone lowered linearly over 1 or 3
days (to 70 % or 50 % of its value). Air temperature, humidity and CO2 stay as recorded.
A drought counts as warned if an alert is sent at any time while the soil is drying.
SEMI-SYNTHETIC (real readings + added drying), as in ew_adapt.

Run: python scripts/ew_drought.py --out runs/run_ew_drought
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ew_adapt as ew  # noqa: E402
from train_sensor_snn import SensorSNN  # noqa: E402

LIVE = ew.BASE / "runs/run_sensor_snn_resid"
SCENARIOS = {"1 day to 70 %": (1, 0.3), "1 day to 50 %": (1, 0.5), "3 days to 70 %": (3, 0.3), "3 days to 50 %": (3, 0.5)}


def drought(raw: np.ndarray, rng, days: int, depth: float):
    """Soil column only: linear fall to (1-depth) of its value over `days`, then rewatered."""
    out, states, events = raw.copy(), np.zeros(len(raw), np.int8), []
    R = days * ew.DAY
    e = ew.DAY + ew.W + R + int(rng.integers(0, ew.DAY))
    while e < len(raw):
        for n in range(R, -1, -1):
            out[e - n, 2] = max(5.0, raw[e - n, 2] * (1.0 - depth * (1 - n / R)))
            states[e - n] = 2 if n == 0 else 1
        events.append((e, R))
        e += R + 3 * ew.DAY + int(rng.integers(0, ew.DAY))  # 3+ days of normal readings between droughts
    return out, states, events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((LIVE / "metrics_sensor_snn.json").read_text(encoding="utf-8"))
    rule = json.loads((LIVE / "alert_rule.json").read_text(encoding="utf-8"))
    net = SensorSNN()
    net.load_state_dict(torch.load(LIVE / "best_sensor_snn.pt", map_location="cpu"))
    net.eval()
    target = np.array(meta["target_spike_rate"])
    far, base_end = ew.datetime(2100, 1, 1), ew.SPLIT + ew.timedelta(days=ew.BASELINE_DAYS)
    res = {"doc": __doc__.split("\n\n")[1], "scenarios": {}}
    for i, c in enumerate(ew.TEST_COMPS):
        segs = ew.load_comp(c)
        site = ew.site_params(segs, ew.SPLIT, base_end, target)
        P = lambda chs: [ew.probs(net, ew.encode("sod", ch["res"], site)) for ch in chs]  # noqa: E731
        base = ew.build(segs, ew.SPLIT, base_end, "clean", 10 * i)
        g = ew.guard_rule({"p_min": rule["p_min"], "k": rule["consecutive_windows"]}, P(base), base)
        for name, (days, depth) in SCENARIOS.items():
            rng, chs = np.random.default_rng(100 + i), []
            for t, r in segs:
                rr, st, ev = drought(r, rng, days, depth)
                ch = ew.chunks_of(t, rr, st, ev, base_end, far)
                if ch is not None:
                    chs.append(ch)
            res["scenarios"].setdefault(name, {})[c] = ew.score(P(chs), chs, g["p_min"], g["k"])
            print(c, name, res["scenarios"][name][c], flush=True)
    (a.out / "ew_drought.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
