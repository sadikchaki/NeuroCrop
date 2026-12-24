"""Can the live early warning run before the CO2 sensor is installed?

Replays the LIVE sensor model (runs/run_sensor_snn_resid) on the 2 unseen real greenhouse
compartments of scripts/ew_adapt.py (same baseline week, test days and added stress as
ew_dht11.py), once as recorded and once with no CO2 sensor. Without the sensor the live system
leaves CO2 empty, so the model gets no CO2 spikes at all; here that is reproduced by holding the
CO2 column flat AFTER the stress is added (a flat line never spikes, exactly like a missing one).
Nothing is filled in in the live readings. SEMI-SYNTHETIC, as in ew_adapt.

Run: python scripts/ew_no_co2.py --out runs/run_ew_no_co2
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
_chunks_of = ew.chunks_of


def no_co2(raw: np.ndarray) -> np.ndarray:
    out = raw.copy()
    out[:, 3] = out[0, 3]
    return out


def run(variant: str, net, rule, target, comps):
    ew.chunks_of = (lambda t, r, *a: _chunks_of(t, no_co2(r), *a)) if variant == "no_co2" else _chunks_of
    far, base_end = ew.datetime(2100, 1, 1), ew.SPLIT + ew.timedelta(days=ew.BASELINE_DAYS)
    out = {}
    for i, c in enumerate(ew.TEST_COMPS):
        site = ew.site_params(comps[c], ew.SPLIT, base_end, target)
        P = lambda chs: [ew.probs(net, ew.encode("sod", ch["res"], site)) for ch in chs]  # noqa: E731
        base_clean = ew.build(comps[c], ew.SPLIT, base_end, "clean", 10 * i)
        guard = ew.guard_rule({"p_min": rule["p_min"], "k": rule["consecutive_windows"]}, P(base_clean), base_clean)
        res = {"site_guard": guard}
        for m, sd in (("clean", 0), ("full", 4), ("half", 5), ("slow", 6)):
            chs = ew.build(comps[c], base_end, far, m, sd + 10 * i)
            res[m] = ew.score(P(chs), chs, guard["p_min"], guard["k"])
        out[c] = res
    ew.chunks_of = _chunks_of
    return out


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
    comps = {c: ew.load_comp(c) for c in ew.TEST_COMPS}
    res = {"doc": __doc__.split("\n\n")[1], "variants": {}}
    for v in ("with_co2", "no_co2"):
        res["variants"][v] = r = run(v, net, rule, np.array(meta["target_spike_rate"]), comps)
        print(v, {c: (round(r[c]["clean"]["false_alerts_per_week"], 2), r[c]["full"]["warned"], r[c]["half"]["warned"],
                      r[c]["slow"]["warned"], round(r[c]["full"]["mean_lead_min"])) for c in r}, flush=True)
    (a.out / "ew_no_co2.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
