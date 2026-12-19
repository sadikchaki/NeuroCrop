"""Would a DHT11 (instead of a DHT22) break the live early warning?

Replays the LIVE sensor model (runs/run_sensor_snn_resid) on the 2 unseen real greenhouse
compartments of scripts/ew_adapt.py (same baseline week, same test days, same added
stress pattern), with the air temperature / humidity readings turned into what a
DHT11 would report:
  - whole numbers only (1 C, 1 % RH steps; worst case, some DHT11s give 0.1 C)
  - humidity clipped to the DHT11 range 20-90 %, temperature to 0-50 C
The DHT11's +-2 C / +-5 % bias is not added: a fixed offset cancels in the
"change vs same time yesterday" input. Stress is added BEFORE the DHT11 step
(the sensor measures the stressed air). SEMI-SYNTHETIC, as in ew_adapt.

Variants: dht22 (readings as recorded), dht11 (site thresholds re-learnt from the
DHT11 baseline week, what the live system does), dht11_dht22_thresholds (site
thresholds kept from the DHT22 week: shows what the re-learning buys).

Run: python scripts/ew_dht11.py --out runs/run_ew_dht11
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

BASE = ew.BASE
LIVE = BASE / "runs/run_sensor_snn_resid"
_chunks_of = ew.chunks_of


def dht11(raw: np.ndarray) -> np.ndarray:
    out = raw.copy()
    out[:, 0] = np.clip(np.round(out[:, 0]), 0, 50)
    out[:, 1] = np.clip(np.round(out[:, 1]), 20, 90)
    return out


def run(variant: str, net, rule, target, comps, dht22_site):
    ew.chunks_of = (lambda t, r, *a: _chunks_of(t, dht11(r), *a)) if variant != "dht22" else _chunks_of
    far = ew.datetime(2100, 1, 1)
    base_end = ew.SPLIT + ew.timedelta(days=ew.BASELINE_DAYS)
    out = {}
    for i, c in enumerate(ew.TEST_COMPS):
        site = dht22_site[c] if variant == "dht11_dht22_thresholds" else \
            ew.site_params(comps[c], ew.SPLIT, base_end, target)
        P = lambda chs: [ew.probs(net, ew.encode("sod", ch["res"], site)) for ch in chs]  # noqa: E731
        base_clean = ew.build(comps[c], ew.SPLIT, base_end, "clean", 10 * i)
        guard = ew.guard_rule({"p_min": rule["p_min"], "k": rule["consecutive_windows"]}, P(base_clean), base_clean)
        res = {"site_thresholds": np.round(site["th"], 2).tolist(), "site_guard": guard}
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
    target = np.array(meta["target_spike_rate"])
    net = SensorSNN()
    net.load_state_dict(torch.load(LIVE / "best_sensor_snn.pt", map_location="cpu"))
    net.eval()
    comps = {c: ew.load_comp(c) for c in ew.TEST_COMPS}
    base_end = ew.SPLIT + ew.timedelta(days=ew.BASELINE_DAYS)
    dht22_site = {c: ew.site_params(comps[c], ew.SPLIT, base_end, target) for c in ew.TEST_COMPS}
    res = {"doc": __doc__.split("\n\n")[1:3], "live_rule": {"p_min": rule["p_min"], "k": rule["consecutive_windows"]},
           "variants": {}}
    for v in ("dht22", "dht11", "dht11_dht22_thresholds"):
        res["variants"][v] = r = run(v, net, rule, target, comps, dht22_site)
        print(v, {c: (round(r[c]["clean"]["false_alerts_per_week"], 2), r[c]["full"]["warned"], r[c]["half"]["warned"],
                      r[c]["slow"]["warned"], (r[c]["site_guard"]["p_min"], r[c]["site_guard"]["k"])) for c in r}, flush=True)
    (a.out / "ew_dht11.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
