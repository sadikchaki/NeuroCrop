"""Choose and test the soil-dryness alert (scripts/soil_rule.py) on real greenhouse readings.

Same semi-synthetic setup as ew_drought.py: real 15-min readings with soil moisture alone lowered
linearly over 1 or 3 days (to 70 % or 50 % of its value), then rewatered, 3+ normal days between
droughts. Droughts start only after the 7-day baseline.
- settings (share x baseline, k readings in a row) are chosen on the 4 TRAINING compartments:
  best mean warned rate with <= 1 false alert/week on clean readings (as for the SNN rule);
- results are reported on the 2 UNSEEN compartments from 2020-03-23, as in ew_drought.py.
A drought counts as warned if the alert comes while the soil is drying; lead = hours before the
driest point. Any other alert counts as false.

Run: python scripts/ew_soil_rule.py --out runs/run_ew_soil_rule
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ew_adapt as ew  # noqa: E402
from soil_rule import SoilDryRule  # noqa: E402

SCENARIOS = {"1 day to 70 %": (1, 0.3), "1 day to 50 %": (1, 0.5), "3 days to 70 %": (3, 0.3), "3 days to 50 %": (3, 0.5)}
SHARES, KS = (0.6, 0.7, 0.8, 0.85, 0.9), (1, 4, 8)
BASELINE_DAYS, STEP_MIN = 7, ew.STEP_MIN


def drought_after(t, raw, start, rng, days, depth):
    """Soil column only, events from `start` on; returns readings and [(driest row, ramp rows)]."""
    out, events, R = raw.copy(), [], days * ew.DAY
    e = int(np.searchsorted(t, np.datetime64(start))) + R + int(rng.integers(0, ew.DAY))
    while e < len(raw):
        for n in range(R, -1, -1):
            out[e - n, 2] = max(5.0, raw[e - n, 2] * (1.0 - depth * (1 - n / R)))
        events.append((e, R))
        e += R + 3 * ew.DAY + int(rng.integers(0, ew.DAY))
    return out, events


def replay(segs, lo, share, k, scenario, seed):
    """Run the rule over all segments from `lo`. Returns false alerts/week, events, warned, leads (h)."""
    rule = SoilDryRule(share, k, STEP_MIN, BASELINE_DAYS)
    base_end, rng = lo + timedelta(days=BASELINE_DAYS), np.random.default_rng(seed)
    false, rows, events, warned, leads, learnt = 0, 0, 0, 0, [], None
    for t, r in segs:
        keep = t >= np.datetime64(lo)
        t, r = t[keep], r[keep]
        if not len(t):
            continue
        ev = []
        if scenario:
            r, ev = drought_after(t, r, max(base_end, t[0].astype("datetime64[s]").astype(datetime)), rng, *scenario)
        alerts = []
        for i, when in enumerate(t.astype("datetime64[s]").astype(datetime)):
            out = rule.update("z", when, float(r[i, 2]))
            if out == "learnt":
                learnt = when
            elif out == "alert":
                alerts.append(i)
            rows += learnt is not None
        # droughts that start before the rule has a normal level (gaps in the data) are not scored
        ev = [(e, R) for e, R in ev if learnt is not None and t[e - R] >= np.datetime64(learnt)]
        for e, R in ev:
            events += 1
            hit = [a for a in alerts if e - R <= a <= e]
            warned += bool(hit)
            leads += [(e - hit[0]) * STEP_MIN / 60] if hit else []
        false += sum(not any(e - R <= a <= e for e, R in ev) for a in alerts)
    weeks = rows * STEP_MIN / (60 * 24 * 7)
    return {"false_alerts_per_week": false / weeks if weeks else 0.0, "events": events,
            "warned": warned / events if events else None, "mean_lead_h": float(np.mean(leads)) if leads else 0.0}


def evaluate(comps, lo_of, share, k):
    out = {}
    for i, c in enumerate(comps):
        segs, lo = ew.load_comp(c), lo_of(c)
        out[c] = {"clean": replay(segs, lo, share, k, None, 0)}
        for name, sc in SCENARIOS.items():
            out[c][name] = replay(segs, lo, share, k, sc, 100 + i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    train_lo = {c: ew.load_comp(c)[0][0][0].astype("datetime64[s]").astype(datetime) for c in ew.TRAIN_COMPS}
    grid = []
    for share in SHARES:
        for k in KS:
            r = evaluate(ew.TRAIN_COMPS, train_lo.get, share, k)
            fa = max(r[c][s]["false_alerts_per_week"] for c in r for s in r[c])
            warned = float(np.mean([r[c][s]["warned"] for c in r for s in SCENARIOS]))
            lead = float(np.mean([r[c][s]["mean_lead_h"] for c in r for s in SCENARIOS]))
            grid.append({"share": share, "k": k, "max_false_alerts_per_week": fa, "mean_warned": warned,
                         "mean_lead_h": lead})
            print(grid[-1], flush=True)
    ok = [g for g in grid if g["max_false_alerts_per_week"] <= ew.MAX_FA_WEEK] or grid
    best = max(ok, key=lambda g: (round(g["mean_warned"], 3), -g["max_false_alerts_per_week"], g["mean_lead_h"]))
    test = evaluate(ew.TEST_COMPS, lambda c: ew.SPLIT, best["share"], best["k"])
    for c, r in test.items():
        print(c, r, flush=True)
    res = {"doc": __doc__.split("\n\n")[1], "baseline_days": BASELINE_DAYS, "train_grid": grid,
           "chosen": {"share": best["share"], "k": best["k"]}, "test": test}
    (a.out / "ew_soil_rule.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
