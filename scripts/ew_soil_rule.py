"""Choose and test the soil-dryness alert (scripts/soil_rule.py).

Two kinds of test data, both labelled semi-synthetic or simulated:
1. Greenhouse (as in ew_drought.py): real 15-min readings with soil moisture alone lowered linearly
   over 1 or 3 days (to 70 % or 50 % of its value), then rewatered, 3+ normal days between droughts,
   none in the first 7 days. Training: 4 compartments; reported: the 2 unseen ones from 2020-03-23.
2. Hand-watered pot (SIMULATED, simple water-balance model, `pot`): the soil swings between waterings
   every 1, 2 or 3 days, which greenhouse slabs on drip irrigation do not do. Droughts: watering stops
   until the pot reaches the wilting level (25 % of the plant-available water left), then it is
   watered again. Different random seeds for choosing and for reporting.

A drought counts as warned if the alert comes while the soil is drying (pot: before wilting);
lead = hours before the driest point. Any other alert counts as false, and so does any "probe"
message (the readings never jump).
Choice: best mean warned rate (greenhouse and pot weighted equally) with at most 0.25 false alerts
a week (about one a month) in every training run; within 1 point of the best, the setting that
needs more readings in a row (more robust to a noisy sensor), then the longer lead.

Run: python scripts/ew_soil_rule.py --out runs/run_ew_soil_rule
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ew_adapt as ew  # noqa: E402
from soil_rule import SoilDryRule  # noqa: E402

SCENARIOS = {"1 day to 70 %": (1, 0.3), "1 day to 50 %": (1, 0.5), "3 days to 70 %": (3, 0.3), "3 days to 50 %": (3, 0.5)}
POT_CARE = {"watered daily": (1, (5, 10)), "every 2 days": (2, (5, 10)), "every 3 days, cool weather": (3, (3, 6))}
QUANTILES, SHARES, KS = (0.5, 0.25, 0.1), (0.6, 0.7, 0.8, 0.85, 0.9), (1, 4)
MAX_FA = 0.25
STEP = timedelta(minutes=ew.STEP_MIN)


def drought_after(t, raw, start, rng, days, depth):
    """Greenhouse soil column only, events from `start` on; returns readings and [(first, last) row]."""
    out, events, R = raw.copy(), [], days * ew.DAY
    e = int(np.searchsorted(t, np.datetime64(start))) + R + int(rng.integers(0, ew.DAY))
    while e < len(raw):
        for n in range(R, -1, -1):
            out[e - n, 2] = max(5.0, raw[e - n, 2] * (1.0 - depth * (1 - n / R)))
        events.append((e - R, e))
        e += R + 3 * ew.DAY + int(rng.integers(0, ew.DAY))
    return out, events


def pot(rng, interval: int, loss: tuple, drought: bool, days: int = 42, start=datetime(2027, 1, 1)):
    """SIMULATED pot, 15-min readings. Water at ~08:00 every `interval` days back to field capacity
    (35 % VWC, wilting point 12 %); drying in daylight, `loss` % VWC/day when wet, slower as it dries;
    sensor noise 0.3. Droughts (from day 10, then 4+ days apart) skip watering until wilting."""
    fc, wp = 35.0, 12.0
    wilt = wp + 0.25 * (fc - wp)
    theta, L, vals, times, events = fc, rng.uniform(*loss), [], [], []
    next_water = start + timedelta(days=interval, hours=8)
    next_drought = start + timedelta(days=10 + float(rng.uniform(0, 1))) if drought else None
    d_start = None
    for i in range(days * 96):
        t = start + i * STEP
        if t.hour == 0 and t.minute == 0:
            L = rng.uniform(*loss)
        h = t.hour + t.minute / 60
        theta -= L * max(0.0, math.sin(math.pi * (h - 7) / 12)) * math.pi / 24 / 4 * (theta - wp) / (fc - wp)
        if next_drought is not None and d_start is None and t >= next_drought:
            d_start = i
        if d_start is not None and theta <= wilt:
            events.append((d_start, i))
            theta, d_start = fc * rng.uniform(0.92, 1.0), None
            next_drought = t + timedelta(days=4 + float(rng.uniform(0, 2)))
            next_water = t.replace(hour=8, minute=0) + timedelta(days=interval)
        elif t >= next_water:
            if d_start is None:
                theta = fc * rng.uniform(0.92, 1.0)
            next_water += timedelta(days=interval, hours=float(rng.normal(0, 1.5)))
            next_water = next_water.replace(minute=0)
        times.append(t)
        vals.append(theta + rng.normal(0, 0.3))
    return times, vals, events


def run(rule, series):
    """series: [(datetimes, soil values, [(first, last) row of each drought])], fed in order."""
    false, rows, n_ev, warned, leads, probes, learnt = 0, 0, 0, 0, [], 0, None
    for times, vals, events in series:
        alerts = []
        for i, (when, v) in enumerate(zip(times, vals)):
            out = rule.update("z", when, float(v))
            if out == "learnt":
                learnt = when
            elif out == "alert":
                alerts.append(i)
            elif out == "probe":
                probes += 1
            rows += learnt is not None
        # droughts before the rule has a usual low (gaps in the data) are not scored
        events = [(a, b) for a, b in events if learnt is not None and times[a] >= learnt]
        for a, b in events:
            n_ev += 1
            hit = [x for x in alerts if a <= x <= b]
            warned += bool(hit)
            leads += [(b - hit[0]) * ew.STEP_MIN / 60] if hit else []
        false += sum(not any(a <= x <= b for a, b in events) for x in alerts)
    weeks = rows * ew.STEP_MIN / (60 * 24 * 7)
    return {"false_alerts_per_week": (false + probes) / weeks if weeks else 0.0, "probe_messages": probes,
            "events": n_ev, "warned": warned / n_ev if n_ev else None, "mean_lead_h": float(np.mean(leads)) if leads else 0.0}


def greenhouse(segs, lo, scenario, seed):
    rng, base_end, out = np.random.default_rng(seed), lo + timedelta(days=7), []
    for t, r in segs:
        keep = t >= np.datetime64(lo)
        t, r = t[keep], r[keep]
        if not len(t):
            continue
        times = list(t.astype("datetime64[s]").astype(datetime))
        ev = []
        if scenario:
            r, ev = drought_after(t, r, max(base_end, times[0]), rng, *scenario)
        out.append((times, r[:, 2], ev))
    return out


def evaluate(p, comps, lo_of, pot_seeds):
    make = lambda: SoilDryRule(p["share"], p["k"], ew.STEP_MIN, p["quantile"])  # noqa: E731
    res = {"greenhouse": {}, "pot": {}}
    for i, c in enumerate(comps):
        segs, lo = ew.load_comp(c), lo_of(c)
        res["greenhouse"][c] = {"clean": run(make(), greenhouse(segs, lo, None, 0))}
        for name, sc in SCENARIOS.items():
            res["greenhouse"][c][name] = run(make(), greenhouse(segs, lo, sc, 100 + i))
    for name, (interval, loss) in POT_CARE.items():
        for kind in ("normal", "drought"):
            runs = [run(make(), [pot(np.random.default_rng(s), interval, loss, kind == "drought")]) for s in pot_seeds]
            res["pot"][f"{name}, {kind}"] = {
                "false_alerts_per_week": float(np.mean([r["false_alerts_per_week"] for r in runs])),
                "max_false_alerts_per_week": max(r["false_alerts_per_week"] for r in runs),
                "probe_messages": sum(r["probe_messages"] for r in runs), "events": sum(r["events"] for r in runs),
                "warned": None if kind == "normal" else float(np.mean([r["warned"] for r in runs])),
                "mean_lead_h": None if kind == "normal" else float(np.mean([r["mean_lead_h"] for r in runs]))}
    return res


def summary(res):
    gh = [v for c in res["greenhouse"].values() for v in c.values()]
    pt = list(res["pot"].values())
    fa = max([v["false_alerts_per_week"] for v in gh] + [v["max_false_alerts_per_week"] for v in pt])
    w_gh = np.mean([v["warned"] for c in res["greenhouse"].values() for s, v in c.items() if s != "clean"])
    w_pt = np.mean([v["warned"] for v in pt if v["warned"] is not None])
    lead = np.mean([v["mean_lead_h"] for c in res["greenhouse"].values() for s, v in c.items() if s != "clean"]
                   + [v["mean_lead_h"] for v in pt if v["mean_lead_h"] is not None])
    return {"max_false_alerts_per_week": float(fa), "warned_greenhouse": float(w_gh), "warned_pot": float(w_pt),
            "mean_warned": float((w_gh + w_pt) / 2), "mean_lead_h": float(lead)}


def train_one(p: dict) -> dict:
    """One grid point on the training compartments and training pot seeds (run in a worker process)."""
    lo = {c: ew.load_comp(c)[0][0][0].astype("datetime64[s]").astype(datetime) for c in ew.TRAIN_COMPS}
    return {**p, **summary(evaluate(p, ew.TRAIN_COMPS, lo.get, range(10)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    params = [{"quantile": q, "share": sh, "k": k} for q in QUANTILES for sh in SHARES for k in KS]
    with Pool(min(len(params), os.cpu_count() or 1)) as pool:
        grid = pool.map(train_one, params)
    for g in grid:
        print(g, flush=True)
    ok = [g for g in grid if g["max_false_alerts_per_week"] <= MAX_FA] or grid
    top = max(g["mean_warned"] for g in ok)
    best = max((g for g in ok if g["mean_warned"] >= top - 0.01), key=lambda g: (g["k"], g["mean_lead_h"]))
    chosen = {x: best[x] for x in ("quantile", "share", "k")}
    test = evaluate(chosen, ew.TEST_COMPS, lambda c: ew.SPLIT, range(100, 110))
    print("chosen", chosen, json.dumps(test, indent=1), flush=True)
    res = {"doc": __doc__.split("\n\n")[1], "choice": __doc__.split("\n\n")[2].split("\n")[-3:],
           "train_grid": grid, "chosen": chosen, "test": test, "test_summary": summary(test)}
    (a.out / "ew_soil_rule.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
