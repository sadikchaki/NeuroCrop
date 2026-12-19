"""Experiment: early warning on the change vs the SAME TIME YESTERDAY.

Real greenhouse data (scripts/ew_real.py) showed the sensor SNN mistakes the
normal morning warm-up (temperature up, humidity down) for heat/dry stress.
Here every model sees r[t] = x[t] - x[t-96] (96 x 15 min = 24 h), so the
daily cycle cancels and only departures from yesterday remain. Training data,
protocol and seeds as ew_compare.py; first day of each series has no
"yesterday" and is skipped (events there are not scored).

Scored on: simulated held-out week + 10 scenarios (as ew_compare), and the
real greenhouse data (clean alerts/week + semi-synthetic detection, as ew_real).
New experiment only: the live system still uses runs/run_sensor_snn_sod.

Run: python scripts/ew_diurnal.py --out runs/run_ew_diurnal
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from early_warning import STEP_MIN, WINDOW, score_fires  # noqa: E402
from ew_compare import MLP, TRAIN_CSV, test_sets, train  # noqa: E402
from ew_real import HORIZON, RAMP, alerts_from_fires, inject, segments  # noqa: E402
from spike_encode import DELTA_THRESHOLDS, delta_encode, fit_site_thresholds, sod_encode  # noqa: E402
from train_sensor_snn import SensorSNN, load_series  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
DAY = 24 * 60 // STEP_MIN


def resid(raw: np.ndarray) -> np.ndarray:
    return raw[DAY:] - raw[:-DAY]


def wins(r):
    return np.stack([r[i:i + WINDOW] for i in range(len(r) - WINDOW + 1)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--baseline-days", type=int, default=7)
    ap.add_argument("--data", type=Path, default=BASE / "data/greenhouse/agc2_15min")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    _, states, raw = load_series(TRAIN_CSV)
    R, st = resid(raw), states[DAY:]
    W = wins(R)
    y = torch.tensor([int(any(s in ("EVENT", "RAMP") for s in st[i:i + WINDOW])) for i in range(len(W))])
    n = R.shape[1]
    s_norm = sod_encode(W[(y == 0).numpy()])
    target = (s_norm[..., :n] + s_norm[..., n:]).sum(1).mean(0)
    X = {"sod": torch.from_numpy(sod_encode(W)), "delta": torch.from_numpy(delta_encode(W))}
    print(f"train windows {len(W)}, positive {int(y.sum())}", flush=True)

    sim = [(nm, *load_series(p)) for nm, p, _ in test_sets()]
    zones = {}
    for f in sorted(a.data.glob("*.csv")):
        ts, _, rw = load_series(f)
        t0 = datetime.fromisoformat(ts[0]) + timedelta(days=a.baseline_days)
        segs = [(t, r) for t, r in segments(ts, rw) if len(r) >= DAY + WINDOW]
        base = [resid(r) for t, r in segs if datetime.fromisoformat(t[-1]) < t0]
        zones[f.stem] = {"segs": [(t, r) for t, r in segs if datetime.fromisoformat(t[0]) >= t0],
                         "site_th": fit_site_thresholds(np.concatenate(base), target) if base else DELTA_THRESHOLDS}
    weeks = sum(len(r) - DAY - WINDOW + 1 for z in zones.values() for _, r in z["segs"]) * STEP_MIN / (60 * 24 * 7)

    def probs(model, kind, Rw, th=DELTA_THRESHOLDS):
        x = sod_encode(Rw, th) if kind == "sod" else delta_encode(Rw)
        with torch.no_grad():
            return torch.softmax(model(torch.from_numpy(np.asarray(x, dtype=np.float32)))[0], 1)[:, 1].numpy()

    def eval_sim(model, kind):
        per = {}
        for nm, ts, sts, rw in sim:
            p = probs(model, kind, wins(resid(rw)))
            fire = lambda end: int(p[end - WINDOW + 1] >= 0.5) if end - WINDOW + 1 >= 0 else 0  # noqa: E731
            leads, far = score_fires(ts[DAY:], sts[DAY:], fire)
            per[nm] = {"events": len(leads), "warned": sum(l["lead_min"] > 0 for l in leads),
                       "mean_lead_min": float(np.mean([l["lead_min"] for l in leads])) if leads else 0.0,
                       "false_alerts_per_week": far["false_alerts_per_week"]}
        return per

    def eval_real(model, kind, site):
        n_alerts, rng = 0, np.random.default_rng(0)
        out = {}
        for z, zd in zones.items():
            th = zd["site_th"] if site else DELTA_THRESHOLDS
            for _, r in zd["segs"]:
                n_alerts += len(alerts_from_fires(probs(model, kind, wins(resid(r)), th) >= 0.5, 2))
        out["clean_alerts_per_week"] = n_alerts / weeks
        for label, scale in (("detect_full", 1.0), ("detect_half", 0.5)):
            hit = ev = 0
            for z, zd in zones.items():
                th = zd["site_th"] if site else DELTA_THRESHOLDS
                for _, r in zd["segs"]:
                    if len(r) < DAY + RAMP + HORIZON + WINDOW + 1:
                        continue
                    ri, onsets = inject(r, rng, 5, scale)
                    onsets = [e for e in onsets if e >= DAY + RAMP + WINDOW]
                    fire = probs(model, kind, wins(resid(ri)), th) >= 0.5
                    for e in onsets:
                        run = 0
                        for j in range(1, RAMP + 1):  # window index ending at row e-j of ri -> resid row e-j-DAY
                            i = e - j - DAY - WINDOW + 1
                            if i < 0 or not fire[i]:
                                break
                            run += 1
                        ev, hit = ev + 1, hit + (run >= 2)
            out[label] = hit / max(1, ev)
        return out

    res = {"note": "inputs = change vs same time yesterday; sim = SIMULATED, real = AGC 2019 measured "
                   "(detection = real + simulator stress pattern, semi-synthetic)", "eval_weeks_real": weeks,
           "site_thresholds": {z: np.round(v["site_th"], 2).tolist() for z, v in zones.items()}, "methods": {}}
    for name, make, kind in (("snn_sod_diurnal", SensorSNN, "sod"), ("snn_delta_diurnal", SensorSNN, "delta"),
                             ("mlp_delta_diurnal", lambda: MLP(X["delta"].shape[1] * X["delta"].shape[2]), "delta")):
        runs = []
        for seed in a.seeds:
            torch.manual_seed(seed)
            m = make()
            f1 = train(m, X[kind], y, seed)
            runs.append({"seed": seed, "val_f1": f1, "sim": eval_sim(m, kind),
                         "real": eval_real(m, kind, False),
                         **({"real_site": eval_real(m, kind, True)} if kind == "sod" else {})})
            print(name, seed, f"f1={f1:.3f}", runs[-1]["real"], flush=True)
        res["methods"][name] = runs

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ew_diurnal.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = ["Inputs = change vs same time yesterday. Mean over seeds " + str(a.seeds) + ".", "",
             "| method | sim: warned / events | sim: mean lead | sim: false alerts/wk | real clean: alerts/wk "
             "| real+stress full: alerted | half |", "|---|---|---|---|---|---|---|"]
    for name, runs in res["methods"].items():
        for key in ("real", "real_site"):
            if key not in runs[0]:
                continue
            w = np.mean([sum(v["warned"] for v in r["sim"].values()) for r in runs])
            e = sum(v["events"] for v in runs[0]["sim"].values())
            lead = np.mean([np.mean([v["mean_lead_min"] for v in r["sim"].values() if v["events"]]) for r in runs])
            fa = np.mean([np.mean([v["false_alerts_per_week"] for v in r["sim"].values()]) for r in runs])
            c = [r[key]["clean_alerts_per_week"] for r in runs]
            lines.append(f"| {name}{' + site baseline' if key == 'real_site' else ''} | {w:.1f} / {e} | {lead:.0f} min | "
                         f"{fa:.2f} | {np.mean(c):.2f} ± {np.std(c):.2f} | "
                         f"{np.mean([r[key]['detect_full'] for r in runs]):.0%} | {np.mean([r[key]['detect_half'] for r in runs]):.0%} |")
    (a.out / "ew_diurnal.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
