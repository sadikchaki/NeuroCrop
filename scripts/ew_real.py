"""Early warning on REAL sensor data (Obj 1/4).

Data: data/greenhouse/agc2_15min/*.csv (scripts/prep_greenhouse.py): 6 cherry
tomato compartments x 166 days of MEASURED air temperature, humidity, CO2 and
slab water content (AGC 2019, CC0). No stress labels exist.

A. Clean real data. Commercially managed crops, so every alert counts against
   the method: alerts/week is an upper bound on its false-alert rate.
B. Semi-synthetic detection: the simulator's own stress pattern (pcse_bridge:
   air +9 C, RH -28 points, soil water x(1-0.35), linear 8-step prodrome before
   the onset row) ADDED on top of the real readings at 5 random onsets per
   compartment-week. Labelled semi-synthetic, never reported as real stress.

Site baseline: the first --baseline-days of each compartment are used only to
fit per-sensor send-on-delta thresholds (spike_encode.fit_site_thresholds) so
normal spike rates match training; A and B use only the days after it, for
every method. Models, training data, protocol and seeds = scripts/ew_compare.py
(simulated training only; nothing is fitted on greenhouse labels).

Run: python scripts/ew_real.py --out runs/run_ew_real
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from early_warning import STEP_MIN, WINDOW  # noqa: E402
from ew_compare import GRU, MLP, TRAIN_CSV, LogReg, raw_windows, train  # noqa: E402
from spike_encode import DELTA_THRESHOLDS, delta_encode, fit_site_thresholds, sod_encode  # noqa: E402
from train_sensor_snn import SensorSNN, build_windows, load_sensor_model, load_series  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
RAMP, HORIZON = 8, 16


def segments(ts: list[str], raw: np.ndarray) -> list[tuple[list[str], np.ndarray]]:
    """Runs of consecutive 15-min rows (gaps = rows load_series skipped)."""
    t = [datetime.fromisoformat(x) for x in ts]
    cuts = [0] + [i for i in range(1, len(t)) if (t[i] - t[i - 1]).total_seconds() != STEP_MIN * 60] + [len(t)]
    return [(ts[a:b], raw[a:b]) for a, b in zip(cuts, cuts[1:]) if b - a >= WINDOW]


def inject(raw: np.ndarray, rng: np.random.Generator, per_week: float, scale: float):
    """Add the simulator's stress pattern at random onsets; returns (raw copy, onset indices)."""
    out, onsets = raw.copy(), []
    n_events = int(round(len(raw) * STEP_MIN / (60 * 24 * 7) * per_week))
    free = np.ones(len(raw), bool)
    free[:RAMP + HORIZON + WINDOW] = False
    for _ in range(n_events * 20):
        if len(onsets) == n_events or not free.any():
            break
        e = int(rng.choice(np.flatnonzero(free)))
        onsets.append(e)
        free[max(0, e - 96):e + 96] = False  # >= 1 day apart
    for e in onsets:
        for n in range(RAMP, -1, -1):
            s = scale * (1.0 - n / (RAMP + 1))
            r = out[e - n]
            r[0] += 9.0 * s
            r[1] = max(15.0, r[1] - 28.0 * s)
            r[2] = max(5.0, r[2] * (1.0 - 0.35 * s))
    return out, sorted(onsets)


def alerts_from_fires(fire: np.ndarray, k: int) -> list[int]:
    out, streak = [], 0
    for i, v in enumerate(fire):
        streak = streak + 1 if v else 0
        if streak == k:
            out.append(i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=BASE / "data/greenhouse/agc2_15min")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--baseline-days", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import neurocrop as nc
    cfg = nc.load_config(BASE / "neurocrop_config.json")

    # identical training inputs to ew_compare.py
    Xd, y = build_windows(TRAIN_CSV, WINDOW, include_ramp=True)
    Xr_np = raw_windows(TRAIN_CSV)
    cut = int(len(y) * 0.8)
    mu = Xr_np[:cut - WINDOW].reshape(-1, Xr_np.shape[-1]).mean(0)
    sd = Xr_np[:cut - WINDOW].reshape(-1, Xr_np.shape[-1]).std(0) + 1e-6
    Xr, Xs = torch.from_numpy((Xr_np - mu) / sd), torch.from_numpy(sod_encode(Xr_np))
    n_feat = Xr.shape[-1]
    # normal spike rate per sensor on all-NORMAL training windows = the site-baseline target
    s_tr = sod_encode(Xr_np[(y == 0).numpy()])
    target = (s_tr[..., :n_feat] + s_tr[..., n_feat:]).sum(1).mean(0)

    # per compartment: baseline rows -> site thresholds; evaluation segments after it
    zones = {}
    for f in sorted(a.data.glob("*.csv")):
        ts, _, raw = load_series(f)
        t0 = datetime.fromisoformat(ts[0]) + timedelta(days=a.baseline_days)
        segs = segments(ts, raw)
        base = [r for t, r in segs if datetime.fromisoformat(t[-1]) < t0]
        ev = [(t, r) for t, r in segs if datetime.fromisoformat(t[0]) >= t0]
        site_th = fit_site_thresholds(np.concatenate(base), target) if base else DELTA_THRESHOLDS
        zones[f.stem] = {"segs": ev, "site_th": site_th}
    weeks = sum(len(r) - WINDOW + 1 for z in zones.values() for _, r in z["segs"]) * STEP_MIN / (60 * 24 * 7)

    def wins(r):
        return np.stack([r[i:i + WINDOW] for i in range(len(r) - WINDOW + 1)])

    # each method: (zone, raw segment) -> P(stress) per window (window i ends at row i+W-1)
    def method_probs(model, kind, site=False):
        def f(zone, r):
            W = wins(r)
            x = (delta_encode(W) if kind == "delta" else
                 sod_encode(W, zones[zone]["site_th"] if site else DELTA_THRESHOLDS) if kind == "sod"
                 else ((W - mu) / sd))
            with torch.no_grad():
                return torch.softmax(model(torch.from_numpy(np.asarray(x, dtype=np.float32)))[0], 1)[:, 1].numpy()
        return f

    def rule_probs(zone, r):
        W = wins(r)
        return np.array([float(nc.detect_event(w[-2], w[-1], cfg, crop_type="Tomato")[0] != "NORMAL") for w in W])

    def clean(probs_fn, p_min=0.5, k=2) -> dict:
        n, hours, fired, total = 0, Counter(), 0, 0
        for z, zd in zones.items():
            for t, r in zd["segs"]:
                fire = probs_fn(z, r) >= p_min
                idx = alerts_from_fires(fire, k)
                n += len(idx)
                hours.update(datetime.fromisoformat(t[i + WINDOW - 1]).hour for i in idx)
                fired, total = fired + int(fire.sum()), total + len(fire)
        return {"alerts_per_week": n / weeks, "firing_window_rate": fired / total,
                "alerts_by_hour": dict(sorted(hours.items()))}

    def detect(probs_fn, scale, p_min=0.5, k=2, seed=0) -> dict:
        rng = np.random.default_rng(seed)
        leads, alerted, events = [], 0, 0
        for z, zd in zones.items():
            for _, r in zd["segs"]:
                if len(r) < RAMP + HORIZON + WINDOW + 1:
                    continue
                ri, onsets = inject(r, rng, 5, scale)
                fire = probs_fn(z, ri) >= p_min
                for e in onsets:
                    f = [bool(fire[e - j - WINDOW + 1]) for j in range(1, HORIZON + 1) if e - j - WINDOW + 1 >= 0]
                    run = 0
                    for v in f:
                        if not v:
                            break
                        run += 1
                    run = min(run, RAMP)
                    events += 1
                    leads.append(run * STEP_MIN)
                    alerted += run >= k  # the farmer gets a message before onset
        return {"events": events, "alerted_before_onset": alerted / max(1, events),
                "mean_lead_min": float(np.mean(leads)) if leads else 0.0}

    def evaluate(fn, p_min=0.5, k=2):
        return {"clean": clean(fn, p_min, k), "detect_full": detect(fn, 1.0, p_min, k),
                "detect_half": detect(fn, 0.5, p_min, k)}

    res = {"data": "REAL measured sensors (AGC 2019, CC0); detection rows = real + simulator stress pattern (SEMI-SYNTHETIC)",
           "eval_weeks": weeks, "baseline_days": a.baseline_days,
           "site_thresholds": {z: dict(zip(["air_temp_c", "relative_humidity_pct", "soil_moisture_vwc_pct", "co2_ppm"],
                                           np.round(v["site_th"], 2).tolist())) for z, v in zones.items()},
           "trained_thresholds": DELTA_THRESHOLDS.tolist(), "methods": {}}
    res["methods"]["threshold"] = evaluate(rule_probs)
    net, _ = load_sensor_model(BASE / "runs/run_sensor_snn_sod")
    rule = json.loads((BASE / "runs/run_sensor_snn_sod/alert_rule.json").read_text(encoding="utf-8"))
    pm, kk = rule["p_min"], rule["consecutive_windows"]
    res["methods"]["live_snn_sod_tuned"] = evaluate(method_probs(net, "sod"), pm, kk)
    res["methods"]["live_snn_sod_tuned_site"] = evaluate(method_probs(net, "sod", site=True), pm, kk)
    print({k: v["clean"]["alerts_per_week"] for k, v in res["methods"].items()}, flush=True)

    makers = {"snn": (SensorSNN, "delta"), "snn_sod": (SensorSNN, "sod"), "logreg": (lambda: LogReg(WINDOW * n_feat), "raw"),
              "mlp_raw": (lambda: MLP(WINDOW * n_feat), "raw"), "mlp_delta": (lambda: MLP(Xd.shape[1] * Xd.shape[2]), "delta"),
              "gru": (lambda: GRU(n_feat), "raw")}
    for name, (make, kind) in makers.items():
        for variant in ([False, True] if kind == "sod" else [False]):
            runs = []
            for seed in a.seeds:
                torch.manual_seed(seed)
                m = make()
                train(m, {"delta": Xd, "sod": Xs, "raw": Xr}[kind], y, seed)
                runs.append({"seed": seed, **evaluate(method_probs(m, kind, site=variant))})
            res["methods"][name + ("_site" if variant else "")] = {"runs": runs}
            print(name + ("_site" if variant else ""), np.mean([r["clean"]["alerts_per_week"] for r in runs]), flush=True)

    def mean(m, part, key):
        rs = m["runs"] if "runs" in m else [m]
        v = [r[part][key] for r in rs]
        return np.mean(v), np.std(v)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ew_real.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = [f"Real greenhouse sensors (AGC 2019), {weeks:.0f} compartment-weeks after a {a.baseline_days}-day baseline.",
             "Clean = real data, no labels, every alert counted. Detection = real data + simulator stress pattern "
             "(semi-synthetic), 5 onsets/week; 'alerted' = message before onset.", "",
             "| method | alerts/week on clean real data | firing windows | alerted, full stress | alerted, half stress |",
             "|---|---|---|---|---|"]
    for name, m in res["methods"].items():
        c, c_sd = mean(m, "clean", "alerts_per_week")
        fr, _ = mean(m, "clean", "firing_window_rate")
        d1, _ = mean(m, "detect_full", "alerted_before_onset")
        d2, _ = mean(m, "detect_half", "alerted_before_onset")
        sd_txt = f" ± {c_sd:.2f}" if "runs" in m else ""
        lines.append(f"| {name} | {c:.2f}{sd_txt} | {fr:.1%} | {d1:.0%} | {d2:.0%} |")
    lines += ["", "Site thresholds (trained: " + ", ".join(f"{t:g}" for t in DELTA_THRESHOLDS) + "): "
              + "; ".join(f"{z} {list(v.values())}" for z, v in res["site_thresholds"].items())]
    (a.out / "ew_real.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
