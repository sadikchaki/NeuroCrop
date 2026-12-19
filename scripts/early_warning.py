"""Obj-4 early-warning lead time: how far ahead of a known event onset the
sensor SNN fires, measured on windows ENDING before onset (never containing
it). lead = firing run still on at onset x 15 min, capped at the prodrome
(RAMP) length — a model cannot honestly warn before the signal exists.
Abrupt spikes (no prodrome) therefore score 0. False alarms are counted on
windows that contain no EVENT/RAMP row.

Report on a file the model was NOT trained on (data/sim/earlywarn_holdout.csv);
scoring the training file only measures memorisation.

Run: python scripts/early_warning.py --csv data/sim/earlywarn_holdout.csv --weights runs/run_sensor_snn_sod/best_sensor_snn.pt --out runs/run_earlywarn_sod_holdout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = Path(__file__).resolve().parent.parent
WINDOW = 8  # must match the trained sensor SNN
STEP_MIN = 15


def lead_steps(fires: list[int], max_steps: int | None = None) -> int:
    """Firing run that is still on at onset: fires[0] is the window ending 1
    step before onset. Capped at the prodrome length, because firing before
    the stress signal exists is a false alarm (already counted in FAR)."""
    run = 0
    for f in fires:
        if not f:
            break
        run += 1
    return run if max_steps is None else min(run, max_steps)


def prodrome_steps(states: list[str], onset: int) -> int:
    n = 0
    while onset - n - 1 >= 0 and states[onset - n - 1] == "RAMP":
        n += 1
    return n


def score_fires(ts: list[str], states: list[str], fires, horizon: int = 16, window: int = WINDOW,
                alert_after: int = 2):
    """Score any detector. fires(end) -> 0/1 for the window of rows [end-window+1, end].
    Returns (per-onset leads, false-alarm stats) under the same rules for every method.
    lead_min = first firing; alert_lead_min = when the live rule (alert_after
    consecutive firing windows) actually messages the farmer."""
    out = []
    for e in [i for i, s in enumerate(states) if s == "EVENT"]:
        f = [fires(e - k) for k in range(1, horizon + 1) if e - k - window + 1 >= 0]
        ramp = prodrome_steps(states, e)
        lead = lead_steps(f, ramp)
        out.append({"onset": ts[e], "prodrome_min": ramp * STEP_MIN, "lead_min": lead * STEP_MIN,
                    "alert_lead_min": max(0, lead - alert_after + 1) * STEP_MIN, "fires": f})
    # false alarms on windows with no EVENT/RAMP row; false ALERTS = times the
    # live rule (2 consecutive firing windows) would have messaged the farmer
    far = examined = alerts = streak = 0
    for i in range(len(states) - window + 1):
        if {"EVENT", "RAMP"} & set(states[i:i + window]):
            streak = 0
            continue
        f = fires(i + window - 1)
        far += f
        examined += 1
        streak = streak + 1 if f else 0
        alerts += streak == alert_after
    weeks = len(states) * STEP_MIN / (60 * 24 * 7)
    return out, {"far_windows": far, "clean_windows": examined, "far_rate": far / max(1, examined),
                 "false_alerts": alerts, "false_alerts_per_week": alerts / weeks}


def event_leads(csv_path: str | Path, weights: str | Path, horizon: int = 16):
    """Per EVENT onset: lead_min from pre-onset windows + false-alarm count (sensor SNN).
    The spike encoding is taken from the run's metrics file next to the weights."""
    from train_sensor_snn import load_sensor_model, load_series
    ts, states, raw = load_series(csv_path)
    net, encode = load_sensor_model(Path(weights).parent)

    def fires(end: int) -> int:
        x = torch.from_numpy(encode(raw[end - WINDOW + 1:end + 1]))[None]
        return int(net(x)[0].argmax(1).item() == 1)

    with torch.no_grad():
        return score_fires(ts, states, fires, horizon)


def main() -> None:
    ap = argparse.ArgumentParser(description="Early-warning lead-time eval.")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=BASE / "runs/run_sensor_snn_sod/best_sensor_snn.pt")
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    leads, far = event_leads(a.csv, a.weights, a.horizon)
    metrics = {"csv": a.csv.name, "weights": str(a.weights), "horizon_steps": a.horizon,
               "events": leads, "false_alarms": far,
               "events_warned": sum(1 for l in leads if l["lead_min"] > 0),
               "mean_lead_min": float(np.mean([l["lead_min"] for l in leads])) if leads else 0.0}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "earlywarn_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(f"events={len(leads)} warned={metrics['events_warned']} mean_lead={metrics['mean_lead_min']:.0f}min "
          f"far={far['far_windows']}/{far['clean_windows']} ({far['far_rate']:.1%}) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
