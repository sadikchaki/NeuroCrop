"""Milestone 1.3a eval: detected state vs expected_transition_state.

Run:
  ~/.venvs/neurocrop/bin/python evaluate.py --input data/sim/sample_sensor_readings.csv
  ~/.venvs/neurocrop/bin/python evaluate.py --input data/sim/pcse_bridge_readings.csv

Writes eval_report.json next to input. No pipeline changes, evaluation only.
Labels FIRST are skipped (no previous reading to compare).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import neurocrop as nc


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate detector vs expected labels.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path(__file__).parent / "neurocrop_config.json")
    args = ap.parse_args()

    config = nc.load_config(args.config)
    rows = nc.load_rows(args.input)
    obs = [nc.make_observation(r, config) for r in rows]
    obs.sort(key=lambda o: (o["timestamp"], o["zone_id"]))

    # per-zone last VALID observation (mirrors run_pipeline invalid exclusion)
    last_valid: dict[str, dict] = {}
    confusion: Counter = Counter()
    watch_on_normal = total_normal = 0
    event_recall_hit = event_expected = 0

    for o in obs:
        zid = o["zone_id"]
        exp = o["metadata"].get("expected_transition_state", "")
        if not o["valid"]:
            continue
        prev = last_valid.get(zid)
        last_valid[zid] = o
        if prev is None or exp in ("", "FIRST"):
            continue
        detected, _, _ = nc.detect_event(prev["sensor_vector"], o["sensor_vector"], config,
                                           crop_type=o.get("crop_type"))
        # NOTE detect_event returns (state, percentage_array, mask); detected is state string
        detected = str(detected)
        confusion[(exp, detected)] += 1
        if exp == "NORMAL":
            total_normal += 1
            if detected == "WATCH":
                watch_on_normal += 1
        if exp == "EVENT":
            event_expected += 1
            if detected == "EVENT":
                event_recall_hit += 1

    report = {
        "input": str(args.input),
        "confusion_expected_vs_detected": {f"{k[0]}->{k[1]}": v for k, v in sorted(confusion.items())},
        "normal_flagged_watch": watch_on_normal,
        "normal_total": total_normal,
        "false_watch_rate_on_normal": (watch_on_normal / total_normal) if total_normal else 0.0,
        "event_recall": (event_recall_hit / event_expected) if event_expected else None,
        "event_expected": event_expected,
        "note": "Development-only eval. FIRST skipped. Invalid excluded like run_pipeline.",
    }
    out = args.input.parent / (args.input.stem + "_eval_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
