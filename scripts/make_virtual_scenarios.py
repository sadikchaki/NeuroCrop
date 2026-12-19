"""Obj-4 virtual test suite: 10 simulated weeks, each changing ONE thing
relative to the training file (data/sim/earlywarn_bridge.csv = linear 8-step ramp,
full-size heat/dry stress, default climate, 2000-05-18..24, seed 42).

Every scenario uses a different weather week (never the training or
held-out weeks) and its own seed. All rows are SIMULATED (pcse_bridge_v1);
the suite measures how the early-warning methods generalise, not real
crop physiology. Needs ~/.pcse/pcse.db (WSL venv):

  python scripts/make_virtual_scenarios.py   # writes data/sim/scenarios/*.csv + manifest.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data/sim/scenarios"
ONSETS = [(0, "08:45"), (1, "15:00"), (2, "10:30"), (4, "12:15"), (6, "17:30")]
SLOW_ONSETS = [(0, "13:30"), (1, "15:00"), (2, "12:45"), (4, "17:15"), (6, "19:30")]  # ramp must fit in the day

# name, week start, seed, bridge args, what changes vs training
SCENARIOS = [
    ("s01_new_weather", "2000-02-20", 101, [], "same ramp, unseen weather week"),
    ("s02_exp_ramp", "2000-02-27", 102, ["--ramp-shape", "exp"], "accelerating build-up"),
    ("s03_sigmoid_ramp", "2000-03-05", 103, ["--ramp-shape", "sigmoid"], "flat, then sudden mid-ramp change"),
    ("s04_short_ramp", "2000-03-12", 104, ["--ramp-steps", "4"], "1 h build-up instead of 2 h"),
    ("s05_long_ramp", "2000-03-19", 105, ["--ramp-steps", "16"], "4 h build-up"),
    ("s06_mild_stress", "2000-03-26", 106, ["--stress-scale", "0.5"], "half-size stress"),
    ("s07_monsoon", "2000-04-02", 107, ["--climate", "monsoon"], "humid monsoon climate"),
    ("s08_typhoon", "2000-04-09", 108, ["--climate", "typhoon"], "storm day (day 4) without stress"),
    ("s09_slow_12h", "2000-05-01", 109, ["--ramp-steps", "48"], "12 h slow build-up"),
    ("s10_abrupt", "2000-05-08", 110, ["--ramp-steps", "0"], "no build-up (control: lead must be 0)"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, start, seed, extra, change in SCENARIOS:
        d0 = date.fromisoformat(start)
        onsets = SLOW_ONSETS if name == "s09_slow_12h" else ONSETS
        stamps = [f"{d0 + timedelta(days=d)}T{t}" for d, t in onsets]
        first_day, first_time = stamps[0].split("T")
        ramp = extra[extra.index("--ramp-steps") + 1] if "--ramp-steps" in extra else "8"
        args = ["--start", start, "--days", "7", "--event-day-offset", "0", "--event-time", first_time,
                "--extra-events", ",".join(stamps[1:]), "--seed", str(seed),
                "--output", str(OUT / f"{name}.csv")]
        args += [a for a in extra if a not in ("--ramp-steps", ramp)] + ["--ramp-steps", ramp]
        r = subprocess.run([sys.executable, str(BASE / "pcse_bridge.py"), *args],
                           capture_output=True, text=True, cwd=BASE)
        if r.returncode:
            raise SystemExit(f"{name} failed:\n{r.stderr[-1500:]}")
        manifest.append({"name": name, "week_start": start, "seed": seed, "onsets": stamps,
                         "bridge_args": extra, "ramp_steps": int(ramp), "change_vs_training": change})
        print(f"{name}: {change}", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
