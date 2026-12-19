"""Obj-5: MEASURED laptop energy per inference (battery discharge rate).

Windows reports the battery's discharge rate in mW (root/wmi BatteryStatus).
Phases of --phase-s seconds each: idle, sensor SNN inferences in a loop,
photo SNN classifications in a loop. Energy per inference =
(mean power under load - mean idle power) x phase time / inferences done.
Each phase's drop in RemainingCapacity (mWh) is recorded as a cross-check.

Must run ON BATTERY (charger unplugged), other apps closed, screen brightness
fixed, laptop not touched. Refuses to run on mains unless --dry-run.
The result is labelled measured_on_battery only when that was true.

Run: python scripts/laptop_power.py --out runs/run_power
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))


def battery() -> dict:
    ps = ("Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus | "
          "Select-Object PowerOnline,DischargeRate,RemainingCapacity | ConvertTo-Json -Compress")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=30).stdout
    d = json.loads(out)
    d = d[0] if isinstance(d, list) else d
    return {"on_mains": bool(d["PowerOnline"]), "mw": float(d["DischargeRate"]), "mwh": float(d["RemainingCapacity"])}


def sensor_workload():
    from train_sensor_snn import load_sensor_model, load_series
    net, encode = load_sensor_model(BASE / "runs/run_sensor_snn_sod")
    _, _, raw = load_series(BASE / "data/sim/earlywarn_holdout.csv")
    xs = [torch.from_numpy(encode(raw[i:i + 8]))[None] for i in range(0, 600)]
    i = 0

    def step():
        nonlocal i
        with torch.no_grad():
            net(xs[i % len(xs)])
        i += 1
    return step


def photo_workload():
    from predict_image import classify, load_model
    model = load_model()
    photos = sorted((BASE / "data/tom2024/images").rglob("*.jpg"))[:5]
    if not photos:
        raise SystemExit("no photos under data/tom2024/images")
    i = 0

    def step():
        nonlocal i
        classify(model, photos[i % len(photos)])
        i += 1
    return step, model["kind"], model["steps"]


def phase(name: str, seconds: float, step=None, sample_s: float = 5.0) -> dict:
    stop, count = threading.Event(), [0]

    def run():
        while not stop.is_set():
            step()
            count[0] += 1
    th = threading.Thread(target=run) if step else None
    if th:
        th.start()
        time.sleep(min(10, seconds / 4))  # let the load settle before sampling
    start, samples, t0 = battery(), [], time.time()
    c0 = count[0]
    while time.time() - t0 < seconds:
        time.sleep(sample_s)
        samples.append(battery())
    n = count[0] - c0
    end = battery()
    stop.set()
    if th:
        th.join()
    mw = [s["mw"] for s in samples]
    res = {"phase": name, "seconds": round(time.time() - t0, 1), "mean_mw": float(np.mean(mw)),
           "sd_mw": float(np.std(mw)), "samples": len(mw), "inferences": n,
           "capacity_drop_mwh": start["mwh"] - end["mwh"], "on_mains_any": any(s["on_mains"] for s in samples)}
    print(res, flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-s", type=float, default=300)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="allow running on mains (numbers meaningless)")
    a = ap.parse_args()
    b = battery()
    if b["on_mains"] and not a.dry_run:
        raise SystemExit("Unplug the charger first (the discharge rate is only reported on battery).")
    torch.set_num_threads(4)
    s_step = sensor_workload()
    p_step, kind, steps = photo_workload()
    phases = [phase("idle", a.phase_s), phase("sensor_snn", a.phase_s, s_step),
              phase("idle_2", a.phase_s / 2), phase("photo_snn", a.phase_s, p_step)]
    idle = np.mean([p["mean_mw"] for p in phases if p["phase"].startswith("idle")])
    on_battery = not any(p["on_mains_any"] for p in phases) and not b["on_mains"]
    res = {"time": datetime.now().isoformat(timespec="seconds"), "measured_on_battery": on_battery,
           "photo_model": kind, "photo_timesteps": steps, "torch_threads": 4, "phases": phases, "idle_mw": idle}
    for p in phases:
        if p["inferences"]:
            extra_mj = (p["mean_mw"] - idle) * p["seconds"] / p["inferences"]  # mW*s = mJ
            res[f"{p['phase']}_extra_mj_per_inference"] = extra_mj
            res[f"{p['phase']}_ms_per_inference"] = 1000 * p["seconds"] / p["inferences"]
    a.out.mkdir(parents=True, exist_ok=True)
    name = "power.json" if on_battery else "power_DRYRUN_on_mains.json"
    (a.out / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "phases"}, indent=1))


if __name__ == "__main__":
    main()
