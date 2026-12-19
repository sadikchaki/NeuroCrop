"""PCSE WOFOST (wlp) -> NeuroCrop 15-min bridge, v1.

Reads daily weather + daily WOFOST timeseries from ~/.pcse/pcse.db
for one grid/crop/year window, upsamples to 15-min rows with a
diurnal sine + noise model, injects one known heat/dry event,
and writes a CSV compatible with neurocrop.py --input.

Derived values are SYNTHETIC (data_origin=pcse_bridge_v1).
Do not use for crop advice or ML training.
"""

from __future__ import annotations

import argparse
import csv
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def dvs_to_growth_stage(dvs: float) -> str:
    if dvs < 1.0:
        return "vegetative"
    if dvs < 1.5:
        return "flowering"
    return "maturity"


def diurnal_temp(hour: float, tmin: float, tmax: float) -> float:
    tmean = (tmin + tmax) / 2.0
    amp = (tmax - tmin) / 2.0
    # peak ~15h, minimum ~3h
    return tmean + amp * np.sin(2 * np.pi * (hour - 9.0) / 24.0)


def par_model(hour: float, radiation_kj: float, rng: np.random.Generator) -> float:
    # daylight 06:00-19:00, peak scaled by daily radiation
    if hour < 6.0 or hour > 19.0:
        return 0.0
    day_progress = (hour - 6.0) / 13.0
    peak = 1800.0 * min(1.2, max(0.3, radiation_kj / 25000.0))
    value = peak * np.sin(np.pi * day_progress) ** 1.2
    return max(0.0, value + rng.normal(0, 15))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bridge daily WOFOST to 15-min NeuroCrop CSV.")
    parser.add_argument("--grid", type=int, default=31031)
    parser.add_argument("--crop", type=int, default=7)
    parser.add_argument("--crop-name", default="Potato")
    parser.add_argument("--start", default="2000-05-20")
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--zone", default="ZONE_1")
    parser.add_argument("--field", default="FARM_PCSE")
    parser.add_argument("--event-day-offset", type=int, default=1,
                        help="0-based day index in window where the injected event occurs.")
    parser.add_argument("--event-time", default="13:00")
    parser.add_argument("--extra-events", default="",
                        help="comma-separated extra onsets 'YYYY-MM-DDTHH:MM' (same spike shape).")
    parser.add_argument("--ramp-steps", type=int, default=0,
                        help="15-min steps of linear prodrome ramp before each onset (0=abrupt, default). Ramp rows labeled RAMP.")
    parser.add_argument("--ramp-shape", default="linear", choices=["linear", "exp", "sigmoid"],
                        help="prodrome profile: linear (default), exp (slow start, accelerating), "
                             "sigmoid (flat, sudden middle, plateau). Virtual robustness tests only.")
    parser.add_argument("--stress-scale", type=float, default=1.0,
                        help="magnitude of the injected stress at onset (1.0 default; 0.5 = milder).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--climate", default="default", choices=["default", "monsoon", "typhoon"],
                        help="default: Dutch potato weather as-is; monsoon: sustained humidity uplift (India); "
                             "typhoon: one saturated storm day mid-window (Japan). Synthetic either way.")
    parser.add_argument("--output", type=Path, default=Path("data/sim/pcse_bridge_readings.csv"))
    args = parser.parse_args()

    dsn = os.path.expanduser("~/.pcse/pcse.db")
    con = sqlite3.connect(dsn)

    sim = pd.read_sql(
        "select day,DVS,LAI,TWSO,SM from sim_results_timeseries "
        "where grid_no=? and crop_no=? and simulation_mode='wlp' order by day",
        con, params=(args.grid, args.crop),
    )
    weather = pd.read_sql(
        "select day,maximum_temperature,minimum_temperature,vapour_pressure,"
        "rainfall,calculated_radiation from grid_weather where grid_no=? order by day",
        con, params=(args.grid,),
    )
    con.close()

    window_days = pd.date_range(args.start, periods=args.days, freq="D").strftime("%Y-%m-%d").tolist()
    sim = sim[sim["day"].isin(window_days)].reset_index(drop=True)
    weather = weather[weather["day"].isin(window_days)].reset_index(drop=True)
    if len(sim) != args.days or len(weather) != args.days:
        raise SystemExit(f"Window {window_days} not fully in DB (got {len(sim)} sim / {len(weather)} wx rows).")

    merged = pd.merge(sim, weather, on="day", suffixes=("", "_wx"))
    rng = np.random.default_rng(args.seed)
    storm_day = window_days[len(window_days) // 2] if args.climate == "typhoon" else None

    event_day = window_days[args.event_day_offset]
    event_ts = f"{event_day}T{args.event_time}:00"
    print(f"Window: {window_days}, injected event at {event_ts}")
    # (day, step) -> (offset scale, is_onset); ramp predecessors -> partial scales.
    day_index = {d: i for i, d in enumerate(window_days)}
    events: dict[tuple[int, int], tuple[float, bool]] = {}

    def ramp_scale(n: int) -> float:
        """Scale n steps before onset (n=1..R): progress p in (0,1) through the prodrome."""
        p = 1.0 - n / (args.ramp_steps + 1)
        if args.ramp_shape == "exp":
            p = p ** 2
        elif args.ramp_shape == "sigmoid":
            p = 1.0 / (1.0 + np.exp(-10.0 * (p - 0.5)))
        return args.stress_scale * p

    def add_onset(day: str, hh: int, mm: int):
        if day not in day_index:
            raise SystemExit(f"Extra event {day}T{hh:02d}:{mm:02d} outside window {window_days}.")
        di = day_index[day]
        step = int(round((hh * 60 + mm) / 15))
        events[(di, step)] = (args.stress_scale, True)
        for n in range(1, args.ramp_steps + 1):
            if step - n >= 0:
                events.setdefault((di, step - n), (ramp_scale(n), False))

    eh, em = int(args.event_time[:2]), int(args.event_time[3:5])
    add_onset(event_day, eh, em)
    for spec in [s for s in args.extra_events.split(",") if s.strip()]:
        d, hm = spec.strip().split("T")
        add_onset(d, int(hm[:2]), int(hm[3:5]))
    print(f"Onsets: {len([o for _, o in events.values() if o])}, "
          f"ramp rows: {len([o for _, o in events.values() if not o])}")

    header = ["timestamp", "field_id", "zone_id", "crop_type", "growth_stage", "language",
              "air_temp_c", "relative_humidity_pct", "soil_moisture_vwc_pct",
              "soil_temperature_c", "soil_ph", "soil_ec_ms_cm", "co2_ppm",
              "par_umol_m2_s", "leaf_wetness_pct",
              "soil_moisture_depth_cm", "soil_temperature_depth_cm",
              "ec_measurement_type", "ph_measurement_type", "par_location",
              "leaf_wetness_position", "sensor_status", "calibration_date",
              "data_origin", "scenario", "expected_transition_state"]

    rows = []
    for di, day_row in enumerate(merged.itertuples()):
        day, dvs, sm_frac = day_row.day, float(day_row.DVS), float(day_row.SM)
        tmin, tmax = float(day_row.minimum_temperature), float(day_row.maximum_temperature)
        rad = float(day_row.calculated_radiation)
        rain = float(day_row.rainfall)
        if args.climate == "monsoon":
            rain = max(rain, 8.0)  # sustained monsoon wetness
        if storm_day is not None and day == storm_day:
            rain = 60.0  # typhoon landfall day
        rh_uplift = 6.0 if args.climate == "monsoon" else 0.0
        growth_stage = dvs_to_growth_stage(dvs)
        base_vwc = sm_frac * 100.0

        for step in range(96):  # 15-min
            hour = step * 0.25
            hh, mm = int(hour), int((hour % 1) * 60)
            ts = f"{day}T{hh:02d}:{mm:02d}:00"

            air = diurnal_temp(hour, tmin, tmax) + rng.normal(0, 0.2)
            par = par_model(hour, rad, rng)
            # RH inversely follows temp, boosted by rain
            rh = 78 - 1.6 * (air - tmin) + (8 if rain > 5 else 0) + rh_uplift + rng.normal(0, 1.0)
            rh = float(np.clip(rh, 25, 100))
            if storm_day is not None and day == storm_day:
                rh = max(rh, 85.0)  # saturated storm air
            soil_temp = air - 1.5 + rng.normal(0, 0.15)
            vwc = base_vwc + rng.normal(0, 0.15)
            leaf_wet = 85 + rng.normal(0, 3) if (rh > 88 or rain > 0.5 and (hour < 8)) else 5 + rng.normal(0, 1.5)
            leaf_wet = float(np.clip(leaf_wet, 0, 100))

            state = "NORMAL"
            scenario = "pcse_bridge_normal"
            scale, onset = events.get((di, step), (0.0, False))
            if scale > 0.0 or onset:
                # Injected heat/dry spike (scale 1.0) or linear prodrome ramp:
                # guarantees 3+ sensors exceed 20% dev threshold at full scale.
                air += 9.0 * scale
                rh = max(15.0, rh - 28.0 * scale)
                vwc = max(5.0, vwc * (1.0 - 0.35 * scale))
                soil_temp += 5.0 * scale
                state = "EVENT" if onset else "RAMP"
                scenario = "pcse_bridge_heat_dry_injected"

            rows.append({
                "timestamp": ts, "field_id": args.field, "zone_id": args.zone,
                "crop_type": args.crop_name, "growth_stage": growth_stage, "language": "en",
                "air_temp_c": round(float(air), 2),
                "relative_humidity_pct": round(float(rh), 1),
                "soil_moisture_vwc_pct": round(float(vwc), 2),
                "soil_temperature_c": round(float(soil_temp), 2),
                "soil_ph": round(float(6.5 + rng.normal(0, 0.03)), 2),
                "soil_ec_ms_cm": round(float(1.2 + rng.normal(0, 0.02)), 3),
                "co2_ppm": int(420 + rng.normal(0, 6)),
                "par_umol_m2_s": int(round(par)),
                "leaf_wetness_pct": round(float(leaf_wet), 1),
                "soil_moisture_depth_cm": 15, "soil_temperature_depth_cm": 15,
                "ec_measurement_type": "soil_bulk_ec", "ph_measurement_type": "soil_probe",
                "par_location": "canopy", "leaf_wetness_position": "mid_canopy",
                "sensor_status": "ok", "calibration_date": "2000-05-01",
                "data_origin": "pcse_bridge_v1", "scenario": scenario,
                "expected_transition_state": state,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output} (event at {event_ts}).")


if __name__ == "__main__":
    main()
