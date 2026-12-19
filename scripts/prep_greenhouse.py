"""Real greenhouse sensor data -> NeuroCrop 15-min CSV schema.

Source: Autonomous Greenhouse Challenge, 2nd edition (2019), Wageningen
University & Research, CC0, DOI 10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7.
Cherry tomato in 6 glasshouse compartments (Bleiswijk, NL), 2019-12-16 to
2020-05-30, logged every 5 min. Download + checksum: data/DATASETS.md (D8).

Mapping (all MEASURED; nothing is filled in):
  Tair     -> air_temp_c
  Rhair    -> relative_humidity_pct
  CO2air   -> co2_ppm
  WC_slab1 -> soil_moisture_vwc_pct  (rock-wool slab water content, one probe:
                                       a substrate, not soil; level ~2x field soil)
Each 15-min row is the mean of the valid 5-min samples in it. A row with any
sensor missing for the whole 15 min gets empty values and sensor_status=missing
(load_series skips it; windows never span it).

Run: python scripts/prep_greenhouse.py  (expects data/greenhouse/agc2/<team>/*.csv)
"""
from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SRC = {"air_temp_c": ("GreenhouseClimate", "Tair"), "relative_humidity_pct": ("GreenhouseClimate", "Rhair"),
       "soil_moisture_vwc_pct": ("GrodanSens", "WC_slab1"), "co2_ppm": ("GreenhouseClimate", "CO2air")}
EXCEL_EPOCH = datetime(1899, 12, 30)
HEADER = ["timestamp", "field_id", "zone_id", "crop_type", "growth_stage", "language", "air_temp_c",
          "relative_humidity_pct", "soil_moisture_vwc_pct", "co2_ppm", "sensor_status", "data_origin",
          "expected_transition_state"]


def _num(v: str):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def read_team(team_dir: Path) -> dict[datetime, dict[str, float | None]]:
    """5-min samples keyed by time; None = not measured."""
    out: dict[datetime, dict] = {}
    for fname in {f for f, _ in SRC.values()}:
        with open(team_dir / f"{fname}.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row = {k.strip(): v.strip() for k, v in row.items()}
                t = EXCEL_EPOCH + timedelta(days=float(row["%time"]))
                t = t.replace(second=0, microsecond=0) + timedelta(minutes=round(t.second / 60))
                rec = out.setdefault(t, {})
                for key, (src, col) in SRC.items():
                    if src == fname:
                        rec[key] = _num(row[col])
    return out


def bucket(samples: dict[datetime, dict], minutes: int = 15) -> list[dict]:
    groups: dict[datetime, list[dict]] = {}
    for t, rec in samples.items():
        groups.setdefault(t - timedelta(minutes=t.minute % minutes), []).append(rec)
    rows = []
    for start in sorted(groups):
        vals = {}
        for key in SRC:
            xs = [r[key] for r in groups[start] if r.get(key) is not None]
            vals[key] = round(sum(xs) / len(xs), 2) if xs else None
        rows.append({"timestamp": start.isoformat(timespec="seconds"), **vals,
                     "sensor_status": "ok" if all(v is not None for v in vals.values()) else "missing"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=BASE / "data/greenhouse/agc2")
    ap.add_argument("--out", type=Path, default=BASE / "data/greenhouse/agc2_15min")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for team_dir in sorted(p for p in a.src.iterdir() if (p / "GrodanSens.csv").exists()):
        rows = bucket(read_team(team_dir))
        with open(a.out / f"{team_dir.name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, HEADER)
            w.writeheader()
            for r in rows:
                w.writerow({**{k: ("" if r[k] is None else r[k]) for k in r}, "field_id": "AGC2_BLEISWIJK",
                            "zone_id": team_dir.name, "crop_type": "Tomato", "growth_stage": "fruiting",
                            "language": "en", "data_origin": "agc2_real", "expected_transition_state": "NORMAL"})
        ok = sum(r["sensor_status"] == "ok" for r in rows)
        print(f"{team_dir.name}: {len(rows)} rows, {ok} complete ({ok / len(rows):.1%})")


if __name__ == "__main__":
    main()
