"""Live early warning with the same-time-yesterday SNN + 7-day site baseline (scripts/ew_adapt.py).

Synthetic replay (labelled test data, not measurements): 10 days, 2 zones, smooth daily
cycles; ZONE_2 gets the simulator's heat/dry stress pattern (8-step build-up) on day 10
with onset 14:00; ZONE_1 is the control. One DHT failure leaves a gap that must stay empty.
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
RUN = "runs/run_sensor_snn_resid"
pytest.importorskip("snntorch")
if not (BASE / RUN / "best_sensor_snn.pt").exists():
    pytest.skip(f"{RUN} not trained", allow_module_level=True)

from neurocrop import load_config  # noqa: E402
from neurocrop_live import Live  # noqa: E402

START = datetime(2027, 1, 1)
ONSET = START + timedelta(days=9, hours=14)


def lines(cfg):
    rng = np.random.default_rng(0)
    out = []
    for zone, phase in (("ZONE_1", 0.0), ("ZONE_2", 0.4)):
        cal = cfg["live"]["soil_calibration"][zone]
        for i in range(10 * 96):
            t = START + timedelta(minutes=15 * i)
            h = t.hour + t.minute / 60
            day = np.sin((h - 9 + phase) / 24 * 2 * np.pi)
            air, rh = 24 + 5 * day + rng.normal(0, 0.15), 65 - 12 * day + rng.normal(0, 0.6)
            vwc = 30 - 0.1 * (i % 96) / 4 + rng.normal(0, 0.05)  # dries during the day, watered at midnight
            co2 = 430 - 25 * day + rng.normal(0, 3)
            if zone == "ZONE_2" and 0 <= (ONSET - t) / timedelta(minutes=15) <= 8:
                s = 1.0 - ((ONSET - t) / timedelta(minutes=15)) / 9
                air, rh, vwc = air + 9 * s, max(15, rh - 28 * s), vwc * (1 - 0.35 * s)
            raw = round(cal["dry_raw"] + (vwc - cal["dry_vwc"]) * (cal["wet_raw"] - cal["dry_raw"]) / (cal["wet_vwc"] - cal["dry_vwc"]))
            dht_fail = zone == "ZONE_1" and t.day == 4 and t.hour == 10
            out.append((t, json.dumps({"zone": zone, "seq": i, "timestamp": t.isoformat(),
                                       "air_temp_c": None if dht_fail else round(air, 1),
                                       "relative_humidity_pct": None if dht_fail else round(rh, 1),
                                       "soil_raw": raw, "co2_ppm": round(co2), "err": ["dht"] if dht_fail else []})))
    return [l for _, l in sorted(out, key=lambda x: x[0])]


def run(tmp_path, cfg, ls):
    live = Live(cfg, tmp_path, "en", 15, "replay:synthetic_site_baseline", sensor_run=RUN)
    for l in ls:
        live.handle_line(l, datetime.now())
    live.close()
    return live


def test_site_baseline_then_warning_before_onset(tmp_path):
    cfg = load_config(BASE / "neurocrop_config.json")
    ls = lines(cfg)
    run(tmp_path, cfg, ls)
    alerts = [json.loads(l) for l in open(tmp_path / "alerts_log.jsonl", encoding="utf-8")]
    sys_text = [a["text"] for a in alerts if a["kind"] == "system"]
    assert sum("learning this zone's normal pattern" in s for s in sys_text) == 2
    assert sum("site baseline learnt" in s for s in sys_text) == 2
    site = json.loads((tmp_path / "site_baseline.json").read_text(encoding="utf-8"))
    assert set(site) == {"ZONE_1", "ZONE_2"} and all("th" in v and "p_min" in v for v in site.values())
    learnt = min(datetime.fromisoformat(v["learnt_at"]) for v in site.values())
    early = [a for a in alerts if a["kind"] == "early"]
    assert all(datetime.fromisoformat(a["time"]) >= learnt for a in early), "no warnings during the baseline"
    assert not any(a["zone_id"] == "ZONE_1" for a in early), "control zone must stay quiet"
    z2 = [a for a in early if a["zone_id"] == "ZONE_2"]
    assert z2 and ONSET - timedelta(hours=2) <= datetime.fromisoformat(z2[0]["time"]) < ONSET, z2
    assert z2[0]["reason"].get("air_temp_c") == "up", z2[0]["reason"]

    # the DHT gap stays empty, and a restart keeps the learnt baseline
    rows = (tmp_path / "readings.csv").read_text(encoding="utf-8")
    assert "fault:dht" in rows
    n_sys = len(sys_text)
    run(tmp_path, cfg, ls[-8:])
    after = [json.loads(l) for l in open(tmp_path / "alerts_log.jsonl", encoding="utf-8")]
    assert sum(1 for a in after if a["kind"] == "system") == n_sys, "restart must not relearn the baseline"
