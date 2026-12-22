"""Soil-dryness threshold rule (scripts/soil_rule.py) and its use in the live system.

Synthetic readings (test data, not measurements).
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from scripts.soil_rule import SoilDryRule  # noqa: E402

START = datetime(2027, 1, 1)
Q = timedelta(minutes=15)


def feed(rule, values, start=START, zone="Z"):
    """values: list of soil readings (None = missing) every 15 min -> {index: event}."""
    return {i: e for i, v in enumerate(values) if (e := rule.update(zone, start + i * Q, v))}


def test_learns_then_alerts_once_and_rearms_after_watering():
    rule = SoilDryRule(0.8, 2, 15)
    normal = [30.0] * (6 * 96 + 1)
    ev = feed(rule, normal)
    assert ev == {6 * 96: "learnt"}  # 3-day lag + 3 days of readings
    n = len(normal)
    ev = feed(rule, [23.0] * 8 + [28.0] * 4 + [23.0] * 4, START + n * Q)
    # below 0.8 x 30 = 24 for 2 readings -> one alert; 28 >= 27 (midpoint) re-arms; dry again -> alert
    assert ev == {1: "alert", 13: "alert"}


def test_missing_reading_or_gap_restarts_the_count():
    rule = SoilDryRule(0.8, 2, 15)
    feed(rule, [30.0] * (6 * 96 + 1))
    t = START + (6 * 96 + 1) * Q
    assert feed(rule, [23.0, None, 23.0], t) == {}
    assert rule.update("Z", t + 4 * Q, 23.0) is None  # 15-min gap before it: count restarts
    assert rule.update("Z", t + 5 * Q, 23.0) == "alert"


def test_normal_level_follows_slow_change_but_lags_a_drought():
    rule = SoilDryRule(0.8, 1, 15)
    feed(rule, [40.0] * (5 * 96) + [30.0] * (8 * 96))  # settles from 40 to 30, like newly planted slabs
    t = START + 13 * 96 * Q
    assert rule.level("Z", t) == 30.0
    # 2 days of drying to 24.5 (above 0.8 x 30): the level still reads the days before it
    feed(rule, [30 - 5.5 * i / 192 for i in range(192)], t)
    assert rule.level("Z", t + 192 * Q) == 30.0


snn = BASE / "runs/run_sensor_snn_resid/best_sensor_snn.pt"


@pytest.mark.skipif(not snn.exists(), reason="live sensor model not present")
def test_live_sends_localized_soil_alert_and_keeps_state(tmp_path):
    pytest.importorskip("snntorch")
    from neurocrop import load_config
    from neurocrop_live import Live

    cfg = load_config(BASE / "neurocrop_config.json")
    cal = cfg["live"]["soil_calibration"]["ZONE_1"]

    def line(i, vwc):
        raw = round(cal["dry_raw"] + (vwc - cal["dry_vwc"]) * (cal["wet_raw"] - cal["dry_raw"]) / (cal["wet_vwc"] - cal["dry_vwc"]))
        return json.dumps({"zone": "ZONE_1", "seq": i, "timestamp": (START + i * Q).isoformat(), "air_temp_c": 25.0,
                           "relative_humidity_pct": 60.0, "soil_raw": raw, "co2_ppm": 420})

    # 8 normal days, then soil dries from 30 to 15 over 3 days (a pot left unwatered)
    vwc = [30.0] * (8 * 96) + [30 - 15 * i / 288 for i in range(288)]
    live = Live(cfg, tmp_path, "hi", 15, "replay:synthetic_soil_rule")
    for i, v in enumerate(vwc[:9 * 96]):
        live.handle_line(line(i, v), datetime.now())
    live.close()
    # restart mid-drought: the learnt state comes back from soil_rule_state.json
    live = Live(cfg, tmp_path, "hi", 15, "replay:synthetic_soil_rule")
    assert live.soil_rule.state["ZONE_1"]["learnt"]
    for i, v in enumerate(vwc[9 * 96:], 9 * 96):
        live.handle_line(line(i, v), datetime.now())
    live.close()

    alerts = [json.loads(l) for l in open(tmp_path / "alerts_log.jsonl", encoding="utf-8")]
    assert sum("soil-dryness alerts on" in a["text"] for a in alerts if a["kind"] == "system") == 1
    dry = [a for a in alerts if a["kind"] == "soil_dry"]
    assert len(dry) == 1 and dry[0]["text"] == cfg["advisory_templates"]["hi"]["soil_dry"].format(zone_id="ZONE_1")
    when = datetime.fromisoformat(dry[0]["time"])
    assert START + timedelta(days=8) < when < START + timedelta(days=11), when  # while drying, before the driest point
