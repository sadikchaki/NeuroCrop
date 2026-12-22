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
LEARN = 6 * 96 + 1  # readings until the first usual low exists (3-day lag + 3 days of readings)


def feed(rule, values, start=START, zone="Z"):
    """values: list of soil readings (None = missing) every 15 min -> {index: event}."""
    return {i: e for i, v in enumerate(values) if (e := rule.update(zone, start + i * Q, v))}


def test_learns_then_alerts_once_and_rearms_after_watering():
    rule = SoilDryRule(0.8, 2, 15)
    assert feed(rule, [30.0] * LEARN) == {LEARN - 1: "learnt"}
    # below 0.8 x 30 = 24 for 2 readings -> one alert; 28 >= 27 (midpoint) re-arms; dry again -> alert
    ev = feed(rule, [27.0, 25.0, 23.0, 23.0, 23.0, 28.0, 25.0, 23.0, 23.0], START + LEARN * Q)
    assert ev == {3: "alert", 8: "alert"}


def test_missing_reading_or_gap_restarts_the_count():
    rule = SoilDryRule(0.8, 2, 15)
    feed(rule, [30.0] * LEARN)
    t = START + LEARN * Q
    assert feed(rule, [26.0, 23.0, None, 23.0], t) == {}
    assert rule.update("Z", t + 5 * Q, 23.0) is None  # 15-min gap before it: count restarts
    assert rule.update("Z", t + 6 * Q, 23.0) == "alert"


def test_usual_low_follows_slow_change_but_lags_a_drought():
    rule = SoilDryRule(0.8, 1, 15)
    feed(rule, [40.0] * (5 * 96) + [30.0] * (8 * 96))  # settles from 40 to 30, like newly planted slabs
    t = START + 13 * 96 * Q
    assert rule.level("Z", t) == 30.0
    # 2 days of drying to 24.5 (above 0.8 x 30): the level still reads the days before it
    feed(rule, [30 - 5.5 * i / 192 for i in range(192)], t)
    assert rule.level("Z", t + 192 * Q) == 30.0


def test_sudden_drop_is_a_probe_problem_not_dry_soil():
    rule = SoilDryRule(0.8, 1, 15)
    feed(rule, [30.0] * LEARN)
    t = START + LEARN * Q
    # probe pulled out: 30 -> 5 in one reading, then stays out for a day: one probe message, no dry alert
    assert feed(rule, [5.0] * 96, t) == {0: "probe"}
    assert rule.level("Z", t + 96 * Q) == 30.0  # probe readings are kept out of the usual low
    # pushed back in (jumps up), then the soil really dries slowly: a normal dry alert
    ev = feed(rule, [30.0] + [30 - 10 * i / 96 for i in range(96)], t + 96 * Q)
    assert list(ev.values()) == ["alert"]


def test_low_quantile_ignores_the_normal_swing_between_waterings():
    """A pot watered every morning that dries from 35 to 21 by the next morning is normal."""
    day = [35 - 14 * i / 95 for i in range(96)]
    for q, alerts in ((0.5, True), (0.1, False)):
        rule = SoilDryRule(0.8, 1, 15, quantile=q)
        ev = feed(rule, day * 14)
        assert ("alert" in ev.values()) is alerts, (q, ev)


snn = BASE / "runs/run_sensor_snn_resid/best_sensor_snn.pt"


@pytest.mark.skipif(not snn.exists(), reason="live sensor model not present")
def test_live_sends_soil_alerts_and_keeps_state(tmp_path):
    pytest.importorskip("snntorch")
    from neurocrop import load_config
    from neurocrop_live import Live

    cfg = load_config(BASE / "neurocrop_config.json")

    def line(zone, i, vwc):
        cal = cfg["live"]["soil_calibration"][zone]
        raw = round(cal["dry_raw"] + (vwc - cal["dry_vwc"]) * (cal["wet_raw"] - cal["dry_raw"]) / (cal["wet_vwc"] - cal["dry_vwc"]))
        return json.dumps({"zone": zone, "seq": i, "timestamp": (START + i * Q).isoformat(), "air_temp_c": 25.0,
                           "relative_humidity_pct": 60.0, "soil_raw": raw, "co2_ppm": 420})

    # ZONE_1: 8 normal days, then the pot is left unwatered (30 -> 15 over 3 days).
    # ZONE_2: 8 normal days, then its probe is pulled out of the soil (reads almost dry).
    z1 = [30.0] * (8 * 96) + [30 - 15 * i / 288 for i in range(288)]
    z2 = [30.0] * (8 * 96) + [6.0] * 288
    lines = [line(z, i, v) for i in range(len(z1)) for z, v in (("ZONE_1", z1[i]), ("ZONE_2", z2[i]))]
    live = Live(cfg, tmp_path, "hi", 15, "replay:synthetic_soil_rule")
    for ln in lines[:2 * 9 * 96]:
        live.handle_line(ln, datetime.now())
    live.close()
    # restart mid-drought: the learnt state comes back from soil_rule_state.json
    live = Live(cfg, tmp_path, "hi", 15, "replay:synthetic_soil_rule")
    assert live.soil_rule.state["ZONE_1"]["learnt"]
    for ln in lines[2 * 9 * 96:]:
        live.handle_line(ln, datetime.now())
    live.close()

    alerts = [json.loads(l) for l in open(tmp_path / "alerts_log.jsonl", encoding="utf-8")]
    assert sum("soil-dryness alerts on" in a["text"] for a in alerts if a["kind"] == "system") == 2
    tpl = cfg["advisory_templates"]["hi"]
    dry = [a for a in alerts if a["kind"] == "soil_dry"]
    assert [a["zone_id"] for a in dry] == ["ZONE_1"] and dry[0]["text"] == tpl["soil_dry"].format(zone_id="ZONE_1")
    when = datetime.fromisoformat(dry[0]["time"])
    assert START + timedelta(days=8) < when < START + timedelta(days=11), when  # while drying, before the driest point
    probe = [a for a in alerts if a["kind"] == "soil_probe"]
    assert [a["zone_id"] for a in probe] == ["ZONE_2"] and probe[0]["text"] == tpl["soil_probe"].format(zone_id="ZONE_2")
