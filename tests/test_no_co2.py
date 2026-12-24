"""Running before the CO2 sensor is installed (--no-co2): CO2 stays empty, never filled in, and is
not a fault; the other sensors and the early warning keep working. Synthetic node lines (test data)."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from neurocrop import load_config, make_observation  # noqa: E402

ROW = {"timestamp": "2027-01-01T00:00:00", "field_id": "FARM_1", "zone_id": "ZONE_1", "crop_type": "Tomato",
       "growth_stage": "vegetative", "language": "en", "air_temp_c": 25.0, "relative_humidity_pct": 60.0,
       "soil_moisture_vwc_pct": 30.0, "co2_ppm": "", "sensor_status": "ok"}


def test_empty_co2_is_invalid_unless_marked_not_installed():
    cfg = load_config(BASE / "neurocrop_config.json")
    assert not make_observation(ROW, cfg)["valid"]
    o = make_observation(ROW, {**cfg, "not_installed": ["co2_ppm"]})
    assert o["valid"] and np.isnan(o["sensor_vector"][3]) and o["sensor_vector"][0] == 25.0
    # other sensors are still required
    assert not make_observation({**ROW, "air_temp_c": ""}, {**cfg, "not_installed": ["co2_ppm"]})["valid"]


@pytest.mark.skipif(not (BASE / "runs/run_sensor_snn_resid/best_sensor_snn.pt").exists(), reason="no live model")
def test_live_without_co2_keeps_rows_valid_and_empty(tmp_path):
    pytest.importorskip("snntorch")
    from neurocrop_live import Live

    cfg = {**load_config(BASE / "neurocrop_config.json"), "not_installed": ["co2_ppm"]}
    cal = cfg["live"]["soil_calibration"]["ZONE_1"]
    raw = round(cal["dry_raw"] + (30 - cal["dry_vwc"]) * (cal["wet_raw"] - cal["dry_raw"]) / (cal["wet_vwc"] - cal["dry_vwc"]))
    live = Live(cfg, tmp_path, "en", 15, "replay:synthetic_no_co2")
    start = datetime(2027, 1, 1)
    for i in range(2 * 24 * 60):  # 2 days, one line a minute, as the firmware sends without the sensor
        t = start + timedelta(minutes=i)
        live.handle_line(json.dumps({"zone": "ZONE_1", "seq": i, "timestamp": t.isoformat(),
                                     "air_temp_c": round(25 + 3 * np.sin(i / 229), 1), "relative_humidity_pct": 60.0,
                                     "soil_raw": raw, "co2_ppm": None, "err": ["co2"]}), t)
    live.close()

    rows = (tmp_path / "readings.csv").read_text(encoding="utf-8").splitlines()
    head = rows[0].split(",")
    body = [r.split(",") for r in rows[1:]]
    assert len(body) == 2 * 96
    assert all(r[head.index("co2_ppm")] == "" and r[head.index("sensor_status")] == "ok" for r in body)
    assert live.pipeline.stats["ZONE_1"]["n_invalid"] == 0
    assert len(live.history["ZONE_1"]) > 0  # the early-warning model receives the rows
    alerts = [json.loads(l) for l in open(tmp_path / "alerts_log.jsonl", encoding="utf-8")]
    assert not any("sensor problem" in a["text"] for a in alerts)
    for name in ("processed_observations.jsonl",):
        p = tmp_path / name
        if p.exists() or pytest.fail(f"{name} missing"):  # strict JSON: an empty reading is null, never NaN
            assert all(json.loads(l, parse_constant=lambda c: pytest.fail(f"{c} in {name}")) for l in p.open())
