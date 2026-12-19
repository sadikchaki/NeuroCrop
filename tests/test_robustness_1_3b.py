"""Milestone 1.3b RED tests: robustness (§18) + Telugu advisory (Obj-6).

Run: ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_robustness_1_3b"
Covers: missing values, noise, drift, failure/out-of-range, bad status,
        invalid excluded from pipeline context, Telugu template present.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neurocrop as nc

CONFIG_PATH = Path(__file__).resolve().parents[1] / "neurocrop_config.json"


def load():
    return nc.load_config(CONFIG_PATH)


def base_row(**over):
    row = {
        "field_id": "F", "zone_id": "Z", "crop_type": "Tomato",
        "growth_stage": "vegetative", "language": "te",
        "timestamp": "2026-09-06T06:00:00",
        "air_temp_c": "25.0", "relative_humidity_pct": "65.0",
        "soil_moisture_vwc_pct": "35.0", "co2_ppm": "420",
        "sensor_status": "ok", "calibration_date": "2026-09-01",
        "data_origin": "test", "scenario": "t", "expected_transition_state": "NORMAL",
    }
    row.update(over)
    return row


def test_missing_value_is_invalid():
    config = load()
    o = nc.make_observation(base_row(air_temp_c=""), config)
    assert o["valid"] is False, "empty value must be invalid"
    assert any("Missing air_temp_c" in e for e in o["validation_errors"])


def test_sensor_noise_stays_normal():
    """15-min jitter (0.2C, 0.8RH, 0.1VWC, 4ppm) must stay NORMAL with guards."""
    config = load()
    prev = np.array([25.0, 65, 35, 420])
    cur = np.array([25.2, 64.2, 34.9, 424])
    state, _, _ = nc.detect_event(prev, cur, config)
    assert state == "NORMAL", f"noise flagged: {state}"


def test_slow_drift_stays_normal():
    """Slow drift 0.1C/step must not EVENT; only real jumps should."""
    config = load()
    prev = np.array([25.0, 65, 35, 420])
    cur = np.array([25.1, 64.9, 34.95, 421])
    state, _, _ = nc.detect_event(prev, cur, config)
    assert state == "NORMAL", f"drift flagged: {state}"


def test_out_of_range_failure_is_invalid():
    config = load()
    o = nc.make_observation(base_row(air_temp_c="999"), config)
    assert o["valid"] is False
    assert any("outside physical range" in e for e in o["validation_errors"])


def test_bad_sensor_status_is_invalid():
    config = load()
    o = nc.make_observation(base_row(sensor_status="fault"), config)
    assert o["valid"] is False
    assert any("Sensor status" in e for e in o["validation_errors"])


def test_invalid_excluded_from_pipeline_context():
    """Invalid middle row must not enter buffer/event windows; no false EVENT."""
    import tempfile
    config = load()
    rows = [
        base_row(timestamp="2026-09-06T06:00:00", expected_transition_state="FIRST"),
        base_row(timestamp="2026-09-06T06:15:00"),
        base_row(timestamp="2026-09-06T06:30:00", air_temp_c="999", expected_transition_state="EVENT"),
        base_row(timestamp="2026-09-06T06:45:00"),
    ]
    obs = [nc.make_observation(r, config) for r in rows]
    assert [o["valid"] for o in obs] == [True, True, False, True]
    td = Path(tempfile.mkdtemp())
    nc.run_pipeline(obs, config, td)
    import json
    arch = json.loads((td / "event_archive.json").read_text(encoding="utf-8"))
    assert len(arch) == 0, f"invalid spike created event: {len(arch)}"


def test_telugu_template_present_and_renders():
    """Obj-6: te template must exist and build_advisory must use it."""
    config = load()
    assert "te" in config["advisory_templates"], "missing Telugu template"
    assert "{zone_id}" in config["advisory_templates"]["te"]["event_review"]
    assert "{sensors}" in config["advisory_templates"]["te"]["event_review"]
    fake = {
        "event_id": 1, "zone_id": "ZONE_1", "language": "te",
        "event_timestamp": "2026-09-06T06:00:00",
        "significant_mask": np.array([True, False, False, False]),
    }
    adv = nc.build_advisory(fake, config)
    assert adv["language"] == "te", f"got {adv['language']}"
    assert "ZONE_1" in adv["message"] and adv["sensors"] == ["air_temp_c"]
