"""Detector guards + mask OR (sensor order: air, RH, soil moisture, CO2).

Run: python -m pytest tests/test_detector_1_3a.py -v
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neurocrop as nc

CONFIG_PATH = Path(__file__).resolve().parents[1] / "neurocrop_config.json"


def load():
    return nc.load_config(CONFIG_PATH)


def test_config_has_four_proposal_sensors():
    keys = nc.sensor_keys(load())
    assert keys == ["air_temp_c", "relative_humidity_pct", "soil_moisture_vwc_pct", "co2_ppm"]


def test_zero_prev_large_jump_is_flagged():
    """0 -> 40 soil moisture must NOT be NORMAL (percentage undefined at 0)."""
    config = load()
    prev = np.array([25.0, 65, 0.0, 420])
    cur = np.array([25.0, 65, 40.0, 420])
    state, pct, mask = nc.detect_event(prev, cur, config)
    assert bool(mask[2]) is True, f"0->40 missed: state={state} pct={pct[2]}"
    assert state in ("WATCH", "EVENT")


def test_tiny_absolute_noise_not_flagged():
    """RH 5 -> 3 is 40% but only 2.0 absolute (guard 2.0). Must stay NORMAL."""
    config = load()
    state, pct, _ = nc.detect_event(np.array([17.0, 5.0, 19, 420]), np.array([17.1, 3.0, 19, 420]), config)
    assert state == "NORMAL", f"noise flagged: state={state} pct={pct.tolist()}"


def test_overlap_merges_significant_mask():
    """Second EVENT while active must OR masks, not keep original only."""
    config = load()
    prev = np.array([25.0, 65, 35, 420])
    cur = np.array([34.0, 40, 24, 430])
    _, _, mask1 = nc.detect_event(prev, cur, config)
    obs = {
        "field_id": "F", "zone_id": "Z", "crop_type": "T",
        "timestamp": prev, "sensor_vector": cur, "valid": True,
        "validation_errors": [], "metadata": {"growth_stage": "g", "language": "en"},
    }
    event = nc.start_event(1, obs, [], cur - prev, np.zeros(4), mask1, config)
    mask2 = np.array([False, False, False, True])  # later CO2 jump
    nc.record_active_event(event, dict(obs), "EVENT", config, mask2)
    merged = event["significant_mask"]
    for i in range(4):
        if mask1[i] or mask2[i]:
            assert bool(merged[i]) is True, f"mask bit {i} lost on overlap"
