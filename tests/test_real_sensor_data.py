import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "scripts"))
from prep_greenhouse import bucket  # noqa: E402
from spike_encode import DELTA_THRESHOLDS, fit_site_thresholds  # noqa: E402


def test_bucket_averages_only_measured_values_and_never_fills():
    t0 = datetime(2020, 1, 1)
    full = {"air_temp_c": 20.0, "relative_humidity_pct": 60.0, "soil_moisture_vwc_pct": 70.0, "co2_ppm": 500.0}
    samples = {t0: full, t0 + timedelta(minutes=5): {**full, "air_temp_c": None, "co2_ppm": 600.0},
               t0 + timedelta(minutes=15): {**full, "soil_moisture_vwc_pct": None}}
    rows = bucket(samples)
    assert rows[0]["air_temp_c"] == 20.0 and rows[0]["co2_ppm"] == 550.0 and rows[0]["sensor_status"] == "ok"
    assert rows[1]["soil_moisture_vwc_pct"] is None and rows[1]["sensor_status"] == "missing"


def test_site_thresholds_rise_only_for_noisier_sensors():
    rng = np.random.default_rng(0)
    quiet = np.cumsum(rng.normal(0, 0.01, (500, 4)), 0)
    assert np.allclose(fit_site_thresholds(quiet, np.full(4, 0.5)), DELTA_THRESHOLDS)
    noisy = quiet.copy()
    noisy[:, 3] += rng.normal(0, 40, 500)  # CO2 jumps tens of ppm each step
    th = fit_site_thresholds(noisy, np.full(4, 0.5))
    assert th[3] > DELTA_THRESHOLDS[3] and np.allclose(th[:3], DELTA_THRESHOLDS[:3])
