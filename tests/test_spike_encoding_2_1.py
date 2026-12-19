"""Obj-2 spike-encoding POC tests: heterogeneous ag data -> unified spikes.

Covers: 4-sensor rate coding + delta (temporal-contrast) coding (config-range normalized), image pixel-rate
coding, unified [T, 4+256] tensor + sparsity stats, determinism, and grounding
on REAL files (sample sensor row + one PlantVillage tomato image on disk).

Run: ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_spike_encoding_2_1"
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.spike_encode import (BOUNDS, SENSOR_KEYS, delta_encode, encode_image,
                                  encode_sensors, encode_unified)

STEPS = 25


def _mid_vector():
    # mid-range of each config bound -> p ~ 0.5 per channel
    return [(lo + hi) / 2 for lo, hi in BOUNDS]


def test_sensor_zeros_silent_maxes_saturated():
    z = encode_sensors([lo for lo, _ in BOUNDS], steps=STEPS, seed=0)
    assert z.shape == (STEPS, 4) and z.sum() == 0
    m = encode_sensors([hi for _, hi in BOUNDS], steps=STEPS, seed=0)
    assert m.shape == (STEPS, 4) and m.sum() == STEPS * 4


def test_sensor_deterministic_bounded_and_mid_rate_sane():
    a = encode_sensors(_mid_vector(), steps=200, seed=7)
    b = encode_sensors(_mid_vector(), steps=200, seed=7)
    assert np.array_equal(a, b), "same seed must give identical spikes"
    assert set(np.unique(a)).issubset({0, 1})
    rate = a.mean()
    assert 0.0 < rate < 1.0, rate


def test_image_shape_determinism_and_black_silent():
    rng = np.random.RandomState(0)
    img = (rng.rand(64, 64, 3) * 255).astype(np.uint8)
    a = encode_image(img, steps=STEPS, seed=3)
    assert a.shape == (STEPS, 256)
    assert np.array_equal(a, encode_image(img, steps=STEPS, seed=3))
    black = encode_image(np.zeros((32, 32, 3), dtype=np.uint8), steps=STEPS, seed=3)
    assert black.sum() == 0


def test_unified_concat_shape_and_stats():
    rng = np.random.RandomState(1)
    img = (rng.rand(48, 48, 3) * 255).astype(np.uint8)
    spikes, stats = encode_unified(_mid_vector(), img, steps=STEPS, seed=5)
    assert spikes.shape == (STEPS, 4 + 256)
    for k in ("mean_rate", "sparsity", "sensor_rate", "image_rate"):
        assert k in stats, k
    assert 0.0 <= stats["sparsity"] <= 1.0
    assert abs(stats["sparsity"] - (1.0 - stats["mean_rate"])) < 1e-9


def test_real_sample_sensor_row_encodes():
    import csv
    with open("data/sim/sample_sensor_readings.csv", newline="", encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    vec = [float(row[k]) for k in SENSOR_KEYS]
    s = encode_sensors(vec, steps=STEPS, seed=42)
    assert s.shape == (STEPS, 4)


@pytest.mark.needs_data("data/plantvillage")
def test_real_plantvillage_tomato_image_encodes():
    from PIL import Image
    paths = sorted(Path("data/plantvillage/images/raw/color").glob("Tomato___healthy/*.JPG"))
    assert paths, "no PlantVillage tomato images on disk"
    img = np.asarray(Image.open(paths[0]).convert("RGB"))
    s = encode_image(img, steps=STEPS, seed=42)
    assert s.shape == (STEPS, 256) and s.sum() > 0


def test_delta_encode_on_off_and_thresholds():
    w = np.array([[25.0, 60.0, 20.0, 420.0],
                  [25.4, 60.0, 20.0, 420.0],   # below air threshold 0.5: silent
                  [26.0, 57.0, 20.0, 450.0],   # air +0.6 ON, RH -3 OFF, CO2 +30 ON
                  [26.0, 57.0, 19.0, 450.0]])  # soil -1.0 OFF
    s = delta_encode(w)
    assert s.shape == (3, 8)  # W-1 steps x (4 ON + 4 OFF)
    assert s[0].sum() == 0
    assert s[1].tolist() == [1, 0, 0, 1, 0, 1, 0, 0]
    assert s[2].tolist() == [0, 0, 0, 0, 0, 0, 1, 0]


def test_delta_encode_batched_and_steady_silent():
    w = np.tile(np.array([25.0, 60.0, 20.0, 420.0]), (5, 8, 1))
    s = delta_encode(w)
    assert s.shape == (5, 7, 8) and s.sum() == 0


def test_sod_encode_sees_slow_drift_that_delta_misses():
    from scripts.spike_encode import sod_encode
    # air rises 0.2/step: below the 0.5 per-step delta threshold, but the
    # accumulated drift crosses it every ~3 steps
    w = np.array([[25.0 + 0.2 * i, 60.0, 20.0, 420.0] for i in range(8)])
    assert delta_encode(w).sum() == 0
    s = sod_encode(w)
    assert s.shape == (7, 8) and s[:, 0].sum() == 2 and s[:, 1:].sum() == 0
    assert sod_encode(np.tile(w[0], (8, 1))).sum() == 0
