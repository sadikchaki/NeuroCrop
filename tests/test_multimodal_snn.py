"""Obj-3 multimodal SNN pieces (fast, no cached features needed)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multimodal_snn import N_POP, PROFILES, FusionSNN, population_code, sample_sensors  # noqa: E402
from tomato_labels import PV_TOMATO_10  # noqa: E402


def test_population_code_shape_and_locality():
    rng = np.random.default_rng(0)
    s = population_code(np.array([[0.0, 100.0, 50.0, 420.0]]), rng, steps=400)
    assert s.shape == (1, 400, 4 * N_POP)
    rate = s[0].mean(0).reshape(4, N_POP)
    assert rate[0].argmax() == 0 and rate[1].argmax() == N_POP - 1  # low temp -> first neuron, RH 100 -> last


def test_sampled_sensors_follow_profiles_when_informative():
    rng = np.random.default_rng(1)
    mites = PV_TOMATO_10.index("Tomato___Spider_mites Two-spotted_spider_mite")
    v = sample_sensors(np.full(500, mites), rng, p_inf=1.0)
    lo, hi = PROFILES[PV_TOMATO_10[mites]]["rh"]
    assert (v[:, 1] >= lo).all() and (v[:, 1] <= hi).all()


def test_fusion_forward_modes():
    img, sen = torch.rand(3, 15, 256).round(), torch.rand(3, 15, 32).round()
    for mode in ("fusion", "image", "sensor"):
        assert FusionSNN(mode=mode)(img, sen).shape == (3, 10)
