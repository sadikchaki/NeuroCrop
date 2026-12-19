"""Obj-2: multimodal spike encoding — heterogeneous ag data to spikes.

Sensors, delta (temporal-contrast) coding: a window of readings
[W, n_sensors] becomes ON/OFF spikes [W-1, 2*n_sensors]; channel i fires ON
when sensor i rose by more than its threshold since the previous reading,
OFF when it fell. Thresholds are the detector's absolute guards in
`neurocrop_config.json` (physical units), so sensor noise stays silent.
This is the input the sensor SNN is trained on and runs on live.

Sensors, rate coding: one reading -> Bernoulli spikes [T, n_sensors] with
probability = config-range-normalised value.
Images: grayscale, resize to img_size^2, same rate coding.
`encode_unified` concatenates sensor + image rate codes -> [T, n + img_size**2]
plus sparsity stats. The image SNN itself is directly encoded (its first
conv+LIF layer turns pixels into spikes), so this unified tensor is a
representation/energy-proxy tool, not the image model's input.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
_CFG = json.loads((BASE / "neurocrop_config.json").read_text(encoding="utf-8"))
SENSOR_KEYS = [s["key"] for s in _CFG["sensors"]]
BOUNDS = [(s["minimum"], s["maximum"]) for s in _CFG["sensors"]]
DELTA_THRESHOLDS = np.array(_CFG["event_detection"]["absolute_change_thresholds"], dtype=float)


def delta_encode(windows: np.ndarray, thresholds: np.ndarray = DELTA_THRESHOLDS) -> np.ndarray:
    """[..., W, n] raw readings -> [..., W-1, 2n] float32 ON/OFF spikes."""
    d = np.diff(np.asarray(windows, dtype=float), axis=-2)
    return np.concatenate([d > thresholds, d < -thresholds], axis=-1).astype(np.float32)


def sod_encode(windows: np.ndarray, thresholds: np.ndarray = DELTA_THRESHOLDS) -> np.ndarray:
    """Send-on-delta (level-crossing) coding: a sensor spikes ON/OFF when it has
    moved >= threshold away from its value at its own last spike (the first row
    of the window to start with), and the reference then moves to the current value.
    Unlike delta_encode, slow drift accumulates into spikes.
    [..., W, n] -> [..., W-1, 2n] float32."""
    w = np.asarray(windows, dtype=float)
    ref = w[..., 0, :].copy()
    out = []
    for t in range(1, w.shape[-2]):
        d = w[..., t, :] - ref
        on, off = d >= thresholds, d <= -thresholds
        ref = np.where(on | off, w[..., t, :], ref)
        out.append(np.concatenate([on, off], axis=-1))
    return np.stack(out, axis=-2).astype(np.float32)


def fit_site_thresholds(baseline: np.ndarray, target_rate: np.ndarray,
                        thresholds: np.ndarray = DELTA_THRESHOLDS, window: int = 8) -> np.ndarray:
    """Site baseline: scale each sensor's send-on-delta threshold (never below the
    trained value) until its spike rate on a baseline period of this site's own
    MEASURED readings [T, n] is at most target_rate (spikes per window per sensor,
    the training data's NORMAL rate). Assumes the baseline period is stress-free."""
    W = np.stack([baseline[i:i + window] for i in range(len(baseline) - window + 1)])
    n, out = len(thresholds), np.array(thresholds, dtype=float)
    for s in range(n):
        for f in np.arange(1.0, 20.01, 0.25):
            th = out.copy()
            th[s] = thresholds[s] * f
            spk = sod_encode(W, th)
            if (spk[..., s] + spk[..., n + s]).sum(-1).mean() <= target_rate[s]:
                break
        out[s] = thresholds[s] * f
    return out


def _rate_code(probs: np.ndarray, steps: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return (rng.rand(steps, probs.shape[0]) < probs).astype(np.int64)


def encode_sensors(vector: list[float], steps: int = 25, seed: int = 42) -> np.ndarray:
    """One reading (config sensor order) -> [steps, n_sensors] binary spikes."""
    assert len(vector) == len(BOUNDS), f"need {len(BOUNDS)} sensors, got {len(vector)}"
    probs = np.array([min(1.0, max(0.0, (v - lo) / (hi - lo))) for v, (lo, hi) in zip(vector, BOUNDS)])
    return _rate_code(probs, steps, seed)


def encode_image(image: np.ndarray, steps: int = 25, seed: int = 42,
                 img_size: int = 16) -> np.ndarray:
    """H x W x 3 uint8 image -> [steps, img_size**2] binary spikes."""
    from PIL import Image
    g = np.asarray(Image.fromarray(image).convert("L").resize((img_size, img_size)),
                   dtype=np.float64) / 255.0
    return _rate_code(g.reshape(-1), steps, seed)


def encode_unified(sensor_vector: list[float], image: np.ndarray, steps: int = 25,
                   seed: int = 42, img_size: int = 16) -> tuple[np.ndarray, dict]:
    """One sensor reading + one image -> ([steps, n_sensors + img_size**2], stats)."""
    s = encode_sensors(sensor_vector, steps, seed)
    im = encode_image(image, steps, seed + 1, img_size)
    spikes = np.concatenate([s, im], axis=1)
    mean_rate = float(spikes.mean())
    stats = {"mean_rate": mean_rate, "sparsity": 1.0 - mean_rate,
             "sensor_rate": float(s.mean()), "image_rate": float(im.mean())}
    return spikes, stats
