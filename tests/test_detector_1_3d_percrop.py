"""Per-crop thresholds: Potato overrides derived from bridge distributions.

Potato: pct 15% (NORMAL max 9.8% vs EVENT min 21.7% on air/RH/soil moisture).
Other crops fall back to global (20%).
Run: python -m pytest tests/test_detector_1_3d_percrop.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


def _cfg():
    import json
    return json.loads(Path("neurocrop_config.json").read_text(encoding="utf-8"))


def _vec(air=25.0, rh=60.0, vwc=20.0, co2=420.0):
    return np.array([air, rh, vwc, co2])


def test_potato_15pct_counts_tomato_20pct_does_not():
    from neurocrop import detect_event
    cfg = _cfg()
    prev, cur = _vec(air=25.0), _vec(air=29.0)  # 16%, abs 4.0
    assert detect_event(prev, cur, cfg, crop_type="Potato")[0] == "WATCH"
    assert detect_event(prev, cur, cfg, crop_type="Tomato")[0] == "NORMAL"


def test_unknown_crop_falls_back_to_global():
    from neurocrop import detect_event
    cfg = _cfg()
    prev, cur = _vec(air=25.0), _vec(air=29.0)
    assert detect_event(prev, cur, cfg, crop_type="Cotton")[0] == "NORMAL"
    assert detect_event(prev, cur, cfg)[0] == "NORMAL"


def test_potato_heat_dry_event_is_event():
    from neurocrop import detect_event
    cfg = _cfg()
    state, _, mask = detect_event(_vec(air=25.0, rh=70.0, vwc=22.0), _vec(air=34.0, rh=42.0, vwc=14.0),
                                  cfg, crop_type="Potato")
    assert state == "EVENT" and mask.tolist() == [True, True, True, False], (state, mask)
