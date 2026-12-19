"""PAR day/night guard tests: dawn/dusk PAR swings are diurnal, not crop events.

PAR counts as significant only when BOTH readings are daylight
(min(prev,cur) >= event_detection.par_night_threshold). Daytime PAR jumps
must still count. Run:
  ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_detector_1_3c_par"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


def _cfg():
    import json
    return json.loads(Path("neurocrop_config.json").read_text(encoding="utf-8"))


def _vec(par, air=25.0):
    v = np.array([air, 60.0, 20.0, 23.0, 6.5, 1.2, 420.0, par, 5.0])
    return v


def test_dawn_par_transition_ignored():
    from neurocrop import detect_event
    cfg = _cfg()
    assert cfg["event_detection"].get("par_night_threshold", 0.0) > 0
    state, _, mask = detect_event(_vec(0.0), _vec(800.0), cfg)
    assert state == "NORMAL", state
    assert not mask[7]


def test_daytime_par_jump_still_counts():
    from neurocrop import detect_event
    cfg = _cfg()
    state, _, mask = detect_event(_vec(800.0), _vec(1500.0), cfg)
    assert bool(mask[7]) and state == "WATCH", (state, mask)


def test_night_flat_par_stays_silent():
    from neurocrop import detect_event
    cfg = _cfg()
    state, _, _ = detect_event(_vec(0.0), _vec(0.0), cfg)
    assert state == "NORMAL", state


def test_daytime_par_slope_silenced():
    # 15-min diurnal slope, bridge NORMAL max abs 152: significant under old
    # abs guard 30, silent under rate guard 160.
    from neurocrop import detect_event
    cfg = _cfg()
    assert cfg["event_detection"]["absolute_change_thresholds"][7] == 160.0
    state, _, mask = detect_event(_vec(600.0), _vec(730.0), cfg)
    assert state == "NORMAL" and not mask[7], (state, mask)


def test_par_catastrophic_drop_still_fires():
    # dust-storm style collapse must still count.
    from neurocrop import detect_event
    cfg = _cfg()
    state, _, mask = detect_event(_vec(1500.0), _vec(200.0), cfg)
    assert bool(mask[7]), (state, mask)
