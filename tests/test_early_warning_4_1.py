"""Early-warning lead-time tests (Obj-4): how far ahead of an event onset the
sensor-SNN fires, measured on ramp-injected bridge rows with known onsets.

Run: ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_early_warning_4_1"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


W = "runs/run_sensor_snn_delta/best_sensor_snn.pt"


def test_lead_counts_run_still_on_at_onset():
    from scripts.early_warning import lead_steps
    # fires[0] = window ending 1 step before onset
    assert lead_steps([1, 1, 1, 0, 0, 0]) == 3
    assert lead_steps([0, 0, 0]) == 0
    # silent just before onset = no warning, whatever fired earlier
    assert lead_steps([0, 1, 1, 1]) == 0
    assert lead_steps([1, 0, 1, 1]) == 1


def test_lead_capped_at_prodrome():
    from scripts.early_warning import lead_steps, prodrome_steps
    assert lead_steps([1] * 10, max_steps=4) == 4
    states = ["NORMAL", "RAMP", "RAMP", "RAMP", "EVENT"]
    assert prodrome_steps(states, 4) == 3
    assert prodrome_steps(["NORMAL", "EVENT"], 1) == 0


def test_abrupt_spike_has_zero_lead():
    # no prodrome -> the cap forces lead 0 (honest baseline)
    from scripts.early_warning import event_leads
    leads, _ = event_leads("data/sim/pcse_bridge_readings.csv", W, horizon=12)
    assert len(leads) == 1
    assert leads[0]["lead_min"] == 0 and leads[0]["prodrome_min"] == 0, leads


def test_holdout_events_warned_before_onset():
    # held-out simulated week (not used in training): every event warned early
    from scripts.early_warning import event_leads
    leads, far = event_leads("data/sim/earlywarn_holdout.csv", W, horizon=16)
    assert len(leads) == 5, leads
    assert all(0 < l["lead_min"] <= l["prodrome_min"] for l in leads), leads
    assert far["far_rate"] < 0.10, far


def test_score_fires_counts_false_alerts_with_streak_rule():
    from scripts.early_warning import score_fires
    states = ["NORMAL"] * 40
    ts = [str(i) for i in range(40)]
    pattern = {10, 11, 12, 20, 30, 31}  # two streaks of >=2 -> 2 alerts; single blip -> none
    _, far = score_fires(ts, states, lambda e: int(e in pattern), window=2, alert_after=2)
    assert far["false_alerts"] == 2 and far["far_windows"] == 6


def test_alert_lead_accounts_for_consecutive_rule():
    from scripts.early_warning import score_fires
    states = ["NORMAL"] * 10 + ["RAMP"] * 4 + ["EVENT"] + ["NORMAL"] * 5
    ts = [str(i) for i in range(len(states))]
    leads, _ = score_fires(ts, states, lambda e: int(10 <= e <= 13), window=2, alert_after=2)
    assert leads[0]["lead_min"] == 60 and leads[0]["alert_lead_min"] == 45
