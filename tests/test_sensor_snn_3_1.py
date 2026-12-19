"""Sensor-side SNN tests (Obj-3/4): bridge windows -> EVENT/NORMAL spikes.

Fast (CPU seconds, tiny subsets of data/sim/pcse_bridge_readings.csv). Run:
  ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_sensor_snn_3_1"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_window_builder_shapes_labels_and_bounds():
    from scripts.train_sensor_snn import build_windows
    X, y = build_windows("data/sim/pcse_bridge_readings.csv", window=8)
    assert X.shape[1:] == (7, 8) and X.shape[0] == len(y) == 281  # delta spikes: W-1 steps, 4 ON + 4 OFF
    assert set(y.tolist()).issubset({0, 1}) and y.sum() == 8
    assert set(X.unique().tolist()).issubset({0.0, 1.0})


def test_window_builder_ramp_aware_mode():
    from scripts.train_sensor_snn import build_windows
    X0, y0 = build_windows("data/sim/earlywarn_bridge.csv", window=8)
    assert int(y0.sum()) == 40, int(y0.sum())  # 5 events x 8 windows
    X1, y1 = build_windows("data/sim/earlywarn_bridge.csv", window=8, include_ramp=True)
    assert int(y1.sum()) > int(y0.sum())  # prodrome windows join positives
    assert X1.shape[1:] == (7, 8)


def test_net_forward_shape_and_spikes():
    import torch
    from scripts.train_sensor_snn import SensorSNN
    net = SensorSNN()
    logits, rate = net((torch.rand(4, 7, 8) > 0.8).float())
    assert logits.shape == (4, 2) and 0.0 <= rate <= 1.0


def test_tiny_train_runs_and_saves():
    import json
    import subprocess
    out = Path("runs/run_sensor_snn_smoke")
    r = subprocess.run(
        [sys.executable, "scripts/train_sensor_snn.py", "--epochs", "2",
         "--max-train", "32", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"sensor snn failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "metrics_sensor_snn.json").read_text(encoding="utf-8"))
    assert m["window"] == 8 and (out / "best_sensor_snn.pt").exists()
