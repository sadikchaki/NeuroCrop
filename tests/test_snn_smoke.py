"""SNN smoke test: 1 epoch on 64 tomato images proves the spiking pipeline
runs (encode -> LIF dynamics -> spike-count loss -> metrics.json).

Slow (~minutes CPU). Run:
  ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_snn_smoke; test_snn_smoke.test_smoke()"
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.mark.needs_data("data/plantvillage")
def test_smoke():
    import json
    import subprocess
    out = Path("runs/run_snn_smoke")
    r = subprocess.run(
        [sys.executable, "scripts/train_snn.py",
         "--epochs", "1", "--timesteps", "5", "--batch", "8", "--img", "64",
         "--max-train", "64", "--max-val", "32", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"snn trainer failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "metrics_snn.json").read_text(encoding="utf-8"))
    assert m["epochs"] == 1 and 0.0 <= m["val_accuracy"] <= 1.0
    assert 0.0 <= m["mean_spike_rate"] <= 1.0
    assert (out / "best_snn.pt").exists()
    assert len(m["labels"]) == 10, m["labels"]
