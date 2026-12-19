"""Baseline smoke test: 1 epoch on 64 tomato images proves the training
pipeline runs end-to-end (data -> model -> metrics.json) before heavy compute.

Slow (~minutes, downloads ~20MB ImageNet weights once). Run:
  ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_baseline_smoke; test_baseline_smoke.test_smoke()"
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.mark.needs_data("data/plantvillage")
def test_smoke():
    import json
    import subprocess
    out = Path("runs/run_baseline_smoke")
    r = subprocess.run(
        [sys.executable, "scripts/train_baseline.py",
         "--subset", "tomato", "--epochs", "1", "--batch", "8",
         "--max-train", "64", "--max-val", "32", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"trainer failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["epochs"] == 1 and 0.0 <= m["val_accuracy"] <= 1.0
    assert (out / "best.pt").exists()
    assert len(m["labels"]) == 10, m["labels"]
