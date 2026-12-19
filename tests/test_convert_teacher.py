"""SpikingJelly conversion tests: ResNet-18 teacher -> IF SNN.

Needs CUDA venv. Run:
  ~/.venvs/neurocrop-cu126/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_convert_teacher"
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("spikingjelly")  # ANN->SNN conversion lives in the WSL GPU venv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_convert_help_works():
    import subprocess
    r = subprocess.run(
        [sys.executable,
         "scripts/convert_teacher.py", "--help"],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, r.stderr
    assert "--timesteps" in r.stdout


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA (WSL cu126 venv)")
def test_convert_smoke():
    import json
    import subprocess
    out = Path("runs/run_convert_smoke")
    r = subprocess.run(
        [sys.executable,
         "scripts/convert_teacher.py", "--timesteps", "8", "--max-calib", "32",
         "--max-test", "16", "--batch", "8", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"convert failed:\n{r.stderr[-3000:]}"
    m = json.loads((out / "metrics_convert.json").read_text(encoding="utf-8"))
    assert m["timesteps"] == 8 and 0.0 <= m["test_accuracy"] <= 1.0
    assert (out / "snn_converted.pt").exists()
