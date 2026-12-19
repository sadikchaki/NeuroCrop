"""Converted-SNN fine-tune tests: 99.9% conversion + low-T surrogate tuning
on PlantDoc tomato-train (upstream test never touched).

Needs CUDA venv. Run:
  ~/.venvs/neurocrop-cu126/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_finetune_convert"
"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("spikingjelly")  # ANN->SNN conversion lives in the WSL GPU venv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_convert_ft_help_works():
    import subprocess
    r = subprocess.run(
        [sys.executable,
         "scripts/finetune_convert.py", "--help"],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, r.stderr
    assert "--timesteps" in r.stdout and "--lr" in r.stdout


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA + HF datasets (WSL cu126 venv)")
def test_convert_ft_smoke():
    import json
    import subprocess
    out = Path("runs/run_convert_ft_smoke")
    r = subprocess.run(
        [sys.executable,
         "scripts/finetune_convert.py", "--epochs", "1", "--max-train", "32",
         "--timesteps", "8", "--batch", "8", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"convert-ft failed:\n{r.stderr[-3000:]}"
    m = json.loads((out / "metrics_ft_convert.json").read_text(encoding="utf-8"))
    assert m["timesteps"] == 8 and (out / "best_ft_convert.pt").exists()
    assert 0.0 <= m["best_val_acc"] <= 1.0
