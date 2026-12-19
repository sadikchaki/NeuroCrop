"""Fine-tune transfer tests (RQ2 second number): PlantVillage-trained models
fine-tuned on PlantDoc tomato-train rows, gated by val split.

Slow (minutes, loads PlantDoc from local HF cache). Run:
  ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_finetune_transfer"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

needs_hf = pytest.mark.skipif(__import__('importlib').util.find_spec('datasets') is None,
                              reason="needs HF 'datasets' + local PlantDoc cache (WSL venv)")


def test_finetune_help_works():
    import subprocess
    r = subprocess.run([sys.executable, "scripts/finetune_transfer.py", "--help"],
                       capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, r.stderr
    assert "--model" in r.stdout and "cnn" in r.stdout and "snn" in r.stdout


@needs_hf
def test_finetune_smoke_cnn():
    import json
    import subprocess
    out = Path("runs/run_finetune_smoke_cnn")
    r = subprocess.run(
        [sys.executable, "scripts/finetune_transfer.py", "--model", "cnn",
         "--epochs", "1", "--max-train", "32", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"finetune cnn failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "metrics_ft.json").read_text(encoding="utf-8"))
    assert m["model"] == "cnn" and (out / "best_ft.pt").exists()


@needs_hf
def test_finetune_smoke_snn():
    import json
    import subprocess
    out = Path("runs/run_finetune_smoke_snn")
    r = subprocess.run(
        [sys.executable, "scripts/finetune_transfer.py", "--model", "snn",
         "--epochs", "1", "--max-train", "32", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"finetune snn failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "metrics_ft.json").read_text(encoding="utf-8"))
    assert m["model"] == "snn" and (out / "best_ft.pt").exists()
