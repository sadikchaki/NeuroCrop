"""ResNet-18 teacher tests: conversion-clean ReLU CNN on tomato splits + D5.

Run (needs CUDA venv):
  ~/.venvs/neurocrop-cu126/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_teacher_resnet"
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_teacher_help_works():
    import subprocess
    r = subprocess.run(
        [sys.executable,
         "scripts/train_teacher.py", "--help"],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, r.stderr
    assert "--epochs" in r.stdout and "teacher" in r.stdout.lower()


@pytest.mark.needs_data("data/tomato-field")
def test_d5_clean_files_exist_and_labeled():
    import json
    d = json.loads(Path("data/tomato-field/clean_train_extra.json").read_text(encoding="utf-8"))
    assert d["total"] == 1026
    base = Path("data")
    n = 0
    for pv, paths in d["paths"].items():
        for rel in paths:
            assert (base / rel).exists(), rel
            n += 1
    assert n == 1026


import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (WSL cu126 venv)")


@needs_cuda
def test_teacher_smoke():
    import json
    import subprocess
    out = Path("runs/run_teacher_smoke")
    r = subprocess.run(
        [sys.executable,
         "scripts/train_teacher.py", "--epochs", "1", "--max-train", "64",
         "--max-val", "32", "--batch", "16", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"teacher failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "metrics_teacher.json").read_text(encoding="utf-8"))
    assert m["epochs"] == 1 and 0.0 <= m["val_accuracy"] <= 1.0
    assert (out / "best_rn18.pt").exists() and len(m["labels"]) == 10
