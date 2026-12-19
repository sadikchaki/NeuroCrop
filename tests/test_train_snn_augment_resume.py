"""train_snn augment + resume tests: CNN-parity augmentation flag and
reboot-proof resume from checkpoint_last.pt. Fast (tiny subsets).
Run: ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_train_snn_augment_resume"
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.mark.needs_data("data/plantvillage")
def test_augment_changes_train_view():
    from scripts.train_snn import SplitListDataset
    import torch
    torch.manual_seed(0)
    paths = sorted((Path("data/plantvillage/images/raw/color/Tomato___healthy").glob("*.JPG")))
    assert paths, "no tomato images"
    rel = "raw/color/Tomato___healthy/" + paths[0].name
    l2i = {"Tomato___healthy": 0}
    ds = SplitListDataset(Path("data/plantvillage/images"), [rel] * 4, l2i, 32,
                          train=True, augment=True)
    a = torch.stack([ds[i][0] for i in range(4)])
    assert a.shape == (4, 3, 32, 32)
    assert not torch.equal(a[0], a[1]), "augment should vary views"


@pytest.mark.needs_data("data/plantvillage")
def test_resume_continues_history():
    import json
    import subprocess
    out = Path("runs/run_snn_resume_smoke")
    base = [sys.executable, "scripts/train_snn.py", "--timesteps", "2",
            "--batch", "4", "--img", "32", "--max-train", "16",
            "--max-val", "8", "--workers", "0", "--out", str(out)]
    r = subprocess.run(base + ["--epochs", "1"], capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"stage1 failed:\n{r.stderr[-2000:]}"
    assert (out / "checkpoint_last.pt").exists()
    r = subprocess.run(base + ["--epochs", "2", "--resume"],
                       capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"resume failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "metrics_snn.json").read_text(encoding="utf-8"))
    assert [h["epoch"] for h in m["history"]] == [1, 2], m["history"]


import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (WSL cu126 venv)")


@needs_cuda
def test_device_cuda_smoke():
    import json
    import subprocess
    out = Path("runs/run_snn_cuda_smoke")
    r = subprocess.run(
        [sys.executable, "scripts/train_snn.py",
         "--timesteps", "2", "--batch", "4", "--img", "32", "--max-train", "16",
         "--max-val", "8", "--workers", "0", "--device", "cuda",
         "--epochs", "1", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"cuda run failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "metrics_snn.json").read_text(encoding="utf-8"))
    assert m["device"] == "cuda" and (out / "best_snn.pt").exists()


def test_gap_head_shape_and_size():
    import torch
    from scripts.train_snn import SpikingCNN
    net = SpikingCNN(10, img=128, gap=True)
    out, _, _ = net(torch.rand(2, 3, 128, 128), 4)
    assert out.shape == (2, 10)
    n = sum(p.numel() for p in net.parameters())
    assert n < 1_000_000, n  # ~140K vs 16.8M flat head
