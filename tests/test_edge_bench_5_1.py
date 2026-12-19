"""Edge benchmark tests (Obj-5): CPU latency/size/energy-proxy for CNN vs SNN.

Fast (<=200 images). Run:
  ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_edge_bench_5_1"
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.mark.needs_data("data/plantvillage")
def test_bench_smoke_writes_report():
    import json
    import subprocess
    out = Path("runs/run_edge_bench_smoke")
    r = subprocess.run(
        [sys.executable, "scripts/edge_bench.py", "--n", "8", "--out", str(out)],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"edge bench failed:\n{r.stderr[-2000:]}"
    m = json.loads((out / "edge_bench.json").read_text(encoding="utf-8"))
    for model in ("cnn", "snn"):
        b = m[model]
        assert b["n"] == 8 and b["ms_per_image"] > 0, b
        assert b["params"] > 0 and b["mb"] > 0, b
        assert 0.0 <= b["spike_rate"] <= 1.0, b
    assert (out / "edge_bench.json").exists()
