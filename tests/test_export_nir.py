import subprocess
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
pytest.importorskip("nir")


def test_nir_file_reproduces_sensor_snn(tmp_path):
    r = subprocess.run([sys.executable, str(BASE / "scripts/export_nir.py"), "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=BASE)
    assert r.returncode == 0, r.stderr[-2000:]  # the script asserts the read-back file reproduces the model
    assert (tmp_path / "sensor_snn.nir").stat().st_size > 0
