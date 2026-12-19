"""Large photo datasets are not in git (data/DATASETS.md): tests marked needs_data skip without them."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_data(path): skip unless this dataset path exists under the repo root")


def pytest_runtest_setup(item):
    for m in item.iter_markers("needs_data"):
        if not (ROOT / m.args[0]).exists():
            pytest.skip(f"dataset not on disk: {m.args[0]} (see data/DATASETS.md)")
