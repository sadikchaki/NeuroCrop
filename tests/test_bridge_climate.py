"""Climate preset tests: monsoon/typhoon bridge variants keep pipeline semantics.

Monsoon = sustained humidity uplift; typhoon = one storm day + humidity.
The injected heat/dry event must survive in both. Fast (tiny windows).
Run: ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_bridge_climate"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

pytestmark = pytest.mark.skipif(not (Path.home() / ".pcse" / "pcse.db").exists(),
                                reason="needs ~/.pcse/pcse.db (present in WSL only)")


def _run_bridge(*args):
    import subprocess
    r = subprocess.run([sys.executable, "pcse_bridge.py", *args],
                       capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, f"bridge failed:\n{r.stderr[-2000:]}"
    return r.stdout


def _rows(path):
    import csv
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def test_monsoon_uplifts_humidity(tmp_path):
    out = tmp_path / "monsoon.csv"
    _run_bridge("--start", "2000-05-20", "--days", "3", "--climate", "monsoon",
                "--seed", "42", "--output", str(out))
    rows = _rows(out)
    assert len(rows) == 288
    import statistics
    rh = statistics.mean(float(r["relative_humidity_pct"]) for r in rows)
    assert rh > 78, rh  # uplifting vs default baseline
    assert sum(1 for r in rows if r["expected_transition_state"] == "EVENT") == 1


def test_typhoon_has_storm_day_and_event(tmp_path):
    out = tmp_path / "typhoon.csv"
    _run_bridge("--start", "2000-05-20", "--days", "3", "--climate", "typhoon",
                "--seed", "42", "--output", str(out))
    rows = _rows(out)
    by_day = {}
    for r in rows:
        by_day.setdefault(r["timestamp"][:10], []).append(float(r["relative_humidity_pct"]))
    import statistics
    means = {d: statistics.mean(v) for d, v in by_day.items()}
    storm = max(means, key=means.get)
    assert means[storm] > 80, means  # storm day saturated vs ~67-72 normal days
    storm_rows = [r for r in rows if r["timestamp"][:10] == storm
                  and r["expected_transition_state"] != "EVENT"]
    assert min(float(r["relative_humidity_pct"]) for r in storm_rows) >= 85.0
    assert sum(1 for r in rows if r["expected_transition_state"] == "EVENT") == 1


def test_default_unchanged():
    import subprocess
    r = subprocess.run([sys.executable, "pcse_bridge.py", "--help"],
                       capture_output=True, text=True, cwd=".")
    assert r.returncode == 0 and "--climate" in r.stdout
