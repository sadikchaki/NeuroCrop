"""Milestone 1.3c registry tests: gate bulk download.

Run: ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_dataset_registry_1_3c"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_registry_exists_with_required_fields():
    from pathlib import Path
    p = Path("data/DATASETS.md")
    assert p.exists(), "data/DATASETS.md missing"
    text = p.read_text(encoding="utf-8")
    for token in ["mohanty/PlantVillage", "geraldmc/plantdoc-full",
                  "License", "Splits", "Risks", "Citation",
                  "leaf_id", "CC BY-SA 3.0", "CC BY 4.0"]:
        assert token in text, f"registry missing: {token}"


def test_downloader_help_works():
    import subprocess
    r = subprocess.run(
        [sys.executable, "scripts/fetch_datasets.py", "--help"],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, r.stderr
    assert "--dataset" in r.stdout and "plantvillage" in r.stdout


def test_tiny_manifest_schema():
    import json
    from pathlib import Path
    m = json.loads(Path("data/plantdoc-tiny/manifest.json").read_text(encoding="utf-8"))
    assert m["hf_id"] == "geraldmc/plantdoc-tiny"
    assert m["license"] == "CC BY 4.0"
    assert sum(m["splits"].values()) == 164, m["splits"]
