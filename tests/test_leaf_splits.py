"""Leaf-grouped split tests: no same-leaf leakage, ratios, determinism.

Run: ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_leaf_splits"
Uses synthetic path lists — needs NO downloaded images.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_leaf_splits import leaf_id_of, make_splits


def toy_paths():
    # 3 labels x 10 leaves x 2 shots = 60 paths; leaf uuid shared by its 2 shots
    paths = []
    for li, label in enumerate(["Tomato___healthy", "Tomato___Early_blight", "Potato___healthy"]):
        for leaf in range(10):
            uuid = f"00000000-0000-0000-0000-{li:04d}{leaf:08d}"
            for shot in range(2):
                paths.append(f"raw/color/{label}/{uuid}___Leaf_{shot}.JPG")
    return paths


def test_leaf_id_of_groups_shots():
    a = "raw/color/Tomato___healthy/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee___Abc_X 12.JPG"
    b = "raw/color/Tomato___healthy/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee___Abc_X 13.JPG"
    assert leaf_id_of(a) == leaf_id_of(b)
    assert leaf_id_of(a) != leaf_id_of(a.replace("aaaaaaaa", "zzzzzzzz"))


def test_no_leaf_leakage_and_full_coverage():
    splits = make_splits(toy_paths(), seed=7)
    assert set(splits) == {"train", "val", "test"}
    all_paths = splits["train"] + splits["val"] + splits["test"]
    assert sorted(all_paths) == sorted(toy_paths()), "paths lost or duplicated"
    leaves = {s: {leaf_id_of(p) for p in splits[s]} for s in splits}
    assert leaves["train"].isdisjoint(leaves["val"])
    assert leaves["train"].isdisjoint(leaves["test"])
    assert leaves["val"].isdisjoint(leaves["test"])


def test_ratios_and_determinism():
    s1 = make_splits(toy_paths(), seed=42)
    s2 = make_splits(toy_paths(), seed=42)
    assert s1 == s2, "splits must be deterministic for same seed"
    n = len(toy_paths())
    # 10 leaves/label quantize to 7/1/2 leaves, so allow ±6pp around 70/15/15
    assert abs(len(s1["train"]) / n - 0.70) < 0.06, len(s1["train"])
    assert abs(len(s1["val"]) / n - 0.15) < 0.06, len(s1["val"])
    assert abs(len(s1["test"]) / n - 0.15) < 0.06, len(s1["test"])
    # every label present in train (stratified)
    for label in ["Tomato___healthy", "Tomato___Early_blight", "Potato___healthy"]:
        assert any(f"/{label}/" in p for p in s1["train"]), f"{label} missing from train"
