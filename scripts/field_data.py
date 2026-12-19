"""Shared image sources for field adaptation (Obj-3 field-photo accuracy).

  plantdoc(split)   PlantDoc tomato rows mapped to the 10 PlantVillage classes
                    (HF geraldmc/plantdoc-full v0.1.0; train -> same seeded
                    90/10 train/val split as finetune_transfer.py; test = the
                    69 upstream test images, never trained on)
  tom2024(split)    TOM2024 (Burkina Faso field phone photos, CC BY 4.0) for the
                    4 classes that map 1:1; split by data/tom2024/split.json
                    (written by scripts/prep_tom2024.py, grouped so near-duplicate
                    crops of one photo never straddle splits)
  plantvillage(split) lab images, leaf-grouped splits (data/plantvillage/leaf_splits.json)

Each returns a list of (loader, label_index) where loader() -> PIL RGB image.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune_transfer import strat_split  # noqa: E402
from tomato_labels import PD2PV, PV_TOMATO_10  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
L2I = {lb: i for i, lb in enumerate(PV_TOMATO_10)}
TOM_DIR = BASE / "data/tom2024"


def _open(path):
    from PIL import Image
    return lambda: Image.open(path).convert("RGB")


def plantdoc(split: str, seed: int = 42) -> list:
    from datasets import load_dataset
    ds = load_dataset("geraldmc/plantdoc-full", revision="v0.1.0", split="train")
    up = "test" if split == "test" else "train"
    rows = [r for r in ds if r["split"] == up and r["host"] == "Tomato" and r["class_label"] in PD2PV]
    if split != "test":
        tr, va = strat_split(rows, seed)
        rows = tr if split == "train" else va
    return [((lambda r=r: r["image"].convert("RGB")), L2I[PD2PV[r["class_label"]]]) for r in rows]


def tom2024(split: str) -> list:
    man = TOM_DIR / "split.json"
    if not man.exists():
        return []
    rows = json.loads(man.read_text(encoding="utf-8"))[split]
    return [(_open(TOM_DIR / rel), L2I[label]) for rel, label in rows]


def plantvillage(split: str, n: int = 0, seed: int = 0) -> list:
    splits = json.loads((BASE / "data/plantvillage/leaf_splits.json").read_text(encoding="utf-8"))["splits"]
    paths = sorted(p for p in splits[split] if "/Tomato" in p)
    if n:
        paths = random.Random(seed).sample(paths, min(n, len(paths)))
    img = BASE / "data/plantvillage/images"
    return [(_open(img / p), L2I[p.split("raw/color/")[1].split("/")[0]]) for p in paths]
