"""Leaf-grouped stratified 70/15/15 splits for PlantVillage color images.

Why: the same physical leaf was photographed multiple times. Random splits
leak same-leaf shots into train+test and inflate accuracy. Grouping by the
uuid prefix of the filename keeps each leaf's shots in exactly one split.

Usage:
  python scripts/make_leaf_splits.py --paths data/plantvillage/color_all.txt --out data/plantvillage/leaf_splits.json
  python scripts/make_leaf_splits.py --scan data/plantvillage/images/raw/color --out data/plantvillage/leaf_splits.json
Each line of --paths: raw/color/<Label>/<uuid>___<rest>.JPG
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def leaf_id_of(path: str) -> str:
    """uuid prefix before '___' in the filename identifies one physical leaf."""
    name = path.replace("\\", "/").split("/")[-1]
    return name.split("___")[0]


def label_of(path: str) -> str:
    """Parent directory, e.g. raw/color/Tomato___healthy/x.JPG -> Tomato___healthy."""
    parts = path.replace("\\", "/").split("/")
    return parts[-2]


def make_splits(paths: list[str], seed: int = 42,
                ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)) -> dict[str, list[str]]:
    by_label: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for p in paths:
        by_label[label_of(p)][leaf_id_of(p)].append(p)
    rng = random.Random(seed)
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for label in sorted(by_label):
        leaves = sorted(by_label[label])
        rng.shuffle(leaves)
        n = len(leaves)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        for i, leaf in enumerate(leaves):
            dest = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            out[dest].extend(sorted(by_label[label][leaf]))
    for k in out:
        out[k] = sorted(out[k])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Leaf-grouped stratified splits.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--paths", type=Path, help="text file, one raw/color/... path per line")
    src.add_argument("--scan", type=Path, help="scan raw/color dir for *.JPG")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.paths:
        paths = [ln.strip() for ln in a.paths.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        paths = []
        for ext in ("*.JPG", "*.jpg", "*.jpeg", "*.png", "*.JPEG", "*.PNG"):
            paths.extend(str(p).replace("\\", "/") for p in sorted(a.scan.rglob(ext)))
        # normalize to raw/color/... form
        norm = []
        for p in paths:
            i = p.find("raw/color/")
            norm.append(p[i:] if i >= 0 else p)
        paths = norm
    splits = make_splits(paths, seed=a.seed)
    total = sum(map(len, splits.values()))
    payload = {"seed": a.seed, "ratios": [0.70, 0.15, 0.15],
               "counts": {k: len(v) for k, v in splits.items()},
               "total": total, "splits": splits}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload["counts"]), "total:", total, "->", a.out)


if __name__ == "__main__":
    main()
