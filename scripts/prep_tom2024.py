"""Prepare TOM2024 (Appiah et al., Mendeley Data 10.17632/3d4yg89rtr.1, CC BY 4.0;
Burkina Faso field phone photos, 2022-23) for NeuroCrop field adaptation.

Only the 4 tomato classes that map onto the PlantVillage label set are used:
  healthy_leaf          -> Tomato___healthy
  alternaria_d          -> Tomato___Early_blight   (Alternaria = early blight pathogen)
  tomato_late_blight_d  -> Tomato___Late_blight
  Mite_d                -> Tomato___Spider_mites Two-spotted_spider_mite
                           (APPROXIMATE: TOM2024 says "mite"; West African tomato mites
                           include red spider and russet mites, not only two-spotted)
Split is by CAPTURE DAY (from the 13-digit ms timestamp in each file name),
shared across classes, so no photo session is in two splits (session leakage,
see arXiv 2610.06369). Day assignment = seeded search for ~70/15/15 per class.

Run: python scripts/prep_tom2024.py    (reads data/tom2024/tom2024.zip)
"""
from __future__ import annotations

import collections
import json
import random
import re
import zipfile
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
TOM = BASE / "data/tom2024"
PREFIX = "TOM2024/CATEGORY A/CATA-English/tomato_diseases/"
MAP = {"healthy_leaf": "Tomato___healthy", "alternaria_d": "Tomato___Early_blight",
       "tomato_late_blight_d": "Tomato___Late_blight",
       "Mite_d": "Tomato___Spider_mites Two-spotted_spider_mite"}
NAME = re.compile(r"(\d+)_(\d{13})(?:_\d+x\d+)?\.(jpe?g|png)", re.I)


def main() -> None:
    z = zipfile.ZipFile(TOM / "tom2024.zip")
    rows = []  # (rel_path, label, day)
    skipped = []
    for n in z.namelist():
        if not n.startswith(PREFIX) or n.endswith("/"):
            continue
        cls, fname = n[len(PREFIX):].split("/", 1)
        if cls not in MAP:
            continue
        m = NAME.fullmatch(fname)
        if not m:
            skipped.append(n)
            continue
        day = datetime.fromtimestamp(int(m.group(2)) / 1000).date().isoformat()
        rel = f"images/{cls}/{fname}"
        dest = TOM / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(n))
        rows.append((rel, MAP[cls], day))

    days = sorted({d for _, _, d in rows})
    per = collections.Counter((d, lb) for _, lb, d in rows)
    tot = collections.Counter(lb for _, lb, _ in rows)

    def cost(assign):
        c = 0.0
        for lb in tot:
            for sp, target in (("val", 0.15), ("test", 0.15)):
                frac = sum(per[(d, lb)] for d in days if assign[d] == sp) / tot[lb]
                c += abs(frac - target)
        return c

    rng = random.Random(42)
    best, best_c = None, 1e9
    for _ in range(5000):
        assign = {d: rng.choices(["train", "val", "test"], [0.7, 0.15, 0.15])[0] for d in days}
        c = cost(assign)
        if c < best_c:
            best, best_c = assign, c
    split = {"train": [], "val": [], "test": []}
    for rel, lb, d in rows:
        split[best[d]].append([rel, lb])
    summary = {sp: dict(collections.Counter(lb for _, lb in v)) for sp, v in split.items()}
    (TOM / "split.json").write_text(json.dumps(
        {**split, "days": best, "summary": summary, "skipped_unparsed": skipped,
         "source": "TOM2024, Mendeley Data 10.17632/3d4yg89rtr.1, CC BY 4.0",
         "rule": "capture-day grouped, shared across classes"}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1), f"\nskipped {len(skipped)}; days {len(days)}")


if __name__ == "__main__":
    main()
