"""Obj-6: native-speaker review of the machine-drafted hi/mr/te farmer messages.

export: every translated string in neurocrop_config.json -> one CSV (UTF-8 with
        BOM so Excel shows Devanagari/Telugu) with the English, the draft and an
        empty correction column per language.
apply:  copies non-empty corrections back into the config. The config before
        the change is kept as neurocrop_config.before_review_<time>.json, and
        {placeholders} must survive unchanged or the row is rejected.

  python scripts/translation_review.py export --out docs/translation_review.csv
  python scripts/translation_review.py apply --csv docs/translation_review.csv --reviewer-hi "Name"
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
CONFIG = BASE / "neurocrop_config.json"
LANGS = {"hi": "Hindi", "mr": "Marathi", "te": "Telugu"}


def items(cfg: dict) -> dict[str, list]:
    """id -> path with '*' where the language code goes (only paths that have an 'en' sibling)."""
    out = {}

    def walk(o, p):
        if isinstance(o, dict):
            if isinstance(o.get("label"), str) and isinstance(o.get("labels"), dict):  # sensors: English in "label"
                key = p + ["labels", "*"]
                out["/".join(map(str, key))] = key
                return
            if "en" in o and any(l in o for l in LANGS):
                key = p + ["*"]
                if all(isinstance(o.get(l), str) for l in ["en", *LANGS]):
                    out["/".join(map(str, key))] = key
                    return
            for k, v in o.items():
                if k in LANGS or k == "en":
                    # language level above the strings: advisory_templates/<lang>/<key>
                    if isinstance(v, dict) and k == "en":
                        for kk in v:
                            key = p + ["*", kk]
                            out["/".join(map(str, key))] = key
                    continue
                walk(v, p + [k])
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, p + [i])
    walk(cfg, [])
    return out


def get(cfg, path, lang):
    if lang == "en" and path[-2:] == ["labels", "*"]:
        return get(cfg, path[:-2] + ["label"], "en")
    o = cfg
    for k in path:
        o = o[lang if k == "*" else k]
    return o


def put(cfg, path, lang, value):
    o = cfg
    for k in path[:-1]:
        o = o[lang if k == "*" else k]
    o[lang if path[-1] == "*" else path[-1]] = value


def placeholders(s: str) -> list[str]:
    return sorted(re.findall(r"\{[a-z_]+\}", s))


def export(out: Path) -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cols = ["id", "english"] + [c for l, n in LANGS.items() for c in (f"{n} draft", f"{n} correction")] + ["notes"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, path in items(cfg).items():
            w.writerow([i, get(cfg, path, "en")] + [x for l in LANGS for x in (get(cfg, path, l), "")] + [""])
    print(f"wrote {out}")


def apply(csv_path: Path, reviewers: dict[str, str]) -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    paths = items(cfg)
    changed, rejected = [], []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            path = paths.get(row["id"])
            if path is None:
                rejected.append((row["id"], "unknown id"))
                continue
            for l, n in LANGS.items():
                new = (row.get(f"{n} correction") or "").strip()
                if not new or new == get(cfg, path, l):
                    continue
                if placeholders(new) != placeholders(get(cfg, path, "en")):
                    rejected.append((row["id"], f"{l}: placeholders {placeholders(new)} != {placeholders(get(cfg, path, 'en'))}"))
                    continue
                put(cfg, path, l, new)
                changed.append((row["id"], l))
    if changed:
        backup = BASE / f"neurocrop_config.before_review_{datetime.now():%Y%m%d_%H%M%S}.json"
        shutil.copy2(CONFIG, backup)
        review = cfg.setdefault("translation_review", {})
        for l in {l for _, l in changed}:
            review[l] = {"reviewed_by": reviewers.get(l, ""), "date": datetime.now().date().isoformat(),
                         "strings_changed": sum(1 for _, x in changed if x == l)}
        CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"applied {len(changed)} corrections; previous config kept as {backup.name}")
    else:
        print("no corrections found")
    for r in rejected:
        print("REJECTED", *r)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, default=BASE / "docs/translation_review.csv")
    p = sub.add_parser("apply")
    p.add_argument("--csv", type=Path, required=True)
    for l in LANGS:
        p.add_argument(f"--reviewer-{l}", default="")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.out)
    else:
        apply(a.csv, {l: getattr(a, f"reviewer_{l}") for l in LANGS})


if __name__ == "__main__":
    main()
