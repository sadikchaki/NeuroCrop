"""Fetch registry datasets reproducibly. Bulk download needs user go-ahead."""
from __future__ import annotations
import argparse, datetime, json
from pathlib import Path

REGISTRY = {
    "plantvillage": {"hf_id": "mohanty/PlantVillage", "config": "default",
                     "revision": "main", "license": "CC BY-SA 3.0"},
    "plantdoc-tiny": {"hf_id": "geraldmc/plantdoc-tiny", "config": None,
                      "revision": "v0.1.0", "license": "CC BY 4.0"},
    "plantdoc-full": {"hf_id": "geraldmc/plantdoc-full", "config": None,
                      "revision": "v0.1.0", "license": "CC BY 4.0"},
}

def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch NeuroCrop registry datasets.")
    ap.add_argument("--dataset", required=True, choices=sorted(REGISTRY),
                    help="plantvillage | plantdoc-tiny | plantdoc-full")
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    from datasets import load_dataset  # needs: pip install datasets pillow
    spec = REGISTRY[a.dataset]
    kw = {"revision": spec["revision"]}
    try:
        if spec["config"]:
            ds = load_dataset(spec["hf_id"], spec["config"], **kw)
        else:
            ds = load_dataset(spec["hf_id"], **kw)
    except ValueError:
        # Hub config names drift (e.g. PlantVillage 'color' -> 'default'); fall back.
        ds = load_dataset(spec["hf_id"], **kw)
    dest = a.out / a.dataset
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": a.dataset, "hf_id": spec["hf_id"],
                "revision": spec["revision"], "license": spec["license"],
                "splits": {k: len(v) for k, v in ds.items()},
                "downloaded_at": datetime.datetime.now().isoformat(timespec="seconds")}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
