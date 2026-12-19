



















# Phase-2 Dataset Registry Implementation Plan+

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Register PlantVillage (primary, proposal Phase-1) + PlantDoc (field transfer test) with licenses, sizes, splits, and a reproducible downloader, without touching the 9-sensor pipeline.

**Architecture:** Docs-first registry (`data/DATASETS.md` = source of truth for source/license/splits/risks), one downloader script per dataset using Hugging Face `datasets` lib (resumable, checksum-verified by HF), tiny-subset smoke test before any gigabyte download. No model training in this plan.

**Tech Stack:** Python 3.12 (`/tmp/opencode/neurocrop-env/bin/python`), Hugging Face `datasets` + `Pillow` (NEW dependency, needs approval), existing `neurocrop.py` untouched.

**Spec:** Grant proposal Phase-1 (`Research Grant Proposal Letter.docx`, Phase 1 – Simulation and CNN Baseline: EfficientNet-B0 on PlantVillage → convert to SNN) + master instruction §§9–10, 15 (data rules, ag realism, ML/SNN baselines with accuracy/precision/recall/F1/confusion, no leaked data).

## Global Constraints

- 9-sensor vector order in `neurocrop_config.json:10-19` NEVER changes in this plan.
- Decision-support only: no irrigation/fertilizer/pesticide actuation code.
- Every dataset labeled REAL vs SIMULATED vs SYNTHETIC vs AUGMENTED with source + license + crop + region + time + variables + units + interval + N + missing + labels + label-method + split usage (§9).
- No leaf leakage: splits must group by `leaf_id` (PlantVillage same physical leaf has multiple photos).
- Core inference stays offline-capable; internet only for dataset download (allowed exception per §21).
- venv at `/tmp/opencode/neurocrop-env/` is EPHEMERAL (wiped once already); downloads go to `/mnt/c/sadik_codes/NeuroCrop/data/` (438 GB free), never `/tmp`.
- Full PlantVillage ≈ 0.8–2.2 GB + PlantDoc ≈ 0.9 GB: NO bulk download without explicit user go-ahead in that task.

---

## File Structure

- `data/DATASETS.md` (CREATE): registry — per-dataset source URL, license, size, classes, tomato overlap, split plan, risks, citations. Single responsibility: human + panel-readable data card.
- `scripts/fetch_datasets.py` (CREATE): CLI `--dataset {plantvillage,plantdoc-tiny,plantdoc-full} --out data/` using `datasets.load_dataset`, prints N + split table, writes `data/<name>/manifest.json`. Single responsibility: reproducible fetch only, no training.
- `tests/test_dataset_registry_1_3c.py` (CREATE): asserts registry file exists with required fields per dataset + downloader `--help` works + tiny-subset manifest schema. Single responsibility: gate bulk download.
- `neurocrop.py`, `neurocrop_config.json`, `pcse_bridge.py`: NOT touched.

**Interfaces:**
- Consumes: Hugging Face dataset IDs `mohanty/PlantVillage` (config `color`), `geraldmc/plantdoc-tiny` (smoke), `geraldmc/plantdoc-full` (later); existing `neurocrop_config.json` sensor list (read-only reference for tomato overlap).
- Produces: `data/DATASETS.md`; `data/<name>/manifest.json` with keys `{dataset, hf_id, revision, splits:{name:n}, license, downloaded_at}`.

---

### Task 1: Dataset registry doc

**Files:**
- Create: `data/DATASETS.md`
- Modify: none
- Test: `tests/test_dataset_registry_1_3c.py::test_registry_exists_with_required_fields`

**Interfaces:**
- Consumes: web-verified facts below (no code dependency).
- Produces: `data/DATASETS.md` with sections per dataset: Source / License / Size / Classes / Tomato overlap / Splits / Risks / Citation.

- [ ] **Step 1: Write the failing test**

```python
def test_registry_exists_with_required_fields():
    from pathlib import Path
    p = Path("data/DATASETS.md")
    assert p.exists(), "data/DATASETS.md missing"
    text = p.read_text(encoding="utf-8")
    for token in ["mohanty/PlantVillage", "geraldmc/plantdoc-full",
                  "License", "Splits", "Risks", "Citation",
                  "leaf_id", "CC BY-SA 3.0", "CC BY 4.0"]:
        assert token in text, f"registry missing: {token}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/tmp/opencode/neurocrop-env/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_dataset_registry_1_3c; test_dataset_registry_1_3c.test_registry_exists_with_required_fields()"`
Expected: FAIL with `data/DATASETS.md missing`

- [ ] **Step 3: Write minimal registry doc**

Create `data/DATASETS.md` with exact content:

```markdown
# NeuroCrop Dataset Registry (Phase-2 prep, 2026-09-10)

## D1 — PlantVillage (PRIMARY, proposal Phase-1 CNN baseline)
- Type: REAL field-lab images (controlled conditions). Label: REAL DATA.
- Source: Mendeley `https://data.mendeley.com/datasets/tywbtsjrjv/1` (canonical); HF mirror `mohanty/PlantVillage` config `color`; paper Hughes & Salathé 2015 `arXiv:1511.08060`; Mohanty et al. 2016 `Frontiers in Plant Science 7:1419`.
- License: CC BY-SA 3.0 (HF card; Mendeley copy states CC BY 3.0 — treat as Share-Alike to be safe; attribute Hughes/Salathé/Mohanty).
- Size: 54,303 images, 38 classes, 14 species, 256×256 RGB. Download ≈ 828 MB (TFDS) / ≈ 2.0–2.2 GB via HF (`download_size` field). Disk plan: 3 GB free under `data/plantvillage/`.
- Tomato overlap (matches our sensor demo crop): 10 classes — Bacterial_spot, Early_blight, Late_blight, Leaf_Mold, Septoria_leaf_spot, Spider_mites, Target_Spot, Yellow_Leaf_Curl_Virus, mosaic_virus, healthy.
- Splits: HF ships train 43,596 / test 10,709 BUT splits are image-random, not leaf-grouped. OUR rule: rebuild stratified 70/15/15 grouped by `leaf_id` (same physical leaf never in two splits) → record exact counts in `data/plantvillage/manifest.json`. Eval: accuracy/precision/recall/F1 + confusion (§15), tomato-subset reported separately.
- Risks: lab lighting/background → poor field transfer (shown by PlantDoc paper, −31% error gap). Mitigate with D2 field test. Some mirrors include `Background_without_leaves` (TFDS drops it — we drop it too).

## D2 — PlantDoc (FIELD TRANSFER TEST, RQ2 support)
- Type: REAL web-scraped field-condition images with bounding boxes. Label: REAL DATA (noisy).
- Source: upstream `https://github.com/pratikkayal/PlantDoc-Dataset` (Singh et al., CoDS-COMAD 2020, IIT Gandhinagar); HF mirror `geraldmc/plantdoc-full` rev `v0.1.0`; tiny smoke `geraldmc/plantdoc-tiny` (164 imgs).
- License: CC BY 4.0 (both upstream and mirror). Attribute Singh/Jain/Jain/Kayal/Kumawat/Batra + mirror.
- Size: 2,578–2,598 images, 28 classes, 13 species; upstream train 2,251–2,342 / test 231–236 (mirror: 2,342/236). Download ≈ 908 MB. Heterogeneous resolution 189–4000 px, lighting, backgrounds — by design.
- Tomato overlap: yes (multiple tomato disease classes; exact list pinned at download time in manifest).
- Splits: keep upstream train/test intact for comparability; report PlantVillage-trained model transfer accuracy on PlantDoc test WITHOUT retraining first (honest field gap), then fine-tune as second number.
- Risks: web-scraped, no pathologist supervision (FieldPlant critique), possible mislabels + some lab-like images, tiny per-class test sets → wide confidence intervals. Never claim SOTA from this alone; keep PlantVillage primary.

## Non-goals (this plan)
- No Indian cotton/Toor/Bajra/Jowar field collection (proposal Phase-3 future scope, needs KVK consent).
- No CNN/SNN training (next plan). No `neurocrop.py`/config changes.
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/tmp/opencode/neurocrop-env/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_dataset_registry_1_3c; test_dataset_registry_1_3c.test_registry_exists_with_required_fields(); print('PASS')"`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add data/DATASETS.md tests/test_dataset_registry_1_3c.py 2>/dev/null || true
git commit -m "docs: add Phase-2 dataset registry PlantVillage + PlantDoc" 2>/dev/null || echo "no git repo, skip commit"
```

### Task 2: Downloader script (no bulk download yet)

**Files:**
- Create: `scripts/fetch_datasets.py`
- Modify: none
- Test: `tests/test_dataset_registry_1_3c.py::test_downloader_help_works`

**Interfaces:**
- Consumes: `pip install datasets pillow` (NEW — run only after user approves dependency step below); HF IDs above.
- Produces: `data/<name>/manifest.json` = `{dataset, hf_id, revision, splits, license, downloaded_at}`; images under `data/<name>/` via HF cache.

- [ ] **Step 1: Write the failing test** (append to same test file)

```python
def test_downloader_help_works():
    import subprocess
    r = subprocess.run(
        ["python3", "scripts/fetch_datasets.py", "--help"],
        capture_output=True, text=True, cwd=".")
    assert r.returncode == 0, r.stderr
    assert "--dataset" in r.stdout and "plantvillage" in r.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/tmp/opencode/neurocrop-env/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_dataset_registry_1_3c; test_dataset_registry_1_3c.test_downloader_help_works()"`
Expected: FAIL with `No such file` / non-zero return

- [ ] **Step 3: Write minimal implementation** (`scripts/fetch_datasets.py`)

```python
"""Fetch registry datasets reproducibly. Bulk download needs user go-ahead."""
from __future__ import annotations
import argparse, datetime, json
from pathlib import Path

REGISTRY = {
    "plantvillage": {"hf_id": "mohanty/PlantVillage", "config": "color",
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
    if spec["config"]:
        ds = load_dataset(spec["hf_id"], spec["config"], **kw)
    else:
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
```

- [ ] **Step 4: Run test to verify it passes** (help only — no download, no new install)

Run: `python3 scripts/fetch_datasets.py --help`
Expected: exit 0, shows `--dataset`

- [ ] **Step 5: Commit** (same message pattern, `feat: add dataset fetcher (no bulk download)`)

### Task 3: Smoke verify on tiny subset (FIRST and ONLY download in this plan)

**Files:**
- Modify: none (writes `data/plantdoc-tiny/manifest.json` only)
- Test: `tests/test_dataset_registry_1_3c.py::test_tiny_manifest_schema`

**Interfaces:**
- Consumes: Task 2 script + approved `pip install datasets pillow`.
- Produces: `data/plantdoc-tiny/manifest.json` with 164 images.

- [ ] **Step 1: Write the failing test**

```python
def test_tiny_manifest_schema():
    import json
    from pathlib import Path
    m = json.loads(Path("data/plantdoc-tiny/manifest.json").read_text())
    assert m["hf_id"] == "geraldmc/plantdoc-tiny"
    assert m["license"] == "CC BY 4.0"
    assert sum(m["splits"].values()) == 164, m["splits"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: same runner for `test_tiny_manifest_schema`
Expected: FAIL with `manifest.json missing`

- [ ] **Step 3: Dependency approval gate (STOP — ask user)**

Say: "Needs `pip install datasets pillow` (~size) into `/tmp/opencode/neurocrop-env/` (ephemeral — reinstall after reboot) and 164-image download (~50 MB). Approve?" Do NOT run without explicit yes.

- [ ] **Step 4: Run minimal download (only after yes)**

Run: `/tmp/opencode/neurocrop-env/bin/pip install datasets pillow && /tmp/opencode/neurocrop-env/bin/python scripts/fetch_datasets.py --dataset plantdoc-tiny --out data`
Expected: `manifest.json` with total 164

- [ ] **Step 5: Run test to verify it passes + commit** (`test: verify tiny subset fetch`)

### Task 4: Readme log + closeout

**Files:**
- Modify: `neurocrop_readme.md` (append `## 25.5 Phase-2 dataset registry` with sources/licenses/sizes + tiny-verify result)
- Test: re-run full suite: 1.3a (4) + 1.3b (7) + registry (3) = 14 PASS; `evaluate.py --input sample_sensor_readings.csv` unchanged.

**Interfaces:**
- Consumes: manifests from Tasks 1–3.
- Produces: updated readme section.

- [ ] **Step 1: Run full verification**

Run: `/tmp/opencode/neurocrop-env/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_detector_1_3a as a, test_robustness_1_3b as b, test_dataset_registry_1_3c as c; n=0; [exec('getattr(m,f)()') or print('PASS',m.__name__,f) or globals().update(n=n+1) for m in (a,b,c) for f in dir(m) if f.startswith('test_')]; print('done')"` then `/tmp/opencode/neurocrop-env/bin/python evaluate.py --input sample_sensor_readings.csv | tail -n 4`
Expected: 14 PASS, eval `EVENT->EVENT: 1`, false-WATCH 0.0

- [ ] **Step 2: Append readme + commit**

## Self-Review

1. Spec coverage: proposal Phase-1 PlantVillage baseline → Task 1 D1 + Task 2 fetcher; RQ1 metrics → registry eval lines + Task 4 re-verify; RQ2 image+sensor vs image-only → D2 transfer-test design (training itself is next plan, correctly excluded); §§9/10/15/21/22 → Global Constraints + manifest schema + no-bulk-download gate. Gap: none in registry scope.
2. Placeholder scan: no TBD/TODO/"appropriate handling"; exact IDs, revisions, sizes, license strings, file paths, commands included. `pip install` sized as gate, not hidden.
3. Type consistency: `manifest.json` keys identical in Task 2 producer and Task 3 consumer (`dataset, hf_id, revision, splits, license, downloaded_at`); test asserts same keys.

---

## Status Addendum — audit 2026-09-10 (plan scope DONE, work continued beyond)

Original Tasks 1–4 VERIFIED DONE on disk (re-ran 2026-09-10 with `~/.venvs/neurocrop`, `/tmp` venv wiped):
- Task 1: `data/DATASETS.md` exists with all required tokens (`mohanty/PlantVillage`, `geraldmc/plantdoc-full`, `License`, `Splits`, `Risks`, `Citation`, `leaf_id`, `CC BY-SA 3.0`, `CC BY 4.0`) — PASS.
- Task 2: `scripts/fetch_datasets.py --help` exit 0 with `--dataset` — PASS. Note: `plantvillage` config pinned to `default` with fallback (HF renamed `color` → `default`).
- Task 3: `data/plantdoc-tiny/manifest.json` = 164 train, `CC BY 4.0` — PASS.
- Task 4: `neurocrop_readme.md` §§25.5–25.7 logged registry + follow-ons; full sensor suite still green.

Beyond-plan work (separately approved, all on disk — see `neurocrop_readme.md` §§25.6–25.8):
- Bulk PlantVillage: `data/plantvillage/data.zip` 2.18 GB + `images/raw/color/` 54,305 files / 38 dirs / 918 MB.
- Leaf splits: `scripts/make_leaf_splits.py` + `tests/test_leaf_splits.py` (3/3) → `data/plantvillage/leaf_splits.json` train 37,997 / val 8,129 / test 8,179, 0 overlap.
- CNN baseline: `scripts/train_baseline.py` + `tests/test_baseline_smoke.py` → `run_baseline_tomato/` best val_acc 0.9846, held-out test acc 0.9740 (2,734 imgs).
- SNN: `scripts/train_snn.py` (snnTorch LIF) + `tests/test_snn_smoke.py` → `run_snn_smoke/` val_acc 0.5938 DONE; `run_snn_tomato/` full run killed TWICE by host WSL restarts (~19:14, ~19:41 UTC; journal shutdown signatures, no code bug) → script hardened (per-epoch `best_snn.pt` + `checkpoint_last.pt`); pilot `run_snn_pilot/` PROVED checkpoint path. 6-hour plan (user-approved, standing heavy-compute permission): 5 epochs × T=15 × batch 16 × img 128 (batch 32 OOM-certain at 7.7/7.8 GB; T cut 25→15 keeps 5-epoch parity with CNN) — relaunched ~19:53 UTC (PID 753). First full run did all 5 epochs but diverged ep5 + a `.cpu()`-aliasing bug overwrote the 0.35 best (fixed with `.clone()`); CNN test verified 0.9740; LR probes picked 3e-4; full re-run PID 2352 in progress. See readme §§25.8–25.9.
- DONE 2026-09-11: re-run finished all 5 epochs, best val 0.7091, held-out test 0.7121 (clone fix verified end-to-end). CNN 0.9740 vs SNN 0.7121 on same splits. See readme §25.10.
- TRANSFER DONE 2026-09-11 (registry D2 design): plantdoc-full downloaded (2,578 rows, upstream 2,342/236 in-column); no-retraining transfer on 69 tomato test imgs — CNN 0.2609, SNN 0.1449; blights transfer, spots/molds don't. See readme §25.11.
- OBJ-2 POC DONE 2026-09-11 (beyond registry scope): `scripts/spike_encode.py` + 6 TDD tests (suite 23/23) — 9-sensor + image pixel-rate coding → unified [T,265] spikes + sparsity stats; proven on real sensor row + real tomato leaf. See readme §25.12.
- FINE-TUNE DONE 2026-09-11 (RQ2 second numbers): `scripts/finetune_transfer.py` + 3 TDD tests — PlantDoc-train only (611/66); transfer test CNN 0.2609→0.4638, SNN 0.1449→0.2029. See readme §25.13.
- SENSOR-SNN DONE 2026-09-11 (Obj-3/4 path): `scripts/train_sensor_snn.py` + 3 TDD tests (suite 29/29) — bridge windows → EVENT/NORMAL, best val F1 1.00 on 2 pos windows (pipeline proof, not a claim). See readme §25.14.
- EARLY-WARNING DONE 2026-09-12 (Obj-4): `scripts/early_warning.py` + 3 TDD tests — lead-time protocol on 5-onset ramp bridge; model scores 0,165,0,0,0 min (protocol works, model memorized one spike — retrain on multi-event data is next). See readme §25.14b.
- RETRAIN FIXES IT 2026-09-12: RAMP-aware retrain (665 windows/80 pos, val F1 0.63) → leads 75,90,75,30,90 min on all 5 events, abrupt control 0, FAR trade-off 4.3%→10.8% stated. See readme §25.17.
- FUSION ARCH DONE 2026-09-12 (Obj-3): `scripts/fusion_snn.py` + 3 TDD tests — frozen branches, consistency proven, head untrained (no paired labels; no fabricated numbers). See readme §25.18.
- RECTIFY + REORG DONE 2026-09-12: dead venv paths fixed, stale lines fixed, suite 43/43, repo reorganized (archive/ for superseded runs+logs, junk deleted). See readme §25.19.
- PAR GUARD + CROP BLOCKS 2026-09-12: `par_night_threshold: 20.0` (TDD 3/3, false-WATCH 63→59, recall intact); rice/cotton downloads honestly blocked (no license / broken data / login wall). Suite 44/44 with PAR tests. See readme §25.20.
- PER-CROP THRESHOLDS 2026-09-12: Potato pct 15% + leaf abs 85.0 (evidence-derived, fallback global; fixed evaluate.py crop blindness); false-WATCH 59→38, all remaining are daytime PAR volatility. Suite 45 fast PASS. See readme §25.21.
- OFFLINE-MSGS DONE 2026-09-11 (Obj-6): `scripts/offline_msgs.py` + 5 TDD tests (suite 34/34) — store-and-forward queue, ≤160-char packs, EN/HI/MR/JA renders (+TE retained). See readme §25.15.
- EDGE-BENCH + SURVEY DONE 2026-09-11 (Obj-5/Obj-1): `scripts/edge_bench.py` — CPU CNN 26ms/img vs SNN 152ms/img (sparsity pays only on neuromorphic HW); cotton/rice candidates as D3/D4 SURVEY entries in registry (no downloads). See readme §25.16.
- Env note: use persistent `~/.venvs/neurocrop` (`torch 2.14+cpu`, `snntorch 1.0.0`); `/tmp/opencode/neurocrop-env` is ephemeral.
