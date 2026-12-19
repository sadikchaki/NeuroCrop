# NeuroCrop Dataset Registry (Phase-2 prep, 2026-09-10)

## D1 — PlantVillage (PRIMARY, proposal Phase-1 CNN baseline)
- Type: REAL DATA — lab/controlled-condition leaf images. NOT field data.
- Source: canonical Mendeley `https://data.mendeley.com/datasets/tywbtsjrjv/1`; HF mirror `mohanty/PlantVillage` config `color`; papers Hughes & Salathé 2015 `arXiv:1511.08060`, Mohanty et al. 2016 `Frontiers in Plant Science 7:1419`.
- License: CC BY-SA 3.0 (HF card; Mendeley copy states CC BY 3.0 — treat as Share-Alike to be safe; attribute Hughes/Salathé/Mohanty).
- Size: 54,303 images, 38 classes, 14 species, 256×256 RGB. Download ≈ 828 MB (TFDS) / ≈ 2.0–2.2 GB via HF. Disk plan: 3 GB under `data/plantvillage/`.
- ON DISK (verified 2026-09-10): `data.zip` 2.18 GB (163,034 entries: color+grayscale+segmented, zip test OK); extracted `images/raw/color/` only = 54,305 files across 38 class dirs (52,803 `.JPG` + 1,500 `.jpg` + 1 `.jpeg` + 1 `.png`; 918 MB).
- Splits: HF ships train 43,596 / test 10,709 BUT image-random, not leaf-grouped. OUR rule: rebuild stratified 70/15/15 grouped by `leaf_id` (same physical leaf never in two splits) → record exact counts in `data/plantvillage/manifest.json`. Eval: accuracy/precision/recall/F1 + confusion (§15); tomato subset reported separately.
- OUR SPLITS (verified 2026-09-10, `leaf_splits.json`, seed 42): train 37,997 / val 8,129 / test 8,179 = 54,305; leaf overlap 0/0/0; all 38 classes in train; tomato images 12,707/2,719/2,734 = 18,160. Finding: all 54,305 uuid prefixes unique (1 shot per uuid), so grouping is vacuously safe — no multi-shot leaves in color set; the guard stays for future data.
- Tomato overlap (matches our sensor demo crop): 10 classes — Bacterial_spot, Early_blight, Late_blight, Leaf_Mold, Septoria_leaf_spot, Spider_mites Two-spotted, Target_Spot, Yellow_Leaf_Curl_Virus, mosaic_virus, healthy.
- Risks: lab lighting/background → poor field transfer (PlantDoc paper shows up to 31% error gap). Mitigate with D2 field test. Some mirrors add `Background_without_leaves` (TFDS drops it — we drop it too).
- Citation: Hughes, D.P. & Salathé, M. (2015) `arXiv:1511.08060`; Mohanty, S.P. et al. (2016) `Frontiers in Plant Science 7:1419`.

## D2 — PlantDoc (FIELD TRANSFER TEST, RQ2 support)
- Type: REAL DATA (noisy) — web-scraped field-condition images with bounding boxes.
- Source: upstream `https://github.com/pratikkayal/PlantDoc-Dataset` (Singh et al., CoDS-COMAD 2020, IIT Gandhinagar); HF mirror `geraldmc/plantdoc-full` rev `v0.1.0`; tiny smoke `geraldmc/plantdoc-tiny` (164 imgs).
- License: CC BY 4.0 (upstream + mirror). Attribute Singh/Jain/Jain/Kayal/Kumawat/Batra + mirror.
- Size: 2,578–2,598 images, 28 classes, 13 species; upstream train ≈2,251–2,342 / test ≈231–236 (mirror: 2,342/236). Download ≈ 908 MB. Heterogeneous resolution 189–4000 px, lighting, backgrounds — by design.
- Tomato overlap: yes (multiple tomato disease classes; exact list pinned at download time in manifest).
- Splits: keep upstream train/test intact for comparability; report PlantVillage-trained model transfer accuracy on PlantDoc test WITHOUT retraining first (honest field gap), then fine-tune as second number.
- Risks: web-scraped, no pathologist supervision (FieldPlant critique), possible mislabels + some lab-like images, tiny per-class test sets → wide confidence intervals. Never claim SOTA from this alone; keep PlantVillage primary.
- Citation: Singh, D. et al. (2020) PlantDoc, Proc. 7th ACM IKDD CoDS & 25th COMAD, pp. 249–253.

## D3 — Cotton candidates (SURVEY ONLY, not downloaded, 2026-09-11)

- C1 (recommended): Mendeley `t9hgvk2h9p` v1 (2025, Ripon et al., Data in Brief) — 1,373 original + 4,963 augmented, 5 classes (Alternaria, Bacterial Blight, Fusarium Wilt, Verticillium Wilt, healthy). License: **CC BY 4.0 explicit**. Mobile-phone field captures.
- C2 (Obj-4 fit): Mendeley `74jsdxtmx2` v1 (2025, D Y Patil Institute, India) — 4 classes + **severity levels (mild/moderate/severe/critical)**. License: **CC BY 4.0 explicit**. Severity staging is the closest public proxy for early-detection work.
- C3 (field-realistic): SAR-CLD-2024, Mendeley `b3jy2p6k8w` v2 — 2,137 expert-supervised field images, 7 classes (blight, curl virus, pests, healthy), NCRI Gazipur. License: UNVERIFIED (check before download).
- Kaggle sets (Bhoi 1951, D1 2400/6, D2 1710/4): license unclear, deprioritized.

## D4 — Rice/paddy candidates (SURVEY ONLY, not downloaded, 2026-09-11)

- R1 (recommended): HF `Project-AgML/paddy_disease_classification` (Paddy Doctor, Petchiammal et al. 2022) — 10,407 images, 10 classes, ~820 MB, AgML-indexed. License: VERIFY on card before download.
- R2 (license-clean): HF `LeafNet75/Rice-Disease-Classification-Dataset` — 4,078 rows, 4 classes (Brown Spot, Healthy, Leaf/Neck Blast), ~2 GB. License: **Apache-2.0 explicit**.
- R3 (largest, skewed): HF `minhhungg/rice-disease-dataset` — 37,978 images, 21 classes (disease+pest+nutrient), Vietnam origin, 37.6× imbalance. License: Apache-2.0. Note origin/imbalance before use.
- Rule: download exactly ONE cotton + ONE rice set after license check + user go-ahead; tomato pipeline (D1/D2) stays the evaluation reference.

## D5 — Tomato field extension (DOWNLOADED, leakage-audited, 2026-09-13)

- Source: GitHub `ai-agriculture-circuits-and-systems/tomato_leaf_disease` (10,584 imgs, same 10 classes, 256×256 RGB). License: **CC BY 4.0** (LICENSE file vendored as `data/tomato-field/LICENSE-CC-BY-4.0.txt`).
- Leakage audit (filename match vs ALL PlantVillage splits): 9,558/10,584 are reshuffled PlantVillage files — including **1,416 of our TEST images**. Naive merge = test leakage. REJECTED.
- Kept: `data/tomato-field/clean_train_extra.json` = **1,026 genuinely-new images** (filename absent from train/val/test), train-only use. Skewed: mosaic_virus 665 (our rarest class — welcome), Leaf_Mold 196, Early_blight 150; 5 classes add 0.
- Rule: clean list only, never touch val/test membership.

## D6 — TOM2024 tomato field photos (DOWNLOADED 2026-12-16, field adaptation)

- Source: Appiah, Hackman, Diallo, Ogunjobi et al., **TOM2024**, Mendeley Data, DOI 10.17632/3d4yg89rtr.1. License: **CC BY 4.0** (verified via Mendeley API; attribution required in any publication). Zip kept at `data/tom2024/tom2024.zip` (1.48 GB, 3 crops).
- Field photos taken on farms in Burkina Faso by extension officers (Samsung phones, 2022–23), varied light/backgrounds.
- Used: 4 tomato classes that map 1:1 to our labels: healthy_leaf 782, alternaria (= early blight) 322, late blight 74, mite 390 (**approximate** mapping to two-spotted spider mite: West African "mite" can be red spider/russet mite). Extracted to `data/tom2024/images/`.
- Split: `data/tom2024/split.json` by **capture day** (timestamp in file name), shared across classes, so no photo session spans splits (session-leakage rule, arXiv 2610.06369): train 1,070 / val 264 / test 234 (`scripts/prep_tom2024.py`).
- Not used: virosis (cannot map to a specific virus), pests (Helicoverpa, Tuta), fruit/physiological classes.

## D7 — Real paired image + sensor data (CANDIDATE, not downloaded)

- LG AI Research Crop Disease Diagnosis (CDD, Dacon competition 235870): greenhouse crops incl. tomato, every image with its own environment CSV (temperature, humidity, CO₂, …). Needs a Dacon account + acceptance of competition terms → **user action**.
- Caution: arXiv 2610.06369 shows CDD sensor values mostly identify the photo session (91.9 % of test images have exact sensor duplicates in train); multimodal gains vanish on session-held-out splits. Any use must split by session and report a timestamp-only baseline.

## D8 — Real greenhouse sensor time series (AGC 2019) — DOWNLOADED 2026-12-17

- Autonomous Greenhouse Challenge, 2nd edition (2019), Wageningen University & Research.
  DOI 10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7 (https://data.4tu.nl/articles/_/12764777/2). Licence **CC0**.
- File `data/greenhouse/agc2/agc2.7z` (8,418,715 bytes, MD5 2a0c7f3332881caef54ca8f4dc60c9a3, verified), extracted in place.
- Cherry tomato, 6 glasshouse compartments (Bleiswijk, NL), 2019-12-16 → 2020-05-30, every 5 min.
  All four NeuroCrop readings are MEASURED: `Tair`, `Rhair`, `CO2air` (GreenhouseClimate.csv) and
  `WC_slab1` (GrodanSens.csv, rock-wool slab water content: a substrate, not soil; ~85 % vs ~20 % field soil).
- Converted by `scripts/prep_greenhouse.py` → `data/greenhouse/agc2_15min/<compartment>.csv` (15-min means of
  valid samples; 95 % of rows complete; incomplete rows left empty, `sensor_status=missing`, never filled).
- No stress/disease labels. Used for: real false-alert rate and semi-synthetic detection (`scripts/ew_real.py`,
  `scripts/ew_diurnal.py`). It is a high-tech greenhouse with CO₂ dosing, a harder setting than the target open field.
- Also downloaded for reference, not used: 4th edition (2024, dwarf tomato, CC BY 4.0,
  DOI 10.4121/fa102772-32db-4b30-bace-12f2016722ce) time series `data/greenhouse/agc4/` (6,014,133 bytes,
  MD5 c4da1b2696c4a1e5ea5744f2482b0f93, verified): has air temperature, RH and CO₂ but no substrate water content.

## Non-goals (registry scope)
- No Indian cotton/Toor/Bajra/Jowar field collection (proposal Phase-3 future scope, needs KVK/farmer consent).
- No CNN/SNN training (next plan after registry). No `neurocrop.py`/config changes.
