# NeuroCrop — Handoff Context

**Project:** NeuroCrop — smart-agriculture crop monitoring with Spiking Neural Networks (SNNs)
**Prototype due:** March 2027
**Prepared:** 2026-09-14
**Location:** `/mnt/c/sadik_codes/NeuroCrop`
**Working environment:** WSL2 (kernel 6.1.8.33.2-2), Windows host, project on `/mnt/c/` (DrvFs)

---

> **2026-12-16 update — read this first.** Sections below describe the
> 2026-09-14 state. Since then: 4-sensor schema (air temp, RH, soil moisture,
> CO₂; the 9-sensor order is retired), delta-spike sensor SNN, ESP32 + laptop
> live system (`neurocrop_live.py`, `firmware/`), Windows Python 3.13 as the
> main runtime (WSL venvs only for PCSE/CUDA/spikingjelly). Current status:
> `docs/requirements.md`; hardware: `docs/hardware.md`; changelog: docs/project-history.md §25.31.

## 1. Goal in Detail

NeuroCrop is a field-level smart-agriculture decision-support system that analyzes temporal sensor data from crop zones, detects meaningful anomalies/events, and alerts farmers. It is **decision-support only** — it detects/analyzes, generates alerts, notifies the farmer, but makes **no automatic actuation** (no irrigation control, no hardware control).

**Final deliverable:** A physical hardware prototype by March 2027.

**Architecture (field-level, not plant-per-device):**
```
FIELD
  ├── ZONE N ── sensor nodes / camera
  └── ...
        ▼
 CENTRAL EDGE DEVICE
        ▼
   FARMER PHONE (offline-capable, multilingual)
```

**Core data pipeline:**
Periodic Sensing → Validation → Timestamped Observation → Historical Storage → Compare Current vs Previous → Event Detection → Retrieve Full Context → Future SNN/Risk Analysis → Alert Farmer

**9-sensor fixed vector order** (immutable, in `neurocrop_config.json`):
`air_temp, relative_humidity, soil_moisture, soil_temperature, soil_ph, soil_EC, CO2, PAR, leaf_wetness`

**Scholarship objectives (Obj-1 → Obj-6):**
- Obj-1: Public datasets + sensor data (PlantVillage, PlantDoc, cotton/rice survey, D5 tomato extension)
- Obj-2: Multimodal spike encoding (unified [T,265] spike tensor)
- Obj-3: SNN architecture (visual image SNN + environmental sensor SNN + fusion)
- Obj-4: Early-stage detection via SNN temporal processing
- Obj-5: Low-power edge prototype (latency/size/sparsity tables)
- Obj-6: Offline multilingual alerts (EN/HI/MR/TE/JA, ≤160-char SMS packs, store-and-forward queue)

---

## 2. Where Things Stand Currently

**Phase 1.2 (event context lifecycle)** — DONE & verified (16-row sample: 1 event, BEFORE/EVENT/AFTER windows archived).

**Detector hardening (milestone 1.3a + 1.3b)** — DONE. `% + absolute` change guards, invalid-row exclusion, per-crop Potato thresholds, PAR night/rate guards. Bridge false-WATCH driven from 65.7% → 0; EVENT recall 1.0 maintained. Telugu advisory template added.

**PCSE/WOFOST bridge** — DONE. `pcse_bridge.py` converts daily WOFOST + weather → 96×15-min rows/day via diurnal sine + noise. Dutch/monsoon/typhoon climates supported. 7-day 5-event early-warning bridge built.

**Datasets** — PlantVillage bulk (54,303 images, leaf-grouped splits 37,997/8,129/8,179) on disk. PlantDoc full (2,578 rows, upstream splits) on disk. D5 tomato extension (1,026 verified-new images) downloaded and leakage-audited. Cotton/rice blocked by licenses/logins.

**Models (tomato, 10 classes, same leaf splits):**
- CNN EfficientNet-B0: test **0.9740** / macro-F1 0.970
- Teacher ResNet-18: test **0.9931**
- Surrogate SNN (16.8M params): test **0.7121** / macro-F1 0.641
- Converted SNN (SpikingJelly, ANN→SNN): **0.9835 @ T=512**; robust-norm **0.9627 @ T=128**
- GAP-tiny SNN (72,906 params, 293 KB): test **0.8983** / F1 0.873 — beats big surrogate SNN
- Field transfer (69 field imgs, zero-shot): CNN 0.261, surrogate SNN 0.145, converted SNN 0.319
- Fine-tuned (PlantDoc train): CNN **0.464**, SNN **0.203**

**Sensor-side SNN event classifier** — DONE. Sliding W=8 windows → EVENT/NORMAL. Early warning: **72-min mean lead**, 5/5 synthetic onsets, abrupt-spike control 0.

**Fusion SNN** — Architecture wired (frozen branches + untrained fusion head), wiring proven, **head untrained** (no paired image+sensor labels exist).

**Offline alerts (Obj-6)** — DONE: `scripts/offline_msgs.py`, store-and-forward queue, ≤160-char packs, 5 languages, flush online/offline cycle verified (5/5).

**Edge benchmarks** — DONE: CNN 26.3 ms/img / 4.0M params / 16.3 MB / acc 0.975; SNN 152 ms/img / 16.8M params / 67.3 MB / acc 0.695, spike rate 0.13% output. SNN advantage only pays off on neuromorphic hardware.

**GPU** — RTX 4050 6 GB in WSL; `~/.venvs/neurocrop-cu126` (torch 2.14+cu126) for training/high-T eval; CPU venv for everything green.

**Full test suite:** 43/43 green (last full re-verify after reorg). Reorg complete: superseded runs → `archive/`, smoke dirs disposable.

**Current environment issue (opencode crashing):** OpenCode runs from `/mnt/c/` (Windows DrvFs mount). Evidence shows repeated WSL reboots (`uptime` ~4-6 min, unclean shutdowns every ~10-25 min), killing long GPU/SNN runs. OpenCode log shows `stream error: No payment method` for `gpt-5.4-nano` (title model) — non-fatal, build agent falls back to `muse-spark`. Known upstream issues: `@parcel/watcher` native crash on DrvFs/inotify exhaustion (SIGILL/SIGSEGV), cross-filesystem tool-call hangs, WSL2 bootstrap deadlocks. Workaround used: `OPENCODE_EXPERIMENTAL_DISABLE_FILEWATCHER=true opencode`, or run from native WSL ext4 (`~/` instead of `/mnt/c/`).

---

## 3. All Files Involved

### Core pipeline
| File | Role |
|------|------|
| `neurocrop.py` | Main pipeline: validation, observation, buffer, detect_event, record_active_event, run_pipeline, advisories |
| `neurocrop_config.json` | Config: 9-vector order, validation ranges, event-detection thresholds, per-crop Potato block, advisory templates (EN/HI/MR/TE/JA), PAR guards |
| `docs/project-history.md` | Full project conversation context (§1–25.30), the primary living spec |
| `evaluate.py` | Confusion matrix, false-WATCH rate, EVENT recall report generator |
| `pcse_bridge.py` | WOFOST daily weather → 15-min sensor rows bridge (diurnal + noise + injected events) |

### Scripts (training/eval/utility)
| File | Role |
|------|------|
| `scripts/train_snn.py` | Surrogate SNN trainer (CPU/CUDA, T timesteps, checkpoint/resume, LR, augment) |
| `scripts/train_baseline.py` | EfficientNet-B0 CNN baseline trainer |
| `scripts/train_teacher.py` | ResNet-18 ImageNet-pretrained teacher (for ANN→SNN conversion) |
| `scripts/train_sensor_snn.py` | Sensor-side EVENT/NORMAL SNN (9→64→32→2, W=8 windows) |
| `scripts/finetune_transfer.py` | Fine-tune base weights on PlantDoc tomato-train |
| `scripts/finetune_convert.py` | 99.9% conversion + surrogate fine-tuning at low T |
| `scripts/convert_teacher.py` | SpikingJelly Max-norm ANN→SNN conversion |
| `scripts/eval_snn.py` / `scripts/eval_baseline.py` | Held-out test/val evaluation |
| `scripts/eval_transfer.py` | Field-transfer evaluation |
| `scripts/spike_encode.py` | Unified [T,265] multimodal spike encoding (Obj-2 POC) |
| `scripts/fusion_snn.py` | Fusion architecture proof (frozen branches + untrained head) |
| `scripts/early_warning.py` | Lead-time protocol + metrics |
| `scripts/offline_msgs.py` | Store-and-forward offline advisory queue (Obj-6) |
| `scripts/edge_bench.py` | Edge latency/size/sparsity benchmark (Obj-5) |
| `scripts/make_leaf_splits.py` | Leaf-grouped stratified splits |
| `scripts/fetch_datasets.py` | Dataset fetcher (PlantVillage/PlantDoc) |

### Tests
| File | Role |
|------|------|
| `tests/test_detector_1_3a.py` | Detector hardening (4 tests) |
| `tests/test_robustness_1_3b.py` | Robustness + Telugu (7 tests) |
| `tests/test_dataset_registry_1_3c.py` | Dataset registry (3 tests) |
| `tests/test_leaf_splits.py` | Split integrity (3 tests) |
| `tests/test_baseline_smoke.py` | CNN smoke (1 test) |
| `tests/test_snn_smoke.py` | SNN smoke (1 test) |
| `tests/test_spike_encoding_2_1.py` | Spike encoding (6 tests) |
| `tests/test_early_warning.py` | Early warning protocol (3 tests) |
| `tests/test_offline_msgs.py` | Offline alerts (5 tests) |
| `tests/test_edge_bench.py` | Edge bench (1 test) |

### Data
| Path | Role |
|------|------|
| `data/plantvillage/` | 54,305 extracted images + `leaf_splits.json` |
| `data/plantdoc-full/` | 2,578 rows manifest |
| `data/sim/sample_sensor_readings.csv` / `.json` | 16-row synthetic test set |
| `data/sim/pcse_bridge_readings.csv` | 288-row bridge sim (injected event) |
| `data/sim/earlywarn_bridge.csv` | 7-day 5-onset early-warning set |
| `step3_wofost_potato_wlp.csv` | 97-day WLP WOFOST output |
| `runs/run_output/` | Live pipeline output dependency |
| `archive/` | 17 superseded run dirs + logs |

### Docs
| File | Role |
|------|------|
| `docs/requirements.md` | Requirements record (Obj-1→6 status, acceptance criteria, env/hardware specs) — **the proposal/objectives source of truth** |
| `docs/panel-brief.md` | One-page scholarship panel brief (numbers, honest limits, ask) |
| `docs/hardware-readiness-audit.md` | Hardware audit |
| `docs/superpowers/plans/` | Phase-2 dataset registry plan |

### Environment (outside repo)
| Path | Role |
|------|------|
| `~/.venvs/neurocrop` | CPU venv (persistent) — pipeline, tests, evals |
| `~/.venvs/neurocrop-cu126` | CUDA venv — gradient training + high-T eval |
| `~/.pcse/pcse.db` | PCSE parameter DB |
| `~/.config/opencode/opencode.jsonc` | OpenCode config (superpowers plugin) |
| `~/.local/share/opencode/log/opencode.log` | OpenCode crash log |

---

## 4. What Failed and Why

### A. OpenCode crashes on `/mnt/c/` (DrvFs) — environment, not code
- **Symptom:** WSL reboots every ~10–25 min (`unclean shutdown`, `uptime` resets), killing long-running GPU/SNN training. Process gone, `runs/run_snn_tomato/` empty, logs stuck at header.
- **Root cause:** OpenCode running on a Windows mount (`/mnt/c/`). Upstream issues documented:
  - `@parcel/watcher` native `subscribe()` SIGILL/SIGSEGV crash on DrvFs/inotify exhaustion (GitHub #16610, #32930) — kills the TUI.
  - Cross-filesystem agent tool-call dispatch hangs (read tool hangs on `/mnt/c/`, tool-call dispatch deadlocks).
  - WSL2 bootstrap deadlock during init (#46142).
- **Workarounds used:** `OPENCODE_EXPERIMENTAL_DISABLE_FILEWATCHER=true opencode`; run from native WSL ext4 (`~/`). No code change fixes this.

### B. Checkpoint aliasing bug (fixed)
- `best_state = {k: v.cpu() ...}` — `.cpu()` on CPU tensors returns self (no copy), so `best_state` aliased live params. Final collapsed epoch-5 weights overwrote epoch-1 best in `train_snn.py` AND `train_baseline.py`.
- **Fix:** `.detach().cpu().clone()` in both trainers + eval scripts. Verified end-to-end.

### C. SNN surrogate low-T recovery failed (honest negative)
- `finetune_convert.py`: 99.9% conversion then surrogate fine-tuning at T=16/64 on PlantDoc-train (611 imgs). Transfer 0.246–0.304, does **not** beat zero-shot high-T (0.319 @ T=512). Rate codes at T≤64 too coarse for 611-image fine-tuning.
- **Verdict:** Deployable-accurate (≥0.95 at low T) stays open; needs more data or hybrid recipes, not blind reruns.

### D. Augmented 10-epoch SNN underperformed (honest negative)
- `run_snn_tomato_aug/`: 10 epochs + augment, LR 3e-4 → best val 0.606, test 0.605. **Worse** than plain 5-epoch run (0.712). Augmentation destabilized late training.

### E. MaxPool ANN→SNN conversion failed (honest negative)
- Direct MaxPool net conversion → 0.149 (rate-coding equivalence needs AvgPool). AvgPool-surgery-without-retrain → 0.03. Only retrained-avgpool teacher converts cleanly.

### F. Blocked objectives (external dependencies, not code bugs)
- Cotton/rice training data: logins/licenses (Mendeley, IEEE Dataport restricted, HF card no license) → **not downloaded** (honored no-bulk-download-without-license rule).
- Indian field collection (cotton/Toor/Bajra/Jowar): blocked by KVK consent.
- Paired image+sensor+outcome rows: blocked by field pilot.
- Fusion head training: blocked by paired data.
- Pi/Jetson measured run, neuromorphic deployment, joules/inference: blocked by hardware.
- Farmer validation of translations: blocked by humans.
- Real radio last hop: blocked by GSM/LoRa hardware.

---

## 5. Next Step

### Immediate (this session)
1. **Resolve the opencode crash environment first** — before any coding, move work off `/mnt/c/`:
   - Clone/copy the repo into native WSL ext4 (e.g. `~/neurocrop/` or `~/code/NeuroCrop/`) — per WSL docs recommendation ("For the smoothest experience, consider cloning/copying your repo into the WSL filesystem").
   - Or launch with `OPENCODE_EXPERIMENTAL_DISABLE_FILEWATCHER=true opencode` to bypass the file watcher.
   - This prevents WSL reboots from killing long GPU training runs.

2. **Decide scope based on `docs/requirements.md` acceptance criteria** (Section 6 below). The unmet acceptance criteria are:
   - `≥0.90 at deployable latency` — open (low-T recovery stalled at 0.246–0.304 transfer)
   - Field-pilot validation — open
   - Hardware-measured efficiency — open
   - Farmer-accepted alerts — open

### Recommended sequencing
- **Short-term:** Document all honest negatives (already done in docs/project-history.md §25.x). Freeze the current model scoreboard: CNN 0.9740 / surrogate 0.7121 / converted 0.9835 / GAP-tiny 0.8983.
- **Medium-term:** Secure field pilot access (KVK/farmer partners, India tomato/cotton; Japan rice/greenhouse tomato) — this is the single blocker for Obj-3 fusion head, Obj-4 real validation, Obj-6 farmer validation, and acceptance criteria.
- **Long-term:** Pi/Jetson bench rig + neuromorphic hardware for Obj-5 joules/inference and March 2027 prototype.

**Do NOT** launch another blind 3–6 h full SNN training run until host stability (WSL reboot cadence) is confirmed — two identical environment kills already occurred.

---

## 6. Does Our Product Need All This? (Audit vs Proposal Objectives)

**Source of truth:** `docs/requirements.md` (Obj-1 → Obj-6, status marks ✅ met | 🟡 partial | ❌ open).

| Objective | Status | Assessment |
|-----------|--------|------------|
| Obj-1 Datasets + sensor data | 🟡 Partial | PlantVillage, PlantDoc, D5 done ✅. Cotton/rice blocked by license/login ❌. Indian field collection blocked ❌. Paired image+sensor+outcome blocked ❌. **Needed for fusion head + real validation — but cotton/rice can be deferred; tomato + potato suffice for the core claim.** |
| Obj-2 Multimodal spike encoding | ✅ Met | Unified [T,265] POC done. Learned encoding (CNN-feature→spike) is open but not blocking. |
| Obj-3 SNN architecture | 🟡 Partial | Image SNNs ✅ (0.984 converted), sensor SNN ✅, fusion wired ✅, **fusion head NOT trained** (blocked by paired data). Architecture proven; training needs field pilot. |
| Obj-4 Early detection | 🟡 Partial | Protocol + metrics ✅ (72-min mean lead, 5/5 synthetic). Real pre-symptom validation blocked ❌ (field pilot). |
| Obj-5 Low-power edge | 🟡 Partial | CPU/GPU tables ✅. Pi/Jetson measured ❌, neuromorphic ❌, joules/inference ❌ (all hardware-blocked). |
| Obj-6 Offline alerts | 🟡 Partial | Templates + queue + packs ✅ (5 languages). Real radio ❌, farmer validation ❌ (human-blocked). |

### Honest answer to "do we need all of this?"

**No — not everything needs to be built now.** The scope expanded well beyond the minimum viable for a March 2027 prototype:

**Built but arguably beyond minimum scope:**
- Bulk PlantVillage (54K images) + full leaf splits — justified for Obj-1/D1, but cotton/rice equivalents remain blocked.
- 10-epoch augmented SNN run — **produced a negative result** (underperformed); not needed for the deliverable.
- MaxPool conversion attempt — **negative result**; only AvgPool path is deployable.
- Low-T surrogate fine-tuning — **negative result**; stalled at 0.246–0.304 transfer.

**What is genuinely needed to meet acceptance criteria (`docs/requirements.md §5`):**
1. Sensor pipeline: 1/1 events, 0 false-WATCH — ✅ DONE.
2. Lab accuracy ≥0.95 — ✅ DONE (converted SNN 0.984).
3. Honest field numbers reported — ✅ DONE (transfer + fine-tuned, both models).
4. `≥0.90 at deployable latency` — ❌ OPEN — this is the critical gap; low-T recovery stalled.
5. Field-pilot validation — ❌ OPEN — single biggest blocker.
6. Hardware-measured efficiency — ❌ OPEN — needs Pi/Jetson rig.
7. Farmer-accepted alerts — ❌ OPEN — needs humans.

### Recommendation
**Scope down to what unlocks the acceptance criteria:**
- Keep the working sensor pipeline + lab-accurate converted SNN (already done).
- **Do not** chase more SNN architecture variants (augmentation, low-T recovery, MaxPool) without paired field data — diminishing returns already demonstrated.
- **Prioritize:** field pilot access (KVK consent) + Pi/Jetson bench rig. These unblock Obj-3 fusion, Obj-4 real validation, Obj-5 hardware numbers, Obj-6 farmer validation, and acceptance criteria 4–7.
- Datasets beyond tomato/potato (cotton/rice) can wait — they are blocked by licenses anyway and not required for the tomato prototype.

**Bottom line:** The product does **not** need every variant built. It needs: (1) the working sensor pipeline, (2) one deployable-accuracy model at low latency, (3) field pilot data, (4) edge hardware measurements. Everything else is optional research scope.

---

**Next coding session should start at:** `docs/project-history.md` §25.30 (final state), then address the opencode crash environment (move off `/mnt/c/`), then decide on field pilot / hardware per Section 6.
