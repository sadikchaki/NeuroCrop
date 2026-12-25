# NeuroCrop — Requirements and Objective Traceability (2026-12-16)

Single source of truth for what the prototype must do. The authority is the
original research proposal, *"Low Power Neuromorphic AI Based Smart Crop
Health Monitoring System for Rural Agriculture"*; its objectives are quoted
verbatim below. The 2026-09-14 version of this file is kept at
`archive/superseded/docs_2026-09-14/requirements.md`.

Status: ✅ done and tested | 🟡 partial | ❌ open | 🔧 built, not yet tested on physical hardware.
"Simulated" means PCSE/WOFOST-derived sensor series (`pcse_bridge.py`), not field data.

## 1. Objectives (verbatim) and status

| # | Objective (proposal wording) | Status | Evidence |
|---|---|---|---|
| 1 | "Collect and utilize publicly available crop disease datasets along with agricultural sensor data such as crop images, soil moisture, temperature, humidity, and gas readings for system development and evaluation. Future work may explore the creation of an Indian crop temporal dataset for crops such as cotton, Toor dal, Bajra, and Jowar, etc." | 🟡 | Images: PlantVillage, PlantDoc, D5 and TOM2024 (field phone photos, CC BY 4.0) on disk with licences, used for training and evaluation. Sensors: the schema is exactly the four named readings. Training series are simulated (WOFOST + public weather); since 2026-12-17 a **real public sensor dataset** (D8, AGC 2019 greenhouse, CC0: measured air temperature, RH, CO₂ and substrate water, 6 compartments × 166 days) is used for evaluation (`runs/run_ew_real/`). Own field readings still need the nodes. The Indian temporal dataset is future work, as the proposal says. |
| 2 | "Develop a multimodal spike-encoding approach to convert heterogeneous agricultural data from images and sensors into a unified spiking representation suitable for Spiking Neural Network (SNN) processing." | ✅ | `scripts/spike_encode.py`: delta ON/OFF coding for sensors (used by the sensor SNN), rate coding for images, unified `[T, 4+256]` tensor. Tests: `test_spike_encoding_2_1.py`. |
| 3 | "Design and implement an SNN-based architecture capable of analysing both visual and environmental sensor information for crop health monitoring and disease classification." | 🟡 | Image SNN: converted spiking ResNet-18, field-adapted (held-out field tests: TOM2024 0.885, PlantDoc 0.493 at 256 steps). Sensor SNN: send-on-delta, 2,722 params. Joint image+sensor SNN (`scripts/multimodal_snn.py`) trained and tested on **simulated** pairings only; over 5 seeds the gain over image-only is small and not consistent (+1.7 points TOM2024, better in 3/5 seeds). The live system combines both branches with transparent rules (`scripts/predict_image.py`, `neurocrop_live.py`). A real benefit from fusion cannot be shown until real paired data exists. |
| 4 | "Explore the ability of SNN temporal processing to identify early-stage crop stress and disease indicators before severe visible symptoms appear, enabling timely intervention by farmers." | 🟡 (simulation done) | Send-on-delta sensor SNN vs 5 conventional methods on 11 unseen simulated weeks (`runs/run_ew_compare/`). Over 10 build-up scenarios it warns 4.9/5 events, mean lead 113 min. With the alert rule tuned on a separate validation week (`runs/run_ew_calibrate/`), every event is warned in 9 of 10 scenarios with 0.4 false alerts/week; slow 12-h build-ups are missed. Abrupt control: lead 0. **Real sensor data (D8, `runs/run_ew_real/`): the live model would alert ~33×/week on healthy greenhouse crops** (morning warm-up looks like heat/dry stress; simulated CO₂ was unrealistically flat). Comparing with the same time yesterday + a 7-day site baseline (`runs/run_ew_diurnal/`) cut this to ~9/week. **Fixed 2026-12-18 (`runs/run_ew_adapt/`, now the live default):** the SNN learns 'normal' from real greenhouse readings with the stress pattern added on top; on 2 unseen compartments and unseen dates: **0.22 false alerts/week, 100 % of full-size and 98 % of half-size stress warned before onset (58 min lead), 75 % of 12-h build-ups**. Each zone's first 7 days are its site baseline. Real pre-symptom data: by decision, out of scope for now. |
| 5 | "Develop and test a low-power prototype system using edge computing platforms and neuromorphic-compatible software frameworks, with future scope for deployment on dedicated neuromorphic hardware." | 🔧 | ESP32 firmware + laptop live runner (serial ingestion, two zones, validation, fault/reconnect handling) tested by replay and by an **emulated ESP32** over the same serial code path (faults, dropped link, offline; 1-week soak: flat memory) — software only. Sensor SNN exported to **NIR** (neuromorphic exchange format; file reproduces the model exactly) and runs unchanged with **8-bit weights** (2.7 KB). **Laptop energy measured on battery (2026-12-19, `runs/run_power/`, `runs/run_power_2/`):** sensor SNN 7.5–9.7 mJ extra per check (1.4 ms); photo SNN 73–211 J per photo (9.8–24 s; CPU speed differed between runs). The laptop's own idle draw (15–19 W) is far larger than both models together. ESP32 node power needs the USB meter. |
| 6 | "Design an offline-capable multilingual farmer alert system that can provide infestation alert, crop health notifications and recommendations in regional languages such as Hindi, Marathi, and Telugu with minimal internet dependency." | 🟡 | Alerts in hi/mr/te (+en, ja) with no internet: local page `alerts.html` over the laptop hotspot, store-and-forward outbox, ≤160-char packs; pest classes (spider mite) raise an infestation alert. **Translations corrected and checked by a native speaker on 2026-12-22 (reviewer not named), including the later rewordings and the soil-dryness message.** |

## 2. Research questions (from the proposal)

| RQ | Current answer (honest) |
|---|---|
| RQ1 SNN detects/classifies disease from images + sensor data | Field-adapted converted spiking ResNet-18 (256 steps), held-out field photos: TOM2024 0.885 (234 imgs, 4 classes), PlantDoc 0.493 (69 imgs, 8 classes). The equivalent ANN scores 0.923 / 0.536. The earlier small GAP SNN scored 0.06 / 0.20 on the same tests. |
| RQ2 Visual + sensor beats image-only | **Cannot be answered yet**: needs paired image + sensor + outcome rows from the pilot. |
| RQ3 Early signs before visible symptoms | Simulation: positive (see Obj-4). Real greenhouse sensors + added stress pattern (semi-synthetic): after training on real background, 0.22 false alerts/week and ~100 % of stress warned before onset (`runs/run_ew_adapt/`). Real symptom data needs the pilot. |
| RQ4 Low-power offline system on edge devices "such as Raspberry Pi 5" | Edge compute = ESP32 sensor nodes + laptop (decided 2026-12-16; no Pi; proposal wording unchanged since it says "such as"). Offline operation implemented. Laptop energy measured from battery discharge: ~8 mJ per sensor check, 73–211 J per photo; idle laptop 15–19 W dominates (`runs/run_power*/`). |

H₀/H₁ (SNN vs conventional AI on accuracy, early identification, energy):
- Disease classification: on lab images the SNN scores 0.931 vs a CNN's 0.974, so the SNN is *not* better.
- Early identification (simulation, `runs/run_ew_compare/`): over 10 build-up weeks the SNN warns earliest
  (4.9/5 events, 113 min mean lead) but raises ~3 false alerts/week with the default rule; an ANN
  on raw values warns 4.9/5 at 99 min with 0.06 false alerts/week. Better lead, worse false alarms:
  this does not show a significant SNN advantage.
- Energy (theoretical, 45 nm per-operation costs; not measured): about 1.4 nJ per check for the SNN vs
  19 nJ for the equally accurate ANN (14x less) and 127 nJ for a GRU. On the laptop CPU the SNN is
  *slower* (1.2 ms vs 0.03 ms per check); the saving only appears on neuromorphic hardware.
  Measured on the laptop (battery discharge, 2 runs): 7.5–9.7 mJ per sensor check, millions of
  times the 1.4 nJ neuromorphic estimate, and the ANN was not measured the same way.
- Real greenhouse sensors (`runs/run_ew_real/`): models on raw values hardly alert (0–4/week) but also miss 87–100 % of injected stress (real levels are far from the training ranges); change-based models (SNNs, delta MLP) catch ~100 % but alert 10–35×/week. No method is usable on real data without site adaptation.
- Trained on real background (`runs/run_ew_adapt/`, 2 unseen compartments, 3 seeds): SNN 0.22 false alerts/week, 100 % warned; **the ANN twin with the same spike input is equal** (0.27, 99 %, `runs/run_ew_adapt_mlp_sod/`); conventional models on scaled raw changes are worse (logistic regression 2.7, MLP 1.6, GRU 4.5 false alerts/week, 85–91 % warned). The gain comes from the input design (24-h change, send-on-delta, site thresholds, real-background training), not from spiking neurons.
- Overall: H₀ is not rejected on accuracy or early detection. The energy advantage is theoretical only.

## 3. Sensor architecture (minimum justified by the proposal)

The proposal names four readings: "soil moisture, temperature, humidity, and gas".

| Cat. | Sensor | Decision | Why |
|---|---|---|---|
| A — mandatory | Air temperature (DHT22) | kept | named in Obj-1 |
| A | Relative humidity (DHT22) | kept | named in Obj-1; drives the humid-disease-risk rule |
| A | Soil moisture (capacitive v1.2) | kept | named in Obj-1 |
| A | CO₂ gas (MH-Z19B) | kept | "gas readings" in Obj-1; NDIR, factory-calibrated |
| B — optional | Crop images (phone camera) | kept, manual | photos dropped into `data/live/inbox/<ZONE>/` |
| C — removed | soil temperature | dropped | simulator derived it as air − 1.5 °C (redundant) |
| C | soil pH, soil EC, PAR, leaf wetness | dropped | not named in the proposal; pure noise in the simulator (no stress signal) |

The 9-sensor config is archived at
`archive/superseded/neurocrop_config_9sensor_2026-09-14.json`; old 9-feature
runs are in `archive/old_runs/`. Sensor order is now fixed as
`air_temp_c, relative_humidity_pct, soil_moisture_vwc_pct, co2_ppm`.

## 4. Functional requirements

- [x] Two independent zones, one ESP32 node each, JSON lines on USB serial every 60 s
- [x] Laptop timestamps, validates (range, fault flags, soil-probe disconnect), buckets to 15 min
- [x] Missing/faulty readings stay empty and are reported, **never filled with invented values**
- [x] Lost readings (sequence gaps), node restarts, offline nodes and USB reconnects reported
- [x] Event detection (% + absolute guards, per-crop thresholds) with context capture
- [x] Alert raised at event start, queued once (id-deduplicated), restart-safe
- [x] Early warning from the sensor SNN on the change vs the same time yesterday, after a 7-day site baseline per zone; P≥0.99 for 2 windows, ≤1 alert per zone per 6 h, reason = sensors that moved (previous simulator-only model kept: `--sensor-model runs/run_sensor_snn_sod`)
- [x] Photo classification with confidence gate (<0.6 → "uncertain, retake photo")
- [x] Decision support only: no actuator code anywhere (firmware drives no output pins)
- [x] Emulated ESP32 over the real serial code path: firmware faults, dropped link, offline node (software only)
- [ ] Physical hardware test (🔧 pending parts)
- [x] Native-speaker review of hi/mr/te texts (2026-12-22)

## 5. Data

- Tomato images: 12,707 train / 2,719 val / 2,734 test (leaf-grouped, seed 42) + 1,026 D5 (train-only); PlantDoc 69 field test images.
- Sensor training: `data/sim/earlywarn_bridge.csv` (simulated, 5 ramp events); held-out: `data/sim/earlywarn_holdout.csv` (simulated week 2000-04-20..26, seed 11, never used for training).
- Every row carries `data_origin` (simulation / replay / esp32_live) and live soil readings carry the calibration that produced them.

## 6. Current measured results (all reproducible from files on disk)

| Item | Result | File |
|---|---|---|
| **Live photo model**: converted spiking ResNet-18, field-adapted, 256 steps | TOM2024 field 0.885 (≥0.6 conf: 82 % answered, 96 % right); PlantDoc field 0.493; lab 0.956; ~8 s/photo laptop CPU | `runs/run_field_eval_conv_p999_T256/` |
| Joint image+sensor SNN (simulated pairings), **5 seeds** | image-only → joint, mean ± SD: TOM2024 0.883±0.025 → 0.900±0.016; PlantDoc 0.449±0.040 → 0.478±0.043; lab 0.970 → 0.974. Joint beats image-only in only 3/5 seeds per set: **not a consistent gain**. (First single run, seed 42: 0.880 → 0.906, too optimistic.) Pairings simulated: capability, not real benefit | `runs/run_multimodal_snn/multiseed_summary.json`, `run_multimodal_snn_seed4*/` |
| Photo SNN, early exit (stop when answer stable) | no gain: accuracy keeps rising to 256 steps; best rule = fixed 192 steps: TOM2024 0.868, PlantDoc 0.406, lab 0.943 (vs 0.885 / 0.493 / 0.957). Live stays at 256 | `runs/run_early_exit/early_exit.json` |
| Photo SNN on the laptop GPU (RTX 4050) | 0.9 s/photo at 256 steps (CPU ~8–12 s), same model and accuracy; used automatically when torch has CUDA | `runs/run_photo_latency/gpu_latency.json` |
| Photo SNN, degraded phone photos (TOM2024 / PlantDoc, accuracy) | clean 0.885 / 0.493; messaging-app JPEG 0.889 / 0.449; blur 0.816 / 0.435; 64-px 0.808 / 0.435; rotated 0.829 / 0.478; dark 0.731 / 0.406; overexposed 0.774 / 0.391. Lighting hurts most; the 0.6 gate answers fewer bad photos | `runs/run_photo_robustness/photo_robustness.json` |
| Photo model retrained with wider lighting (validation-only decision) | Validation: dark TOM2024 0.682 → 0.788, overexposed PlantDoc 0.409 → 0.515, but clean PlantDoc 0.561 → 0.485, so the rule (clean within 1 point) fails and the live model is kept | `runs/run_photo_robustness_val_current/`, `runs/run_photo_robustness_val_light/`, `runs/run_photo_robustness_light/` |
| same at 128 steps | TOM2024 0.816, PlantDoc 0.362, lab 0.902; ~4 s/photo | `runs/run_field_eval_conv_p999_T128/` |
| Field-adapted ResNet-18 ANN (conventional) | TOM2024 0.923 (TTA 0.944), PlantDoc 0.536, lab 0.981 | `runs/run_field_eval_rn18_tom/` |
| ANN adapted on PlantDoc only (ablation) | TOM2024 0.145, PlantDoc 0.478, lab 0.984 | `runs/run_field_eval_rn18_pdonly/` |
| Lab-only ResNet-18 (before field adaptation) | TOM2024 0.111, PlantDoc 0.290 | `runs/run_field_eval_teacher_base/` |
| Small GAP SNN field-adapted (negative result) | TOM2024 0.718, PlantDoc 0.130, lab collapses to 0.688 | `runs/run_field_eval_gap_tom/` |
| Max-norm conversion at 64 steps (negative result) | lab 0.235: max-norm needs ~512 steps; 99.9 % norm fixes it | `runs/run_field_eval_conv_T64/` |
| GAP image SNN (previous live model), lab test (2,734) | acc 0.931, macro-F1 0.917, ~97 ms/img CPU; field: TOM2024 0.056, PlantDoc 0.203 | `runs/run_snn_gap/test_metrics.json`, `runs/run_field_eval_base*/` |
| …with confidence ≥0.6 | 94.2 % of photos answered, 95.6 % of those correct | same, `selective_by_confidence` |
| GAP SNN, PlantDoc field (69) | acc 0.203 (Sep weights: 0.174) | `runs/run_transfer_gap_dec05/` |
| CNN baseline, lab test | acc 0.974 | `runs/run_baseline_tomato/` |
| Sensor SNN, send-on-delta (live model) | val F1 0.938, 2,722 params; tuned alert rule P≥0.9 for 2 windows | `runs/run_sensor_snn_sod/` |
| Early warning, live model, held-out week | 5/5 warned, mean 108 min first-firing lead, 2.4 % false windows | `runs/run_earlywarn_sod_holdout/` |
| Early warning on REAL greenhouse sensors (D8, 128 compartment-weeks, no labels) | live model + tuned rule: 33 alerts/week; with 7-day site baseline 18.5; threshold rule 2.0 but catches 1 % of injected stress; raw-value MLP/GRU/logreg 0–4/week but catch 0–13 % | `runs/run_ew_real/ew_real.md` |
| **Live sensor model since 2026-12-18**: SNN on 24-h change, trained on real greenhouse background + added stress (seed 44, chosen on validation), rule P≥0.99 for 2 windows, 6-h cooldown, 7-day site baseline | unseen compartments + dates, 3 seeds: 0.22 ± 0.23 false alerts/week; warned before onset 100 % (full), 98 % (half), 75 % (12-h build-up); lead 58 min. Same data, current previous live model: 38 false alerts/week. Simulated weeks: all events warned in 7/10 build-up weeks; misses short 1-h (3/4 caught), half-size (1/4) and 12-h (0/4) simulated build-ups; 0 false alerts | `runs/run_ew_adapt/ew_adapt.md`, `runs/run_sensor_snn_resid/` |
| ANN twin (same spikes) / conventional models on the same test | MLP on SNN spikes 0.27 false/week, 99 % warned (equal to SNN); logistic regression 2.7, MLP 1.6, GRU 4.5 false/week on scaled raw changes; per-site rule re-tuning from 1 week is worse for every method | `runs/run_ew_adapt_mlp_sod/`, `runs/run_ew_adapt/` |
| Live program with the new model, synthetic 10-day 2-zone replay | no warnings in the baseline week; baselines learnt day 8; Zone 2 warned 75 min before onset with reason (temperature up, humidity down, soil drying); control quiet; DHT gap left empty; restart keeps the baseline. 10-day soak: memory flat | `tests/test_live_site_baseline.py`, `runs/run_soak/` |
| Same, inputs = change vs same time yesterday (first experiment, superseded) | SNN send-on-delta + site baseline: 8.8 ± 1.2 alerts/week, 91 % of injected stress alerted; simulation: 39/44 events warned, 83 min lead | `runs/run_ew_diurnal/ew_diurnal.md` |
| Sensor SNN exported to NIR | file read back + independent simulation: logits identical (max diff 1e-6); with NIR's reset-to-zero rule 99.4 % same decisions | `runs/run_nir_export/` |
| Sensor SNN with 8 / 6 / 4-bit weights (no retraining) | 8-bit: identical alerts (45/55, 73 min, 0.36 false/week), 2.7 KB vs 10.9 KB; 6-bit ≈ same; 4-bit: more false alerts with the default rule | `runs/run_quantize/quantize.json` |
| Live program, emulated ESP32 (socket), 7-day 2-zone soak | 20,160 lines in 37 s, all 1,344 rows; memory flat (190 MB, +0.4 MB); raw log ~4.3 MB/week | `runs/run_soak/soak.json`, `tests/test_fake_esp32.py` |
| SNN vs conventional, 11 simulated weeks × 3 seeds | see Objective 4 and the H₀/H₁ notes in §2 | `runs/run_ew_compare/ew_compare.md` |
| Sensor SNN (delta, previous model) | val F1 0.933, 2,722 params, spike rate 9 % | `runs/run_sensor_snn_delta/` |
| Early warning, held-out simulated week | 5/5 warned, lead [120,105,120,120,90] min, FAR 3.1 % | `runs/run_earlywarn_delta_holdout/` |
| Early warning, abrupt control | lead 0, FAR 1.8 % | `runs/run_earlywarn_delta_abrupt/` |
| Old 9-sensor SNN, same held-out week | 4/5 warned, mean 42 min, FAR 10.6 % | `archive/old_runs/run_earlywarn_v2_holdout_9sensor/` |
| ESP32 firmware build (arduino-cli, esp32 core 4.0.0) | compiles with all warnings on: 0 warnings; 300 KB flash (22 %), 23 KB RAM (7 %). Compile only, not run on a board | `runs/run_firmware_compile/compile_log.txt` |
| Laptop energy, measured from battery discharge rate (2026-12-19, 2 runs, Windows WMI) | idle 15.2 / 18.8 W (stable within each run); sensor SNN +7.1 / +5.5 W over 220k checks → 9.7 / 7.5 mJ per check, 1.4 ms; photo SNN (T=256, CPU) +8.7 / +7.5 W → 211 J at 24 s/photo / 73 J at 9.8 s/photo. A first run was discarded: idle drifted 22→29 W (`runs/run_power_try1_overwritten/`) | `runs/run_power/`, `runs/run_power_2/` |
| DHT11 instead of DHT22 (2026-12-19, live model, 2 unseen real compartments, readings rounded to 1 °C / 1 % and RH clipped to 20–90 %, semi-synthetic stress) | false alerts 0–0.27/week (DHT22: 0–0.4); full-size stress 100 % warned (same); half-size 94–100 % (DHT22 100 %); 12-h build-ups 8–100 % (DHT22 50–100 %). Usable; slow build-ups suffer most | `runs/run_ew_dht11/ew_dht11.json` |
| Slow soil-only drought, live model (2026-12-22, 2 unseen real compartments, soil moisture alone lowered over 1 or 3 days, semi-synthetic) | warned 17–91 % of 1-day and 0–22 % of 3-day droughts; false alerts 0–0.27/week. The model is a fast-stress detector; the pilot plan expects it to stay mostly silent during a pot drought | `runs/run_ew_drought/ew_drought.json` |
| Soil-dryness threshold rule next to the SNN (2026-12-22; chosen with ≤ 0.25 false alerts/week on 4 training compartments + simulated hand-watered pots; tested on 2 unseen compartments, same semi-synthetic droughts, and new pot simulations) | alert below 70 % of the median of the readings 3–10 days earlier; sudden drop → "check the probe" instead. Greenhouse: 0 false alerts/week; droughts to 50 % all warned (9–28 h before the driest point), mild ones to 70 % 22–44 %. Simulated pots: 0 false alerts/week on normal care; droughts warned 100 % (watered daily, 25 h before wilting), 78 % (every 2 days), 100 % (every 3 days, cool). 0 false probe messages. First setting (80 %) replaced: up to 1.6 false alerts/week on pots watered every 2 days. A threshold rule, not SNN evidence | `runs/run_ew_soil_rule/ew_soil_rule.json` |
| Live early warning without the CO₂ sensor (`--no-co2`, 2026-12-24; same 2 unseen compartments, semi-synthetic stress) | CO₂ left empty, never filled. False alerts/week 0 / 0.54 without vs 0 / 0.40 with CO₂; full-size and half-size stress 100 % warned both ways; 12-h build-ups 100 / 54 % vs 100 / 50 %; full-size lead 69 / 67 vs 68 / 65 min | `runs/run_ew_no_co2/ew_no_co2.json` |
| ESP32 firmware in Wokwi simulator (2026-12-18) | boots, prints the expected JSON every 60 s; DHT22 change, soil ADC (GPIO34 pot 0→2033), missing CO₂ reported as null + `err`, `Z` command answered. Simulator only, not hardware | `runs/run_firmware_wokwi/serial_log.txt` |
| Test suite (Windows) | 102 passed, 9 skipped (CUDA / PCSE DB / spikingjelly / HF datasets) | `python -m pytest tests -q` |

Caveat on early warning: training and held-out weeks come from the same
simulator with the same synthetic ramp shape, so the lead time measures the
method, not real crop physiology.

## 7. Constraints (never violated)

- Decision support only; no irrigation or actuator control.
- No fabricated sensor values; no hardware claims before physical tests.
- No test-set leakage; negative results stay reported.
- Hardware scope: 2 zones, ESP32, laptop compute, phone camera, breadboard; no Pi/Jetson/GSM/LoRa.
