# Results (draft chapter, 2026-12-22)

Draft for the thesis results chapter. Every number comes from a result file in `runs/`, named next to
it; figures are made by `python scripts/make_figures.py` from the same files. Two kinds of evidence
are kept apart throughout: **measured** (real readings, real photos, real laptop) and
**semi-synthetic** (real readings with a stress pattern added). Nothing here was tested on the
physical sensor nodes yet; that is the pilot (`docs/pilot-plan.md`).

## 1. Leaf disease and pest recognition from photos (Objectives 1 and 3, RQ1)

A ResNet-18 trained on PlantVillage lab photos and adapted to field photos (PlantDoc and TOM2024
training splits) was converted to a spiking network (integrate-and-fire neurons, 99.9th-percentile
normalisation, 256 timesteps). On held-out test photos (Figure 3, `runs/run_field_eval_conv_p999_T256/`,
`runs/run_field_eval_rn18_tom/`):

| Test set | Standard network | Spiking network |
|---|---|---|
| TOM2024 field photos (n = 234) | 92.3 % | 88.5 % |
| PlantDoc field photos (n = 69) | 53.6 % | 49.3 % |
| PlantVillage lab photos (n = 2,734) | 98.1 % | 95.6 % |

The spiking network keeps most of the standard network's accuracy but is 3–4 points lower on every
set. Fewer timesteps cost accuracy: accuracy keeps rising up to 256 steps, so stopping early does not
help (`runs/run_early_exit/`). PlantDoc photos (cluttered backgrounds, several leaves) remain hard for
both networks; with n = 69 the PlantDoc figure has a wide uncertainty.

**Robustness to poor phone photos** (Figure 4, `runs/run_photo_robustness/`). Accuracy holds under
heavy JPEG compression and off-centre crops, falls 6–8 points with blur, low resolution or rotation (TOM2024),
and falls most for dark (−15 points on TOM2024) and overexposed photos (−11 points).

**Retraining with wider lighting did not help enough.** A copy of the photo model was retrained with stronger
brightness and contrast changes (`finetune_field.py --light-aug`, `runs/run_field_rn18_tom_light/`). The choice was made on
the validation photos only, with a rule fixed beforehand: replace the live model only if clean accuracy drops by no more
than 1 point and the dark and overexposed results improve. On validation, dark TOM2024 photos improved from 0.682 to 0.788
and overexposed PlantDoc photos from 0.409 to 0.515, but clean PlantDoc accuracy fell from 0.561 to 0.485. The live model
was therefore kept. The test photos, scored afterwards only for the record, show the same pattern (overexposed TOM2024
0.774 → 0.880; clean 0.885 → 0.880 and 0.493 → 0.478). Evidence: `runs/run_photo_robustness_val_current/`,
`runs/run_photo_robustness_val_light/`, `runs/run_photo_robustness_light/`. The practical answer stays the same: take
photos in shade or daylight, and let the 0.6 confidence gate refuse doubtful ones.

**Speed.** One photo takes 0.9 s on the laptop GPU and 8–12 s on its CPU (`runs/run_photo_latency/`).

## 2. Early stress warning from sensor readings (Objective 4, RQ3, H₀/H₁)

**Model.** A small spiking network (8→64→32→2 leaky integrate-and-fire neurons, 2,722 weights) reads
eight 15-minute windows of the four sensors. Its input is the **change against the same time
yesterday**, turned into ON/OFF spikes by send-on-delta coding with thresholds learnt for each site
during a 7-day baseline week. An alert is sent when P(stress) ≥ 0.99 for 2 consecutive windows, at
most once per 6 hours per zone.

**Simulation first** (`runs/run_ew_compare/`, `runs/run_ew_calibrate/`). On 11 simulated weeks the
first spiking model warned 4.9 of 5 stress events on average, 113 minutes before onset, but so did a
standard network on raw values (99 minutes) with fewer false alerts. Abrupt events cannot be warned
(lead 0), as expected.

**Real sensors exposed the simulation's limits** (`runs/run_ew_real/`). On a real greenhouse dataset
(Autonomous Greenhouse Challenge 2019, CC0; 6 compartments × 166 days), the simulation-trained model
raised about 33–38 false alerts per week on healthy crops. The normal morning warm-up looks like heat
and dry-air stress, and simulated CO₂ was much flatter than real CO₂.

**Trained on real background readings** (`runs/run_ew_adapt/`, Figures 1–2). Trained on 4
compartments with the stress pattern added on top of their real readings, and tested on the other 2
compartments and later dates (3 training seeds):

| Method | False alerts/week | Warned: full-size | half-size | slow 12-h | Mean lead |
|---|---|---|---|---|---|
| Spiking network (live model) | **0.22** | **100 %** | **98 %** | 75 % | 58 min |
| Standard network, same spike input | 0.27 | 99 % | 98 % | 72 % | 79 min |
| MLP, raw changes | 1.55 | 91 % | 53 % | 58 % | 71 min |
| Logistic regression, raw changes | 2.71 | 85 % | 62 % | 97 % | 67 min |
| GRU, raw changes | 4.53 | 91 % | 78 % | 96 % | 80 min |
| Previous model (simulation-trained) | 38 | 79 % | 78 % | 81 % | 101 min |

The spiking network meets the design target (at most 1 false alert per week, at least 80 % of stress
warned). But **a standard network given the same spike input does equally well**: the improvement
comes from the input design (24-hour change, send-on-delta spikes, per-site thresholds, training on
real background readings), not from spiking neurons. On early identification, H₀ (no significant
advantage of SNNs over conventional AI) is therefore **not rejected**.

**What it cannot see.** Slow stress is its weak point: 75 % of 12-hour build-ups are warned, and a
slow soil-only drought is mostly missed: 17–91 % of 1-day and 0–22 % of 3-day droughts
(Figure 5, `runs/run_ew_drought/`). It is a fast-stress detector. A stress that repeats at the same
hour every day becomes "normal" after the first day.

**Covering slow drying with a plain rule.** A separate soil-dryness rule now runs next to the SNN: it
alerts when soil moisture falls below 70 % of the zone's normal level (the median of its readings 3–10
days earlier), and treats a sudden drop as a sensor that has come out of the soil. Its settings were
chosen with at most one false alert a month allowed, on the 4 training greenhouses and a simulated
hand-watered pot. On the 2 unseen greenhouses it warned every drought to 50 % (9–28 h before the
driest point) and 22–44 % of mild ones to 70 %, with no false alerts; on new pot simulations it gave
no false alerts and warned 100 % of droughts in pots watered daily (25 h before wilting) and 78 % in
pots watered every 2 days (Figure 5, `runs/run_ew_soil_rule/`). A first setting (80 % of normal)
warned more but gave up to 1.6 false alerts a week on pots watered every 2 days. This is a threshold
rule, not an SNN result: it shows that the system as a whole covers slow drying, not that the SNN does.

**Sensor choice.** With a cheaper DHT11 (whole-number readings, humidity ≥ 20 %) the model still
works (0–0.27 false alerts/week, 100 % full-size stress warned) but misses more slow build-ups
(8–100 % vs 50–100 %) (`runs/run_ew_dht11/`). The DHT22 was kept.

## 3. Joint photo and sensor network (Objective 3, RQ2)

One spiking network reading leaf-photo features and the zone's sensor window was trained on
**simulated** photo–sensor pairings. Over 5 seeds, accuracy changed from image-only to joint:
TOM2024 88.3 ± 2.5 → 90.0 ± 1.6 %, PlantDoc 44.9 ± 4.0 → 47.8 ± 4.3 %, lab 97.0 → 97.4 %
(`runs/run_multimodal_snn/`). The gain is small and appeared in only 3 of 5 seeds, so it is not
shown to be real. RQ2 needs real paired data, which the pilot collects.

## 4. Low power and neuromorphic readiness (Objective 5, RQ4)

| What | Result | Evidence |
|---|---|---|
| Theoretical energy per sensor check (45 nm operation costs) | SNN 1.4 nJ, equally accurate ANN 19 nJ, GRU 127 nJ | `runs/run_ew_compare/` |
| Measured on the laptop (battery discharge, 2 runs) | sensor SNN 7.5–9.7 mJ per check (1.4 ms); photo SNN 73–211 J per photo on CPU; laptop idle 15–19 W | `runs/run_power/`, `runs/run_power_2/` |
| Export to NIR (neuromorphic exchange format) | exported file reproduces the model's outputs (max difference about 10⁻⁶) | `runs/run_nir_export/` |
| 8-bit weights | identical alerts; 2.7 KB instead of 10.9 KB | `runs/run_quantize/` |

The energy advantage of spiking networks is **theoretical**: on a laptop CPU the SNN is slower than
the ANN (1.2 vs 0.03 ms per check) and the measured energy is millions of times the neuromorphic
estimate. The laptop itself (15–19 W idle) dominates the system's energy; the models are cheap
next to it. A real saving needs neuromorphic hardware, which the NIR export prepares for (future
scope, as the proposal states).

## 5. Live system and hardware readiness (Objectives 5 and 6)

- Two-zone live program: serial ingestion, validation, 15-minute rows, both networks, offline
  alerts in Hindi, Marathi, Telugu, English and Japanese on a local page over the laptop hotspot.
  Missing readings are logged as missing, never filled in.
- Emulated ESP32 nodes with injected faults (boot text, broken lines, sensor failures, restarts,
  dropped link): every fault reported correctly; 10-day two-node soak with flat memory
  (189.8 → 192.9 MB) (`runs/run_soak/`).
- Firmware: 0 compiler warnings, 22 % flash (`runs/run_firmware_compile/`); runs in the Wokwi ESP32
  simulator with all checks passing (`runs/run_firmware_wokwi/`).
- Alert translations were machine-drafted, then corrected on 2026-12-22 from a native-speaker review
  (52 strings; reviewer not named); the later rewordings and the new soil-dryness message were checked too
  (`docs/translation_review.csv`).
- Test suite: 102 passed, 9 skipped (skips need CUDA or large datasets).

## 6. Summary against the hypotheses

| Comparison | Finding |
|---|---|
| Disease classification | SNN 3–4 points below the equivalent ANN: no SNN advantage |
| Early identification | SNN equals the ANN given the same spike input; both beat raw-value methods: no SNN-specific advantage |
| Energy | SNN advantage theoretical only (needs neuromorphic hardware) |

H₀ is not rejected on any of the three. The project's contribution is a working low-cost,
offline, multilingual system and an input design (24-hour change, send-on-delta spikes, per-site
baseline) that cuts false alerts on real sensors from 38 to 0.2 per week, with an honest account of
where spiking networks do and do not help.

## 7. Limits

- Sensor stress events are added to real readings, not observed in plants (semi-synthetic).
- A Dutch high-tech greenhouse is not an Indian open field.
- Field photo test sets are small (69 and 234 photos).
- Nothing has yet run on the physical sensor nodes; the pilot will provide the first real-plant
  evidence, as a small case study.
