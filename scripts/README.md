# scripts/

All scripts run from the repository root (`python scripts/<name>.py ...`). Each one starts with a
docstring that says what it does and gives its exact run command. They sit in one folder on purpose,
because they import each other by module name (for example `from train_sensor_snn import SensorSNN`).

## Data preparation
| Script | Purpose |
|---|---|
| `fetch_datasets.py` | download the registered datasets (see `data/DATASETS.md`) |
| `make_leaf_splits.py` | leaf-grouped 70/15/15 PlantVillage splits (no leaf in two splits) |
| `prep_tom2024.py` | prepare the TOM2024 field tomato photos |
| `prep_greenhouse.py` | real greenhouse sensors (AGC 2019) → 15-min NeuroCrop CSV |
| `make_virtual_scenarios.py` | 10 simulated test weeks, each changing one condition |
| `field_data.py`, `tomato_labels.py` | shared image sources and label mapping (imported) |

## Photo models (leaf disease)
| Script | Purpose |
|---|---|
| `train_baseline.py`, `eval_baseline.py` | CNN baseline (EfficientNet-B0) |
| `train_snn.py`, `eval_snn.py` | spiking CNN trained directly (snnTorch) |
| `train_teacher.py`, `convert_teacher.py`, `finetune_convert.py` | ResNet-18 teacher → converted spiking ResNet-18 |
| `finetune_field.py`, `eval_field.py` | adapt to and test on real field photos |
| `finetune_transfer.py`, `eval_transfer.py` | lab → field transfer tests (PlantDoc) |
| `predict_image.py` | classify one photo and draft the farmer message (used live) |
| `photo_robustness.py` | accuracy on blurred, dark, overexposed, small or rotated photos |
| `early_exit_photo.py` | can the spiking model stop early? (it cannot without losing accuracy) |

## Sensor models and early warning
| Script | Purpose |
|---|---|
| `spike_encode.py` | sensor readings → spikes (send-on-delta, per-site thresholds) |
| `train_sensor_snn.py` | sensor SNN: 8-step windows → NORMAL / STRESS |
| `early_warning.py` | lead time before known stress onsets |
| `ew_compare.py`, `ew_calibrate.py` | SNN vs conventional methods; alert-rule tuning (simulation) |
| `ew_real.py`, `ew_diurnal.py` | first tests on real greenhouse sensors |
| `ew_adapt.py` | the current model: trained on real readings, tested on unseen compartments |
| `ew_dht11.py` | would a cheaper DHT11 sensor still work? |
| `ew_no_co2.py` | does the live model still work before the CO₂ sensor is installed? (yes) |
| `ew_drought.py` | does the live model notice a slow, soil-only drought? (mostly not) |
| `soil_rule.py`, `ew_soil_rule.py` | soil-dryness threshold rule next to the SNN; choose and test its settings |
| `multimodal_snn.py` | one SNN reading photo + sensors together |

## Low power and neuromorphic readiness
| Script | Purpose |
|---|---|
| `edge_bench.py` | latency, size and energy proxy, CNN vs SNN |
| `laptop_power.py` | measured laptop energy per inference (on battery) |
| `export_nir.py` | export the sensor SNN to NIR (neuromorphic exchange format) |
| `quantize_sensor_snn.py` | 8/6/4-bit weights |

## Live system support and farmer messages
| Script | Purpose |
|---|---|
| `fake_esp32.py` | emulated ESP32 node (TCP) for testing without hardware |
| `soak_test.py` | multi-day run with two emulated nodes (memory, stability) |
| `offline_msgs.py` | store-and-forward farmer messages for low-network areas |
| `translation_review.py` | export/apply native-speaker review of hi/mr/te messages |
| `build_paired_dataset.py` | turn live logs into a paired photo + sensor dataset and symptom lead times |
| `hardware_day.py` | guided node checks, soil calibration and CO₂ zero point on hardware day |
| `draw_wiring.py` | draws the wiring and setup diagrams in `docs/figures/` |

## Report
| Script | Purpose |
|---|---|
| `make_figures.py` | draw the report figures in `docs/figures/` from the result files |
