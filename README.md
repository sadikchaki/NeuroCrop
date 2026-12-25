# NeuroCrop

**Low-power neuromorphic AI for crop-health monitoring in rural agriculture.**

NeuroCrop watches two field zones with cheap ESP32 sensor nodes (air temperature, humidity, soil
moisture, CO₂) and smartphone leaf photos. Spiking neural networks (SNNs) on a laptop turn these into
early stress warnings and disease alerts. The alerts are sent without internet, in Hindi, Marathi,
Telugu, English or Japanese.
It is decision support only: the system never switches irrigation or any other equipment.

> **Status (December 2026): software prototype.** It is tested in simulation, on real public sensor and
> photo datasets, and with an emulated ESP32. The firmware compiles and runs in the Wokwi simulator.
> **It has not yet been tested on physical hardware**; that is the next step.
> What is proven and what is not: [`docs/requirements.md`](docs/requirements.md).

```
 ZONE 1 / ZONE 2                     LAPTOP (edge computer, offline)                       FARMER
 ESP32 + DHT22 + soil probe   USB    ┌───────────────────────────────────────────┐   phone on the
 + MH-Z19B CO₂  ── JSON/min ───────► │ validate → 15-min rows → sensor SNN       │   laptop hotspot
                                     │   (change vs same time yesterday,         │──► alerts.html
 smartphone leaf photo ── inbox ───► │    send-on-delta spikes) → early warning  │    hi / mr / te
                                     │ photo → spiking ResNet-18 → disease/pest  │    en / ja
                                     └───────────────────────────────────────────┘
```

## Research objectives and where they stand

| # | Objective (short) | Status |
|---|---|---|
| 1 | Use public crop-disease and agricultural sensor data | Mostly done: 4 photo datasets and a real greenhouse sensor dataset; own field data needs the nodes |
| 2 | Multimodal spike encoding (images + sensors) | Done (`scripts/spike_encode.py`) |
| 3 | SNN architecture for visual + sensor data | Mostly done: photo SNN and sensor SNN deployed; joint SNN gain not yet consistent |
| 4 | Early stress detection before visible symptoms | Done in simulation and on real sensor data with added stress; real symptoms need the pilot |
| 5 | Low-power prototype, neuromorphic-compatible | Software done: NIR export, 8-bit weights, measured laptop energy; physical nodes pending |
| 6 | Offline multilingual farmer alerts | Done; Hindi, Marathi and Telugu texts checked by a native speaker |

## Key results

| What | Result |
|---|---|
| Early warning on **real** greenhouse sensors (2 compartments never seen in training; stress added on top of the real readings) | **0.22 false alerts/week**, 100 % of stress events warned before onset (98 % half-size, 75 % slow 12-h build-ups), mean lead 58 min. The previous simulation-trained model raised 38 false alerts/week. |
| Same input, conventional networks | An ANN given the same spikes is equally good (0.27/week). Raw-value logistic regression, MLP and GRU: 1.6–4.5 false alerts/week. The gain comes from the input design, not from spiking itself. |
| Leaf-disease photos (converted spiking ResNet-18, 256 steps) | Real field photos: TOM2024 0.885, PlantDoc 0.493 (equivalent ANN: 0.923 / 0.536). Lab photos: 0.97 |
| Photo robustness | Holds under JPEG compression and off-centre crops; drops 11–15 points on dark or overexposed photos |
| Laptop energy (measured on battery) | Sensor SNN ≈ 8 mJ per check (1.4 ms); photo SNN 73–211 J per photo on CPU (0.9 s per photo on the laptop GPU) |
| Neuromorphic readiness | Sensor SNN exported to NIR, reproduced exactly; runs unchanged with 8-bit weights (2.7 KB) |
| Live system | Two zones, fault and reconnect handling, 10-day soak with two emulated nodes: memory flat |
| ESP32 firmware | 0 compiler warnings, 22 % flash; all checks pass in the Wokwi simulator |
| Tests | 102 passed, 9 skipped (skips need CUDA or large optional datasets) |

The early-warning model is a fast-stress detector: it mostly misses slow, soil-only droughts
(`runs/run_ew_drought/`). A plain soil-dryness rule runs next to it: it warned every deep drought
with no false alerts in the same test (`runs/run_ew_soil_rule/`). Honest limits: the stress events in the sensor tests are added to real readings, not observed in
plants. A Dutch greenhouse is not an Indian open field. The energy advantage of SNNs is theoretical
until the models run on neuromorphic hardware. Details: [`docs/panel-brief.md`](docs/panel-brief.md).

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q

# live system with no hardware: replays one recorded day of two zones
python neurocrop_live.py --replay tests/data/replay_two_zones.jsonl --out data/replay_demo --lang mr --sensor-model runs/run_sensor_snn_sod

# live system with an emulated ESP32 node
python scripts/fake_esp32.py --tcp 7001 --zone ZONE_1 --faults &
python neurocrop_live.py --port socket://localhost:7001
```

**The easy way: the NeuroCrop app.** Double-click `NeuroCrop.bat` (or run `python neurocrop_app.py`). One window
shows whether the system is on, both zones and their live readings, the farmer messages, the node tests, leaf
photos and the settings. It works without internet and runs the same programs described below.

With hardware, from the command line: `python neurocrop_live.py --port COM5 --port COM6 --lang hi`. Wiring, calibration and
hardware checks are in [`docs/hardware.md`](docs/hardware.md); `scripts/hardware_day.py` guides them. Each zone first learns its normal daily
pattern for 7 days; no early warnings are given in that week.

## Repository layout

| Path | What is there |
|---|---|
| `neurocrop_app.py`, `app/`, `NeuroCrop.bat` | the app: one window to start, watch, test and set up the live system |
| `neurocrop_live.py` | the live system (ESP32 serial nodes + phone photos → SNNs → offline alerts) |
| `neurocrop.py`, `evaluate.py`, `pcse_bridge.py` | event pipeline, its evaluation, WOFOST crop-simulator bridge |
| `neurocrop_config.json` | zones, sensor ranges, calibration, alert texts in 5 languages |
| `scripts/` | training, evaluation and tool scripts, indexed by area in [`scripts/README.md`](scripts/README.md) |
| `tests/` | pytest suite |
| `firmware/neurocrop_node/` | ESP32 sketch, plus `wokwi/` simulator files |
| `runs/` | results of every experiment cited in the docs; `runs/logs/` holds console logs |
| `data/` | dataset registry ([`DATASETS.md`](data/DATASETS.md)), simulated sets, real greenhouse 15-min data |
| `docs/` | requirements and traceability, hardware guide, panel brief, audit, full project history |
| `archive/` | superseded runs and documents, kept for traceability |

## Data and models

Large photo datasets (PlantVillage, PlantDoc, TOM2024; ~7 GB) are not in this repository. Sources,
licences and download steps are in [`data/DATASETS.md`](data/DATASETS.md) and
`scripts/fetch_datasets.py`. The repository includes the small sensor models, the live photo model
(`runs/run_field_rn18_tom/snn_converted_p999_T256.pt`) and the real greenhouse data (AGC 2019, CC0).
Larger training checkpoints are kept offline. Tests that need them are skipped.

## Documentation

- [`Explanation.md`](Explanation.md): the whole project explained in plain words, A to Z (start here)
- [`docs/requirements.md`](docs/requirements.md): objectives, research questions, all results with evidence paths
- [`docs/hardware-setup-no-co2.md`](docs/hardware-setup-no-co2.md): step-by-step build with diagrams, before the CO₂ sensor and USB meter are bought
- [`docs/hardware.md`](docs/hardware.md): parts list, wiring, calibration, hardware test checklist
- [`docs/before-hardware-guide.md`](docs/before-hardware-guide.md): steps done before the parts arrive
- [`docs/pilot-plan.md`](docs/pilot-plan.md): the two-zone pilot (baseline week, drought episodes, daily routine)
- [`docs/results-chapter-draft.md`](docs/results-chapter-draft.md): results write-up, figures in `docs/figures/`
- [`docs/panel-brief.md`](docs/panel-brief.md): short summary for reviewers
- [`docs/project-history.md`](docs/project-history.md): full development history and changelog
- `docs/folder-moves-2026-12-19.tsv`: old → new paths after the 2026-12-19 reorganisation

## License

MIT ([`LICENSE`](LICENSE)). The datasets keep their own licences (see `data/DATASETS.md`).
