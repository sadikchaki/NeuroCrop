# NeuroCrop explained simply, from A to Z

This file explains the whole project in plain words: what it does, how the parts work together,
what the code does, what every folder holds, how it was tested, what it can and cannot do yet, and
how to answer the questions teachers are likely to ask. Technical words are explained the first time
they appear, and a glossary sits at the end (§15).

---

## 1. NeuroCrop in one minute

NeuroCrop is a small, cheap system that **watches tomato plants in two parts of a field** (called
*zones*) and **warns the farmer early** when something is going wrong, in the farmer's own language.

- In each zone a small sensor box measures **air temperature, air humidity, soil moisture and CO₂**
  once a minute.
- The farmer can also take a **photo of a leaf** with a phone. The system says which disease or pest
  it most likely shows, or that the leaf looks healthy.
- A **laptop at the farm** does all the thinking. It needs **no internet**.
- The warnings appear on the farmer's phone in **Hindi, Marathi, Telugu, English or Japanese**, and
  each one says what was seen and what to do.
- The "thinking" uses **spiking neural networks (SNNs)**, a brain-like kind of AI that could run on
  very low-power chips in future.
- It is **decision support only**: it gives advice. It never switches pumps or anything else on or off.

The short version for a teacher: *"NeuroCrop turns cheap sensor readings and phone photos into early,
local-language crop warnings, offline, using spiking neural networks, and we tested honestly where
it works and where it does not."*

---

## 2. The problem it solves

- Farmers often notice stress (heat, dry soil) or disease only when the leaves already look bad.
  By then part of the crop may be lost.
- Many farms have poor internet, so cloud-based apps do not work reliably.
- Most apps are in English, and many give advice that is hard to understand or trust.
- AI usually needs a lot of electricity; a farm may have little.

NeuroCrop's answer: **sensors that notice changes before the leaves show them**, a **photo checker**
for diseases, everything **offline on a local computer**, messages **in the farmer's language**, and
AI that is designed to be **low power**.

---

## 3. The big ideas, explained simply

**Sensor.** A small part that measures one thing, for example how wet the soil is.

**ESP32.** A tiny, cheap computer board (about ₹450). It reads the sensors and sends the readings to
the laptop over a USB cable. The program running on it is called the *firmware*.

**Edge computing.** The thinking happens *at the farm* (on the laptop), not on a far-away server.
That is why it works without internet.

**Neural network.** A computer program that learns patterns from many examples instead of being
told the rules. Shown thousands of leaf photos with their disease names, it learns to name the
disease of a new photo.

**Spiking neural network (SNN).** A neural network that works more like the brain. Its "neurons"
stay quiet most of the time and only send a short pulse (a *spike*) when something important
happens. On special chips (*neuromorphic hardware*, such as Intel Loihi) this saves a lot of energy,
because silent neurons use almost no power. NeuroCrop uses SNNs for both the sensor warnings and the
photo checker.

**Neuromorphic hardware.** Computer chips built for spiking networks. We do not have one; instead we
prepared the model so it can move to one (exported to the standard NIR format, and shown to work
with 8-bit numbers, which such chips use).

**Send-on-delta.** A way to turn readings into spikes: send a spike only when a value has changed by
more than a set step since the last spike. "Temperature went up a step" becomes one spike. No change,
no spike.

**Training, validation and test data.** A model learns from *training* data. Choices (like which
version of the model to keep) are made on *validation* data. The final score is measured once on
*test* data that the model and the choices never saw. That keeps the results honest.

**False alert.** A warning when nothing was actually wrong. Too many of them and farmers stop
trusting the system, so we count them carefully (as "false alerts per week").

**Lead time.** How long before the problem the warning came. Longer is better.

**Decision support.** The system advises; the farmer decides and acts.

---

## 4. The six research objectives and where each stands

| # | Objective (short) | Status today |
|---|---|---|
| 1 | Use public crop-disease photo datasets and farm sensor data | Mostly done: 4 photo datasets and a real greenhouse sensor dataset are used. Our own field data needs the hardware. |
| 2 | Turn photos and sensor readings into spikes in one common format | Done (`scripts/spike_encode.py`). |
| 3 | Build SNNs for photos and sensors | Mostly done: the photo SNN and the sensor SNN are used live. A single SNN that reads photo + sensors together works, but its gain is not yet consistent. |
| 4 | Detect stress before visible symptoms | Done in simulation and on real greenhouse readings with added stress. Real plant symptoms need the pilot. |
| 5 | Low-power prototype, ready for neuromorphic chips | Software done: energy measured on the laptop, NIR export, 8-bit weights. Physical sensor boxes pending (hardware arriving). |
| 6 | Offline, multilingual farmer alerts | Done: works without internet; Hindi, Marathi and Telugu texts checked by a native speaker. |

The full list with evidence for every claim is in `docs/requirements.md`.

---

## 5. The hardware (per zone, two zones)

| Part | What it does | Why this one |
|---|---|---|
| ESP32 DevKit | Reads the three sensors every minute and sends one line of text to the laptop | Cheap, reliable, enough pins |
| DHT22 | Air temperature and humidity | More precise than the cheaper DHT11 (we tested DHT11 too: it works but misses more slow changes) |
| Capacitive soil moisture sensor | How wet the soil is | Does not rust like the cheaper metal-fork sensors |
| MH-Z19B | CO₂ in the air | Proper infrared CO₂ sensor; plants use CO₂, so it reflects plant activity |
| Breadboard + jumper wires | Connects everything without soldering | Easy to build and fix |
| USB data cable | Power for the box and data to the laptop | One cable does both |
| Laptop | The "edge computer": runs all the AI, shows the alerts page | Already owned; no Raspberry Pi needed |
| Smartphone | Takes leaf photos; opens the alerts page over the laptop's Wi-Fi hotspot | Every farmer has one |

Wiring, calibration and the hardware checklist: `docs/hardware.md`.

---

## 6. The big picture: how everything flows

```
 ZONE 1 and ZONE 2 (in the field)            LAPTOP (no internet needed)                    FARMER
 ┌──────────────────────────┐         ┌───────────────────────────────────────────┐
 │ ESP32 + DHT22 + soil     │  USB    │ 1. receive and check each reading         │
 │ probe + MH-Z19B          │ ──────► │ 2. average into one row every 15 minutes  │
 │ one reading per minute   │  text   │ 3. three "watchers" look at the rows:     │
 └──────────────────────────┘         │    a. sudden-change detector              │   phone on the
                                      │    b. spiking early-warning model         │   laptop hotspot
 phone leaf photo ── copied ────────► │    c. soil-dryness rule                   │ ──► alerts page
 into the zone's inbox folder         │ 4. photo checker (spiking ResNet-18)      │   in hi/mr/te/en/ja
                                      │ 5. write the message in the farmer's      │
                                      │    language → alerts page + outbox        │
                                      └───────────────────────────────────────────┘
```

**A minute in the life of NeuroCrop:**

1. The ESP32 in Zone 2 reads the sensors and sends a line like
   `{"zone":"ZONE_2","seq":812,"air_temp_c":31.4,"relative_humidity_pct":48.0,"soil_raw":2210,"co2_ppm":455}`.
2. The laptop program (`neurocrop_live.py`) stamps it with the time, saves it untouched in a raw log,
   turns the soil number into a moisture percentage (using the calibration), and checks for problems
   (sensor missing, cable pulled, lines lost).
3. Every 15 minutes it averages the minute readings of each zone into one row and saves that row.
4. Each new row goes to three watchers (§7.3–7.5). If one of them finds something, it writes a
   message.
5. If the farmer copied a leaf photo into the zone's folder, the photo checker names the disease and
   adds advice, taking the zone's humidity and stress into account (§7.6).
6. Every message is written in the chosen language and put on a simple web page that the farmer's
   phone opens over the laptop's Wi-Fi hotspot, and into an "outbox" that could later be sent as SMS.

---

## 7. Each part in detail

### 7.1 The sensor box firmware (`firmware/neurocrop_node/neurocrop_node.ino`)

The program on the ESP32. Once a minute it:
- reads temperature and humidity from the DHT22;
- reads the soil sensor 16 times and averages them (to calm down electrical noise);
- reads CO₂ from the MH-Z19B (it ignores CO₂ for the first few minutes while the sensor warms up);
- sends one line of text (JSON) with all values, a counter (`seq`) and a list of errors (`err`).

If a sensor fails, its value is sent as empty (`null`) and the error is named. **It never makes up a
value.** It also answers a command to set the CO₂ sensor's zero point outdoors. It was compiled with
no warnings and checked in the Wokwi ESP32 simulator; it has not yet run on a real board.

### 7.2 Receiving and cleaning the readings (`neurocrop_live.py`)

This is the main program that runs during the pilot. For every line it:
- adds the laptop's time and saves the line untouched (`data/live/raw_readings.jsonl`), so nothing is
  ever lost or changed;
- turns the soil sensor's raw number into a soil-moisture percentage, using that zone's calibration
  (measured in dry and in wet soil on hardware day);
- notices problems: a sensor error, a soil number outside the valid range (probe unplugged), a gap in
  the counter (lines lost) or a counter that went back (the box restarted), and a zone that has been
  silent for 3 minutes (cable or power problem). Each of these becomes a system message;
- averages each zone's readings into one row every 15 minutes (`data/live/readings.csv`).

**Missing values stay missing.** If a sensor gave no valid reading in a 15-minute period, that cell is
left empty and that row is not used by the early-warning model (the soil rule still uses the soil
value if the soil sensor itself was fine). This rule matters: a broken sensor must never look like a
stressed plant.

### 7.3 Watcher 1: the sudden-change detector (`neurocrop.py`)

The simplest watcher. It compares each 15-minute row with the previous one. A sensor counts as
"changed a lot" only if it changed by more than 20 % **and** by more than a minimum amount (for
example 0.5 °C), so tiny wobbles do not count.
- 1 or 2 sensors changed a lot → a **"watch"** message: minor changes, keep watching, tell the
  agriculture officer if it keeps happening.
- 3 or more → an **"event"** message: significant changes, check the field and the sensor setup.

It is a simple safety net, labelled as development-level in the code.

### 7.4 Watcher 2: the spiking early-warning model (the main AI for sensors)

This is the SNN that looks for the pattern of plant stress (hot, dry air and drying soil) a little
before it fully happens. Step by step:

1. **Compare with yesterday.** Plants follow a daily rhythm: warm at noon, cool at night. So instead
   of the raw value, the model looks at the *change compared with the same time yesterday*. A warm
   noon is normal; a noon 5 °C hotter than yesterday's noon is not.
2. **Turn changes into spikes** (send-on-delta). For each of the 4 sensors there is an "up" spike and
   a "down" spike, so 8 inputs. The step size for each sensor is learnt for each zone during its
   first week, so a naturally jumpy zone does not spike all the time.
3. **Look at the last 2 hours.** The model reads 8 rows (8 × 15 min) of spikes at a time.
4. **The network.** 8 inputs → 64 spiking neurons → 32 spiking neurons → 2 outputs (normal / stress).
   It is very small: 2,722 numbers in total, about 2.7 KB with 8-bit weights.
5. **The alert rule.** An alert is sent only when the model is very sure (99 %) for 2 windows in a row,
   at most once every 6 hours per zone. Each alert says which sensors moved (for example
   "temperature up, humidity down").
6. **The baseline week.** For each zone's first 7 days the model only learns what is normal there and
   gives no early warnings (the alerts page says so). The plants must be healthy that week.

How it was trained: on real readings from a Dutch research greenhouse (6 compartments, 2019–2020),
with stress patterns added on top. The final scores come from 2 compartments it never saw (§9).

What it cannot see: slow problems. It is built for stress that builds up over hours. A pot that dries
slowly over several days is mostly missed. That is why Watcher 3 exists.

### 7.5 Watcher 3: the soil-dryness rule (`scripts/soil_rule.py`)

A plain, transparent rule, not AI, that runs next to the SNN to catch slow drying:

- **What is normal for this zone?** The middle value (median) of the zone's soil-moisture readings
  from 3 to 10 days ago. Using days that are a few days old means a drought that has just started
  cannot pull "normal" down with it, while slow changes (the plant growing and drinking more) are
  still followed.
- **When does it warn?** When the soil falls below **70 % of that normal level**. It sends one alert
  ("soil moisture has fallen well below its usual level, check the soil by hand and water if it is
  dry") and stays quiet until the soil has been watered again.
- **The probe check.** Real soil never dries by more than about 6 % in 15 minutes. If the reading
  suddenly drops by more than 20 % of the normal level in one go, the probe has probably slipped out
  of the soil. Then the farmer is asked to check the sensor instead of being told the soil is dry,
  and no dry alert is sent until the reading comes back.
- **It switches on after 6 days** of readings (the alerts page says "soil-dryness alerts on").
- **Why 70 % and not 80 %?** We first used 80 %. Tests with a simulated hand-watered pot showed that a
  pot watered every 2 days normally dries a lot before the next watering, and at 80 % that gave up to
  1.6 false alerts a week. Farmers would stop trusting it. So the setting was chosen again, this time
  allowing at most one false alert a month: 70 % gave **no false alerts at all** on new test data,
  and still caught every serious drought (§9). The trade-off: mild dips are not reported.

It is reported as a threshold rule, never as an SNN result.

### 7.6 The photo checker (`scripts/predict_image.py`)

The farmer copies a leaf photo into `data/live/inbox/ZONE_1/` (or `ZONE_2/`). The program then:

1. runs it through the photo SNN, which picks one of **10 classes**: bacterial spot, early blight,
   late blight, leaf mould, Septoria leaf spot, spider mites, target spot, yellow leaf curl virus,
   mosaic virus, or healthy;
2. checks how sure it is. **Below 60 % sure it says "uncertain"** and asks for a clearer photo of one
   leaf on a plain background (or to inspect the plants by eye) instead of guessing;
3. writes advice for that kind of problem: for a disease, remove badly affected leaves, keep leaves
   dry, ask the KVK or agriculture officer before any spray; for a virus, remove infected plants and
   use yellow sticky traps; for mites, check under the leaves and spray plain water;
4. **adds the sensor context:** if the zone's humidity is 85 % or more, it adds that high humidity
   helps leaf disease spread; if the zone's sensors also show stress, it says so.

**How the photo model was made.** A normal network (ResNet-18) was first trained on lab photos
(PlantVillage), then adapted with real field photos (PlantDoc, TOM2024), and then **converted into a
spiking network**: every neuron becomes a spiking neuron, and the photo is shown for 256 small time
steps while the spikes are counted. Conversion keeps most of the accuracy (§9). The converted model
is `runs/run_field_rn18_tom/snn_converted_p999_T256.pt`.

### 7.7 The farmer messages

- All message texts live in one file, `neurocrop_config.json`, with `{placeholders}` such as
  `{zone_id}` or `{name}` that the program fills in. Changing a text never needs a code change.
- Languages: Hindi, Marathi, Telugu (checked by a native speaker), English and Japanese.
- Disease names keep the English name in brackets, for example "अगेती झुलसा (Early Blight)", so a
  farmer can show the message to an expert.
- Every message says **what was seen and what to do**, because farmers have to understand it at once
  and be able to trust it.
- **Offline delivery:** the laptop writes `data/live/alerts.html`. The farmer's phone joins the laptop's
  Wi-Fi hotspot and opens that page (it refreshes every 30 seconds). No internet is involved.
  Each message is also saved in an outbox as a short (≤160-character) packet, so it could be sent by
  SMS when a network is available.
- `scripts/translation_review.py` exports all texts to a spreadsheet for native speakers and copies
  their corrections back safely (it refuses any change that breaks a placeholder).

### 7.8 Keeping the system itself healthy

- A zone silent for 3 minutes, a node restart or lost lines → a system message.
- The USB connection is retried every 5 seconds if a cable is pulled.
- Restarting the program continues where it stopped: it does not repeat old alerts and it keeps what
  each zone has learnt.
- Tested in a 10-day run with two emulated sensor boxes: memory use stayed flat.

### 7.9 Research parts outside the live loop

- **Joint photo + sensor SNN** (`scripts/multimodal_snn.py`): one network that reads a photo and the
  sensor history together. It works, but over several runs it was not consistently better than the
  two separate models, so the live system keeps them separate. This is reported honestly.
- **Energy and neuromorphic readiness:** energy measured on the laptop (`scripts/laptop_power.py`), the
  sensor SNN exported to the NIR format and checked to give the same answers
  (`scripts/export_nir.py`), and shown to give the same alerts with 8-bit weights
  (`scripts/quantize_sensor_snn.py`).

---

## 8. How we know it works (and how we kept the testing honest)

- **Unseen data only for final scores.** Every result in §9 is measured on data the model never
  learnt from: unseen greenhouse compartments for the sensor model, held-out field photos for the
  photo model. Choices were made on validation data first.
- **Semi-synthetic stress is labelled as such.** We have no real farm recordings of stressed plants
  yet, so stress was added on top of *real* greenhouse readings. The documents always say so.
- **Compared with ordinary AI.** The SNN was compared with logistic regression, a normal neural
  network (MLP) and a GRU (a network for time series), and with a normal network given the same
  spikes.
- **Negative results are kept.** For example, the retrained wider-lighting photo model was *not*
  used because it did worse on clean photos, and the joint SNN's gain is reported as inconsistent.
- **Software tests.** 94 automatic tests (`tests/`; 85 run on the laptop, 9 need a graphics card or large datasets) check every part, from the spike encoding to
  the whole live system with emulated sensor boxes. Run them with `python -m pytest tests -q`.
- **Hardware without hardware.** The firmware was checked in the Wokwi simulator, and the live program
  was tested with `scripts/fake_esp32.py`, a program that pretends to be a sensor box, including
  faults.

---

## 9. Main results in plain words

| What | Result | In plain words |
|---|---|---|
| Sensor early warning, real greenhouse readings with added stress, 2 unseen compartments | 0.22 false alerts per week; 100 % of strong stress warned before it started, 98 % of half-strength, 75 % of slow 12-hour build-ups; on average 58 minutes early | About one false alarm a month, and almost every stress caught early |
| The older model on the same data | 38 false alerts per week | The new input design (compare with yesterday) fixed the false alarms |
| Ordinary AI on the same test | 1.6–4.5 false alerts per week; a normal network given the same spikes: 0.27 | The gain comes from how the input is prepared, not from spiking itself (an honest finding) |
| Slow soil-only drought | The SNN warned 6–58 % of them | The SNN is a fast-stress detector |
| Soil-dryness rule, same droughts + simulated hand-watered pots | No false alerts; every drought to 50 % caught (9–28 h before the driest point); pots watered daily: 100 % of droughts caught, about 25 h before wilting; watered every 2 days: 78 % | The plain rule covers what the SNN misses, without false alarms |
| Leaf photos, real field photos | 88.5 % correct on TOM2024, 49.3 % on PlantDoc; 97 % on lab photos | Good on clear tomato field photos; mixed photos with backgrounds are hard |
| Same task, normal (non-spiking) network | 92.3 % / 53.6 % | Converting to spikes costs a few points |
| Bad photos | Fine with blur, compression and cropping; 11–15 points worse in dark or very bright light | Take photos in shade or daylight; the 60 % gate refuses doubtful ones |
| Energy on the laptop | ≈ 8 mJ per sensor check (1.4 ms); a photo takes 73–211 J on the processor, 0.9 s on the graphics card | The sensor model is extremely cheap; photos are the expensive part |
| Neuromorphic readiness | NIR export gives identical answers; 8-bit weights (2.7 KB) give identical alerts | Ready to move to a neuromorphic chip |
| Live system | Two zones, faults, restarts, 10-day run with flat memory | Stable enough for the pilot |
| Firmware | 0 warnings, 22 % of the ESP32's memory; all checks pass in the simulator | Ready to flash on hardware day |

Every number has its evidence folder listed in `docs/requirements.md`. Figures are in `docs/figures/`.

---

## 10. What it cannot do yet (honest limits)

- **Not yet tested on physical hardware.** The parts are being bought; the hardware checklist and
  the pilot plan are ready (`docs/hardware.md`, `docs/pilot-plan.md`).
- **The stress in the sensor tests was added to real readings**, not observed in real stressed plants.
  The pilot will give the first real stress episodes.
- **A Dutch high-tech greenhouse is not an Indian open field.** That is why each zone learns its own
  normal week before warning.
- **The energy advantage of SNNs is theoretical** until the models run on a neuromorphic chip. On the
  laptop an SNN is not cheaper than a normal network.
- **Photos with busy backgrounds** (PlantDoc) are still hard (49 %).
- **The early-warning SNN misses slow drying**, which is why the soil-dryness rule exists.
- **Decision support only:** it never controls irrigation.

---

## 11. Every folder and file, A to Z

### Main files (top folder)

| File | What it is |
|---|---|
| `README.md` | Front page of the project on GitHub: what it is, results, how to run it |
| `Explanation.md` | This file |
| `LICENSE` | MIT licence: others may reuse the code with credit |
| `requirements.txt` | The Python packages to install |
| `neurocrop_app.py`, `app/`, `NeuroCrop.bat` | **The app**: one window that starts and stops the live system, shows both zones, runs the node tests, checks photos and changes settings. It only shows what the programs below measured |
| `neurocrop_live.py` | **The live system** (§7.2–7.8): reads the sensor boxes and photos, runs the watchers and the photo checker, writes the alerts |
| `neurocrop.py` | The shared reading pipeline: checks each row, keeps recent rows per zone, runs the sudden-change detector (§7.3), queues messages |
| `neurocrop_config.json` | **All settings in one place:** zones, sensor ranges, soil calibration, detector thresholds, soil-rule settings, and every farmer message in 5 languages |
| `evaluate.py` | Scores the pipeline on simulated test data |
| `pcse_bridge.py` | Links to WOFOST/PCSE, a scientific crop simulator, to make realistic simulated weather and soil data |

### `firmware/`
`neurocrop_node/neurocrop_node.ino` is the ESP32 program (§7.1). `neurocrop_node/wokwi/` holds the
files for the Wokwi online simulator (a virtual ESP32 with virtual sensors).

### `scripts/`
All other programs, grouped in `scripts/README.md`. Each starts with a short description and the
exact command to run it. The main groups:
- **Data preparation:** download datasets (`fetch_datasets.py`), split photos so the same leaf is never
  in two splits (`make_leaf_splits.py`), prepare the TOM2024 photos and the greenhouse readings
  (`prep_tom2024.py`, `prep_greenhouse.py`), make simulated test weeks (`make_virtual_scenarios.py`).
- **Photo models:** a normal CNN baseline, a directly trained spiking CNN, the ResNet-18 teacher and
  its conversion to spikes, field adaptation, robustness tests, and `predict_image.py` used live.
- **Sensor models and early warning:** spike encoding (`spike_encode.py`), the sensor SNN
  (`train_sensor_snn.py`), the current model's training and tests (`ew_adapt.py`), comparisons with
  ordinary AI (`ew_compare.py`), the DHT11 and drought tests, and the soil-dryness rule
  (`soil_rule.py`, `ew_soil_rule.py`).
- **Low power:** benchmarks, laptop energy, NIR export, 8-bit weights.
- **Live support:** the fake sensor box (`fake_esp32.py`), the long stability test (`soak_test.py`),
  the offline outbox (`offline_msgs.py`), the translation review tool, the paired photo + sensor
  dataset builder, and the hardware-day helper (`hardware_day.py`).
- **Report:** `make_figures.py` draws the figures in `docs/figures/` from the result files.

### `tests/`
The automatic tests (pytest). Each file tests one part; the name says which (for example
`test_soil_rule.py`, `test_live_two_zones.py`). `conftest.py` makes tests skip politely when a large
dataset is not on the computer. `tests/data/` holds small recorded examples used by the tests.

### `runs/`
**The evidence.** One folder per experiment, holding its results (JSON or Markdown files, sometimes
small models). Every number in the documents points to one of these folders. Important ones:
- `run_sensor_snn_resid/`: the live early-warning model and its alert rule
- `run_field_rn18_tom/`: the live photo model
- `run_ew_adapt/`: the main early-warning results on real greenhouse data
- `run_ew_drought/`, `run_ew_soil_rule/`: slow drought, and the soil-dryness rule
- `run_photo_robustness*/`: photo tests under bad conditions
- `run_power*/`: laptop energy measurements
- `run_nir_export/`, `run_quantize/`: neuromorphic readiness
- `run_soak/`: the 10-day stability test
- `run_firmware_compile/`, `run_firmware_wokwi/`: firmware checks
- `logs/`: the console output of long runs

### `data/`
- `DATASETS.md`: where every dataset comes from, its licence and how it is used
- `greenhouse/`: the real Dutch greenhouse readings (Autonomous Greenhouse Challenge 2019, free to use)
- `sim/`: simulated sensor data sets
- `plantvillage/`, `plantdoc-*`, `tom2024/`, `tomato-field/`: the photo datasets (large, not on GitHub;
  `scripts/fetch_datasets.py` downloads them)
- `cache/`: downloaded files kept to avoid downloading again
- `live/` (created when the live system runs): the readings, raw log, alerts page, outbox, photo
  inbox and what each zone has learnt

### `docs/`
| File | What it is |
|---|---|
| `requirements.md` | Objectives, research questions and **every result with its evidence** |
| `hardware-setup-no-co2.md` | Step-by-step build with diagrams, without the CO₂ sensor and USB meter |
| `hardware.md` | Parts list, wiring, calibration, how to run the live system, hardware checklist |
| `before-hardware-guide.md` | The steps done before the parts arrived |
| `pilot-plan.md` | The 25-day two-zone experiment, with its rules fixed in advance |
| `results-chapter-draft.md` | A draft of the results chapter for the report |
| `figures/` | The report figures |
| `panel-brief.md` | A short summary for reviewers |
| `hardware-readiness-audit.md` | What was checked before buying hardware |
| `translation_review.csv` | Every farmer message in all languages, for native-speaker review |
| `project-history.md` | The full development diary, step by step |
| `handoff.md` | Notes for picking the work up again |
| `folder-moves-2026-12-19.tsv` | Old → new file locations after the tidy-up |
| `superpowers/plans/` | Older step-by-step implementation plans |

### `archive/`
Old versions kept for traceability, never deleted: superseded runs (`old_runs/`), old code, configs and
documents (`superseded/`), a damaged early data file (`damaged/`), old logs. Private conversation
exports there are kept off GitHub.

---

## 12. How to run things

```bash
python -m pip install -r requirements.txt     # install the Python packages
python -m pytest tests -q                     # run all automatic tests

# the live system without hardware: replays one recorded day of two zones
python neurocrop_live.py --replay tests/data/replay_two_zones.jsonl --out data/replay_demo --lang mr --sensor-model runs/run_sensor_snn_sod

# the live system with a pretend sensor box (two terminals)
python scripts/fake_esp32.py --tcp 7001 --zone ZONE_1 --faults
python neurocrop_live.py --port socket://localhost:7001

# with the real sensor boxes (hardware day), in Hindi
python neurocrop_live.py --port COM5 --port COM6 --lang hi
python -m http.server 8000 -d data/live       # then open http://<laptop-ip>:8000/alerts.html on the phone

# check one leaf photo
python scripts/predict_image.py --image <photo.jpg> --zone ZONE_1 --lang hi

# write down what you see in the field (for the pilot)
python neurocrop_live.py --observe ZONE_2 wilting --note "lower leaves droop"
```

Hardware day is guided by `scripts/hardware_day.py` (checks, soil calibration, CO₂ zero point); the
steps are in `docs/hardware.md`.

---

## 13. What happens next

1. **Hardware day.** Wire one box, flash the firmware, run the 30-minute check, calibrate the soil
   sensor in dry and wet soil, zero the CO₂ sensor outdoors, then test the fault messages by unplugging
   wires on purpose. Then build the second box.
2. **The pilot** (`docs/pilot-plan.md`, about 25 days): a healthy baseline week in both zones, then
   Zone 2 is not watered until the first wilting (at most 6 days) while Zone 1 is watered normally,
   recovery, and a repeat. We record what the system says and what we see, and compare. The expected
   result was written down in advance: the soil-dryness rule should warn before wilting, and the SNN
   will probably stay mostly silent during slow drying.
3. **Final report** by March 2027, using `docs/results-chapter-draft.md` and the figures.

---

## 14. Questions teachers may ask, with short answers

**Why spiking neural networks and not normal AI?**
On neuromorphic chips, SNNs use energy only when spikes happen, which suits a farm with little power.
We also tested honestly: on our test, a normal network given the same spike input was just as
accurate. The real gain came from how we prepared the input (comparing with yesterday), and the SNN
keeps the door open to very low-power chips.

**Is the stress in your tests real?**
The sensor readings are real (a research greenhouse); the stress patterns were added on top, and we
label this clearly. Real stress comes in the pilot, where we let one zone dry out under a fixed plan.

**What if a sensor breaks?**
Its value is left empty and a system message names the problem. The AI never sees a made-up number,
so a broken sensor cannot look like a sick plant.

**What if there is no internet?**
Nothing changes. Everything runs on the laptop, and the phone reads the alerts over the laptop's own
Wi-Fi hotspot.

**How do you avoid false alarms?**
The SNN only alerts when it is 99 % sure twice in a row, at most once every 6 hours, after learning
each zone's normal week. The soil rule compares each pot with its own usual low and recognises a
sensor that has slipped out of the soil. We measured false alerts on data the system never saw:
about one a month or fewer.

**Why also a plain rule for the soil? Isn't that cheating?**
No: we found the SNN misses slow drying, and we say so. A transparent rule covers that case, and it is
reported separately as a rule, not as an SNN result.

**How accurate is the photo checker?**
About 88 % on real tomato field photos and 97 % on lab photos. Below 60 % confidence it refuses to
guess and asks for a better photo.

**Does it tell farmers which pesticide to use?**
No. It gives safe first steps and tells them to ask their KVK or agriculture officer before any spray.

**Why a laptop and not a Raspberry Pi?**
The laptop is the edge computer: it is already available, fast enough for the photo model, and keeps
everything on the farm. The ESP32 boxes do the sensing.

**Who checked the translations?**
A native speaker reviewed the Hindi, Marathi and Telugu texts. Disease names also keep the English
name in brackets.

**What is new in your work?**
A full offline chain from cheap sensors and phone photos to local-language advice, with spiking
networks for both, a site-learning early warning tested on unseen real data, honest comparison with
ordinary AI, and preparation for neuromorphic chips.

---

## 15. Glossary

| Word | Meaning |
|---|---|
| ADC | The part of the ESP32 that turns a voltage (from the soil sensor) into a number |
| Baseline week | Each zone's first 7 days, used to learn what is normal there |
| Calibration | Measuring a sensor in known conditions (dry and wet soil) so its numbers mean something |
| CNN | Convolutional neural network, the usual kind of network for photos |
| Confidence | How sure the model is about its answer (0–100 %) |
| CO₂ | Carbon dioxide; plants take it in during the day |
| Edge computing | Doing the computing on site instead of in the cloud |
| False alert | A warning when nothing was wrong |
| Firmware | The program running on the ESP32 |
| JSON | A simple text format for data, like `{"air_temp_c": 31.4}` |
| KVK | Krishi Vigyan Kendra, the local farm science centre |
| Lead time | How early a warning came before the problem |
| LIF / IF neuron | Leaky / plain integrate-and-fire: the spiking neurons used in our SNNs |
| Neuromorphic chip | A chip built to run spiking networks with very little energy |
| NIR | Neuromorphic Intermediate Representation, a standard file format for moving SNNs between chips and tools |
| Pilot | The real small-scale trial with two zones of plants |
| Quantisation (8-bit) | Storing the model's numbers with fewer digits so it fits on small chips |
| ResNet-18 | A well-known photo network with 18 layers; our photo model is a spiking version of it |
| Semi-synthetic | Real data with an artificial change added on purpose |
| Send-on-delta | Send a spike only when a value changed by more than a set step |
| SNN | Spiking neural network |
| Soak test | Running the system for many days to see if it stays stable |
| Spike | A short on/off pulse that a spiking neuron sends |
| Test / validation / training data | Used to measure the final score / make choices / learn |
| VWC | Volumetric water content: the share of the soil volume that is water (soil moisture %) |
| Zone | One part of the field with its own sensor box |
