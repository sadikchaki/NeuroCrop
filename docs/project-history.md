# NeuroCrop — Project Conversation & Technical Context

## 1. Project Identity

**Project name:** NeuroCrop

**Core idea:** A smart-agriculture system using neuromorphic computing / Spiking Neural Networks (SNNs) to analyze field sensor data efficiently and alert a farmer when meaningful crop/environmental anomalies are detected.

**Final deliverable:** A physical hardware prototype by **March 2027**.

**Current stage:** Building the data-collection and temporal-event foundation before introducing ML/DL/SNNs or hardware.

**Development philosophy:**
> Learn → Implement → Test → Understand → Improve → Learn the next concept

The implementation should progress one concrete stage at a time rather than jumping through the entire roadmap.

---

# 2. Current Technical Direction

NeuroCrop is designed from a **field-level** perspective, not a plant-per-device perspective.

The hierarchy is:

```text
FIELD
  │
  ├── ZONE 1 ── sensor nodes / camera
  ├── ZONE 2 ── sensor nodes / camera
  ├── ZONE 3 ── sensor nodes / camera
  │
  └── ...
          │
          ▼
   CENTRAL EDGE DEVICE
          │
          ▼
     FARMER PHONE
```

### Important architectural decisions

- Monitoring units are **zones**, not individual plants.
- A large field can contain multiple zones because environmental conditions vary spatially.
- Multiple sensor nodes can send data to one central computational/edge device.
- There is **no requirement for one computational device per zone**.
- The current system is **decision support only**:
  - detect/analyze
  - generate an alert
  - notify the farmer
  - farmer makes the final decision
- NeuroCrop does **not automatically control irrigation or other farm equipment** at this stage.

---

# 3. Current Data Pipeline

The intended architecture is:

```text
Periodic Sensing
      ↓
Validation
      ↓
Timestamped Observation
      ↓
Historical Storage
      ↓
Compare Current vs Previous
      ↓
Event Detection
      ↓
Retrieve Full Context
      ↓
Future SNN / Risk Analysis
      ↓
Alert Farmer
```

The important principle is **event-driven processing**.

Sensors may collect data periodically, but the computationally heavier analysis should eventually focus on meaningful changes/events rather than treating every reading identically.

---

# 4. Sensor Inputs

The current core system uses **9 sensor features**.

| # | Feature | Unit |
|---|---|---|
| 1 | Air Temperature | °C |
| 2 | Relative Humidity | %RH |
| 3 | Soil Moisture | VWC% |
| 4 | Soil Temperature | °C |
| 5 | Soil pH | pH |
| 6 | Soil Electrical Conductivity | mS/cm |
| 7 | CO₂ | ppm |
| 8 | PAR | µmol/m²/s |
| 9 | Leaf Wetness | % |

### Fixed NumPy vector order

```python
[
    air_temp,
    relative_humidity,
    soil_moisture,
    soil_temperature,
    soil_ph,
    soil_EC,
    CO2,
    PAR,
    leaf_wetness
]
```

This order should remain consistent throughout the project.

Potential future additions such as NPK, organic carbon, micronutrients, VOCs, etc. are not part of the current 9-feature core vector.

---

# 5. Sensor Validation

Current broad ranges are intended only for **physical/plausibility validation**.

They are NOT crop-health thresholds.

Current ranges:

```text
Air Temperature      : 0–50 °C
Relative Humidity    : 0–100 %RH
Soil Moisture        : 0–100 VWC%
Soil Temperature     : 0–50 °C
Soil pH              : 0–14
Soil EC               : 0–20 mS/cm
CO₂                  : 0–5000 ppm
PAR                  : 0–2500 µmol/m²/s
Leaf Wetness         : 0–100 %
```

Later, crop-, cultivar-, growth-stage-, soil-, and environment-specific thresholds should be derived from reliable datasets/sources.

Do not interpret the current validation ranges as optimal agricultural ranges.

---

# 6. Previous Data Model

Each sensor reading is represented as an observation dictionary:

```python
observation = {
    "field_id": field_id,
    "zone_id": zone_id,
    "crop_type": crop_type,
    "timestamp": timestamp,
    "sensor_vector": sensor_vector,
    "valid": all(validation)
}
```

The important concept is that one observation contains:

- where the data came from
- which zone it belongs to
- what crop is being monitored
- when it was recorded
- the complete 9-feature sensor vector
- whether the reading passed validation

---

# 7. NumPy Usage

NumPy is currently being used to represent sensor readings numerically.

Example:

```python
sensor_vector = np.array([
    air_temp,
    relative_humidity,
    soil_moisture,
    soil_temperature,
    soil_ph,
    soil_EC,
    CO2,
    PAR,
    leaf_wetness
])
```

The goal is to establish a clean numerical representation now so that it can later be passed into ML/SNN processing.

---

# 8. Temporal Analysis

The system compares consecutive observations from the same zone.

For two vectors:

```text
Previous = X(t-1)
Current  = X(t)
```

the change vector is:

```text
ΔX = X(t) - X(t-1)
```

Implemented conceptually as:

```python
def calculate_change(previous_vector, current_vector):
    return current_vector - previous_vector
```

This allows NeuroCrop to detect **changes over time**, rather than evaluating every reading in isolation.

---

# 9. Current Temporary Event Detection

The current prototype calculates percentage change for each sensor:

```text
percentage change =
|current - previous|
-------------------- × 100
      |previous|
```

A temporary development threshold of **20%** was used.

Current state logic:

```text
0 significant changes       → NORMAL
1–2 significant changes     → WATCH
3+ significant changes      → EVENT
```

This threshold is purely for development/testing.

It is **not a scientifically validated agricultural anomaly threshold**.

Future event detection will need a more robust approach based on sensor characteristics, crop/environment context, historical baselines, and eventually learned models.

---

# 10. Current Storage Architecture

A rolling buffer is maintained separately for every zone:

```python
zone_buffers = {
    f"ZONE_{i + 1}": deque(maxlen=10)
    for i in range(number_of_zones)
}
```

The rolling buffer behaves like temporary memory.

When it reaches its maximum size, the oldest observations are automatically removed.

Conceptually:

```text
Old → [t1, t2, t3, ... t10] ← New

New reading arrives

      ↓

[t2, t3, t4, ... t10, t11]
```

This is intended to provide the basis for a **dashcam-style event recording mechanism**.

---

# 11. Dashcam Analogy

A major design decision is that NeuroCrop should not simply save only the reading that caused an event.

Instead, it should preserve the temporal context surrounding an event.

The desired structure is:

```text
Time ──────────────────────────────────────────────►

     BEFORE EVENT       EVENT          AFTER EVENT
   ┌───────────────┐   ┌───────┐     ┌───────────────┐
   │ t-5 ... t-1   │ → │  t0   │ →  │ t+1 ... t+5   │
   └───────────────┘   └───────┘     └───────────────┘
          │                 │                 │
          └─────────────────┴─────────────────┘
                    EVENT RECORD
```

The purpose is to understand:

- what conditions existed before the event
- what changed during the event
- how the system behaved afterward

This temporal context will be valuable later for ML/SNN processing.

---

# 12. Why Normal Data Should Not Simply Be Deleted

An earlier idea was to delete readings where nothing was wrong.

The refined decision is:

- Keep recent routine observations in a rolling buffer.
- Permanently preserve important event windows.
- Use intelligent long-term storage later.
- Normal historical data can still be useful for:
  - baselines
  - anomaly detection
  - dataset creation
  - model training
  - understanding normal temporal patterns

Therefore, the system should **not blindly discard all normal data**.

A future storage strategy can use:

```text
Recent high-resolution buffer
+
Event archive
+
Older compressed/downsampled routine data
```

---

# 13. Context Retrieval Principle

If one sensor changes significantly, NeuroCrop should not send only that one value to the future analysis system.

Example:

```text
Soil moisture suddenly decreases
```

The system should retrieve the complete context for that zone, such as:

```text
Air temperature
Humidity
Soil moisture
Soil temperature
pH
EC
CO₂
PAR
Leaf wetness
```

along with temporal information.

The idea is:

> One abnormal sensor reading should trigger retrieval of the relevant contextual sensor vector and nearby historical observations.

This is important because an anomaly may only make sense when viewed together with other environmental parameters.

---

# 14. Previous Event Archive

The prototype previously stored events in:

```python
event_archive = []
```

Each event was conceptually:

```python
event_record = {
    "event_id": ...,
    "field_id": ...,
    "zone_id": ...,
    "crop_type": ...,
    "event_timestamp": ...,
    "change_vector": ...,
    "percentage_change": ...,
    "context": [...]
}
```

Events can be retrieved by ID.

---

# 15. Important Limitation Identified

The previous implementation had a major limitation.

When an event was detected, it immediately copied the current rolling buffer into the event archive.

Therefore, the saved context was effectively:

```text
whatever happened to be inside the last 10 readings
```

It did NOT explicitly distinguish:

```text
BEFORE EVENT
EVENT
AFTER EVENT
```

Also, at the moment an event is first detected, the future readings obviously do not exist yet.

Therefore, the event cannot be finalized immediately.

---

# 16. Current Immediate Development Task

The next implementation task is:

## Phase 1.2 — Proper Event Context Retrieval

Implement a dashcam-like event lifecycle.

Required behavior:

### Step 1 — Detect Event

A new observation causes the event detector to report:

```text
EVENT
```

### Step 2 — Mark Event Start

The system identifies the current observation as the event observation.

### Step 3 — Preserve BEFORE Context

The observations already present in the rolling buffer immediately before the event should be preserved as:

```python
"before_event"
```

### Step 4 — Preserve EVENT Context

The triggering observation(s) should be stored separately as:

```python
"event"
```

### Step 5 — Continue Collecting

The system must NOT archive the event immediately.

It should continue collecting observations after the event.

### Step 6 — Capture AFTER Context

A predefined number of subsequent observations should be stored as:

```python
"after_event"
```

### Step 7 — Finalize Event

Only after enough post-event observations have been collected should the complete event be permanently added to:

```python
event_archive
```

---

# 17. Target Event Structure

The new event record should conceptually become:

```python
event_record = {
    "event_id": ...,
    "field_id": ...,
    "zone_id": ...,
    "crop_type": ...,
    "event_timestamp": ...,
    "change_vector": ...,
    "percentage_change": ...,

    "context": {
        "before_event": [...],
        "event": [...],
        "after_event": [...]
    }
}
```

The exact implementation can evolve, but the semantic separation must remain.

---

# 18. Event Lifecycle

The intended state machine is:

```text
NORMAL
   │
   │ significant anomaly
   ▼
EVENT DETECTED
   │
   ▼
CAPTURE BEFORE
   │
   ▼
CAPTURE EVENT
   │
   ▼
CAPTURE AFTER
   │
   │ enough post-event readings collected
   ▼
FINALIZE EVENT
   │
   ▼
PERMANENT EVENT ARCHIVE
```

A useful implementation concept is an active event state for each zone.

For example:

```text
No active event
      ↓
Active event
      ↓
Collect post-event observations
      ↓
Finalize
      ↓
No active event
```

Because zones operate independently, each zone should eventually be able to have its own event state.

---

# 19. Why This Must Be Implemented Before ML/SNN

The temporal data foundation should be correct before introducing machine learning.

The future SNN/ML system should eventually receive meaningful temporal sequences rather than arbitrary snapshots.

For example:

```text
BEFORE
[normal conditions]
      ↓
EVENT
[rapid environmental change]
      ↓
AFTER
[recovery / worsening / stabilization]
```

This creates a much more useful representation of an agricultural event.

---

# 20. Current Project Boundary

At this stage, DO NOT jump ahead to:

- CNN
- Deep Learning
- SNN implementation
- ML model training
- hardware deployment
- Raspberry Pi deployment
- camera integration
- automatic irrigation/control
- final agricultural thresholds

Those are later stages.

The immediate objective is to make the **sensor → temporal storage → event → context retrieval** foundation robust.

---

# 21. CSV and JSON File Integration

### Why we use CSV and JSON files

NeuroCrop uses two complementary data formats:

**CSV (Comma-Separated Values):**
- Best for manually viewing, editing, and collecting sensor rows in Excel or Google Sheets
- Each row is one timestamped zone observation
- Human-readable tabular format
- Ideal for data entry, quick inspection, and spreadsheet-based analysis
- The sample `data/sim/sample_sensor_readings.csv` contains 16 test records in column format

**JSON (JavaScript Object Notation):**
- Better for software/API exchange and richer nested data
- Suitable for configuration, saved event windows, and notifications
- Structured data that preserves hierarchy and metadata
- The sample `data/sim/sample_sensor_readings.json` contains the same 16 test records in object format

### Nine numerical values ingested (fixed order)

Every row contains these 9 sensor values, in this exact order:

| # | Feature | Unit |
|---|---|---|
| 1 | Air temperature | °C |
| 2 | Relative humidity | %RH |
| 3 | Soil moisture | VWC% |
| 4 | Soil temperature | °C |
| 5 | Soil pH | pH |
| 6 | Soil EC | mS/cm |
| 7 | CO₂ | ppm |
| 8 | PAR | µmol/m²/s |
| 9 | Leaf wetness | % |

### Additional context fields ingested

Beyond the 9 sensor values, each row includes:

- `field_id` — identifier for the field
- `zone_id` — identifier for the zone within the field
- `crop_type` — crop being monitored
- `timestamp` — reading timestamp
- `language` — advisory language preference
- `sensor_depths` — sensor placement depths
- `ec_ph_type` — EC/pH measurement type
- `par_leaf_wetness_placement` — PAR/leaf-wetness placement
- `calibration_date` — last calibration date
- `sensor_status` — sensor operational status
- `data_origin` — source label (e.g., `simulated`, `field`, `pilot`)
- `scenario` — test scenario identifier
- `expected_test_state` — expected state for testing

### Sample data provenance

The test datasets are **synthetic**, not from real farms:

- `data/sim/sample_sensor_readings.csv` and `data/sim/sample_sensor_readings.json` contain the same 16 records
- Zone 1 contains one temperature/RH/VWC/soil-temperature event followed by five post-event readings; Zone 2 remains normal
- Every row is labeled: `data_origin = simulated`
- **Do not trust these values for crop advice, biological conclusions, or ML training**
- For trustworthy future data, follow this hierarchy:
  - Raw public/field data → unchanged and source-cited
  - Derived data → conversion method documented
  - Synthetic test data → clearly marked `simulated`
  - Real pilot data → sensor readings + farmer/plant outcomes

### Running with either dataset

```bash
python neurocrop.py --input data/sim/sample_sensor_readings.csv
python neurocrop.py --input data/sim/sample_sensor_readings.json
```

The code requires NumPy. CSV is best for manual viewing/editing; JSON is better for software exchange and nested data such as configuration and event archives.

---

# 22. Current Status

Completed/established:

- Field → Zone architecture
- 9-sensor data vector
- Physical range validation
- NumPy representation
- Timestamped observations
- Observation dictionaries
- Multiple-zone simulation
- Rolling buffers
- Temporal difference calculation
- Temporary percentage-change event detection
- NORMAL / WATCH / EVENT states
- Event archive concept
- Event retrieval concept
- Context-aware analysis concept
- Dashcam-style storage concept

## Currently being implemented

**Phase 1.2 — Proper BEFORE → EVENT → AFTER event windows.**

### What this implements

- **Step 1** — Detect Event: A new observation triggers the event detector, reporting `EVENT`
- **Step 2** — Mark Event Start: The system identifies the current observation as the event observation
- **Step 3** — Preserve BEFORE Context: Observations already in the rolling buffer before the event are stored as `"before_event"`
- **Step 4** — Preserve EVENT Context: The triggering observation(s) are stored separately as `"event"`
- **Step 5** — Continue Collecting: The system does NOT archive the event immediately; it continues collecting
- **Step 6** — Capture AFTER Context: A predefined number of subsequent observations are stored as `"after_event"`
- **Step 7** — Finalize Event: Only after enough post-event observations are collected, the complete event record is permanently added to `event_archive`

### Target Event Structure

```python
event_record = {
    "event_id": ...,
    "field_id": ...,
    "zone_id": ...,
    "crop_type": ...,
    "event_timestamp": ...,
    "change_vector": ...,
    "percentage_change": ...,

    "context": {
        "before_event": [...],
        "event": [...],
        "after_event": [...]
    }
}
```

## Immediate next coding objective

Modify the existing Python program so an event:

1. detects a trigger,
2. preserves pre-event readings,
3. stores the triggering event reading(s),
4. continues collecting readings,
5. captures post-event readings,
6. finalizes the complete event record,
7. stores it permanently in the event archive.

This is the exact point from which the next coding session should continue.

---

# 23. Session Update — 2026-09-10 (Phase 1.2 Done, Virtual Simulation Started)

## 23.1 Phase 1.2 verified complete

`neurocrop.py` now implements BEFORE → EVENT → AFTER lifecycle:
- `start_event()` preserves `before_event = list(buffer)`
- `record_active_event()` extends `event` on repeated EVENT, else collects `after_event` for `post_event_length = 5`
- `run_pipeline()` finalizes to `event_archive.json` + `notification_log.jsonl`
- Proven on `data/sim/sample_sensor_readings.csv` (16 rows): 1 EVENT in ZONE_1 at `2026-09-06T06:30:00` with 2 before / 1 event / 5 after, ZONE_2 all NORMAL
- Advisory is decision-support only: `urgency = review soon`, `confidence = development only`

Known edge cases (not fixed yet):
- `WATCH` computed but never archived/notified — only `EVENT` creates active events
- Zero previous value (`previous == 0`, e.g. leaf wetness) yields 0% change — misses 0→N jumps (`detect_event`)
- Invalid readings still enter buffer + `after_event` context
- Overlapping EVENT while active keeps original `significant_mask`

## 23.2 Superpowers plugin installed

Per `https://raw.githubusercontent.com/obra/superpowers/refs/heads/main/.opencode/INSTALL.md`:
- Global `~/.config/opencode/opencode.jsonc` already had `{"plugin": ["superpowers@git+https://github.com/obra/superpowers.git"]}` — no edit needed
- No legacy symlink install found (`plugins/`, `skills/`, `superpowers/` absent)
- Package cached under `~/.cache/opencode/packages/superpowers@git+https:/.../skills/` (`brainstorming`, `systematic-debugging`, `tdd`, `writing-plans`, etc.)

## 23.3 PCSE + WOFOST — what they are

- **WOFOST (WOrld FOod STudies):** Wageningen daily crop simulator (since 1980s, used in EU MARS). Deterministic, not ML. Inputs: daily weather (`TMIN/TMAX/IRRAD/RAIN/WIND/VAP`), soil (`.soil`), crop genetics (`.crop`), management (`.agro`: sowing/harvest). Loop per day: `weather → DVS (phenology: 0 emergence, 1 flowering, 2 maturity) → light intercept (LAI) → photosynthesis − respiration → partitioning (TWLV/TWST/TWRT vs TWSO yield) → soil water update`. Levels: potential (light+temp), water-limited (+drought), nutrient-limited (via QUEFTS).
- **PCSE (Python Crop Simulation Environment):** `pip install pcse`, pure-Python harness for WOFOST/LINTUL/LINGRA. Provides `Engine`, `AgroManager`, `WeatherDataProviders`, `ParameterProvider`, `Wofost72_PP / Wofost72_WLP_CWB`, tests + notebooks (`github.com/ajwdewit/pcse`).

Why for NeuroCrop: hand-made 16-row CSV is `data_origin = simulated` but not biologically consistent. PCSE gives months of consistent trajectories to test the Phase-1 detector + build BEFORE/EVENT/AFTER training windows for future SNN.

9-sensor mapping (fixed order in `neurocrop.py`):
- direct: `air_temp_c`, `par_umol_m2_s`, `relative_humidity_pct` ← weather file; `soil_moisture_vwc_pct` ← `SM` (needs `wlp` mode)
- derived/constant + noise: `soil_temperature_c`, `leaf_wetness_pct`, `soil_ph`, `soil_ec_ms_cm`, `co2_ppm`
- `growth_stage` ← `DVS`; `LAI/TWSO` = future SNN context, not sensors

## 23.4 Step 1 — working env (done)

Host had Python 3.14 with no `pip`, no `sudo`. So:
- installed `uv` user-space to `~/.local/bin/uv` (v0.12.12)
- created `/tmp/opencode/neurocrop-env/` with Python 3.12.14 (PCSE 6.0.13 targets 3.8–3.12)
- installed `pcse==6.0.13 + pandas + matplotlib + numpy`, then downgraded `pandas 3.0.5 → 2.2.3`, `numpy 2.5.3 → 1.26.4` — fixes `KeyError: 0` in `pandas/indexes/base.py` (PCSE uses old `series[0]` indexing)
- auto-created `~/.pcse/pcse.db` on first import
- verified: `python -m unittest pcse.tests.test_wofost72.TestPotentialPotato` → `OK`
- reuse: `source /tmp/opencode/neurocrop-env/bin/activate`; run pipeline with same env: `python neurocrop.py --input data/sim/sample_sensor_readings.csv --output-dir runs/run_output`
- No repo files changed in Step 1.

## 23.5 Step 2 — first full-season demo (done)

Ran existing PCSE demo, no NeuroCrop changes:
- `Wofost72_PP`, crop 7 (potato), grid 31031 (Netherlands), year 2000, `mode='pp'`
- 97 days `2000-02-20 → 2000-05-26`, saved `/tmp/opencode/step2_wofost_potato.csv`
- start: `DVS 0.0, LAI 0.14, TAGP 60, TWSO 0, SM 0.3175` → end: `DVS 2.0, LAI 4.0, TAGP 14232, TWSO 7249, SM 0.3175`
- `SM` flat = expected in `pp` (water ignored). Varying `SM` needs `mode='wlp'`.
- Rerun: `run_wofost(dsn=~/.pcse/pcse.db, crop=7, grid=31031, year=2000, mode='pp', clear_table=True)` then `select day,DVS,LAI,TWSO,SM from sim_results_timeseries`
- Small changes: `mode='wlp'` for drought; `crop=3` wheat; list crops via `select crop_no,crop_name from crops`, grids via `select grid_no from gridsystem limit 10`

## 23.6 Next — Step 3 (pending approval)

1. Re-run same with `mode='wlp'` so `SM` varies
2. Sketch bridge `daily WOFOST → 15-min NeuroCrop rows` (diurnal sine + noise + injected heat/dry event at known timestamp) → feed existing `run_pipeline()` — no detector changes yet
3. Tomato/India later (no default WOFOST tomato set — needs copy/calibration or LINTUL params)

---

# 24. Session Update — 2026-09-10 (Step 3 Done: WLP + Bridge v1)

## 24.1 Env was wiped, recreated

- `/tmp/opencode/neurocrop-env/` was gone (`/tmp` cleared); `uv` at `~/.local/bin/uv` survived, `~/.pcse/pcse.db` survived.
- Recreated: `uv venv /tmp/opencode/neurocrop-env --python 3.12` (Python 3.12.14), `uv pip install pcse==6.0.13 pandas matplotlib numpy`, then downgrade `pandas 3.0.5 → 2.2.3`, `numpy 2.5.3 → 1.26.4`.
- Verified: `python -m unittest pcse.tests.test_wofost72.TestPotentialPotato` → `OK`.
- Lesson: `/tmp` is ephemeral — consider moving venv to a persistent path (e.g. `./.venv` or `~/.venvs/neurocrop`) next session.

## 24.2 WLP re-run (SM now varies)

- `run_wofost(dsn=~/.pcse/pcse.db, crop=7, grid=31031, year=2000, mode='wlp', clear_table=True)` from `pcse.tests.run_wofost` (note: lives in `pcse.tests`, not `pcse.util`).
- 97 days `2000-02-20 → 2000-05-26`, saved `step3_wofost_potato_wlp.csv`.
- `SM` 0.179–0.267 (mean 0.223) vs flat 0.3175 in `pp`; `TWSO` 6136 vs 7249 in `pp` (~15% drought penalty); `LAI` max 7.83, end 3.66.
- Weather window used for bridge: `grid_weather` grid 31031, e.g. `2000-05-20..22`: TMAX 24.4→28.4 °C, rain 0 except 24.1 mm on 05-23.

## 24.3 Bridge v1 (`pcse_bridge.py`, no detector changes)

- New file `pcse_bridge.py`: daily WOFOST+weather → 96×15-min rows/day via diurnal sine + noise; `DVS → growth_stage`; `SM×100 → VWC%`; `soil_temp ≈ air−1.5`; `pH/EC/CO₂` constants+noise; `PAR` from `calculated_radiation` (0 at night); `RH` inverse-temp + rain boost; all rows `data_origin=pcse_bridge_v1`.
- Demo window: `--start 2000-05-20 --days 3` → `data/sim/pcse_bridge_readings.csv` (288 rows), injected heat/dry spike at `2000-05-21T13:00:00` (`air+9`, `RH−28`, `VWC×0.65`, `soilT+5`, `expected_transition_state=EVENT`, else `NORMAL`).
- Pipeline result (`run_bridge_wlp/`): 1 event, trigger ts matches injected ts exactly; `before=10/event=2/after=5`, `cut_short=False`; advisory lists air/RH/VWC/soilT/leaf-wetness. `event=2` because the post-spike recovery step also exceeds the % threshold (known overlapping-EVENT merge behaviour).
- New finding: many sunset/night `NORMAL`-labelled steps flagged `WATCH` (PAR→0 and small-absolute sensors blow up % change). Evidence for next step: per-sensor absolute-change guards — detector NOT changed yet per plan.
- Regression: `data/sim/sample_sensor_readings.csv → runs/run_output/` still 1 event, unchanged.

---

# 25. Session Update — 2026-09-10 (Milestone 1.3a Done: Detector Hardening)

## 25.1 Root causes (evidence before fix)

- `detect_event` used % only: `prev==0` gave 0% (leaf 0→40 missed = NORMAL).
- Tiny absolute noise blew up %: leaf 5.0→2.5 = 50% = false WATCH.
- Bridge eval BEFORE fix: 188/286 NORMAL steps flagged WATCH (65.7%), +1 NORMAL→EVENT recovery.
- Invalid rows entered `zone_buffer` + `after_event` (sensor failure looked like disease).
- Overlap merge kept only first `significant_mask`.

## 25.2 Changes (additive, 9-vector order untouched)

- `neurocrop_config.json`: added `event_detection.absolute_change_thresholds = [0.5, 2.0, 0.5, 0.5, 0.1, 0.05, 15.0, 30.0, 3.0]` (order = sensors list). Sensor counts only if BOTH % and absolute exceed guards.
- `neurocrop.py detect_event`: absolute+percent rule; `prev==0` counts iff absolute > guard.
- `neurocrop.py record_active_event(event, obs, state, config, mask=None)`: ORs new mask on overlap.
- `neurocrop.py run_pipeline`: invalid observations are logged to `processed_observations.jsonl` but excluded from buffer and before/event/after windows; `previous` is always last VALID.
- New `tests/test_detector_1_3a.py` (4 tests, TDD RED 1/4 → GREEN 4/4).
- New `evaluate.py`: `python evaluate.py --input <csv>` writes `<stem>_eval_report.json` (confusion, false-WATCH rate, EVENT recall; FIRST skipped).

## 25.3 Verification (fresh runs)

- Tests: 4/4 pass (`zero-prev flagged`, `tiny noise NORMAL`, `PAR 0→5 NORMAL`, `mask OR`).
- Eval AFTER fix: sample 16-row `NORMAL→NORMAL 13, EVENT→EVENT 1`, false-WATCH 0/13, recall 1.0. Bridge 288-row `NORMAL→NORMAL 222, NORMAL→WATCH 63, NORMAL→EVENT 1, EVENT→EVENT 1`, false-WATCH 63/286 (22.0% vs 65.7% before), recall 1.0.
- Pipeline: `sample → run_verify_1_3a_csv/` 1 event (2/1/5, unchanged advisory); `bridge → run_verify_1_3a_bridge/` 1 event at injected ts (10/2/5). Invalid-spike check: 999°C row excluded, 0 events.
- 9-sensor order, bridge CSV format, advisory templates unchanged. `runs/run_output/` + `run_bridge_wlp/` originals left intact; new outputs in `run_verify_1_3a_*/` + `*_eval_report.json`.

Known remaining: ~22% WATCH on bridge are mostly dusk/dawn PAR swings + small RH/leaf noise; PAR-day/night awareness and per-crop thresholds are future work, not in 1.3a.

## 25.4 Milestone 1.3b (robustness §18 + Telugu Obj-6)

- New `tests/test_robustness_1_3b.py` (7 tests): missing value → invalid; 15-min noise stays NORMAL; slow drift stays NORMAL; out-of-range (999°C) → invalid; `sensor_status=fault` → invalid; invalid middle row excluded from buffer/event windows (0 events); Telugu template renders.
- RED 6/7 (only Telugu missing — proves 1.3a guards already handle noise/drift/failure) → GREEN 11/11 with 1.3a suite.
- `neurocrop_config.json`: added `advisory_templates.te` (Telugu, same decision-support wording, `{zone_id}` + `{sensors}` placeholders). Verified `build_advisory(language=te)` renders, e.g. `జోన్ ZONE_2: Air temperature లో ...`.
- Regression: sample eval still `NORMAL→NORMAL 13, EVENT→EVENT 1`, pipeline `run_verify_1_3b/` 1 event 2/1/5. 9-vector untouched.
- Note: sensor labels in advisories stay English (`Air temperature`, etc.) — translating labels is future work with farmer validation.

## 25.5 Phase-2 dataset registry + tiny smoke (approved, downloaded)

- Plan: `docs/superpowers/plans/2026-09-10-phase2-dataset-registry.md`. Registry: `data/DATASETS.md` (D1 PlantVillage primary 54,303 imgs / CC BY-SA 3.0 / leaf_id-grouped splits rule; D2 PlantDoc field test 2,578 imgs / CC BY 4.0 / keep upstream splits).
- Fetcher: `scripts/fetch_datasets.py` (`--dataset plantvillage|plantdoc-tiny|plantdoc-full` → `data/<name>/manifest.json`). Needed `pip install datasets pillow` (via `uv pip`, approved).
- Tiny smoke APPROVED + DONE: `data/plantdoc-tiny/manifest.json` = 164 train (`geraldmc/plantdoc-tiny` rev `v0.1.0`); decode verified RGB 768×514 `Apple Scab Leaf`, features `[image, class_label, class_idx, host, disease, is_healthy, split, filename]`.
- Tests 14/14 (1.3a 4 + 1.3b 7 + registry 3). Eval unchanged (`EVENT→EVENT 1`, false-WATCH 0). Bulk PlantVillage (~2 GB) NOT downloaded — needs separate approval.

## 25.6 Bulk PlantVillage on disk + leaf splits (approved, verified 2026-09-10)

- Approval: user said "continue and execute whatever is pending" → bulk fetch authorized.
- Hurdles hit honestly: HF `color` config renamed to `default` (fetcher pinned + fallback kept); first `data.zip` attempt stalled unauthenticated (killed, speed-tested OK, retried clean).
- `data/plantvillage/data.zip` 2.18 GB, zip integrity OK (163,034 entries: color+gray+segmented). Extracted `images/raw/color/` only = 54,305 files / 38 dirs / 918 MB.
- `scripts/make_leaf_splits.py` (seeded, stratified 70/15/15 by uuid-prefix leaf groups) + `tests/test_leaf_splits.py` (TDD: RED missing-module → GREEN 3/3 after tolerance fix for 10-leaf quantization).
- `data/plantvillage/leaf_splits.json`: train 37,997 / val 8,129 / test 8,179; overlap 0; 38 classes in train; tomato 18,160. Finding: 54,305 unique uuids = 1 shot/leaf, guard vacuously safe.
- False alarm during verification: inline overlap check split full path instead of basename — script's `leaf_id_of` (basename-first) confirmed 0 overlap. Lesson: always use the function, not ad-hoc copies.
- Full suite 17/17, sensor eval unchanged. Next: EfficientNet-B0 baseline on these splits (new plan, needs approval).

## 25.7 CNN baseline tomato (approved heavy compute, verified 2026-09-10)

- Approval: user authorized heavy compute + debugging of any failures.
- Sweep first: 17/17 tests, evals match, pipelines OK, scripts OK, all 54,305 split paths on disk — ZERO failures found, nothing to rectify (stated, not assumed).
- New dep: `torch==2.14.0+cpu + torchvision==0.29.0+cpu` (CPU wheels; ephemeral venv note applies).
- `scripts/train_baseline.py`: EfficientNet-B0 ImageNet-pretrained, classifier → N classes, 224px, Adam 1e-3, seed 42; saves `best.pt + metrics.json` (acc/P/R/F1/confusion) for future SNN H0/H1 comparison. Test split NEVER touched in training.
- TDD: `tests/test_baseline_smoke.py` (1 epoch / 64 imgs → metrics.json + best.pt; smoke val_acc 0.50) → GREEN before heavy run.
- REAL run `runs/run_baseline_tomato/` (tomato 10 classes, train 12,707): 5 epochs × ~16 min CPU (12 cores): val 0.955 → 0.959 → 0.985 → 0.972 → 0.976; best val_acc 0.9846, macro-F1 0.9703, `best.pt` 16 MB.
- HELD-OUT TEST (2,734 imgs, never seen): acc **0.9740**. Weakest: Target_Spot R=0.873; mosaic_virus n=57 tiny but P/R 1.00/0.98.
- Honest limits: lab images only (field gap unmeasured — PlantDoc transfer is next), CPU-only, 5 epochs, no augmentation beyond crop/flip.

## 25.8 SNN tomato — smoke DONE, full run PENDING (audit 2026-09-10)

- Audit finding: disk is ahead of §25.7 — `scripts/train_snn.py` + `tests/test_snn_smoke.py` + `runs/run_snn_smoke/` exist but were never logged.
- Design (in `scripts/train_snn.py` header): compact spiking CNN (snnTorch LIF, surrogate gradients) on SAME tomato leaf splits as CNN baseline for honest CNN-vs-SNN comparison. Net: 128px → Conv3-32/LIF/Pool → Conv32-64/LIF/Pool → FC(64*32*32,256)/LIF → FC(256,10). Static image repeated over T steps; loss = CE on summed membrane/readout spikes. Saves `best_snn.pt + metrics_snn.json`. Direct EfficientNet conversion rejected: rate-coding depthwise SiLU net needs 100+ timesteps × 12.7k imgs on CPU (too slow) and lossy.
- New dep: `snntorch==1.0.0` (CPU; persistent venv `~/.venvs/neurocrop`, `/tmp/opencode/neurocrop-env` wiped again).
- TDD smoke DONE: `tests/test_snn_smoke.py` (1 epoch / T=5 / 64 train / 32 val / img 64 → `runs/run_snn_smoke/metrics_snn.json + best_snn.pt`) → GREEN. `runs/run_snn_smoke/metrics_snn.json`: val_acc 0.5938, spike_rate 0.00086, params 4,250,826, held-out test n=2,734 untouched.
- Full run PENDING (where work stopped): `runs/run_snn_tomato/` exists but EMPTY (0 files); `run_snn_tomato.log` shows two starts (`classes=10 train=12707 val=2719 test=2734 steps=25`, restart 2026-09-10T18:50:56Z with persistent venv) with no `metrics_snn.json` / `best_snn.pt` written — 5-epoch × T=25 CPU run never completed (killed/interrupted, no checkpoint).
- RESUMED 2026-09-10 ~19:05 UTC: launched `~/.venvs/neurocrop/bin/python scripts/train_snn.py --epochs 5 --timesteps 25 --batch 32 --img 128 --workers 4 --out runs/run_snn_tomato` (nohup, PID 810, ~450% CPU, log `run_snn_tomato.log`). Est. ~3–4 h CPU. Monitor: `tail -f run_snn_tomato.log; ls -lh runs/run_snn_tomato/` — done = `best_snn.pt + metrics_snn.json`.
- KILLED by environment 2026-09-10 ~19:14 UTC: WSL rebooted (`uptime` 1 min, journal shows unclean shutdown/remount at 19:14), process gone, log stuck at header line, `runs/run_snn_tomato/` still empty — no code bug, no epoch had finished (first epoch needs ~30–40 min).
- Hardened + RELAUNCHED ~19:16 UTC: `scripts/train_snn.py` now saves `best_snn.pt` on every improvement + `checkpoint_last.pt` (epoch/model/opt/best_acc/history) each epoch, so a reboot/OOM-kill loses at most one epoch; also guards `best_state is None`. Relaunched with `--workers 2` (same math, lower loader memory) as PID 557. Same monitor as above; resume point = `checkpoint_last.pt` if killed again.
- KILLED AGAIN ~19:41 UTC (2nd time): journal shows shutdown sequence 19:28–19:30 + 19:41 (`unclean shutdown`, `Reached target shutdown.target`) — host is restarting WSL every ~10–25 min. PID 557 gone, log stuck at header, `runs/run_snn_tomato/` empty again. Two identical environment kills → per debugging discipline, NO blind 3rd full relaunch (3–4 h job cannot fit a ~20-min reboot window).
- Decision: prove the checkpoint path with a short pilot that fits the window (`run_snn_pilot/`: 1 epoch, T=10, img 96, 512 train / 128 val, ~minutes), keep full 5-epoch run gated on host stability (needs human: check Windows sleep/update/WSL auto-stop).
- PILOT DONE ~19:46 UTC: `run_snn_pilot/` 1 epoch in 1.1 min → val_acc 0.258 (pipeline proof only, not a result), `best_snn.pt` (37 MB) + `checkpoint_last.pt` (109 MB) + `metrics_snn.json` all written — checkpoint path PROVEN. Full-run per-epoch cost scales to ~25–30 min at T=25/img 128 (vs ~20-min reboot window), so full run stays gated.
- 6-HOUR PLAN (user-approved ~19:53 UTC, standing permission for heavy compute — do not re-gate): 5 epochs × T=15 (not 25) × batch 16 (not 32) × img 128. Why: pilot scaling → ~71 min/epoch ≈ ~6 h total; keeps epoch count equal to CNN (5), timesteps still show real LIF dynamics (vs pilot's 10). Batch 16 forced by RAM: batch 32 hit 7.7/7.8 GB + swap (OOM-certain), batch 16 sits at ~3.6 GB flat. T25/batch32 attempt (PID 683) killed cleanly before OOM, nothing lost (no epoch had finished). Differences vs CNN (batch 32, 224px) logged as honest limits for the comparison.
- FULL RUN (3rd launch) ~19:53 UTC, PID 753: `train_snn.py --epochs 5 --timesteps 15 --batch 16 --img 128 --workers 2 --out runs/run_snn_tomato`, stable at ~195% CPU / 3.6 GB. First `epoch 1/5` line expected ~21:05. Monitor: `tail -f run_snn_tomato.log; ls -lh runs/run_snn_tomato/`.

## 25.9 SNN full run finished ALL 5 epochs — then a checkpoint bug ate the best (found + fixed 2026-09-11)

- Run PID 753 completed 01:43 UTC (~6 h, no reboot this time): ep1 loss 4.71 val 0.350 / ep2 3.37 val 0.246 / ep3 3.51 val 0.350 / ep4 3.75 val 0.348 / ep5 4.35 val **0.055** (late collapse; best val 0.3505).
- Held-out TEST (`scripts/eval_snn.py`, NEW — test split still never trained on): **test_acc 0.055**, all 2,734 predictions collapsed to one class. Val re-eval also 0.055 despite log saying 0.35 → pipeline bug, not just a weak model.
- ROOT CAUSE (verified 24/24 tensors identical between `best_snn.pt` and final `checkpoint_last.pt`): `best_state = {k: v.cpu() ...}` — `.cpu()` on CPU tensors returns SELF, no copy, so `best_state` aliased live params and the final save persisted collapsed epoch-5 weights over the epoch-1 best. Same one-line pattern existed in `scripts/train_baseline.py` (fixed too; CNN was lucky — ep5 val 0.976 ≈ best 0.9846, and a real eval now confirms CNN test **0.9740**, matching the old claim).
- FIX: `.detach().cpu().clone()` in both trainers + `scripts/eval_snn.py` (`--split test|val`) and `scripts/eval_baseline.py` (NEW) for honest held-out reporting.
- LR PROBES (1 epoch, 512 train / full-val check, img 128, T=15): LR 1e-3 → loss 24.3 / val 0.22 (unstable, same as diverged run); LR 3e-4 → loss 21.8 / val 0.44 subset / 0.37 full-val (sane, no collapse; saved file verified working). Evidence-based call: full re-run at LR 3e-4.
- FULL RE-RUN ~02:30 UTC, PID 2352: `--epochs 5 --timesteps 15 --batch 16 --img 128 --workers 2 --lr 0.0003`, ~6 h. Old collapsed `runs/run_snn_tomato/` cleared first (only mush + logs; nothing of value lost — best number 0.3505 survives in this log).

## 25.10 SNN re-run DONE — honest CNN-vs-SNN numbers (2026-09-11 ~09:15 UTC)

- Re-run PID 2352 finished 09:12 UTC, all 5 epochs, no crash: ep1 loss 3.09 val 0.580 / ep2 1.52 val 0.516 / ep3 1.51 val 0.542 / ep4 1.41 val **0.615** / ep5 1.28 val **0.709** (best). Stable convergence — LR 3e-4 call confirmed (vs 1e-3 run that collapsed ep5).
- Best-file integrity PROVEN: `best_snn.pt` == final checkpoint model (ep5 best, 24/24 tensors), and held-out TEST (`scripts/eval_snn.py --split test`, 2,734 never-trained images): **test_acc 0.7121, macro-F1 0.6408** — reproduces val 0.709. The `.clone()` fix works end-to-end.
- CNN-vs-SNN (same leaf splits, tomato 10 classes): CNN EfficientNet-B0 test **0.9740** / macro-F1 0.969 vs SNN spiking-CNN test **0.7121** / macro-F1 0.641. Gap ≈ 26 pp — expected: lab images, tiny 16.8M-param SNN from scratch vs ImageNet-pretrained EfficientNet, 5 epochs, no augmentation parity. Honest limits: SNN batch 16 vs CNN 32 (RAM), T=15, img 128 vs 224. Field gap since measured: transfer CNN 0.261 / SNN 0.145, fine-tuned 0.464 / 0.203 (see §25.11, §25.13).
- Artifacts: `runs/run_snn_tomato/{best_snn.pt, checkpoint_last.pt, metrics_snn.json, test_metrics.json}`; eval scripts `scripts/eval_snn.py`, `scripts/eval_baseline.py` (CNN test re-verified 0.9740 with real script).

## 25.11 PlantDoc field-transfer test DONE — honest field gap (2026-09-11)

- Protocol (per registry D2 design): PlantVillage-trained models → PlantDoc upstream TEST rows only (`split=='test'`, `host=='Tomato'`), NO retraining. Download: `data/plantdoc-full/manifest.json` (2,578 rows; upstream splits in-column: 2,342 train / 236 test — matches registry).
- Mapping: 9 of 10 tomato classes map (`Tomato leaf`→healthy … `Tomato mold leaf`→Leaf_Mold); **Target_Spot has no PlantDoc equivalent** (model predictions landing there count as errors: CNN 0, SNN 1). Tomato test = **69 imgs, 8 classes** (no spider-mites/Target_Spot in test) — tiny per-class sets, wide confidence intervals, never claim SOTA (registry risks, honored).
- Results (`scripts/eval_transfer.py` NEW, `run_transfer_{cnn,snn}/transfer_metrics.json`): CNN **0.2609** acc / 0.143 F1 (lab was 0.9740); SNN **0.1449** acc / 0.042 F1 (lab was 0.7121). Field gap is real and large for both — the −31%-style transfer loss the registry warned about, measured not assumed.
- Per-class (CNN): Early_blight R=0.56, Late_blight 0.50, Septoria 0.55 transfer; Bacterial_spot/Leaf_Mold/healthy/mosaic collapse to ~0. SNN keeps only Late_blight (R=0.90), rest ~0. Blight lesions survive the lab→field shift best; spots/molds/healthy do not. Fine-tune-as-second-number is future work, not done here.

## 25.12 Obj-2 spike-encoding POC DONE — one tensor covering all 6 objectives (2026-09-11)

- What: `scripts/spike_encode.py` (NEW, TDD: `tests/test_spike_encoding_2_1.py` 6/6, full suite 23/23). 9-sensor vector → min-max normalize with `neurocrop_config.json` ranges (read-only) → Bernoulli rate code; image → 16×16 grayscale → same rate code; `encode_unified` → **[T, 265] binary spikes + {mean_rate, sparsity, sensor_rate, image_rate}**. Seeded, deterministic. Honesty: pixel-rate POC, no learned features — the learned SNN sits downstream.
- Proof on REAL files: sample sensor row (ZONE_1) + real `Tomato___Early_blight` leaf → (25, 265), sparsity 0.61.
- Objective coverage: Obj-1 uses registry datasets + sensor rows; Obj-2 IS this POC; Obj-3/4 consume its output (BEFORE/EVENT/AFTER windows encode as sequences next); Obj-5 gets sparsity as the energy proxy; Obj-6's sensor stream is already one input branch.
- Next: feed unified spikes into a 2-branch SNN (sensor-MLP + image-CSNN, late fusion) for Obj-3.

## 25.13 Fine-tune second numbers DONE (2026-09-11)

- What: `scripts/finetune_transfer.py` (NEW, TDD 3/3) — fine-tune base weights on PlantDoc tomato-train only (611 train / 66 val, seeded 90/10 stratified), upstream test NEVER touched. Shared `scripts/tomato_labels.py` (stdlib-only mapping, no drift); `--init-pt` resume flag added after host reboot killed the first CNN attempt at epoch 3 (4th reboot kill overall — per-epoch `best_ft.pt` saves meant only ~5 min lost); `--weights` flag added to `eval_transfer.py`.
- CNN (LR 1e-4, 10 ep, ~1.2 min/ep): train loss 4.49→0.94, val 0.303→0.470. Transfer test: **0.2609 → 0.4638** acc (+78%), F1 0.143→0.351.
- SNN (LR 5e-5, 10 ep, ~3.6 min/ep): train loss 7.65→1.47, val 0.197→0.227 (66-img val, noisy). Transfer test: **0.1449 → 0.2029** acc (+40%), F1 0.042→0.128.
- Honest reading: fine-tuning helps both, CNN far more (pretrained features adapt fast; SNN from-scratch features + 611 field imgs + surrogate gradients = slow). 69-img test → wide intervals, unchanged caveat. RQ2 first+second numbers now complete for both models.

## 25.14 Sensor-side SNN event classifier DONE (2026-09-11)

- What: `scripts/train_sensor_snn.py` (NEW, TDD 3/3, suite 29/29) — sliding W=8 windows of normalized 9-sensor rows (level-coded currents over 8 LIF steps) → EVENT/NORMAL. Net 9→64→32→2 (2,786 params). Labels = injected-spike ground truth in `data/sim/pcse_bridge_readings.csv` (281 windows, 8 positive; class-weighted loss).
- Result (`run_sensor_snn/`): best val **F1 1.00**, final recall 1.00 / precision 0.40, mean spike rate 0.075. Honesty: val has only 2 positive windows and stratified split leaks overlapping windows — pipeline proof (sensor spikes → event decision, the Obj-3/4 path), NOT a performance claim.
- First SNN on the SENSOR side (all prior SNN work was image-only); fuses with the image branch next (Obj-3), and its spike rate joins the Obj-5 energy story.

## 25.14b Obj-4 early-warning protocol DONE — model fails it honestly (2026-09-12)

- Protocol: `scripts/early_warning.py` (TDD 3/3) — for each known onset, score windows ENDING 1..16 steps before it; lead = longest firing run × 15 min. Bridge extended backward-compatibly (`--extra-events`, `--ramp-steps`; default regen reproduces original CSV 0/7,776 cells): `data/sim/earlywarn_bridge.csv` = 7 days, 5 onsets, 8-step (2h) linear prodromes (`RAMP` rows), seed 7.
- Result (`run_earlywarn/`): leads **0, 165, 0, 0, 0 min** (mean 33), false alarms 25/585 (4.3%). Abrupt-spike control scores 0 as required.
- Honest reading: the protocol works, the MODEL doesn't reliably early-warn — it memorized ONE training spike (F1 1.0 on overlapping windows) and fires inconsistently (the single 165-min lead even spans pure-normal windows). Fix is retraining the sensor-SNN on multi-event data, not tuning the metric. That retrain is next for Obj-4.

## 25.15 Obj-6 offline message system DONE (2026-09-11)

- What: `scripts/offline_msgs.py` (NEW, TDD 5/5, suite 34/34) — store-and-forward advisory queue for very-low-network areas. `enqueue()` persists to `outbox.jsonl` (survives offline); `pack()` compresses to ≤160-char ASCII (`NC1 ZONE_1 2026-09-06T06:30:00 AT,RH,SM,ST,LW ja` = 48 chars, SMS-sized); `flush()` sends when any link exists else bumps retries and keeps all; `render()` localizes at the handset. Transport simulated (queue/retry real, radio fake) — stated, not hidden.
- Languages (per request): EN + Hindi + Marathi (India) + Japanese (Japan); Telugu template retained. Sensor names stay English in all languages (farmer validation pending — same rule as §25.4). 9-sensor vector order untouched (only a `ja` template key added to config).
- Proven on the real archived event (`runs/run_output/event_archive.json` → 48-char pack, all 4 renders clean, flush offline→online cycle verified).

## 25.16 Edge benchmark + cotton/rice survey DONE (2026-09-11)

- Edge (`scripts/edge_bench.py`, TDD 1/1, `runs/run_edge_bench/edge_bench.json`, 200 tomato test imgs, batch-1 CPU): CNN **26.3 ms/img**, 4.0M params, 16.3 MB, acc 0.975; SNN **152 ms/img** (5.8× slower — 15 timesteps on CPU), 16.8M params, 67.3 MB, acc 0.695, output spike rate 0.0013.
- Honest Obj-5 reading: on CPU the SNN is slower AND bigger — its advantage is spike sparsity (0.13% output activity) which pays off only on event-driven neuromorphic hardware, not on this CPU. No Pi/Jetson run yet.
- Survey (web, not downloaded): cotton → Mendeley `t9hgvk2h9p` (CC BY 4.0, 1,373+4,963) recommended, `74jsdxtmx2` (CC BY 4.0 + severity levels, Indian institute — best Obj-4 proxy), SAR-CLD-2024 (license unverified); rice → HF `Project-AgML/paddy_disease_classification` (10,407 imgs, license to verify — CHECKED 2026-09-12: card states no license, upstream IEEE Dataport restricted → NOT downloaded), `LeafNet75` (card claims Apache-2.0 but viewer shows broken label encoding → NOT downloaded). Logged as D3/D4 SURVEY entries in `data/DATASETS.md`.

## 25.17 Sensor-SNN retrain FIXES early warning (2026-09-12)

- Fix: `build_windows(..., include_ramp=True)` (RAMP-prodrome windows join positives) + `--include-ramp` flag; retrained on `data/sim/earlywarn_bridge.csv` (665 windows, 80 positives, 50 epochs, seconds): best val **F1 0.63** (honest, non-trivial vs the leaky 1.00).
- Re-measured (`run_earlywarn_v2/`): leads **75, 90, 75, 30, 90 min** — ALL 5 events early-warned, mean 72 min. Abrupt-spike control still **0** (no phantom early warning).
- Stated trade-off: false alarms rose 25/585 → 63/585 (4.3% → 10.8%) — RAMP-positive training makes the model fire more readily. Tuning that trade-off (thresholds, more events) is future work.

## 25.18 Fusion SNN architecture proof DONE (2026-09-12)

- What: `scripts/fusion_snn.py` (TDD 3/3) — frozen image branch (`runs/run_snn_tomato`) + frozen sensor branch (`run_sensor_snn_v2`) + randomly-initialized fusion head over hook-tapped embeddings (256+32). No train-file modifications (hooks only). Forward returns disease_img + event + embeddings + disease_fused.
- Proven: shapes; disease_img == standalone SNN and event == standalone sensor-SNN predictions (wiring correct); branches stay frozen while head trains. Live demo: real Late_blight leaf → class 2 correct; real bridge window through the pipe.
- Stated limit: fusion head UNTRAINED — no paired image+sensor labels exist. Training it honestly needs field collection (paired photo + window + outcome). No pseudo-paired numbers fabricated.

## 25.19 Rectify pass + repo reorg DONE (2026-09-12)
- Rectified: dead `/tmp` venv paths in all test/docstring run-commands → persistent venv / `sys.executable` (both old smokes re-proven green); 2 stale readme lines fixed; all 14 scripts + bridge + evaluate `--help` verified; sensor-SNN retrained RAMP-aware (§25.17); fusion proof (§25.18).
- Verified: full suite **43/43** (38 fast + 5 slow smokes, each executed), sensor eval unchanged (`EVENT→EVENT 1`, false-WATCH 0).
- Reorg: `archive/old_runs/` ← 12 superseded run dirs (verify_*, bridge_wlp, sample_*, pilot, probes, earlywarn-v1); `archive/logs/` ← 7 logs; `archive/` ← step3 WLP csv; deleted `__pycache__` ×3, empty `opencode/`, 2 regenerable eval reports. Live model dirs, test-input CSVs, `runs/run_output/` (test dependency) untouched. Post-reorg suite re-verified.

## 25.20 PAR night guard + crop-download blocks (2026-09-12)
- PAR guard (`neurocrop.py` + `neurocrop_config.json` `par_night_threshold: 20.0`, TDD 3/3): PAR counts only when both readings are daylight — dawn/dusk swings are diurnal, not crop events. Bridge false-WATCH 63→59 (22.0%→20.6%), EVENT recall intact, both pipelines still archive exactly 1 event. Remainder is RH/leaf noise → per-crop thresholds are the next detector step.
- Crop downloads BLOCKED honestly: rice AgML mirror states no license (upstream IEEE Dataport restricted) → not downloaded; LeafNet75 card claims Apache-2.0 but its viewer errors on broken label encoding → not downloaded; Mendeley cotton sets need login (no public file endpoint). Registry D3/D4 stay SURVEY.
- Sections §§25.12–25.19 reordered chronologically (they had drifted).

## 25.23 CUDA env verdict: GPU exists, now used (2026-09-13)

- Found: RTX 4050 6 GB visible in WSL all along; venv torch was CPU-only (my day-one miss, logged). New `~/.venvs/neurocrop-cu126` (torch 2.14+cu126, snntorch, spikingjelly); CPU venv untouched as fallback. Mirror needed UV_HTTP_TIMEOUT=600 for 800 MB nvidia wheels.
- Verdict smoke: forward batch16/T15 peaks **0.42 GB** (cap 4.0 GB, headroom huge for inference; training memory measured at run start). GPU 51°C.
- Policy: GPU = gradient training + high-T eval only; everything green stays on CPU by default.

## 25.21 Per-crop thresholds (Potato) DONE (2026-09-12)

- Evidence first: bridge NORMAL max vs EVENT magnitudes per sensor — air 9.2/35.5, RH 9.8/80.4, VWC 3.4/53.5, soilT 11.6/21.7 (%); leaf INVERTED (321/43, rain-driven); 38/41 false triggers were leaf alone; event transition fires air/RH/VWC/soilT (no leaf).
- Change (`neurocrop.py` `detect_event(..., crop_type=None)` + `per_crop.Potato`: pct 15%, leaf abs 3.0→85.0; unknown crops + Tomato fall back to global; `evaluate.py` now passes crop_type like the pipeline — it was silently mirroring old behavior).
- Result: bridge false-WATCH 59→38 (20.6%→13.3%), EVENT recall 1.0, sample (Tomato) 0.0 unchanged, both pipelines still 1 event. All remaining 38 are daytime PAR volatility (sine slope + noise) — PAR rate guard is the next detector step. TDD 4/4, suite 45 fast PASS.

## 25.22 Augmented 10-epoch SNN: honest negative (2026-09-12/13)- Run (PID 650, ~14 h, `run_snn_tomato_aug/`, LR 3e-4 + `--augment` crop/flip + `--resume` support, both TDD-tested): ep2 0.584 → ep4 dip 0.425 → ep7 best **0.606** → ep9 wobble → ep10 0.590. Held-out test **0.6050** (reproduces val; best-file integrity re-verified 16/24 tensors differ from final).
- Bottom line: 10 augmented epochs (0.605) UNDERPERFORM the plain 5-epoch run (0.712). Augmentation at LR 3e-4 destabilized late training instead of closing the gap. `runs/run_snn_tomato/` stays the champion — fusion branch untouched (correct). Next gap levers, if ever: lower LR + augmentation, or T=25 with the memory for it — not another blind long run.

## 25.24 GPU online + tomato extension D5 (2026-09-13)

- GPU: RTX 4050 6 GB was visible all along; CPU-only torch was my day-one miss. New `~/.venvs/neurocrop-cu126` (torch 2.14+cu126, snntorch, spikingjelly; CPU venv untouched). Verdict smoke: forward batch16/T15 peaks 0.42 GB (cap 4.0). Policy: GPU = gradient training + high-T eval; everything green stays CPU by default.
- Trainer port: `--device cuda/cpu` in `train_snn.py` (default cpu, behavior preserved — CPU smoke re-proven), VRAM peak logged to metrics, `--augment`/`--resume` TDD-tested.
- D5 tomato extension: GitHub CC BY 4.0 set (10,584 imgs) downloaded — but 9,558 are PlantVillage reshuffles INCLUDING 1,416 test images. Naive merge rejected; kept `clean_train_extra.json` = 1,026 verified-new images, train-only (mosaic-heavy: 665, our rarest class).
- Next: ResNet-18 teacher (gate 0.96) → SpikingJelly conversion → recovery.

## 25.25 Converted SNN hits 0.9835 — parity (2026-09-13)

- Teacher (`scripts/train_teacher.py`, TDD 3/3): ResNet-18 ImageNet-pretrained, AvgPool variant (conversion-clean), fine-tuned 8 epochs on GPU (~1.2 min/ep, 3.1 GB VRAM): val **0.9915**, held-out TEST **0.9931** — beats EfficientNet's 0.9740. D5 1,026 merged train-only.
- Conversion (`scripts/convert_teacher.py`, TDD 2/2, SpikingJelly Max-norm): direct convert of MaxPool net FAILED (0.149 — rate-coding equivalence needs AvgPool, literature-confirmed); avgpool-surgery-without-retrain also fails (0.03 — expected). Retrained-avgpool teacher converts cleanly: T=128 → 0.7129, T=256 → 0.9360, **T=512 → 0.9835** (gap under 1 pp, ~24 min eval).
- Transfer (no retraining, 69 field imgs): converted SNN **0.3188** — beats CNN's 0.261 and surrogate's 0.145.
- Scoreboard: CNN 0.9740 / surrogate-SNN 0.7121 / converted-SNN **0.9835** / teacher 0.9931. Parity goal MET — by conversion, not surrogate training (stated). Surrogate path stays as the low-timesteps research line; conversion is the deployable accuracy line.

## 25.26 Monsoon/typhoon bridge climates DONE (2026-09-13)

- What: `--climate {default,monsoon,typhoon}` in `pcse_bridge.py` (TDD 3/3) — monsoon sustains humidity uplift (India), typhoon saturates one mid-window storm day (Japan); injected event preserved in both. Backward compatible (default regen still 0 diffs).
- Proof (`data/sim/monsoon_bridge.csv`, 288 rows, kept): pipeline archives exactly 1 event (EVENT→EVENT 1); false-WATCH was 38/286 at the time, later driven to 0 by the PAR rate guard (§25.27).
- Japan/India framing: detector + sensor-SNN now have monsoon/typhoon fixtures to run against; rice/cotton training data still the external blocker.

## 25.27 PAR rate guard + graded response + robust conversion (2026-09-14)

- PAR guard: NORMAL 15-min PAR steps peak at abs 152 (dawn/dusk slope) while heat events move PAR ≤23 — PAR never contributed a true trigger (38/38 false). Global + Potato abs guard 30→160 (TDD, `test_detector_1_3c_par` now 5 tests): bridge AND monsoon false-WATCH **38→0**, EVENT recall 1.0, sample 0.0, pipelines still 1 event each. Dust-storm collapses (1500→200) still fire.
- Graded response: `build_watch_advisory()` (urgency monitor) in all 5 languages + `watch_log.jsonl` + per-zone `zone_summary.json` heartbeat — silence now means healthy, not dead sensors (TDD 3/3).
- Conversion: SpikingJelly `99.9%` robust-norm mode added (`--mode`); at T=128: test **0.9627** (gap 3pp, 7 min) with transfer 0.232 — the deployable operating point vs Max T=512's 0.984/0.319. Full ladder: Max T8 0.00 / T128 0.713 / T256 0.936 / T512 0.984; 99.9% T128 0.963.

## 25.28 GAP tiny SNN + panel brief DONE (2026-09-14)

- GAP head (`--gap` in `train_snn.py`, TDD): AdaptiveAvgPool replaces the 16.7M flat FC → **72,906 params, 293 KB** (230× smaller). Trained 5 ep GPU (~4 min/ep, batch 16 = 2.9 GB VRAM, under cap; reboot killed ep5, `--resume` finished it in production).
- Result (`runs/run_snn_gap/`): val **0.9128**, held-out test **0.8983**/F1 0.873, transfer 0.174 — beats the 16.8M net (0.712) on every axis. Architecture > epochs.
- `eval_snn.py` / `eval_transfer.py` take `--gap` for GAP weights.
- Panel brief: `docs/panel-brief.md` — one-page scholarship artifact (numbers, honest limits, field-pilot ask).

## 25.29 Converted low-T recovery: honest negative (2026-09-14)

- What: `scripts/finetune_convert.py` (TDD 2/2) — 99.9% conversion then surrogate fine-tuning on PlantDoc-train (611/66) at low T, upstream test read-only. VRAM policy enforced live (batch16/T32 hit 5.7 GB → killed, relaunched batch8/T16 then batch2/T64, all ≤3.5 GB).
- T=16: best val 0.364, transfer **0.246**. T=64: best val 0.485, transfer **0.304**.
- Bottom line: low-T recovery does NOT beat zero-shot high-T (0.319 @T512). Rate codes at T≤64 are too coarse for 611-image fine-tuning to fix. Deployable-accurate (≥0.95 at low T) stays open — needs more data or hybrid recipes, not more blind runs.

## 25.30 Final cleanup DONE (2026-09-14)

- Archived 5 more superseded dirs (maxpool teacher, failed/ladder conversions, aug-10ep run → `archive/` now 17 dirs, 1.1 GB); deleted 11 regenerable smoke dirs + 3 `__pycache__` + 2 root logs (smoke regeneration proven: deleted `runs/run_sensor_snn_smoke` recreated green).
- Fixed `convert_teacher.py` default weights → avgpool teacher (old default pointed at archived maxpool dir).
- Layout rule going forward: top-level `run_*` = live model outputs referenced by scripts/tests; everything superseded goes to `archive/`; smoke dirs are disposable. Post-clean suite green.
- Reading note: `run_*` paths in §§25.5–25.22 predate the reorgs — superseded ones now live under `archive/old_runs/`, logs under `archive/logs/`. Numbers unchanged.

## 25.31 Proposal-aligned restructure: 4 sensors, delta SNN, live system (2026-12-16)

Authority: the original proposal's six objectives (quoted in `docs/requirements.md`).

- **Sensors 9 → 4** (air temp, RH, soil moisture, CO₂ = the proposal's "temperature, humidity, soil moisture, gas"). Soil temperature was air − 1.5 °C in the simulator (redundant); pH/EC/PAR/leaf wetness are not in the proposal and carried no stress signal. The old config is at `archive/superseded/neurocrop_config_9sensor_2026-09-14.json`; old runs are in `archive/old_runs/*_9sensor`. The PAR guard and fusion_snn.py (untrained head) moved to `archive/superseded/`.
- **Delta ON/OFF spike encoding** (`spike_encode.delta_encode`, thresholds = detector absolute guards) now feeds the sensor SNN, so Obj-2 is in the working pipeline. New sensor SNN `runs/run_sensor_snn_delta`: val F1 0.933, 2,722 params.
- **Lead-time metric fixed**: before, the metric counted the longest firing run anywhere and had no cap. Now it counts only the run still on at onset, capped at the prodrome length. New held-out simulated week `data/sim/earlywarn_holdout.csv` (seed 11). Held-out: 5/5 warned, lead [120,105,120,120,90], FAR 3.1 %. The old 9-sensor model on the same week: 4/5, mean 42 min, FAR 10.6 %. Abrupt control: 0.
- **Pipeline bugs fixed**: zone stats were counted into the wrong zone (stale `stats` variable); the farmer alert went out only after context capture (75 min late) and was queued twice. It is now sent once, at event start. Restart-safe (`Pipeline(fresh=False)`).
- **Live system** `neurocrop_live.py` + `firmware/neurocrop_node/neurocrop_node.ino`: ESP32 JSON over USB serial, laptop timestamps, soil calibration, fault/lost-reading/restart/offline reports, never invents missing values, early warning, photo inbox → GAP SNN → disease/pest(infestation)/uncertain alerts, offline `alerts.html` page. Tested by replay (`tests/data/replay_two_zones.jsonl`) only; **hardware untested, firmware not compiled yet**.
- **Image model**: `scripts/predict_image.py` (GAP SNN, confidence gate 0.6). Test 0.931; ≥0.6 → 94.2 % coverage, 95.6 % accuracy. Field (PlantDoc 69) re-measured on current weights: 0.203 (`runs/run_transfer_gap_dec05`).
- **Data repair**: `data/sim/sample_sensor_readings.csv` had lost its `timestamp` header on 2026-10-18 (every row invalid). It was restored from the JSON copy; the damaged file is in `archive/damaged/`.
- **Windows portability**: UTF-8 file reads, UTF-8 console, `sys.executable` in tests, environment-only tests skip with a reason. `requirements.txt` added.
- **Tests**: 57 passed, 9 skipped on Windows (`python -m pytest tests -q`); PCSE bridge tests 3/3 in WSL. New: `tests/test_live_two_zones.py`.
- **Docs**: `docs/requirements.md` (objectives verbatim + status), `docs/hardware.md` (BOM, wiring, calibration, physical test checklist), `docs/panel-brief.md` rewritten; old versions in `archive/superseded/docs_2026-09-14/`.

## 25.32 Objective 3 field photos, Objective 4 standard-AI comparison, paired-data logging (2026-12-17)

- **Field photos (Obj-3):** added TOM2024 (Burkina Faso field phone photos, CC BY 4.0; 4 tomato classes; split by capture day so no photo session spans splits; `scripts/prep_tom2024.py`, `data/DATASETS.md` D6). Fine-tuned the ImageNet ResNet-18 teacher on PlantDoc + TOM2024 field photos with PlantVillage replay (`scripts/finetune_field.py`), then converted it to a spiking IF network with 99.9 % normalisation (`scripts/eval_field.py --arch converted`). Held-out results at 256 steps: TOM2024 0.885, PlantDoc 0.493, lab 0.956. Before: the small SNN scored 0.056 / 0.203. This is now the live photo model (`scripts/predict_image.py`, ~8 s/photo on the laptop CPU, needs spikingjelly).
- **Negative results kept:** the small GAP SNN cannot learn field photos (PlantDoc 0.13, and its lab accuracy collapses to 0.69). Max-norm conversion at 64 steps fails (lab 0.235). PlantDoc-only adaptation does not transfer to TOM2024 (0.145). Without adaptation, the model is confidently wrong on field photos: 86 % of PlantDoc photos pass the 0.6 confidence gate, and only 24 % of those are right.
- **Joint image+sensor SNN (Obj-3):** `scripts/multimodal_snn.py`. The image branch is the converted network's spikes; the sensor branch population-codes temperature, humidity, soil moisture and CO₂. It is trained on SIMULATED sensor pairings drawn from literature weather ranges per disease, with shuffled and uninformative sensor controls. Image-only → joint: TOM2024 0.880 → 0.906, PlantDoc 0.435 → 0.464, lab 0.970 → 0.979; with shuffled or uninformative sensors it falls back to image-only level (`runs/run_multimodal_snn/`). Small gain, one seed, simulated pairings: this tests capability only; RQ2 needs real paired data.
- **Early warning vs standard AI (Obj-4, H0/H1):** `scripts/ew_compare.py` runs on 11 unseen simulated weeks (`scripts/make_virtual_scenarios.py`: shape, length, size, climate and abrupt variations) × 3 seeds. Methods: SNN, threshold rule, logistic regression, two ANNs and a GRU. The SNN warns earliest; an ANN on raw values has almost no false alerts; the SNN's energy advantage (~14× vs the matched ANN) is theoretical (45 nm op costs), and on the laptop CPU the SNN is slower.
- **Send-on-delta encoding** (`spike_encode.sod_encode`) fixes the delta SNN's blindness to slow drift: on the 12-h build-up, 0.7/5 → 4/5 warned. It is the new live sensor model (`runs/run_sensor_snn_sod`). Its alert rule (P≥0.9 for 2 windows) was tuned on a separate validation week (`scripts/ew_calibrate.py`): 0.4 false alerts/week over 10 test weeks, but slow 12-h build-ups are missed with the tuned rule.
- **Paired data collection (item 3):** each photo is logged with the zone's measured 2-h sensor window. `neurocrop_live.py --observe ZONE CODE` records what a person saw; `scripts/build_paired_dataset.py` builds the paired dataset (labels from humans only) and a symptom-lead report.
- Tests: 67 passed, 9 skipped (Windows).

## 25.33 Work before the hardware arrives (2026-12-17)

- **Real sensor data (Obj-1/4):** public AGC 2019 greenhouse dataset (CC0; D8 in `data/DATASETS.md`): measured air temperature, RH, CO₂ and slab water content, 6 tomato compartments × 166 days (`scripts/prep_greenhouse.py`, gaps left empty). `scripts/ew_real.py`: the live sensor SNN would alert ~33×/week on these healthy crops (morning warm-up looks like heat/dry stress; simulated CO₂ was unrealistically flat). Raw-value models hardly alert but also miss injected stress. Fix tested in `scripts/ew_diurnal.py`: input = change vs the same time yesterday + per-site spike thresholds learnt in a 7-day baseline (`spike_encode.fit_site_thresholds`): 8.8 alerts/week, 91 % of injected stress caught, simulation still 39/44 warned. Live model NOT changed (user decision pending).
- **Joint photo+sensor SNN, 5 seeds:** gain over photo-only is small and inconsistent (TOM2024 0.883 → 0.900, better in 3/5 seeds). The single-seed result in 25.32 was optimistic (`runs/run_multimodal_snn/multiseed_summary.json`).
- **Photo SNN speed:** early exit does not help (accuracy rises until 256 steps; `scripts/early_exit_photo.py`). The laptop GPU runs the same model in 0.9 s/photo vs ~8–12 s on CPU; `predict_image.py` now uses CUDA when available.
- **Photo robustness** (`scripts/photo_robustness.py`): JPEG compression harmless; blur / low resolution −7 points; dark / overexposed −11 to −15 points on TOM2024.
- **Hardware readiness, software only:** firmware compiles with 0 warnings (`runs/run_firmware_compile/`); Wokwi simulator files (`firmware/neurocrop_node/wokwi/`); emulated ESP32 over the same serial code (`scripts/fake_esp32.py`, live `--port socket://…`, `tests/test_fake_esp32.py`: faults, dropped link, offline); 7-day 2-zone soak: memory flat (`scripts/soak_test.py`, `runs/run_soak/`).
- **Neuromorphic / low power:** sensor SNN exported to NIR, read back and verified exactly (`scripts/export_nir.py`, `runs/run_nir_export/`); 8-bit weights give identical alerts at 2.7 KB (`scripts/quantize_sensor_snn.py`); battery-based laptop energy script ready (`scripts/laptop_power.py`, needs a run on battery).
- **Translations:** review sheet `docs/translation_review.csv` + `scripts/translation_review.py apply` (keeps a backup, rejects lost placeholders).
- User steps: `docs/before-hardware-guide.md`. Tests: 73 passed, 9 skipped (Windows).

## 25.34 Early warning fixed for real sensor behaviour (2026-12-18)

- `scripts/ew_adapt.py`: models learn "normal" from REAL greenhouse readings (AGC 2019, 4 compartments, before 2020-03-23) with the project's stress pattern added in varied shapes/lengths/sizes, plus the simulated week. Input = change vs the same time yesterday; per-site send-on-delta thresholds (SNN) or scaling (ANNs) from each site's first 7 days. Global alert rule chosen on validation; tested on 2 other compartments from 2020-03-23 after their own 7-day baseline (unseen compartments and dates). Alerts: once per firing run, 6-h cooldown; an event counts only if an alert is sent before onset.
- Results (3 seeds): SNN 0.22 false alerts/week, 100 % / 98 % / 75 % warned (full / half / 12-h), 58 min lead; previous live model 38 false alerts/week on the same data. Logistic regression 2.7, MLP 1.6, GRU 4.5 false alerts/week. **ANN twin with the same spikes is equal** (0.27, 99 %; `runs/run_ew_adapt_mlp_sod/`): the gain is the input design, not spiking. Re-tuning the rule per site from one week is worse for all methods (too little data); the "site guard" (only stricter) is used instead.
- Simulated weeks cross-check: all events warned in 7/10 build-up weeks; misses short 1-h (3/4), half-size (1/4) and 12-h (0/4) simulated build-ups.
- Live: `runs/run_sensor_snn_resid/` (seed 44, chosen on validation) is the default (`neurocrop_live.py --sensor-model`; old: `runs/run_sensor_snn_sod`). Per zone: 7-day baseline with no early warnings (`data/live/site_baseline.json`), then P≥0.99 for 2 windows, ≤1 alert per 6 h, reason = sensors that moved (`reason` field + console). Missing rows → no decision, nothing filled. History pruned to 2 days after the baseline.
- Tests: `tests/test_live_site_baseline.py` (synthetic 10-day replay); one-day replay tests pinned to the old model. 74 passed, 9 skipped. 10-day soak: memory flat (`runs/run_soak/`; previous soak kept as `runs/run_soak_old_model_2026-12-17/`).
- Limits: stress is added, not observed; a Dutch high-tech greenhouse is not an Indian open field; a stress that repeats at the same hour every day becomes "normal" after the first day (the warning targets the first occurrence); the baseline week must be healthy.


## 25.35 Repository tidy-up for git (2026-12-19)

- Approved by the user: deleted only rebuildable files (Python caches, `.pytest_cache`, `firmware/neurocrop_node/build/`). No results deleted.
- Moved: every `run_*` folder → `runs/`; root `*.log` → `runs/logs/`; root simulated CSV/JSON sets → `data/sim/`; `handoff.md` → `docs/`; 11 superseded run folders no doc cited → `archive/old_runs/`; `readme_convos/`, `Neuro.vscode/` → `archive/`. Full old → new list: `docs/folder-moves-2026-12-19.tsv`. Paths in code, tests and active docs were rewritten (249 references); result files inside run folders, `archive/` and `docs/superpowers/` keep their original text as written at the time.
- Fixed a date-dependent test (`tests/test_live_two_zones.py`: an observation recorded at "now" fell within 24 h of a fixed symptom time from 2026-12-19 on).
- Added `.gitignore` (datasets, caches, big model weights, private conversation exports) and `README.md`. Git would hold 336 files, ~64 MB; largest file is the live photo model (45 MB). Big weights stay on disk only: back them up separately.
- Tests: 74 passed, 9 skipped after the move.

## 25.36 Published to GitHub (2026-12-19)

- Repository: https://github.com/sadikchaki/NeuroCrop (branch `main`, SHA-256 object format). 27 topic commits on top of the GitHub initial commit (MIT licence).
- `neurocrop_readme.md` moved to `docs/project-history.md` (this file); `scripts/README.md` indexes the scripts by area; root `README.md` rewritten with objectives, results and limits.
- Fresh-clone check: tests that need the photo datasets (not in git) now skip via a `needs_data` marker (`tests/conftest.py`): 66 passed, 17 skipped on a clean clone; 74 passed, 9 skipped with the datasets.

## 25.37 Last work before the hardware (2026-12-20 to 2026-12-22)

- Hardware-day helper `scripts/hardware_day.py` (checks H1, H3–H6, H8; soil calibration writes the config and keeps a backup), drought replay (`runs/run_ew_drought/`: the SNN mostly misses slow soil-only drying), two-zone pilot plan (`docs/pilot-plan.md`), report figures and a results-chapter draft (`docs/figures/`, `docs/results-chapter-draft.md`).
- Photo model retrained with wider lighting (`--light-aug`, `runs/run_field_rn18_tom_light/`). Decided on validation photos only: dark and overexposed photos improved, clean PlantDoc fell 0.561 → 0.485, so the live photo model is kept.
- Translations: 52 hi/mr/te corrections from a native-speaker review (reviewer not named) applied with `scripts/translation_review.py`; nouns after `{name}` dropped where the class names already end in them; early warning keeps the sensors as the subject. Pre-review config kept in `archive/superseded/`.
- Soil-dryness rule (`scripts/soil_rule.py`) next to the SNN: alert below 80 % of the median of the readings 3–10 days earlier. A normal level learnt once from the first week was rejected first: the greenhouse slabs fell from ~93 % to ~75 % after planting, so it went stale. Chosen on 4 training compartments; on 2 unseen ones it warned all 1-day and 3-day droughts, 7–40 h before the driest point, 0 false alerts/week on normal readings (`runs/run_ew_soil_rule/`). Live: `kind: soil_dry`, state in `data/live/soil_rule_state.json`, new `soil_dry` message in five languages (hi/mr/te awaiting a native-speaker check).
- Tests: 83 passed, 9 skipped.

## 25.38 Soil rule made trustworthy, and a plain-words guide (2026-12-22)

- Owner's rule: farmer messages must say plainly what is happening and what to do, so farmers understand and trust them. English `watch_review` now says to inform the agriculture officer and `humid_risk` to check the plants soon, matching the native-checked translations. The native speaker also checked the later rewordings and the soil-dryness message.
- False-alert fix for the soil rule: a simulated hand-watered pot (`pot` in `scripts/ew_soil_rule.py`, watered every 1, 2 or 3 days) showed that the first setting (80 % of the median) gave up to 1.6 false alerts/week on pots watered every 2 days. Re-chosen with at most 0.25 false alerts/week in every training run: 70 % of the median of the readings 3–10 days earlier, one reading (`runs/run_ew_soil_rule/`). Unseen tests: 0 false alerts; droughts to 50 % all warned; pots watered daily 100 % (25 h before wilting), every 2 days 78 %. The pilot plan now recommends daily watering.
- Probe check: a drop of more than 20 % of the normal level in one reading (real drying ≤ ~6 % per 15 min in the greenhouse data) sends a localized "check that the soil sensor is still in the soil" message (`soil_probe`) instead of a dry alert. 0 false probe messages in all tests.
- `Explanation.md`: the whole project in plain words, linked from the README.

## 25.39 Building without the CO₂ sensor and USB meter (2026-12-24)

- The hardware was bought except the CO₂ sensor and the USB meter. Without CO₂ every live row would have counted as invalid, so the early warning would never have run. New `--no-co2` flag (`neurocrop_live.py`, `scripts/hardware_day.py check`): CO₂ stays empty (never filled in) and is not reported as a fault. Off by default.
- Replay on the 2 unseen greenhouse compartments (`scripts/ew_no_co2.py`, `runs/run_ew_no_co2/`): warnings about equal with and without CO₂; false alerts/week 0 / 0.54 without, 0 / 0.40 with.
- When the sensor is added, the site baseline must be relearnt (7 days): it holds no normal CO₂ pattern.
- Build guide with diagrams: `docs/hardware-setup-no-co2.md` (`scripts/draw_wiring.py`). Not yet run on real boards. Tests: 88 passed, 9 skipped.
