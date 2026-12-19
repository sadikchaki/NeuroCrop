# NeuroCrop — Hardware-Readiness Audit (2026-09-14)

Role: research reviewer + hardware/deployment engineer. Rule applied:
executing code proves engineering effort, not scientific validity and not
deployment readiness. Verdicts: PROVEN (evidence on disk) / GAP (missing) /
UNKNOWN (unverifiable) / NO (contradicted).

> **2026-12-16 update — read this first.** This audit describes the
> 2026-09-14 state. Since then: 4-sensor schema (air temp, RH, soil moisture,
> CO₂; the 9-sensor order is retired), delta-spike sensor SNN, ESP32 + laptop
> live system (`neurocrop_live.py`, `firmware/`), Windows Python 3.13 as the
> main runtime (WSL venvs only for PCSE/CUDA/spikingjelly). Current status:
> `docs/requirements.md`; hardware: `docs/hardware.md`; changelog: docs/project-history.md §25.31.
> Links 7, 9, 10 (sensor→CSV, MCU ingestion, power-loss state) now have code; still untested on hardware.
> 2026-12-18: firmware verified in the Wokwi ESP32 simulator (`runs/run_firmware_wokwi/serial_log.txt`), NOT on a physical board.

## 1. Headline verdict: NOT READY for hardware connection

The software is a strong lab prototype with unusually honest records. It is
not deployable today. Three facts force this verdict: (a) no model has seen
Indian or Japanese field conditions; (b) no centimeter of the stack below
CSV files exists (no MCU, comms, camera, or power code); (c) the only
deployment-grade accuracy number needs 512 timesteps (~2.5 s/image).

## 2. End-to-end trace (one row per link)

| # | Link | Status | Evidence / reason |
|---|---|---|---|
| 1 | Objectives defined | PROVEN | 6 scholarship objectives; requirements.md acceptance criteria |
| 2 | Datasets carry licenses + provenance | PROVEN | DATASETS.md D1–D5; CC BY-SA 3.0 / CC BY 4.0 / Apache-2.0 |
| 3 | Splits leak-free | PROVEN | leaf-grouped, 0 overlap; D5 filename-audited; 9,558 reshuffles rejected |
| 4 | Models trained as documented | PROVEN | metrics_*.json reproduce; seeds fixed; best-file integrity verified 2× |
| 5 | Test discipline | PROVEN | 66/66 green; TDD log; negative results kept (aug-10ep, MaxPool, T≤64) |
| 6 | Sensor CSV schema | PROVEN | 9-vector fixed order + metadata; invalid exclusion tested |
| 7 | Physical sensor → CSV | GAP | No driver, no ADC/MCU code, no calibration procedure (calibration_date collected, never used) |
| 8 | Camera → image file | GAP | No capture daemon, no exposure/resolution control, no leaf localization |
| 9 | MCU / edge ingestion | GAP | Zero serial/MQTT/GPIO/HTTP code in repo (verified by search); CSVs are hand-placed |
| 10 | Time sync / power-loss state | GAP | Buffers are RAM-only deques; edge reboot loses context (no journaling) |
| 11 | Inference runtime on edge | GAP | Numbers are workstation CPU/GPU only; no Pi/Jetson run; no joules measured |
| 12 | Neuromorphic efficiency claim | UNKNOWN | 0.13% sparsity measured, but cashable only on event-driven silicon never tested |
| 13 | Pipeline → message queue wiring | GAP | `enqueue()` exists but nothing calls it from pipeline outputs; manual step |
| 14 | Radio last hop | GAP | Queue/retry real, radio simulated; no GSM/LoRa code |
| 15 | Farmer output validation | GAP | 5 language templates exist; zero native-speaker validation (JA written by a non-speaker) |
| 16 | Safety posture | PROVEN | Decision-support only, no actuation code paths exist |

## 3. India / Japan conditions verdict

| Claim | Verdict | Reason |
|---|---|---|
| Trained on Indian field conditions | NO | PlantVillage = controlled lab (US/EU); D5 GitHub = unknown geography; bridge = Dutch WOFOST grid 31031 + synthetic profiles |
| Trained on Japanese conditions | NO | Nothing Japan-grown anywhere; only a JA text template + synthetic typhoon profile |
| Evaluated on Indian conditions | UNKNOWN leaning NO | PlantDoc (IIT Gandhinagar authors) is web-scraped global imagery — author nationality is not data provenance; per-image geography unknown |
| Evaluated on Japanese conditions | NO | Zero Japan-origin evaluation images |
| Monsoon/typhoon bridge presets | HYPOTHESIS, not evidence | Synthetic RH uplifts; they test code robustness, not agronomy |
| Per-crop Potato thresholds | SIMULATED | Derived from 288 synthetic rows; no real potato field data |

## 4. Scientific-validity challenges (execution ≠ validity)

1. **69-image field test**: all transfer/fine-tune conclusions rest on n=69 with ≤11/class. Confidence intervals span tens of points. Fine for direction, void for claims.
2. **Test-set reuse**: the same 69 PlantDoc images scored 6+ model variants (transfer, FT, converted, GAP). Decisions were informed by it — treat as validation, not a held-out test, going forward.
3. **Mosaic class (n=57)**: weakest support; per-class recall as low as 0.39 (surrogate). Any deployment must confess minority-class blindness.
4. **Converted SNN @T=512**: 0.984 is real but costs ~2.5 s/image and 43 MB — it is a lab result until a low-T variant holds accuracy (T≤64 recovery stalled at 0.246–0.304 transfer).
5. **Sensor-SNN evidence base**: 5 synthetic onsets; FAR 10.8% on synthetic clean windows. Real-field FAR unknown and almost certainly worse.
6. **WATCH digest untested with humans**: template exists, no farmer has read one.
7. **License contagion (legal, UNKNOWN)**: PlantVillage CC BY-SA 3.0 ShareAlike — whether deployed weights derived from it inherit obligations needs legal review before any commercial pilot.
8. **Timestamp trust**: pipeline sorts by timestamp but nothing authenticates sensor clocks; skewed/frozen clocks fail silently (no staleness detector).

## 5. Gap register before procurement (numbered)

1. G-SENSORS: selected sensor part numbers + placement/depth spec matching the 9-vector units
2. G-MCU: ingestion firmware (sampling cadence, validation, local buffering, clock discipline)
3. G-CAMERA: capture + exposure + resolution pipeline feeding 224/256px RGB
4. G-COMMS: GSM/LoRa last hop +_tested_ against the 48-char pack format
5. G-POWER: solar + battery sizing from MEASURED (not estimated) draw + power meter
6. G-EDGE: Pi/Jetson bring-up with the actual weight files + latency/thermal log
7. G-PILOT: one plot, consent, paired photo+window+outcome protocol
8. G-HUMAN: native-speaker validation HI/MR/TE/JA; farmer accept/reject loop design
9. G-LEGAL: CC BY-SA implications for deployed weights; data consent forms
10. G-OPS: power-loss journaling, remote health heartbeat, model-update procedure

## 6. What is genuinely ready today

- Methodology and records (audit-grade; rare at this stage)
- Sensor pipeline + detector (0 false-WATCH on sim) as a simulation-validated algorithm
- Converted SNN 0.984 as the accuracy artifact (needs low-T work for deployment)
- Offline message formats + queue logic (needs radio + humans)
- Panel brief + requirements record as funding instruments

Signed: audit 2026-09-14. No code modified. No purchases recommended.
