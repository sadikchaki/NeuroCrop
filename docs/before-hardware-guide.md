# What you can do before the hardware arrives — step-by-step (2026-12-17)

Everything below needs only the laptop and a browser unless stated. Each step says
what it proves and what to send back / where the result is saved. Steps are
independent; do them in any order. Nothing here deletes or overwrites results.

---

## Step 1 — Run the real firmware in a browser simulator (Wokwi), ~15 min

**DONE 2026-12-18: all checks passed in the simulator. Log: `runs/run_firmware_wokwi/serial_log.txt`.**

Already done by me: the firmware compiles for the ESP32 with 0 warnings (`runs/run_firmware_compile/`).
This step goes further and proves: the actual `neurocrop_node.ino` runs on a (virtual) ESP32 and
prints the JSON lines the laptop expects, including error flags.

1. Open https://wokwi.com and sign in (free account), then **New Project → ESP32**
   (choose the plain "ESP32" Arduino template).
2. In the `sketch.ino` tab, delete everything and paste the full contents of
   `firmware/neurocrop_node/neurocrop_node.ino`.
3. In the `diagram.json` tab, replace everything with
   `firmware/neurocrop_node/wokwi/diagram.json`.
   If Wokwi shows a wiring error, add the parts by hand with the blue **+** button:
   DHT22 (VCC→3V3, SDA→GPIO4, GND→GND) and a Potentiometer (VCC→3V3, SIG→GPIO34, GND→GND).
4. Click the **Library Manager** tab (book icon) → **+** → add `DHT sensor library`
   and `Adafruit Unified Sensor` (same as `wokwi/libraries.txt`).
5. Press the green **▶** button. Within a few seconds the Serial Monitor should show a line like
   `{"zone":"ZONE_1","seq":0,...,"air_temp_c":26.0,"relative_humidity_pct":65.0,"soil_raw":...,"co2_ppm":null,"err":["co2"]}`
   - `"err":["co2"]` is **expected**: Wokwi has no MH-Z19B CO₂ sensor, so the firmware correctly reports it missing.
   - Readings repeat every 60 s (simulated time; can be slower than real time).
6. Checks (tick in `docs/hardware.md` §6 only after doing them on the REAL board later):
   - Click the DHT22 and change temperature/humidity → next line changes.
   - Turn the potentiometer → `soil_raw` changes (0–4095).
   - In the Serial Monitor input type `Z` and Enter → a line starting with `#` appears.
7. Send me: a screenshot or copy of 3 printed lines. I will add them to the readiness audit as
   "firmware verified in simulator (Wokwi)", NOT as hardware verified.

---

## Step 2 — Measure the laptop's real energy per inference, ~25 min

**DONE 2026-12-19: two clean runs (`runs/run_power/`, `runs/run_power_2/`); results in `docs/requirements.md`.**

Proves: a MEASURED energy number for Objective 5 (until now only a theoretical estimate).

1. Charge the laptop to > 60 %, then **unplug the charger**.
2. Close all other apps (browser, VS Code can stay but idle). Set screen brightness to a fixed
   middle value; turn off keyboard backlight; do not touch the laptop during the run.
3. In a terminal in the project folder:
   `python scripts/laptop_power.py --out runs/run_power`
   It runs idle (5 min) → sensor SNN loop (5 min) → idle (2.5 min) → photo SNN loop (5 min)
   and refuses to start if the charger is plugged in.
4. Repeat once more with `--out runs/run_power_2` (two runs show how stable the number is).
5. Tell me when done; results are in `runs/run_power*/power.json`. I will add them next to the
   theoretical estimate, clearly labelled "laptop, measured from battery discharge rate".

---

## Step 2b (optional) — Let the live program use the laptop GPU, ~10 min

Proves nothing new, but makes photo answers ~10x faster (0.9 s instead of ~8–12 s per photo,
same model, same accuracy; measured in `runs/run_photo_latency/`). The code already uses the GPU when
the installed PyTorch supports it; your Windows PyTorch is the CPU-only build.

1. In a terminal: `python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126`
   (about 2.5 GB download; it replaces the CPU build).
2. Check: `python -c "import torch; print(torch.cuda.is_available())"` must print `True`.
3. Run `python -m pytest tests -q` and tell me the last line.
   To undo: `python -m pip install --upgrade --force-reinstall torch torchvision` (back to the CPU build).
Note for the report: the GPU is fast but not low-power; the low-power path remains the SNN on
neuromorphic hardware (future scope). Do the energy measurement (Step 2) with the setup you will demo.

---

## Step 3 — Native-speaker review of the Hindi, Marathi and Telugu messages (Objective 6)

Proves: the farmer messages are correct and natural, not only machine-drafted.

Status 2026-12-22: 52 corrections from a native-speaker review are applied; the sheet now shows
the corrected text as the draft. Only the few rewordings in the notes column still need a quick
native-speaker check, using the steps below.

1. Open `docs/translation_review.csv` in Excel or Google Sheets (24 messages: alert
   texts, photo results, disease names, sensor names).
2. Give it to one native speaker per language (a friend, teacher or KVK staff member).
   For each row they read the **English** and the **draft**, and only if the draft is wrong
   or unnatural write the better text in that language's **correction** column.
   Keep anything in curly brackets exactly as is, e.g. `{zone_id}`, `{conf}`.
3. Save the sheet as CSV (UTF-8) in the same place.
4. Run, with the reviewers' names (or initials):
   `python scripts/translation_review.py apply --csv docs/translation_review.csv --reviewer-hi "Name" --reviewer-mr "Name" --reviewer-te "Name"`
   The old config is kept as `neurocrop_config.before_review_<date>.json`; rows that lost a
   `{placeholder}` are rejected and listed.
5. Tell me; I will rerun the tests and update the Objective 6 status.

---

## Step 4 (optional) — Real paired photo + sensor data (Objective 3)

Only needed if you want a real (not simulated) test of photo+sensor fusion before your own
zones produce data.

1. Create an account at https://dacon.io and open competition **235870**
   ("LG AI Research Crop Disease Diagnosis").
2. Read and accept the competition terms (check that academic use in a thesis is allowed;
   if it is not, stop here and tell me).
3. Download the data zip into a new folder `data/cdd/` (do not unzip elsewhere) and tell me.
   I will split it by photo session (the known leakage problem, arXiv 2610.06369) and run the
   joint SNN on it with a timestamp-only baseline.

---

## Step 5 — Buy the parts (when ready)

The bill of materials is in `docs/hardware.md` §1. Also buy a **USB power meter** (USB-A
inline type) for measuring the ESP32 node's own power. When parts arrive, follow
`docs/hardware.md` §2–§6 in order; the emulated tests mean the laptop software side is ready.

---

## Step 6 — Early-warning decision: DONE (2026-12-18)

You chose: improve the model first, then switch. Result: the new model (`runs/run_ew_adapt/`) meets the
target (0.22 false alerts/week, ~100 % of added stress warned on unseen greenhouse data) and is now
the live default. What it means for you when the nodes run: **the first 7 days are a baseline week
per zone with no early warnings, and the plants must be healthy during it** (`docs/hardware.md` §5).
