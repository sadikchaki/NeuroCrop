# NeuroCrop — Hardware Build and Test Guide (2 zones)

**Status: none of this has been tested on physical hardware yet.** The
firmware compiles with 0 warnings (`runs/run_firmware_compile/`) and runs in the Wokwi ESP32
simulator with all simulated checks passing (`runs/run_firmware_wokwi/serial_log.txt`,
2026-12-18), but it has not run on a real board. The
laptop software is tested only with recorded/replayed node lines
(`tests/data/replay_two_zones.jsonl`). Record each result below as you go.

**CO₂ sensor or USB meter not bought yet?** Follow the step-by-step guide with diagrams in
[`hardware-setup-no-co2.md`](hardware-setup-no-co2.md).

## 1. Bill of materials

Prices are rough Indian retail estimates (Dec 2026). Check them when ordering.

| Qty | Part | Purpose | ≈ ₹ each |
|---|---|---|---|
| 2 | ESP32 DevKit V1 (38-pin, CP2102 or CH340 USB) | one node per zone | 400–500 |
| 2 | DHT22 / AM2302 module (with pull-up on board) | air temperature + humidity | 250–350 |
|   | *Fallback: DHT11* (same wiring; firmware line `DHT dht(DHT_PIN, DHT22);` → `DHT11`; use the same type in both zones) | tested in replay only: works, but misses more slow 12-h build-ups and reads ≥ 20 % RH only (`runs/run_ew_dht11/`) | |
| 2 | Capacitive soil moisture sensor v1.2 | soil moisture | 80–150 |
| 2 | MH-Z19B (0–5000 ppm) with pin header | CO₂ ("gas readings") | 1,800–2,400 |
| 2 | Half-size breadboard + jumper wires (M-M, M-F) | wiring | 150–250 |
|   | Jumpers needed: per node 10 M-F (DHT22 3, soil 3, MH-Z19B 4) + 2 M-M (3V3 and GND to the rails) → **20 M-F + 4 M-M** for 2 nodes. Buy one 40-pack of each (+ a 40-pack F-F as spare) | | 50–80 per pack |
| 2 | USB data cable (micro-USB or USB-C to match board), ≥1.5 m | power + serial to laptop | 100–200 |
| 1 | USB power meter (e.g. UM25C-class, logs mWh) | Obj-5 energy measurement | 300–1,500 |
| 1 | Powered USB hub (only if laptop has <2 free ports) | | 500–800 |
| — | 2 potted tomato plants, two pots of the same soil, cups of dry/wet soil for calibration | zones + calibration | — |

**Approximate total: ₹6,000–9,000.** The CO₂ sensors are about 60 % of the total.
The smartphone camera and the laptop are already owned.

Not needed (by decision): Raspberry Pi/Jetson, GSM/LoRa radio, relays/pumps,
solar/battery (the nodes are powered over USB from the laptop).

## 2. Wiring (per node; also in the firmware header)

| Sensor pin | ESP32 pin | Note |
|---|---|---|
| DHT22 VCC / GND | 3V3 / GND | |
| DHT22 DATA | GPIO4 | 10 kΩ pull-up to 3V3 if the module has none |
| Soil VCC / GND | 3V3 / GND | power at 3.3 V so output stays inside ADC range. Some v1.2 boards only react on 5 V: if dry and wet read almost the same, measure AOUT with a multimeter while VCC is on VIN (5 V); move VCC to VIN only if AOUT stays below 3.3 V |
| Soil AOUT | GPIO34 | ADC1, input-only pin |
| MH-Z19B Vin / GND | VIN (5 V from USB) / GND | needs 4.5–5.5 V; **not** 3V3 |
| MH-Z19B TX | GPIO16 (RX2) | its UART is 3.3 V logic, so it connects directly |
| MH-Z19B RX | GPIO17 (TX2) | |

## 3. Flash the firmware

1. Install Arduino IDE 2, add the ESP32 board package (Espressif), select **ESP32 Dev Module**.
2. Library Manager: install **DHT sensor library** (Adafruit) and **Adafruit Unified Sensor**.
3. Open `firmware/neurocrop_node/neurocrop_node.ino`. For node 2, change `#define ZONE_ID "ZONE_1"` to `"ZONE_2"`.
4. Upload. Open the Serial Monitor at 115200 baud. Expect one JSON line per minute, for example:
   `{"zone":"ZONE_1","seq":0,"uptime_s":0,"air_temp_c":24.6,"relative_humidity_pct":58.2,"soil_raw":2875,"co2_ppm":null,"err":["co2_warmup"]}`
   `co2_ppm` stays `null` with `co2_warmup` for the first 3 minutes. That is expected.

## 4. Calibrate (required before any real reading counts)

**Guided helper** (does steps 1–3 below, checks the result and writes the config; the old config
is kept as `neurocrop_config.before_calibration_<time>.json`):
`python scripts/hardware_day.py calibrate --port COM5 --zone ZONE_1`
CO₂ zero point: `python scripts/hardware_day.py co2-zero --port COM5`.
Every result is saved to `runs/hardware_day/<date>/report.jsonl`.

The values in `neurocrop_config.json → live.soil_calibration` are
**placeholders** (dry 3200 → 5 %, wet 1400 → 45 %). Replace them per probe:

1. **Dry point**: probe in oven-dried or air-dried soil from your pot. Note the steady `soil_raw` → `dry_raw`. Use `dry_vwc` 5.0 (or a gravimetric value if you measure one).
2. **Wet point**: same soil saturated with water and drained for 30 min. Note `soil_raw` → `wet_raw`. Use `wet_vwc` 45.0 (or measured).
3. Write the numbers for each zone into the config and set `live.calibration_date` to the date.
4. Check: in moist soil the converted value should lie between the two points. Raw values outside `soil_raw_valid` [500, 3900] are treated as "probe disconnected".

**CO₂ zero point** (automatic baseline correction is switched off in the firmware):
put the powered node outdoors in fresh air, away from people and exhaust, for at least 20 min.
Then type `Z` in the Serial Monitor and press Enter. The node replies
`# ZONE_x CO2 zero-point calibration command sent (400 ppm)`.
Do this once per sensor and note the date.

## 5. Run the live system

Find the COM ports in Device Manager → Ports (e.g. COM5, COM6). Close the Arduino Serial Monitor first: only one program can hold a port.

```
pip install -r requirements.txt
python neurocrop_live.py --port COM5 --port COM6 --lang hi
python -m http.server 8000 -d data/live      # second terminal
```

Farmer view: connect the phone to the laptop hotspot and open
`http://<laptop-ip>:8000/alerts.html` (no internet needed; page refreshes every 30 s).
Photos: copy leaf photos into `data/live/inbox/ZONE_1/` or `ZONE_2/`, for example over USB or a hotspot file share.

**Site baseline week (early warnings):** the default sensor model compares each reading with the
same time yesterday and learns each zone's normal pattern from its first 7 days. During those days
there are **no early warnings** (the alerts page says so), and the plants must be healthy, or the
baseline will treat stress as normal. Sensor faults, photos and event alerts work from the first
minute. The learnt values are in `data/live/site_baseline.json`; to relearn a zone (e.g. after moving
its node), rename that file and restart. Previous model, no baseline: add `--sensor-model runs/run_sensor_snn_sod`.

**Soil-dryness alert:** a plain rule next to the model warns when a zone's soil moisture falls below
70 % of its usual level (the median of the readings 3–10 days ago). A sudden drop (more than 20 % of
that level in one reading) instead asks the farmer to check that the soil sensor is still in the soil. It switches on after 6 days of
readings ("soil-dryness alerts on" on the alerts page); its state is in `data/live/soil_rule_state.json`.

Dry run without hardware (labelled `replay:` in every row; one replayed day is too short for the
baseline, so it uses the previous model):
`python neurocrop_live.py --replay tests/data/replay_two_zones.jsonl --out data/replay_demo --lang mr --sensor-model runs/run_sensor_snn_sod`

## 6. Physical test checklist (fill in date + result; do not tick before doing it)

Helper for H1, H5, H6 and H8 (one node at a time, Serial Monitor closed):
`python scripts/hardware_day.py check --port COM5 --minutes 30` and
`python scripts/hardware_day.py faults --port COM5`. Copy the PASS/CHECK lines from
`runs/hardware_day/<date>/report.jsonl` into the table.

| # | Test | Pass condition | Date / result |
|---|---|---|---|
| H1 | Each node prints valid JSON for 30 min | no `dht`/`co2` errors after warm-up | Node 1 (no CO₂ sensor): **pass** 2026-12-25, 29 readings in 30 min, no faults. Node 2 (no CO₂ sensor): **pass** 2026-12-25, 30 readings in 30 min, no faults |
| H2 | DHT22 vs a reference thermometer/hygrometer | within ±1 °C / ±5 % RH | Open: no room thermometer yet |
| H3 | Soil calibration dry/wet | wet_raw < dry_raw, both inside valid range | Node 1: **pass** 2026-12-25, dry 2546, wet 1442; repeated the same evening: dry 2511, wet 1310 (in use). Node 2: **pass** 2026-12-25, dry 2844, wet 1557 |
| H4 | CO₂ outdoor zero, then indoors | ≈400 ppm outdoors; rises when breathed on | Open: sensor not bought yet |
| H5 | Unplug DHT22 DATA wire | "sensor problem (fault:dht)" appears, value left empty | Node 1: **pass** 2026-12-25 (node reported the `dht` error; checked with the helper, not yet with the live system). Node 2: **pass** 2026-12-25 (same check) |
| H6 | Pull soil probe out of the header | `fault:soil_disconnected` | Node 1: **pass** 2026-12-25 (AOUT wire pulled, reading outside the valid range; checked with the helper). Node 2: **pass** 2026-12-25 (same check) |
| H7 | Unplug a node's USB for 5 min, replug | "no data … check USB cable", then reconnect + "back online" | Node 1: **pass** 2026-12-25, reported after 3 min, back online by itself, gap left empty (`runs/hardware_day/2026-12-25/h7_live/`). Node 2: open |
| H8 | Press EN (reset) on a node | "node restarted" | Node 1: **pass** 2026-12-25 on the fixed firmware (first try failed: start-up byte made the first line unreadable). Node 2: **pass** 2026-12-25 |
| H9 | Stop watering Zone 2 only (several days) | soil moisture falls in Zone 2 only; any alert names Zone 2 | |
| H10 | Phone photo of a tomato leaf → inbox | photo alert with label + confidence | |
| H11 | Phone on hotspot, no internet | alerts page loads, language correct | |
| H12 | USB power meter on each node, 24 h | record mWh/day per node (Obj-5) | |
| H13 | Laptop inference energy | time × measured package power (e.g. HWiNFO), per image and per window | |

## 7. Collecting paired photo + sensor data (Objective 3 and 4 evidence)

Every photo dropped into `data/live/inbox/<ZONE>/` is logged with that zone's last 2 hours of
**measured** readings (`photo_log.jsonl`). The model's guess is stored but never used as a label.
Labels come only from what a person sees:

```
python neurocrop_live.py --observe ZONE_2 wilting --note "lower leaves droop"
python neurocrop_live.py --observe ZONE_1 healthy --photo IMG_0412.jpg
python neurocrop_live.py --observe ZONE_2 disease_confirmed --photo IMG_0450.jpg --label Tomato___Early_blight
python scripts/build_paired_dataset.py --live data/live
```

Codes: healthy, wilting, yellowing, spots, pests, curling, disease_confirmed, other.
The builder writes `paired_dataset.jsonl` (one row per photo) and `symptom_leads.json`. The second
file records, for each first visible symptom, how long before it the system alerted.

Photo routine: same time each day, one photo per zone, one leaf filling most of the frame
against a plain background (sheet of paper), daylight but no direct sun.

## 8. Honest limits

- The DHT22 and capacitive probe are low-cost sensors. Soil readings depend on calibration and soil type.
- MH-Z19B measures CO₂ only. It does not detect pests or disease by itself; in this system it is the "gas reading" input to the change detector and SNN.
- Indoor/balcony plants are not a field. Results from this setup demonstrate the system, they do not validate it agronomically.
