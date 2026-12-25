# Hardware setup without the CO₂ sensor and the USB meter

Use this guide to build and test both nodes now. The CO₂ sensor (MH-Z19B) and the USB power meter
can be added later without rebuilding anything (Step 9).

**Status: these steps have not been run on real boards yet.** The software side is tested with
recorded and simulated node data only. The results you record while following this guide will be the
first real hardware results.

| Missing part | What you can't do yet | What still works |
|---|---|---|
| CO₂ sensor | CO₂ readings (checks H4 and the CO₂ part of H1) | Temperature, humidity, soil moisture, early warnings, soil-dryness alerts, photos, phone page |
| USB meter | Node energy measurement (check H12, Objective 5) | Everything else |

With `--no-co2`, CO₂ stays **empty**. It is never filled with an invented number.
In a replay on real greenhouse data with added stress, early warnings worked about as well without
CO₂ as with it (`runs/run_ew_no_co2/`).

## The whole setup

![Two pots, two nodes, laptop and phone](figures/setup_overview.png)

## One node

![Wiring of one node](figures/wiring_node_no_co2.png)

## Step 1. Lay out the parts for one node

- 1 ESP32 board, 1 DHT22, 1 soil sensor, 1 breadboard, 1 USB **data** cable (some cables only charge)
- 10 male-to-female jumper wires

If the soil sensor came with its own cable that ends in female plugs, put that cable on the sensor
and use 3 male-to-male wires from its plugs to the breadboard.

Keep the ESP32 off the breadboard, on something that is not metal. It is too wide for a small breadboard.

## Step 2. Wire one node (USB unplugged)

Follow the names **printed on the parts**, not the pin positions in the picture. The pin order
differs between makers.

| # | From | To | Suggested colour |
|---|---|---|---|
| 1 | ESP32 **3V3** | breadboard **+ rail** | red |
| 2 | ESP32 **GND** | breadboard **− rail** | black |
| 3 | DHT22 **+** (or VCC) | **+ rail** | red |
| 4 | DHT22 **−** (or GND) | **− rail** | black |
| 5 | DHT22 **OUT** (or DATA) | an empty breadboard row: **row A** | yellow |
| 6 | ESP32 **D4** (or 4, GPIO4) | **row A**, same row as wire 5 | yellow |
| 7 | Soil **VCC** | **+ rail** | red |
| 8 | Soil **GND** | **− rail** | black |
| 9 | Soil **AOUT** | another empty row: **row B** | green |
| 10 | ESP32 **D34** (or 34, GPIO34) | **row B**, same row as wire 9 | green |

Breadboard basics: the 5 holes of one short row (a–e) are joined, and so are the holes along a rail.
Use the + and − rails on the **same side** of the board; the two sides are not joined. On some boards
a rail is also split in the middle, so keep all rail wires in one half.

If your DHT22 is the bare white part with **4 legs** and no small circuit board, it also needs a
10 kΩ resistor between its DATA leg and the + rail.

## Step 3. Check before plugging in USB

- [ ] Wire 1 is on **3V3**, not on VIN or 5V.
- [ ] No wire joins the + rail to the − rail.
- [ ] Wires 5 and 6 share one row. Wires 9 and 10 share a different row.
- [ ] Every plug is pushed fully in.

If anything gets hot or smells after you plug in USB, unplug it at once and check the wiring again.

## Step 4. Prepare the laptop (once)

1. Install **Arduino IDE 2** from arduino.cc.
2. In File → Preferences → *Additional boards manager URLs*, add
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
3. In Boards Manager, install **esp32** by Espressif Systems.
4. In Library Manager, install **DHT sensor library** (Adafruit). Say yes when it offers to install
   **Adafruit Unified Sensor**.
5. In the project folder, run `pip install -r requirements.txt`.

## Step 5. Load the program onto the ESP32

1. Plug in the ESP32. In Device Manager → Ports (COM & LPT), note its port, for example COM5.
   If no port appears, see *If something goes wrong*.
2. In Arduino IDE, open `firmware/neurocrop_node/neurocrop_node.ino`.
3. Node 1: leave `#define ZONE_ID "ZONE_1"`. **Node 2: change it to `"ZONE_2"`.**
4. Choose the board **ESP32 Dev Module** and your port, then click Upload.
   If it stays on "Connecting...", hold the **BOOT** button until the upload starts.
5. Open the Serial Monitor and set it to **115200 baud**. One line should arrive every minute:

```
{"zone":"ZONE_1","seq":0,"uptime_s":0,"air_temp_c":27.4,"relative_humidity_pct":58.2,"soil_raw":2875,"co2_ppm":null,"err":["co2"]}
```

Your numbers will differ. `"co2_ppm":null` and `"err":["co2"]` are **correct** without the CO₂ sensor.

Quick test, looking at the next line each time:
- Breathe on the DHT22: `relative_humidity_pct` should go up.
- Hold the flat part of the soil probe: `soil_raw` should go **down**.

## Step 6. Test and calibrate the node

**Easier:** open the NeuroCrop app (`NeuroCrop.bat`) and use the **Node tests** page. It finds the port itself and
tells you what to do. The commands below do the same.

**Close the Serial Monitor first.** Only one program can use the port at a time. Change COM5 to your port.

**a) 30-minute check (H1)**

```
python scripts/hardware_day.py check --port COM5 --minutes 30 --no-co2
```

**b) Soil calibration (H3).** Prepare a cup of dry soil and a cup of the same soil, soaked and then
drained for 30 minutes. The program tells you when to move the probe.

```
python scripts/hardware_day.py calibrate --port COM5 --zone ZONE_1
```

Push the probe in only up to the line. The electronics above the line must stay dry.

**c) Fault test (H5, H6, H8).** The program tells you which wire to pull and when to press EN.

```
python scripts/hardware_day.py faults --port COM5
```

Each test prints PASS or CHECK and saves it in `runs/hardware_day/<date>/report.jsonl`.
**Skip `co2-zero` for now.** Also compare the DHT22 with a normal room thermometer (H2). Copy all
results into the table in [`hardware.md`](hardware.md) §6.

## Step 7. Build node 2

Repeat Steps 1–3, 5 and 6 with `ZONE_2` in the program **and** in the calibrate command.
Stick a "1" and a "2" on the boards so that they don't get mixed up.

## Step 8. Run the whole system

1. Put probe 1 in pot 1 and probe 2 in pot 2, up to the line. Plug in both nodes.
2. Find both COM ports in Device Manager, then start the system:

   ```
   python neurocrop_live.py --port COM5 --port COM6 --lang hi --no-co2
   ```

3. In a second terminal, start the phone page:

   ```
   python -m http.server 8000 -d data/live
   ```

4. Connect the phone to the same network as the laptop (the laptop's hotspot, or both on one Wi-Fi).
   Run `ipconfig` on the laptop and note its IPv4 address. On the phone, open
   `http://<that address>:8000/alerts.html`. If Windows Firewall asks, allow Python on private networks.
5. Copy a leaf photo into `data/live/inbox/ZONE_1/`. A photo message should appear on the page (H10).
6. Unplug one node's USB for 5 minutes, then plug it back in. The page should report no data, then
   that the node is back online (H7).

Messages to expect at the start:
- "CO2 sensor not installed" is normal.
- Early warnings start after **7 days** and soil-dryness alerts after **6 days**, because the system
  first learns what is normal for each pot. Keep both plants healthy and water them daily during this
  time. Sensor faults and photos work from the first minute.

## Step 9. When the missing parts arrive

**CO₂ sensor (each node, USB unplugged):**

| MH-Z19B pin | ESP32 pin |
|---|---|
| Vin | **VIN (5 V)**, not 3V3 |
| GND | GND (or the − rail) |
| TX | GPIO16 (RX2) |
| RX | GPIO17 (TX2) |

1. The ESP32 program needs no change. Wait 3 minutes after power-up for the first CO₂ reading.
2. Put the node outdoors in fresh air for 20 minutes, then run
   `python scripts/hardware_day.py co2-zero --port COM5`.
3. Run the 30-minute check again **without** `--no-co2`.
4. Stop the live system. **Rename** `data/live/site_baseline.json` (for example to
   `site_baseline_no_co2.json`; don't delete it) and start the system **without** `--no-co2`.
   The old baseline knows nothing about normal CO₂, so keeping it could cause false alerts.
   Early warnings pause for another 7 days while it learns.

If the CO₂ sensor will arrive within a few days, it is better to start the 7-day learning after
fitting it. Steps 1–7 are still worth doing now.

**USB meter:** plug it between the laptop and one node for 24 hours, note the mWh, then do the same
for the other node (H12). Nothing else changes.

## If something goes wrong

| What you see | What to do |
|---|---|
| No COM port in Device Manager | Try another USB cable (it may be charge-only). Then install the driver for the USB chip on your board: CP2102 (Silicon Labs) or CH340 (WCH) |
| Upload stays on "Connecting..." | Hold BOOT until the upload starts |
| "Access is denied" or "port is busy" | Close the Serial Monitor and any other program using that port |
| Strange characters in the Serial Monitor | Set it to 115200 baud |
| `"err":["dht","co2"]`, temperature `null` | DHT22: check + and −, and that wires 5 and 6 share one row |
| `soil_raw` near 0, or above 3900 | Soil sensor: check VCC and GND, that wire 9 is on AOUT, and that wires 9 and 10 share one row |
| `soil_raw` hardly changes between dry and wet | Some v1.2 boards don't work well on 3.3 V. Read the 5 V note in [`hardware.md`](hardware.md) §2 before changing anything |
| ESP32 keeps restarting, or its light goes off when a wire is added | Unplug USB. Look for a + to − short, then try another USB port |
| Live system reports a CO₂ fault | You left out `--no-co2` |
| Phone can't open the page | Check that both are on the same network, the address is right, and the firewall allows Python |
