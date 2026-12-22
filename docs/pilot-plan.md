# NeuroCrop — Two-Zone Pilot Plan (draft, 2026-12-22)

Purpose: the first evidence from **real plants and real sensors**. It answers what no dataset can:
does the system work on hardware for weeks, do its readings and alerts track what a person sees on
the plants, and does any alert come before the first visible symptom (Objective 4, RQ2, RQ3).
Scale: two zones and a few weeks give a **case study** (a handful of episodes), not statistics.
The report must say so.

## 1. Setup

| Item | Zone 1 (control) | Zone 2 (stress) |
|---|---|---|
| Plants | tomato, same age and variety, same pot size and soil | same |
| Place | side by side, same sun and shade | same |
| Node | ESP32 node ZONE_1 | ESP32 node ZONE_2 |
| Watering | normal schedule throughout | normal, except during the drought phases below |

Before day 1: hardware day done (`docs/hardware.md` §3–4, `scripts/hardware_day.py`: H1, H3–H6, H8
pass), soil calibration and CO₂ zero point recorded, both zones reading for at least 24 h.

**Laptop for weeks:** set Windows power to never sleep while plugged in, pause Windows Update for the
pilot, keep the charger in, and start `neurocrop_live.py` again after any restart (the program resumes
from its own files). Copy `data/live/` to a USB stick or Google Drive once a day.

## 2. Phases

| Phase | Days | What happens | What it shows |
|---|---|---|---|
| A. Baseline | 1–7 | Both zones healthy, watered the same. Nothing changed on purpose. | Each zone's normal pattern is learnt (no early warnings this week, by design). False alerts on healthy plants. |
| B. Drought 1 | 8–14 | Stop watering Zone 2 only. Rewater **at the first sign of wilting** (stop rule below) or after 6 days. Zone 1 as normal. | Soil moisture falls in Zone 2 only (H9). Whether any alert comes before visible wilting. |
| C. Recovery | 15–18 | Both zones watered normally. | Readings return; no alerts on recovered plants. |
| D. Drought 2 (repeat) | 19–25 | Same as B, to see if the result repeats. | A second episode (two episodes are much stronger than one). |

Fits the timeline: if the parts arrive by early January, phase A starts within a few days and phase D
ends in early February, well before the March final deadline. If time is short, A + B + C is the
minimum (about 18 days).

**Stop rule (plant welfare):** rewater Zone 2 at the first clear wilting (leaves drooping in the
morning, not just in afternoon heat), or after 6 days without water, whichever comes first. Never let
a plant die. No disease is introduced on purpose; any disease that appears naturally is recorded.

## 3. Daily routine (about 5 minutes)

At the same time each day (morning, daylight, no direct sun on the leaf):
1. One photo per zone: one leaf filling most of the frame on a plain sheet of paper. Copy the photos
   into `data/live/inbox/ZONE_1/` and `ZONE_2/`.
2. Record what you see, with photos:
   `python neurocrop_live.py --observe ZONE_2 healthy --photo IMG_0412.jpg`
   Codes: healthy, wilting, yellowing, spots, pests, curling, disease_confirmed, other.
3. Note any watering, rain, moving a pot or touching a node: `--observe ZONE_2 other --note "watered 500 ml"`.
4. Glance at `alerts.html`: write down any alert and whether it made sense.

## 4. Fixed in advance (do not change during the pilot)

- Alert rule of the early-warning model (`runs/run_sensor_snn_resid/alert_rule.json`: p ≥ 0.99 for
  2 windows, 6 h cooldown) and the site-baseline procedure. No retuning on pilot data.
- Photo model (`runs/run_field_rn18_tom`) and the confidence threshold 0.6.
- What counts as a symptom: the first day an `--observe` record gives wilting, yellowing, spots,
  pests, curling or disease_confirmed.

## 5. What is measured (outputs of `scripts/build_paired_dataset.py --live data/live`)

| Measure | Pass / report |
|---|---|
| Sensor uptime and missing readings per zone | report % of 15-min rows complete |
| H9: soil moisture falls in Zone 2 only during droughts | Zone 2 drops, Zone 1 stays within its baseline range |
| False alerts on healthy plants (Zone 1 all phases, Zone 2 in A and C) | report count per week |
| Symptom lead (`symptom_leads.json`): first alert before the first observed symptom | report per episode: warned or not, lead in hours |
| Photo model vs the person's labels (`paired_dataset.jsonl`) | report accuracy on the pilot photos (small n) |
| Node energy (H12, USB power meter) | mWh per day per node |

## 6. Expected result for the early warning (pre-registered from a replay test)

A replay on real greenhouse readings with soil-only drying added (`scripts/ew_drought.py`,
`runs/run_ew_drought/`) shows that the live early-warning model is built for **fast** stress
(hot, dry air within hours) and mostly **misses slow droughts**: it warned 17–91 % of 1-day
droughts and 0–22 % of 3-day droughts. A pot drying over several days is the slow case. So the
honest prediction is: **the soil readings will show the drought clearly, but the SNN will probably
not warn before wilting.** If that happens it is a valid, reportable result about what the model can
and cannot detect, not a failed pilot.

**Decision (2026-12-22): a soil-dryness rule was added** as a separate alert next to the SNN
(`scripts/soil_rule.py`). It is reported as a threshold rule, never as SNN evidence. Fixed before
phase A:

- alert when a zone's soil moisture is below **80 %** of its normal level for one 15-min reading;
  normal level = median of that zone's readings from 3 to 10 days ago (so it follows plant growth,
  while a drought of a few days barely lowers it); one alert per dry spell, re-armed after watering;
- it switches on after 6 days of readings (the alerts page says "soil-dryness alerts on"), so it is
  active from the end of phase A;
- settings were chosen on 4 training greenhouses and tested on 2 unseen ones: it warned 100 % of the
  1-day and 3-day droughts, 7–40 h before the driest point, with no false alerts on normal readings
  (`runs/run_ew_soil_rule/`, Figure 5).

Pre-registered expectation for the pilot: a soil-dryness alert in Zone 2 during each drought, before
visible wilting, and none in Zone 1. Pots watered by hand swing more than greenhouse slabs, so false
alerts in Zone 1 are possible; they will be counted, not explained away.

## 7. Risks and what to do

| Risk | Effect | Mitigation |
|---|---|---|
| Plants stressed or diseased in the baseline week | baseline learns stress as normal | start with healthy plants; if a zone is stressed in week 1, relearn its baseline (rename `site_baseline.json`) |
| Laptop sleeps, updates or loses power | gaps in data | power settings above; gaps are logged as missing, never filled |
| Weather (rain, heat wave) affects both zones | confounds the drought | Zone 1 is the control: compare zones, not days |
| Probe moved or reinserted | jump in soil readings | record it with `--observe ... other`; recalibrate if moved to new soil |
| Too few episodes | weak conclusions | run phase D; report as a case study |
