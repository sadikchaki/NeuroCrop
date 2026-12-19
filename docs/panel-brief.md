# NeuroCrop — Panel Brief (2026-12-16)

**Project:** Low-power neuromorphic (spiking neural network) crop-health
monitoring for rural agriculture. Decision support only: alerts in
Hindi, Marathi and Telugu that work without internet.
**Prototype:** two plant zones, one ESP32 sensor node each (temperature, humidity,
soil moisture, CO₂), a laptop running the SNNs, and a phone camera.
(Earlier version: `archive/superseded/docs_2026-09-14/panel-brief.md`.)

## What works today

| Task | Result | Data |
|---|---|---|
| Tomato disease from **field** phone photos (spiking ResNet-18, field-adapted) | **0.885** accuracy; when confident (≥0.6), 96 % right | 234 held-out field photos (Burkina Faso, 4 classes) |
| Same model, harder field set | 0.493 | 69 PlantDoc field photos, 8 classes |
| Same model, lab photos | 0.956 | 2,734 held-out lab images |
| Early stress warning, first model trained on simulation only (spiking sensor network, 2,722 params) | 5/5 events warned in 9 of 10 simulated test weeks; mean alert lead 89 min (range 27–186); 0.4 false alerts/week | 10 unseen simulated weeks |
| Control: sudden stress with no build-up | 0 min lead (cannot warn before a signal exists) | simulated |
| Same early-warning model on **real** greenhouse sensor logs (public dataset, healthy crops) | ~33 alerts/week: real daily warm-up looks like stress | 128 compartment-weeks, Netherlands 2019–20 |
| **Fixed early-warning model** (now live): compares with the same time yesterday, learns each zone's normal pattern in its first week, trained on real greenhouse readings with stress added | **0.2 false alerts/week**; stress warned before onset 100 % (full), 98 % (half size), 75 % (12-h build-up); ~1 h lead | 2 greenhouse compartments and dates never trained on; stress pattern added (semi-synthetic) |
| Live system (software) | 2 zones, fault/disconnect/restart reporting, alerts in 5 languages, offline web page | replayed node data |

## Honest limits

- PlantDoc field photos remain hard (0.49), and TOM2024 covers only 4 of the 10 classes.
- Early-warning numbers come from simulated sensor data (WOFOST crop model). They show that the method works, not that it predicts real crop stress. On real sensor logs the first model raised far too many alerts; the fixed model (above) is tested on real readings, but the stress itself is still added, not observed. A standard neural network with the same spike input performs equally well: the gain comes from the input design, not from spiking. A standard neural network gives similar warnings with fewer false alarms; the SNN's advantage is theoretical energy (about 14× fewer operation costs), which needs neuromorphic hardware.
- A joint photo + sensor spiking network exists but is trained only on simulated pairings. Over 5 training runs its gain over photo-only is small and not consistent. Proving that sensors improve diagnosis needs real paired data, which the live system now collects.
- Hardware is designed and coded but not yet built or tested. Energy figures will come from USB power meters.
- On a laptop CPU the SNN is not faster than a normal CNN; the low-power benefit needs neuromorphic hardware (future scope, as the proposal states).
- Translations need review by native speakers.

## Next (to January 2027)

Build the two nodes (≈ ₹6–9k parts), calibrate, run the physical test
checklist (`docs/hardware.md` §6), measure energy, and collect a small paired
photo + sensor log from the two zones.
