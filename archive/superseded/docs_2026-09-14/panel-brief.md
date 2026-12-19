# NeuroCrop — Scholarship Panel Brief (2026-09-14)

**Project:** smart-agriculture crop monitoring with Spiking Neural Networks —
decision-support alerts for farmers, offline-capable, in Hindi/Marathi/Telugu/Japanese/English.
**Prototype due:** March 2027.

## What works today (all numbers held-out, locked splits)

| Task | Best result | How |
|---|---|---|
| Tomato disease classification (lab, 2,734 imgs) | **0.993** teacher ANN / **0.984** converted SNN / 0.974 CNN | ResNet-18 fine-tune → SpikingJelly ANN2SNN @T=512 |
| Tiny deployable SNN | **0.898** at 73K params / 293 KB | GAP-head surrogate SNN, GPU-trained |
| Field transfer (69 field imgs, zero-shot) | 0.319 converted SNN / 0.261 CNN | No retraining; fine-tuned: 0.464 CNN |
| Early warning (sensors) | **72-min mean lead**, 5/5 synthetic onsets | Sensor SNN on 8-row windows; abrupt control 0 |
| Event pipeline | 1/1 events found, **0 false-WATCH** (was 63) | % + absolute + PAR + per-crop guards |
| Offline alerts | 48-char SMS-sized packs, 5 languages, store-and-forward queue | Tested 5/5, radio simulated |

## Honest limits (stated in repo, §§25.x)

- One crop trained (tomato), one simulated (potato). No real field data yet.
- Field test is 69 images — wide confidence intervals, no SOTA claims.
- SNN efficiency (0.13% spike activity) needs neuromorphic hardware to cash in; on CPU the CNN is faster.
- Fusion head untrained (no paired image+sensor labels); radio untested on hardware.

## Why this deserves support

Every number above is reproduced from locked, leakage-audited splits with
negative results reported (augmented 10-epoch SNN underperformed; MaxPool
breaks conversion; 90% of a "new" dataset was reshuffle). The methodology
is grant-ready; what unlocks the rest is one field pilot (2–3 months, one
crop, paired photos + sensor windows + outcomes) plus a Pi/Jetson bench rig.

## Ask

Field access via KVK/farmer partners (India: tomato/cotton; Japan: rice/greenhouse
tomato) + edge hardware for on-device validation.
