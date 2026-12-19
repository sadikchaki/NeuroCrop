# NeuroCrop — Requirements Record (2026-09-14)

Single source of truth for what the system must do, need, and satisfy.
Status marks: ✅ met | 🟡 partial | ❌ open. Evidence in `neurocrop_readme.md` §§25.x.

## 1. Functional requirements (by scholarship objective)

### Obj-1 — Public datasets + sensor data
- [x] PlantVillage bulk + leaf-grouped splits + registry (D1)
- [x] PlantDoc field set + transfer protocol (D2)
- [x] Cotton/rice candidate survey (D3/D4, licenses checked)
- [x] Tomato field extension D5 (1,026 leakage-audited images)
- [ ] Cotton/rice training data (blocked: logins/licenses)
- [ ] Indian field collection cotton/Toor/Bajra/Jowar (blocked: KVK consent)
- [ ] Paired image+sensor+outcome rows (blocked: field pilot)

### Obj-2 — Multimodal spike encoding
- [x] Unified [T,265] spike tensor + sparsity stats (POC, pixel-rate)
- [ ] Learned encoding (CNN-feature → spike)

### Obj-3 — SNN architecture (visual + environmental)
- [x] Image SNNs: surrogate 0.712, GAP-tiny 0.898, converted 0.984
- [x] Sensor SNN: EVENT/NORMAL windows, val F1 0.63 (multi-event)
- [x] Fusion architecture wired (branches frozen, consistency proven)
- [ ] Fusion head trained (blocked: paired data above)

### Obj-4 — Early-stage detection via SNN temporal processing
- [x] Lead-time protocol + metrics (mean 72 min, 5/5 synthetic onsets, abrupt control 0)
- [ ] Validation on real pre-symptom series (blocked: field pilot)

### Obj-5 — Low-power edge prototype
- [x] CPU + GPU latency/size/sparsity tables for all models
- [ ] Pi/Jetson measured run (blocked: hardware)
- [ ] Neuromorphic deployment (blocked: chip access)
- [ ] Joules-per-inference figures (blocked: power meter + hardware)

### Obj-6 — Offline multilingual alerts
- [x] Templates EN/HI/MR/TE/JA; store-and-forward queue; ≤160-char packs
- [ ] Real radio last hop (blocked: GSM/LoRa hardware)
- [ ] Farmer validation of translations (blocked: humans)

## 2. Data requirements

- Tomato: 12,707 train / 2,719 val / 2,734 test (leaf-grouped, seed 42) + 1,026 D5 (train-only) + 69 field test + 611/66 fine-tune split
- Sensors: 9-vector fixed order (`neurocrop_config.json:10-19`, NEVER changes); bridge sims Dutch/monsoon/typhoon + 7-day 5-event set
- Provenance rule: every dataset row labeled REAL / SIMULATED / SYNTHETIC / AUGMENTED with source + license (§9)
- No-leakage rule: leaf-grouped splits; filename-audited merges; test never trained on

## 3. Software environment requirements

- `~/.venvs/neurocrop` (CPU, persistent): pipeline, tests, evals — default for everything green
- `~/.venvs/neurocrop-cu126` (CUDA): gradient training + high-T eval only
- Key deps: torch 2.14, snntorch 1.0, spikingjelly, `datasets`, pillow
- VRAM policy: 4 GB soft cap on RTX 4050 6 GB; exceed only after safety check; one heavy job at a time

## 4. Hardware requirements (prototype, March 2027)

- Edge node: Jetson Orin Nano recommended ($250, 7–15W) or Pi 5 ($80, GAP-SNN/CNN only)
- Per zone: 9 configured sensors + camera (≥256×256) + sensor hub
- Power: solar + battery sized for node + sensors + nightly bursts; USB power meter for joules/inference
- Connectivity: GSM module (SIM800L-class) or LoRa gateway + one test handset per language
- Field: one pilot plot with consent; weatherproof enclosure; spare sensors

## 5. Acceptance criteria (project-done definitions)

- [x] Sensor pipeline: 1/1 events, 0 false-WATCH, heartbeat live
- [x] Lab accuracy ≥0.95 (converted SNN 0.984)
- [x] Honest field numbers reported (transfer + fine-tuned, both models)
- [ ] ≥0.90 at deployable latency (open: low-T recovery stalled at 0.246–0.304 transfer)
- [ ] Field-pilot validation (open: pilot)
- [ ] Hardware-measured efficiency (open: rig)
- [ ] Farmer-accepted alerts (open: humans)

## 6. Global constraints (never violated)

- 9-sensor vector order immutable; decision-support only (no actuation code)
- No bulk download without license check + go-ahead; no test-set leakage, ever
- Negative results reported (aug-10ep, MaxPool failure, T≤64 recovery, reshuffle audit)
- TDD for new behavior; suite green before close; docs updated with every milestone
