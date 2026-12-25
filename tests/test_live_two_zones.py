"""Two-zone pipeline + live-runner regression tests (Obj-5/6, no hardware).

- per-zone stats stay separate (old bug: a stale `stats` dict counted
  every zone into the last one)
- the farmer alert is raised at event START, queued exactly once
- end-to-end replay of tests/data/replay_two_zones.jsonl (ESP32-format JSON
  lines; Zone 2 = held-out simulated stress day, Zone 1 = steady control with
  injected DHT failure, unplugged soil probe and one lost reading)

Replay is simulation: it proves the software path, not the physical sensors.
Run: python -m pytest tests/test_live_two_zones.py -v
"""
import pytest
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import neurocrop as nc

REPLAY = ROOT / "tests/data/replay_two_zones.jsonl"


def _jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _obs(zone, ts, vec, config):
    row = {"field_id": "F", "zone_id": zone, "crop_type": "Tomato", "growth_stage": "vegetative",
           "language": "en", "timestamp": ts, "sensor_status": "ok", "calibration_date": "",
           "data_origin": "test", "scenario": "t", "expected_transition_state": ""}
    row.update({k: str(v) for k, v in zip(nc.sensor_keys(config), vec)})
    return nc.make_observation(row, config)


def test_two_zone_stats_are_separate(tmp_path):
    config = nc.load_config(ROOT / "neurocrop_config.json")
    obs = []
    for i in range(6):
        ts = f"2026-09-06T06:{i * 5:02d}:00"
        obs.append(_obs("ZONE_1", ts, [25, 60, 30, 420], config))
        obs.append(_obs("ZONE_2", ts, [25, 60, 30, 420], config))
    obs.append(_obs("ZONE_2", "2026-09-06T06:30:00", [25, 60, 30, 420], config))
    nc.run_pipeline(obs, config, tmp_path)
    s = json.loads((tmp_path / "zone_summary.json").read_text(encoding="utf-8"))
    assert s["ZONE_1"]["n_observations"] == 6 and s["ZONE_2"]["n_observations"] == 7, s


def test_alert_raised_at_event_start_and_queued_once(tmp_path):
    config = nc.load_config(ROOT / "neurocrop_config.json")
    p = nc.Pipeline(config, tmp_path)
    calm = [25, 60, 30, 420]
    for i in range(4):
        assert p.process(_obs("ZONE_1", f"2026-09-06T06:{i * 15:02d}:00", calm, config)) == []
    raised = p.process(_obs("ZONE_1", "2026-09-06T07:00:00", [34, 40, 20, 420], config))
    assert len(raised) == 1 and raised[0]["zone_id"] == "ZONE_1"
    assert set(raised[0]["sensors"]) >= {"air_temp_c", "relative_humidity_pct", "soil_moisture_vwc_pct"}
    for i in range(1, 4):  # event continues: no repeat alerts
        assert p.process(_obs("ZONE_1", f"2026-09-06T07:{i * 15:02d}:00", [34, 40, 20, 420], config)) == []
    p.finish()
    assert [m["id"] for m in _jsonl(tmp_path / "outbox.jsonl")] == ["E1"]
    assert len(_jsonl(tmp_path / "notification_log.jsonl")) == 1


def _replay(out, lang="mr"):
    # one replayed day: too short for the default model's 7-day site baseline, so these tests
    # pin the previous (simulator-trained) sensor model; the default is tested in test_live_site_baseline.py
    # the recorded day holds raw soil values made with the first placeholder calibration, so replay it
    # with that one, not with the calibration of the real probes
    cfg = json.loads((ROOT / "neurocrop_config.json").read_text(encoding="utf-8"))
    for cal in cfg["live"]["soil_calibration"].values():
        cal.update(dry_raw=3200, dry_vwc=5.0, wet_raw=1400, wet_vwc=45.0)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    r = subprocess.run([sys.executable, "neurocrop_live.py", "--replay", str(REPLAY),
                        "--config", str(out / "config.json"), "--out", str(out), "--lang", lang, "--sensor-model", "runs/run_sensor_snn_sod"],
                       capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]


def test_live_replay_end_to_end(tmp_path):
    _replay(tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "readings.csv", encoding="utf-8")))
    assert {r["zone_id"] for r in rows} == {"ZONE_1", "ZONE_2"}
    assert all(r["data_origin"].startswith("replay:") for r in rows), "replay must be labelled"

    # faults are reported and the failed value is left EMPTY, never invented
    bad = {r["sensor_status"]: r for r in rows if r["sensor_status"] != "ok"}
    assert set(bad) == {"fault:dht", "fault:soil_disconnected"}, set(bad)
    assert bad["fault:dht"]["air_temp_c"] == "" and bad["fault:dht"]["relative_humidity_pct"] == ""
    assert bad["fault:soil_disconnected"]["soil_moisture_vwc_pct"] == ""

    alerts = _jsonl(tmp_path / "alerts_log.jsonl")
    sys_text = " | ".join(a["text"] for a in alerts if a["kind"] == "system")
    assert "fault:dht" in sys_text and "fault:soil_disconnected" in sys_text
    assert "ZONE_1: 1 reading(s) lost" in sys_text

    early = [a for a in alerts if a["kind"] == "early"]
    event = [a for a in alerts if a["kind"] == "event"]
    assert len(event) == 1 and event[0]["zone_id"] == "ZONE_2"
    assert len(early) == 1 and early[0]["zone_id"] == "ZONE_2"
    assert early[0]["timestamp"] < "2026-12-20T15:00:00", "early warning must precede onset"
    assert not any(a.get("zone_id") == "ZONE_1" for a in early + event), "control zone must stay quiet"

    outbox = _jsonl(tmp_path / "outbox.jsonl")
    assert len({m["id"] for m in outbox}) == len(outbox) == 2
    assert (tmp_path / "alerts.html").read_text(encoding="utf-8").count("ZONE_2") >= 2

    s = json.loads((tmp_path / "zone_summary.json").read_text(encoding="utf-8"))
    assert s["ZONE_1"]["n_event_transitions"] == 0 and s["ZONE_1"]["n_invalid"] == 2
    assert s["ZONE_2"]["n_event_transitions"] == 1


def test_live_restart_same_output_does_not_duplicate(tmp_path):
    _replay(tmp_path)
    n_alerts = len(_jsonl(tmp_path / "outbox.jsonl"))
    _replay(tmp_path)  # same lines again = node restart replaying history
    ids = [m["id"] for m in _jsonl(tmp_path / "outbox.jsonl")]
    assert len(ids) == len(set(ids)), ids
    assert len(ids) >= n_alerts


@pytest.mark.needs_data("data/plantvillage")
def test_paired_dataset_and_symptom_lead(tmp_path):
    """Photo gets the zone's measured sensor window; labels come only from a
    human observation; symptom lead = first alert before the observed symptom."""
    import os
    import shutil
    from neurocrop_live import record_observation
    img = sorted((ROOT / "data/plantvillage/images/raw/color").glob(
        "Tomato___Spider_mites Two-spotted_spider_mite/*.JPG"))[0]
    inbox = tmp_path / "inbox" / "ZONE_2"
    inbox.mkdir(parents=True)
    shutil.copy(img, inbox / "leaf1.jpg")
    os.utime(inbox / "leaf1.jpg", (0, 0))  # old enough to count as fully copied
    _replay(tmp_path)
    from datetime import datetime
    # fixed time: datetime.now() came within 24 h of the wilting below from 2026-12-19 on (one episode)
    record_observation(tmp_path, "ZONE_2", "pests", "mites under leaves", photo="leaf1.jpg",
                       label="Tomato___Spider_mites Two-spotted_spider_mite", when=datetime(2026, 12, 1, 9, 0))
    record_observation(tmp_path, "ZONE_2", "wilting", when=datetime(2026, 12, 20, 17, 0))
    r = subprocess.run([sys.executable, "scripts/build_paired_dataset.py", "--live", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = _jsonl(tmp_path / "paired_dataset.jsonl")
    assert len(rows) == 1 and rows[0]["label_source"] == "human"
    assert rows[0]["n_readings"] == 8 and set(rows[0]["sensor_window"][0]) >= {"timestamp", "co2_ppm"}
    leads = json.loads((tmp_path / "symptom_leads.json").read_text(encoding="utf-8"))
    wilt = [l for l in leads if l["symptom"] == "wilting"][0]
    assert wilt["warned"] and wilt["lead_h"] > 2.0, wilt  # early alert came before 15:00


def test_unlabelled_photo_is_not_given_model_label():
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_paired_dataset import paired_rows
    rows = paired_rows([{"zone_id": "ZONE_1", "time": "t", "photo": "x.jpg", "label": "Tomato___healthy",
                         "confidence": 0.99}], [])
    assert rows[0]["label"] is None and rows[0]["model_label"] == "Tomato___healthy"
