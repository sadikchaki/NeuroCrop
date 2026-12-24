"""Hardware-day helper: checks and calibration logic, fed with the emulated ESP32's firmware lines.
Says nothing about real sensors: only that the helper flags what the firmware reports."""
import json
import socket
import sys
import threading
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "scripts"))
from fake_esp32 import node_lines, serve  # noqa: E402
from hardware_day import check_lines, open_port, read_until, soil_verdict, steady, write_calibration  # noqa: E402

CSV = BASE / "data/sim/earlywarn_holdout.csv"
CAL = {"dry_raw": 3200, "dry_vwc": 5.0, "wet_raw": 1400, "wet_vwc": 45.0}


def lines(minutes, faults):
    return [t for k, t in node_lines(CSV, "ZONE_1", CAL, minutes, faults, False) if k == "line"]


def test_clean_node_passes():
    r = check_lines(lines(40, faults=False))
    assert r["pass"] and r["lines"] == 40 and r["zone"] == "ZONE_1", r


def test_faults_are_all_flagged():
    text = " | ".join(check_lines(lines(300, faults=True))["issues"])
    for expected in ("broken JSON", "DHT22 read failed", "soil_raw=4095", "1 line(s) lost", "node restarted"):
        assert expected in text, expected
    assert "CO2 sensor not answering" not in text  # warm-up nulls are expected, not a fault


def test_steady_and_soil_verdict():
    assert steady([3000, 2600, 2610, 2590]) == 2600
    assert steady([3000, 2600, 2900]) is None  # still settling
    assert soil_verdict(3150, 1450) == []
    assert "not lower than dry" in soil_verdict(1450, 3150)[0]
    assert "5 V" in soil_verdict(2900, 2700)[0]  # barely reacts -> voltage hint
    assert "outside the valid range" in soil_verdict(4095, 1400)[0]


def test_write_calibration_keeps_original(tmp_path):
    cfg = tmp_path / "neurocrop_config.json"
    original = {"live": {"calibration_date": "", "soil_calibration": {"ZONE_1": dict(CAL), "ZONE_2": dict(CAL)}}}
    cfg.write_text(json.dumps(original), encoding="utf-8")
    backup = write_calibration(cfg, "ZONE_2", 3050, 1320, "2027-01-05")
    new = json.loads(cfg.read_text(encoding="utf-8"))["live"]
    assert new["soil_calibration"]["ZONE_2"]["dry_raw"] == 3050 and new["soil_calibration"]["ZONE_1"] == CAL
    assert new["calibration_dates"] == {"ZONE_2": "2027-01-05"}
    assert json.loads(backup.read_text(encoding="utf-8")) == original


def test_reads_emulated_node_over_serial_url():
    pytest.importorskip("serial")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=serve, daemon=True, kwargs=dict(
        port=port, zone="ZONE_1", csv_path=CSV, minutes=10, faults=False, realtime=False,
        interval=0.01, drop_s=1.0)).start()
    import time
    time.sleep(0.2)
    with open_port(f"socket://127.0.0.1:{port}") as ser:
        got = read_until(ser, lambda ls: len(ls) >= 10, 15)
    assert check_lines(got)["pass"]


def test_node_without_co2_sensor_passes_only_with_no_co2():
    """CO2 sensor not installed yet: the firmware sends co2_ppm null + err ["co2"] every minute."""
    no_sensor = []
    for t in lines(40, faults=False):
        m = json.loads(t)
        m.update(co2_ppm=None, err=["co2"])
        no_sensor.append(json.dumps(m))
    assert not check_lines(no_sensor)["pass"]
    r = check_lines(no_sensor, no_co2=True)
    assert r["pass"], r
