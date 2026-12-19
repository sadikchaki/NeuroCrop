"""Live program fed by an emulated ESP32 over a socket (same SerialSource as a COM port).
Software path only: says nothing about real sensors, wiring or the USB driver."""
import csv
import json
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))
pytest.importorskip("serial")
pytest.importorskip("snntorch")

from fake_esp32 import serve  # noqa: E402
from neurocrop import load_config  # noqa: E402
from neurocrop_live import Live, SerialSource  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(live, port, until, timeout=40, offline=False):
    src = SerialSource(f"socket://127.0.0.1:{port}")
    t0 = time.time()
    while time.time() - t0 < timeout and not until():
        while (line := src.readline()) is not None:
            live.handle_line(line, datetime.now())
        if offline:
            live.check_offline(datetime.now())
        time.sleep(0.05)
    return src


def test_emulated_node_faults_and_reconnect(tmp_path):
    port = free_port()
    th = threading.Thread(target=serve, daemon=True, kwargs=dict(
        port=port, zone="ZONE_1", csv_path=BASE / "data/sim/earlywarn_holdout.csv", minutes=480,
        faults=True, realtime=False, interval=0.0005, drop_s=0.5))
    th.start()
    time.sleep(0.2)
    live = Live(load_config(BASE / "neurocrop_config.json"), tmp_path, "en", 15, "emulated_esp32")
    run(live, port, lambda: not th.is_alive())
    live.close()

    rows = list(csv.DictReader(open(tmp_path / "readings.csv", encoding="utf-8")))
    assert len(rows) == 480 // 15  # every bucket arrived, including after the dropped connection
    assert all(r["data_origin"] == "emulated_esp32" for r in rows)
    dht = rows[60 // 15]
    assert dht["air_temp_c"] == "" and dht["relative_humidity_pct"] == "" and "dht" in dht["sensor_status"]
    soil = rows[120 // 15]
    assert soil["soil_moisture_vwc_pct"] == "" and "soil_disconnected" in soil["sensor_status"]
    assert rows[0]["co2_ppm"] != ""  # warm-up nulls are skipped, the later minutes of the bucket are real
    system = [json.loads(l)["text"] for l in open(tmp_path / "alerts_log.jsonl", encoding="utf-8")]
    assert any("1 reading(s) lost" in s for s in system)
    assert any("node restarted" in s for s in system)
    assert any("sensor problem" in s for s in system) and any("sensors OK" in s for s in system)


def test_emulated_node_silence_raises_offline(tmp_path):
    cfg = load_config(BASE / "neurocrop_config.json")
    cfg["live"]["offline_after_s"] = 1
    port = free_port()
    th = threading.Thread(target=serve, daemon=True, kwargs=dict(
        port=port, zone="ZONE_2", csv_path=BASE / "data/sim/earlywarn_holdout.csv", minutes=5,
        faults=False, realtime=True, interval=0.05, drop_s=0))
    th.start()
    time.sleep(0.2)
    live = Live(cfg, tmp_path, "en", 15, "emulated_esp32")
    log = tmp_path / "alerts_log.jsonl"
    run(live, port, lambda: log.exists() and "no data" in log.read_text(encoding="utf-8"), timeout=15, offline=True)
    raw = [json.loads(l) for l in open(tmp_path / "raw_readings.jsonl", encoding="utf-8")]
    assert len(raw) == 5 and "timestamp" not in raw[0]  # firmware format: the laptop clock stamps it
    assert "no data for 1 s" in log.read_text(encoding="utf-8")
