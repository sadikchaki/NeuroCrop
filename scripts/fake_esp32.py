"""Emulated ESP32 node for testing neurocrop_live.py before the hardware exists.

Serves, over TCP, the same JSON lines firmware/neurocrop_node.ino prints on USB
serial (one per minute per zone; soil as raw ADC via the zone's calibration in
neurocrop_config.json). The live program connects with
--port socket://localhost:<tcp> through the same SerialSource code as a COM port.
Values come from a CSV (default: the SIMULATED held-out week); the live run is
labelled data_origin=emulated_esp32. This tests software only; it says nothing
about the real sensors, wiring or USB driver.

--faults injects what the firmware can produce: boot text + a malformed line,
CO2 warm-up nulls (first 3 min), a DHT failure, a disconnected soil probe, a
lost line (sequence gap), a node restart (seq back to 0 + boot text) and a
dropped connection (socket closed for --drop-s seconds).

Fast (simulated clock, adds "timestamp" like the replay files):
  python scripts/fake_esp32.py --zone ZONE_1 --tcp 7001 --faults
  python neurocrop_live.py --port socket://localhost:7001 --out data/emulated
Real time (no timestamp, laptop clock, exactly the firmware format):
  python scripts/fake_esp32.py --zone ZONE_1 --tcp 7001 --realtime --interval 60
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import time
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
BOOT_S = 0.3


def soil_raw(vwc: float, cal: dict) -> int:
    """Inverse of neurocrop_live's linear calibration."""
    return round(cal["dry_raw"] + (vwc - cal["dry_vwc"]) * (cal["wet_raw"] - cal["dry_raw"]) / (cal["wet_vwc"] - cal["dry_vwc"]))


def node_lines(csv_path: Path, zone: str, cal: dict, minutes: int, faults: bool, realtime: bool):
    """Yields ('line', text) or ('drop', None) in firmware order."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("sensor_status", "ok") == "ok"]
    seq, boot_min = 0, 0
    if faults:
        yield "line", "ets Jun  8 2016 00:22:57 rst:0x1 (POWERON_RESET),boot:0x13"
        yield "line", '{"zone":"' + zone + '","seq":'  # truncated line (cable noise)
    for m in range(minutes):
        r = rows[(m // 15) % len(rows)]
        t, h = round(float(r["air_temp_c"]), 1), round(float(r["relative_humidity_pct"]), 1)  # Serial.print(x, 1)
        c = round(float(r["co2_ppm"]))
        soil, err = soil_raw(float(r["soil_moisture_vwc_pct"]), cal), []
        if faults:
            if m - boot_min < 3:
                c, err = None, err + ["co2_warmup"]
            if 60 <= m < 75:
                t, h, err = None, None, err + ["dht"]
            if 120 <= m < 140:
                soil = 4095
            if m == 200:
                seq += 1  # this line is lost
                continue
            if m == 260:
                seq, boot_min = 0, m  # node restarted
                yield "line", "ets Jun  8 2016 00:22:57 rst:0xc (SW_CPU_RESET),boot:0x13"
                c, err = None, ["co2_warmup"]
            if m == 320:
                yield "drop", None
        msg = {"zone": zone, "seq": seq, "uptime_s": (m - boot_min) * 60, "air_temp_c": t,
               "relative_humidity_pct": h, "soil_raw": soil, "co2_ppm": c, "err": err}
        if not realtime:
            msg = {**msg, "timestamp": (datetime.fromisoformat(rows[0]["timestamp"]) + timedelta(minutes=m)).isoformat()}
        seq += 1
        yield "line", json.dumps(msg, separators=(",", ":"))


def serve(port: int, zone: str, csv_path: Path, minutes: int, faults: bool, realtime: bool,
          interval: float, drop_s: float, host: str = "127.0.0.1") -> None:
    cfg = json.loads((BASE / "neurocrop_config.json").read_text(encoding="utf-8"))
    cal = cfg["live"]["soil_calibration"][zone]
    with socket.create_server((host, port)) as srv:
        conn, _ = srv.accept()
        # opening the USB port resets a real ESP32, which prints only after booting; pyserial
        # also clears its input buffer on open, so a line sent at once could be dropped
        time.sleep(BOOT_S)
        for kind, text in node_lines(csv_path, zone, cal, minutes, faults, realtime):
            if kind == "drop":
                conn.close()
                time.sleep(drop_s)
                conn, _ = srv.accept()  # the live program reconnects every 5 s
                time.sleep(BOOT_S)
                continue
            conn.sendall((text + "\r\n").encode())  # Serial.println ends lines with CR LF
            time.sleep(interval)
        time.sleep(0.5)
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zone", default="ZONE_1")
    ap.add_argument("--tcp", type=int, default=7001)
    ap.add_argument("--csv", type=Path, default=BASE / "data/sim/earlywarn_holdout.csv")
    ap.add_argument("--minutes", type=int, default=24 * 60, help="node minutes to send")
    ap.add_argument("--faults", action="store_true")
    ap.add_argument("--realtime", action="store_true", help="no timestamp field: the laptop clock is used")
    ap.add_argument("--interval", type=float, default=0.002, help="seconds between lines (60 = real speed)")
    ap.add_argument("--drop-s", type=float, default=7.0)
    a = ap.parse_args()
    print(f"emulated {a.zone} on socket://localhost:{a.tcp} (waiting for neurocrop_live.py)")
    serve(a.tcp, a.zone, a.csv, a.minutes, a.faults, a.realtime, a.interval, a.drop_s)


if __name__ == "__main__":
    main()
