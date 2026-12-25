"""Hardware day helper: guided checks and calibration for one ESP32 node (docs/hardware.md §4, §6).

Steps (one node at a time; close the Arduino Serial Monitor first, only one program can hold a port):
  check      H1: read the node for N minutes; JSON valid, readings in range, no lost lines,
             no DHT/CO2 errors after the 3-min CO2 warm-up, soil value inside the valid range
  calibrate  H3: probe in dry soil, then in wet soil; waits for steady readings, checks the
             range, and writes live.soil_calibration for the zone (old config kept as a copy)
  co2-zero   H4: sends 'Z' (do this outdoors after 20 min in fresh air) and waits for the reply
  faults     H5/H6/H8: asks you to unplug the DHT22 data wire, pull the soil probe, press EN,
             and checks the node reports each one
Each result is appended to runs/hardware_day/<date>/report.jsonl, marked as a PHYSICAL test with
the port. Nothing here is run in software tests against real hardware: a result counts only when
it came from a real board.

Run:
  python scripts/hardware_day.py check --port COM5 --minutes 30
  python scripts/hardware_day.py check --port COM5 --minutes 30 --no-co2   (CO2 sensor not installed yet)
  python scripts/hardware_day.py calibrate --port COM5 --zone ZONE_1
  python scripts/hardware_day.py co2-zero --port COM5
  python scripts/hardware_day.py faults --port COM5
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from datetime import date, datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
CONFIG = BASE / "neurocrop_config.json"
CO2_WARMUP_S = 180
RANGES = {"air_temp_c": (-10, 60), "relative_humidity_pct": (0, 100), "co2_ppm": (300, 5000)}
MIN_SOIL_SPAN = 400  # dry_raw - wet_raw below this = probe barely reacts


# ---------------- pure checks (tested in tests/test_hardware_day.py) ----------------
def parse(line: str) -> dict | None:
    """One node line -> dict; None for boot text, '#' replies and broken lines."""
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        m = json.loads(line)
    except json.JSONDecodeError:
        return None
    return m if isinstance(m, dict) and "zone" in m and "seq" in m else None


def zone_of(lines: list[str]) -> str | None:
    """Zone id of the last readable line."""
    return next((m["zone"] for ln in reversed(lines) if (m := parse(ln))), None)


def check_lines(lines: list[str], valid_soil=(500, 3900), no_co2: bool = False) -> dict:
    """H1 verdict for a list of raw serial lines (no_co2: CO2 sensor not installed yet, its errors are expected)."""
    msgs, issues, broken = [], [], 0
    for ln in lines:
        m = parse(ln)
        if m is None:
            broken += ln.strip().startswith("{")  # boot text / '#' replies are fine
        else:
            msgs.append(m)
    if not msgs:
        return {"pass": False, "lines": 0, "issues": ["no JSON lines from the node"]}
    if broken:
        issues.append(f"{broken} broken JSON line(s)")
    zones = sorted({m["zone"] for m in msgs})
    if len(zones) > 1:
        issues.append(f"more than one zone id on this port: {zones}")
    for a, b in zip(msgs, msgs[1:]):
        if b["seq"] <= a["seq"]:
            issues.append(f"node restarted (seq {a['seq']} -> {b['seq']})")
        elif b["seq"] != a["seq"] + 1:
            issues.append(f"{b['seq'] - a['seq'] - 1} line(s) lost after seq {a['seq']}")
    for m in msgs:
        err, up = set(m.get("err") or []), m.get("uptime_s", 0)
        if "dht" in err:
            issues.append(f"seq {m['seq']}: DHT22 read failed")
        if "co2" in err and up >= CO2_WARMUP_S and not no_co2:
            issues.append(f"seq {m['seq']}: CO2 sensor not answering")
        for k, (lo, hi) in RANGES.items():
            v = m.get(k)
            if v is not None and not lo <= v <= hi:
                issues.append(f"seq {m['seq']}: {k}={v} outside {lo}..{hi}")
        s = m.get("soil_raw")
        if s is None or not valid_soil[0] <= s <= valid_soil[1]:
            issues.append(f"seq {m['seq']}: soil_raw={s} outside {valid_soil[0]}..{valid_soil[1]} (probe disconnected?)")
    return {"pass": not issues, "lines": len(msgs), "zone": zones[0], "issues": issues[:50]}


def steady(values: list[int], n: int = 3, tol: int = 60) -> int | None:
    """Median of the last n readings if they agree within tol counts, else None (still settling)."""
    last = values[-n:]
    return int(statistics.median(last)) if len(last) == n and max(last) - min(last) <= tol else None


def soil_verdict(dry_raw: int, wet_raw: int, valid=(500, 3900)) -> list[str]:
    issues = []
    for name, v in (("dry", dry_raw), ("wet", wet_raw)):
        if not valid[0] <= v <= valid[1]:
            issues.append(f"{name} reading {v} outside the valid range {valid[0]}..{valid[1]}")
    if wet_raw >= dry_raw:
        issues.append("wet reading is not lower than dry: probe in the wrong cup, or not in the soil")
    elif dry_raw - wet_raw < MIN_SOIL_SPAN:
        issues.append(f"dry-wet difference only {dry_raw - wet_raw} counts: the probe barely reacts. "
                      "Some v1.2 boards need 5 V: first measure AOUT with a multimeter while powered from "
                      "VIN (5 V); only if it stays below 3.3 V, move the probe's VCC wire from 3V3 to VIN")
    return issues


def write_calibration(cfg_path: Path, zone: str, dry_raw: int, wet_raw: int, today: str,
                      dry_vwc: float = 5.0, wet_vwc: float = 45.0) -> Path:
    """Store the zone's calibration; the previous config is kept as a copy. Returns the copy's path."""
    backup = cfg_path.with_name(f"{cfg_path.stem}.before_calibration_{datetime.now():%Y%m%d_%H%M%S}.json")
    shutil.copy2(cfg_path, backup)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["live"]["soil_calibration"][zone] = {"dry_raw": dry_raw, "dry_vwc": dry_vwc,
                                             "wet_raw": wet_raw, "wet_vwc": wet_vwc}
    cfg["live"].setdefault("calibration_dates", {})[zone] = today
    cfg["live"]["calibration_date"] = today
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return backup


# ---------------- serial helpers ----------------
def open_port(port: str):
    import serial
    return serial.serial_for_url(port, 115200, timeout=1)


def read_until(ser, stop, timeout_s: float) -> list[str]:
    """Read lines until stop(lines) is true or timeout; echoes each line."""
    lines, t0 = [], time.time()
    while time.time() - t0 < timeout_s:
        raw = ser.readline()
        if raw:
            ln = raw.decode("utf-8", errors="replace").strip()
            lines.append(ln)
            print("  node:", ln[:150])
            if stop(lines):
                break
    return lines


def report(step: str, port: str, result: dict) -> Path:
    out = Path(os.environ.get("NEUROCROP_REPORTS") or BASE / "runs/hardware_day") / date.today().isoformat()
    out.mkdir(parents=True, exist_ok=True)
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "step": step, "port": port,
           "evidence": "emulated node" if port.startswith("socket://") else "physical hardware", **result}
    with (out / "report.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(("PASS " if result.get("pass") else "CHECK ") + step, json.dumps(result, ensure_ascii=False)[:400])
    return out / "report.jsonl"


def soil_point(ser, label: str, zone: str, timeout_s: float = 15 * 60) -> int | None:
    vals: list[int] = []

    def stop(lines):
        m = parse(lines[-1])
        if m and m["zone"] != zone:  # each probe has its own calibration: never save it for the other node
            raise SystemExit(f"This board is {m['zone']}, not {zone}. Nothing was saved. Connect the right board.")
        if m and m.get("soil_raw") is not None:
            vals.append(int(m["soil_raw"]))
        return steady(vals) is not None
    print(f"Waiting for 3 steady soil readings ({label}); one line per minute...")
    read_until(ser, stop, timeout_s)
    return steady(vals)


# ---------------- steps ----------------
def cmd_check(a) -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    with open_port(a.port) as ser:
        lines = read_until(ser, lambda _: False, a.minutes * 60)
    report("H1 node check", a.port, {"minutes": a.minutes, "co2_installed": not a.no_co2,
                                     **check_lines(lines, tuple(cfg["live"]["soil_raw_valid"]), a.no_co2)})


def cmd_calibrate(a) -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    valid = tuple(cfg["live"]["soil_raw_valid"])
    with open_port(a.port) as ser:
        input(f"[{a.zone}] Push the probe into DRY soil up to the line, then press Enter...")
        dry = soil_point(ser, "dry", a.zone)
        input(f"[{a.zone}] Now push it into the WET soil (saturated, drained 30 min), then press Enter...")
        wet = soil_point(ser, "wet", a.zone)
    if dry is None or wet is None:
        report("H3 soil calibration", a.port, {"zone": a.zone, "pass": False, "issues": ["readings never settled"]})
        return
    issues = soil_verdict(dry, wet, valid)
    res = {"zone": a.zone, "dry_raw": dry, "wet_raw": wet, "pass": not issues, "issues": issues}
    if not issues:
        res["config_backup"] = str(write_calibration(CONFIG, a.zone, dry, wet, date.today().isoformat()).name)
        res["written_to"] = "neurocrop_config.json live.soil_calibration"
    report("H3 soil calibration", a.port, res)


def cmd_co2_zero(a) -> None:
    input("Node outdoors in fresh air for >= 20 min, away from people and exhaust? Press Enter to send 'Z'...")
    with open_port(a.port) as ser:
        ser.write(b"Z\n")
        lines = read_until(ser, lambda ls: ls[-1].startswith("#"), 90)
    ok = any(ln.startswith("#") and "zero-point" in ln for ln in lines)
    report("H4 CO2 zero point", a.port, {"pass": ok, "reply": next((ln for ln in lines if ln.startswith("#")), None)})


FAULTS = [
    ("H5 DHT22 unplugged", "Unplug the DHT22 DATA wire (GPIO4)", lambda m: "dht" in (m.get("err") or [])),
    ("H6 soil probe pulled", "Pull the soil probe's AOUT wire out of GPIO34",
     lambda m: m.get("soil_raw") is None or not 500 <= m["soil_raw"] <= 3900),
]


def cmd_faults(a) -> None:
    with open_port(a.port) as ser:
        for step, ask, seen in FAULTS:
            input(f"{ask}, then press Enter (waiting up to 3 min)...")
            lines = read_until(ser, lambda ls: (m := parse(ls[-1])) is not None and seen(m), 180)
            ok = any((m := parse(ln)) is not None and seen(m) for ln in lines)
            report(step, a.port, {"zone": zone_of(lines), "pass": ok, "lines_read": len(lines)})
            input("Plug it back in, then press Enter...")
        input("Press the EN (reset) button on the ESP32, then press Enter (waiting up to 3 min)...")
        lines = read_until(ser, lambda ls: (m := parse(ls[-1])) is not None and m["seq"] == 0, 180)
        report("H8 node restart", a.port, {"zone": zone_of(lines), "pass": any((m := parse(ln)) and m["seq"] == 0 for ln in lines)})
    print("H7 (USB unplugged 5 min) is checked with the live system: it must show "
          "'no data ... check USB cable' and then come back online.")


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroCrop hardware day: guided node checks and calibration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", cmd_check), ("calibrate", cmd_calibrate), ("co2-zero", cmd_co2_zero), ("faults", cmd_faults)):
        p = sub.add_parser(name)
        p.add_argument("--port", required=True, help="COM5, /dev/ttyUSB0, or socket://host:port (emulator)")
        p.set_defaults(fn=fn)
        if name == "check":
            p.add_argument("--minutes", type=float, default=30)
            p.add_argument("--no-co2", action="store_true", help="CO2 sensor not installed yet: ignore its errors")
        if name == "calibrate":
            p.add_argument("--zone", required=True, choices=["ZONE_1", "ZONE_2"])
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
