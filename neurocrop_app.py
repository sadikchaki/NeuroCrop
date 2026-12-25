"""NeuroCrop app: one window for the live system, the node tests, photos and settings.

A small local web server (Python standard library, no internet) that drives the existing programs:
  neurocrop_live.py        monitoring (start / stop)
  scripts/hardware_day.py  node tests and soil calibration
It only shows what those programs measured and wrote; it never makes up a reading.

Run:  python neurocrop_app.py        (or double-click NeuroCrop.bat)
The control page answers only on this laptop. "Phone page" opens a second, read-only server that
shows just the farmer messages to phones on the same Wi-Fi or hotspot.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from scripts.hardware_day import open_port, parse

BASE = Path(__file__).resolve().parent
CONFIG = BASE / "neurocrop_config.json"
APP_PORT, PHONE_PORT = 8765, 8000
USB_CHIPS = {0x10C4, 0x1A86, 0x0403, 0x303A}  # CP210x, CH340, FTDI, Espressif: never open other ports
PHOTO_TYPES = {".jpg", ".jpeg", ".png"}
MAX_PHOTO = 20 * 1024 * 1024
STAGES = ["seedling", "vegetative", "flowering", "fruiting"]
LANGUAGES = {"en": "English", "hi": "Hindi", "mr": "Marathi", "te": "Telugu", "ja": "Japanese"}
OBSERVATIONS = ["healthy", "wilting", "yellowing", "spots", "pests", "curling", "disease_confirmed", "other"]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class UserError(Exception):
    """A problem the person using the app can fix; the text is shown to them."""


# ---------------- settings ----------------
def read_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def settings_view(cfg: dict) -> dict:
    lc = cfg["live"]
    zones = list(lc["soil_calibration"])
    return {"field_id": lc["field_id"], "crop_type": lc["crop_type"], "growth_stage": lc["growth_stage"],
            "language": lc["language"], "co2_installed": lc.get("co2_installed", False),
            "offline_after_min": round(lc["offline_after_s"] / 60),
            "soil_alert_pct": round(100 * lc["soil_dry_rule"]["share"]),
            "zone_names": {z: lc.get("zone_names", {}).get(z) or z.replace("_", " ").capitalize() for z in zones},
            "choices": {"crop_type": sorted({"Tomato", lc["crop_type"], *cfg["event_detection"]["per_crop"]}),
                        "growth_stage": STAGES if lc["growth_stage"] in STAGES else [lc["growth_stage"], *STAGES],
                        "language": {k: LANGUAGES.get(k, k) for k in cfg["advisory_templates"]}},
            "calibration": {z: {**c, "date": lc.get("calibration_dates", {}).get(z, "")}
                            for z, c in lc["soil_calibration"].items()}}


def _text(v, name: str, limit: int) -> str:
    v = v.strip() if isinstance(v, str) else ""
    if not 1 <= len(v) <= limit or not v.isprintable():
        raise UserError(f"{name} must be 1 to {limit} characters.")
    return v


def _whole(v, name: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise UserError(f"{name} must be a whole number from {lo} to {hi}.")
    return v


def apply_settings(cfg: dict, new: dict) -> dict:
    """Checked changes to a copy of the config; everything the app does not know stays as it is."""
    cfg = json.loads(json.dumps(cfg))
    lc, choices = cfg["live"], settings_view(cfg)["choices"]
    for k, name in (("crop_type", "Crop"), ("growth_stage", "Growth stage"), ("language", "Language")):
        if k in new:
            if new[k] not in choices[k]:
                raise UserError(f"{name}: choose one from the list.")
            lc[k] = new[k]
    if "field_id" in new:
        lc["field_id"] = _text(new["field_id"], "Farm name", 40)
    if "zone_names" in new:
        if not isinstance(new["zone_names"], dict) or set(new["zone_names"]) - set(lc["soil_calibration"]):
            raise UserError("Unknown zone.")
        lc["zone_names"] = {**lc.get("zone_names", {}),
                            **{z: _text(n, "Zone name", 24) for z, n in new["zone_names"].items()}}
    if "co2_installed" in new:
        if not isinstance(new["co2_installed"], bool):
            raise UserError("CO₂ sensor must be on or off.")
        lc["co2_installed"] = new["co2_installed"]
    if "offline_after_min" in new:
        lc["offline_after_s"] = 60 * _whole(new["offline_after_min"], "Minutes without data", 2, 60)
    if "soil_alert_pct" in new:
        lc["soil_dry_rule"]["share"] = _whole(new["soil_alert_pct"], "Dry-soil alert level", 50, 90) / 100
    return cfg


def save_config(cfg: dict, backups: Path) -> None:
    backups.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONFIG, backups / f"neurocrop_config.{datetime.now():%Y%m%d_%H%M%S_%f}.json")
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, CONFIG)


def restart_learning(live_dir: Path) -> list[str]:
    """Learn 'normal' again: the learnt files are renamed, never deleted."""
    moved = []
    for name in ("site_baseline.json", "soil_rule_state.json"):
        p = live_dir / name
        if p.exists():
            q = p.with_name(f"{p.stem}.until_{datetime.now():%Y%m%d_%H%M%S}.json")
            p.rename(q)
            moved.append(q.name)
    return moved


# ---------------- reading what the live system wrote ----------------
def tail_jsonl(path: Path, max_bytes: int = 1_500_000) -> list[dict]:
    """Records at the end of a JSONL file (about 2 days of raw readings); half-written lines are skipped."""
    if not path.exists():
        return []
    with path.open("rb") as f:
        size = f.seek(0, 2)
        f.seek(max(0, size - max_bytes))
        lines = f.read().decode("utf-8", errors="replace").splitlines()[1 if size > max_bytes else 0:]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    return [r for r in out if isinstance(r, dict)]


def soil_pct(raw, cal: dict, valid) -> float | None:
    """Same straight line as neurocrop_live.py; None when the probe is disconnected."""
    if raw is None or not valid[0] <= raw <= valid[1]:
        return None
    return round(cal["dry_vwc"] + (raw - cal["dry_raw"]) * (cal["wet_vwc"] - cal["dry_vwc"])
                 / (cal["wet_raw"] - cal["dry_raw"]), 1)


def zones_view(session: Path, cfg: dict, now: datetime, live: bool, hours: int = 24, points: int = 240) -> list[dict]:
    lc = cfg["live"]
    names = settings_view(cfg)["zone_names"]
    rows: dict[str, list] = {z: [] for z in names}
    for r in tail_jsonl(session / "raw_readings.jsonl"):
        if r.get("zone") in rows and "received" in r:
            rows[r["zone"]].append(r)
    learn_file = session / "site_baseline.json"
    learn = tail_json(learn_file)
    out = []
    for z, rs in rows.items():
        cal = lc["soil_calibration"][z]
        zone = {"id": z, "name": names[z], "online": False, "last": None, "values": {}, "series": [],
                "faults": [], "learning": None}
        if rs:
            m = rs[-1]
            seen = datetime.fromisoformat(m["received"])
            zone["last"] = m["received"]
            zone["online"] = live and (now - seen).total_seconds() <= lc["offline_after_s"]
            soil = soil_pct(m.get("soil_raw"), cal, lc["soil_raw_valid"])
            zone["values"] = {"temp": m.get("air_temp_c"), "rh": m.get("relative_humidity_pct"),
                              "soil": soil, "soil_raw": m.get("soil_raw"), "co2": m.get("co2_ppm")}
            if m.get("air_temp_c") is None or m.get("relative_humidity_pct") is None:
                zone["faults"].append("The air sensor (DHT22) is not answering. Check its wires.")
            if soil is None:
                zone["faults"].append("The soil sensor looks disconnected. Check its wires.")
            elif soil < 0:
                zone["faults"].append("The soil reading is drier than the dry cup. Is the probe out of the soil?")
            if lc.get("co2_installed") and m.get("co2_ppm") is None:
                zone["faults"].append("The CO₂ sensor is not answering yet.")
            recent = [r for r in rs if seen - datetime.fromisoformat(r["received"]) <= timedelta(hours=hours)]
            step = max(1, -(-len(recent) // points))
            zone["series"] = [[r["received"], r.get("air_temp_c"), r.get("relative_humidity_pct"),
                               soil_pct(r.get("soil_raw"), cal, lc["soil_raw_valid"])]
                              for r in recent[::-1][::step][::-1]]
        st = learn.get(z) if isinstance(learn, dict) else None
        if st and "start" in st:
            days = (now - datetime.fromisoformat(st["start"])).total_seconds() / 86400
            zone["learning"] = {"done": "th" in st, "day": min(7, int(days) + 1)}
        out.append(zone)
    return out


def tail_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # missing, or being written right now
        return {}


TESTS = {"H1": "Steady readings for 30 minutes", "H3": "Soil sensor calibrated",
         "H5": "Notices when the air sensor is unplugged", "H6": "Notices when the soil sensor is unplugged",
         "H8": "Notices when the node restarts", "H7": "Reconnects after the USB cable is pulled"}


def test_results(root: Path) -> dict[str, dict[str, dict]]:
    """{zone: {test: latest result}} from runs/hardware_day/*/report.jsonl."""
    out: dict[str, dict[str, dict]] = {}
    for f in sorted(root.glob("*/report.jsonl")):
        port_zone: dict[str, str] = {}
        for r in tail_jsonl(f):
            code = str(r.get("step", ""))[:2]
            # records before 2026-12-26 have no zone for H5/H6/H8; one board was connected at a time then,
            # so it is the zone of the previous record on the same port
            zone = r.get("zone") or port_zone.get(r.get("port"))
            if not zone or code not in TESTS:
                continue
            port_zone[r.get("port")] = zone
            prev = out.setdefault(zone, {}).get(code)
            out[zone][code] = {"pass": bool(r.get("pass")), "time": r.get("time"),
                               "tries": (prev["tries"] if prev else 0) + 1, "issues": r.get("issues", [])}
    return out


# ---------------- nodes ----------------
def usb_ports() -> list[str]:
    if os.environ.get("NEUROCROP_PORTS"):  # emulated nodes in tests: socket://localhost:7001,...
        return os.environ["NEUROCROP_PORTS"].split(",")
    from serial.tools import list_ports
    return sorted(p.device for p in list_ports.comports() if p.vid in USB_CHIPS)


def identify(port: str, wait_s: float = 8) -> tuple[str, str | None, str]:
    """(port, zone or None, problem). Opening the port restarts the node, which then sends a line at once."""
    try:
        with open_port(port) as ser:
            end = time.time() + wait_s
            while time.time() < end:
                m = parse(ser.readline().decode("utf-8", errors="replace"))
                if m:
                    return port, m["zone"], ""
    except (OSError, ValueError) as e:  # serial.SerialException is an OSError
        return port, None, "in use by another program" if "denied" in str(e).lower() else str(e)
    return port, None, "connected, but not sending NeuroCrop readings"


def find_nodes() -> tuple[dict[str, str], list[str]]:
    ports = usb_ports()
    if not ports:
        raise UserError("No sensor node found. Connect a node to the laptop with its USB cable and try again.")
    with ThreadPoolExecutor(len(ports)) as ex:
        found = list(ex.map(identify, ports))
    nodes: dict[str, str] = {}
    for port, zone, _ in found:
        if zone in nodes:
            raise UserError(f"Two boards both say they are {zone}. One of them needs the other zone's program.")
        if zone:
            nodes[zone] = port
    problems = [f"{p}: {why}" for p, z, why in found if not z]
    if not nodes:
        raise UserError("No node is sending readings. " + "; ".join(problems))
    return nodes, problems


# ---------------- the app ----------------
class App:
    def __init__(self, base: Path = BASE):
        self.live_dir, self.practice = base / "data/live", base / "data/practice"
        self.tests_root = base / "runs/hardware_day"
        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.phase, self.error, self.session, self.started = "off", "", None, None
        self.nodes: dict[str, str] = {}
        self.job: dict | None = None
        self.job_proc: subprocess.Popen | None = None
        self.phone: ThreadingHTTPServer | None = None

    # sessions
    def sessions(self) -> dict[str, Path]:
        dirs = [self.live_dir, *sorted(self.practice.glob("*"), reverse=True),
                *sorted(self.tests_root.glob("*/*_live"), reverse=True)]
        return {d.relative_to(self.live_dir.parent.parent).as_posix(): d for d in dirs if d.is_dir()}

    def label(self, d: Path) -> str:
        if d == self.live_dir:
            return "Real monitoring"
        try:
            when = datetime.fromtimestamp((d / "raw_readings.jsonl").stat().st_mtime).strftime("%d %b, %H:%M")
        except OSError:
            when = "no readings"
        return f"{'Practice run' if d.parent == self.practice else 'Hardware test'} ({when})"

    def newest(self) -> tuple[Path | None, float]:
        best, t = None, 0.0
        for d in self.sessions().values():
            try:
                m = (d / "raw_readings.jsonl").stat().st_mtime
            except OSError:
                continue
            if m > t:
                best, t = d, m
        return best, t

    def status(self) -> str:
        """off | starting | on | stopping | outside (another program is recording)"""
        with self.lock:
            if self.phase == "on" and self.proc and self.proc.poll() is not None:
                self.phase = "off"
                self.error = "Monitoring stopped by itself. Last lines: " + self.log_tail()
            if self.phase != "off":
                return self.phase
        if self.job and self.job["state"] == "running":
            return "off"
        return "outside" if time.time() - self.newest()[1] < 90 and self.session != self.newest()[0] else "off"

    def log_tail(self) -> str:
        try:
            return " / ".join((self.session / "app_console.txt").read_text(encoding="utf-8", errors="replace")
                              .strip().splitlines()[-3:])
        except (OSError, AttributeError):
            return "(no log)"

    def require_free(self) -> None:
        s = self.status()
        if s == "outside":
            raise UserError("Another program is using the nodes right now (a test started outside this app). "
                            "Wait until it ends.")
        if s != "off":
            raise UserError("Stop monitoring first.")
        if self.job and self.job["state"] == "running":
            raise UserError("A node test is running. Finish or cancel it first.")

    # monitoring
    def start(self, kind: str) -> None:
        if kind not in ("real", "practice"):
            raise UserError("Unknown kind of run.")
        with self.lock:
            self.require_free()
            self.phase, self.error, self.nodes = "starting", "", {}
        threading.Thread(target=self._start, args=(kind,), daemon=True).start()

    def _start(self, kind: str) -> None:
        try:
            cfg = read_config()
            nodes, problems = find_nodes()
            out = self.live_dir if kind == "real" else self.practice / f"{datetime.now():%Y-%m-%d_%H%M%S}"
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", str(BASE / "neurocrop_live.py"), "--out", str(out), "--stop-on-stdin-close"]
            for z in sorted(nodes):
                cmd += ["--port", nodes[z]]
            if not cfg["live"].get("co2_installed"):
                cmd.append("--no-co2")
            with (out / "app_console.txt").open("a", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, cwd=BASE, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=NO_WINDOW)
            with self.lock:
                self.proc, self.session, self.nodes, self.phase = proc, out, nodes, "on"
                self.started, self.error = datetime.now().isoformat(timespec="seconds"), "; ".join(problems)
        except Exception as e:  # shown in the app: this thread has nobody else to tell
            with self.lock:
                self.phase, self.error = "off", str(e)

    def stop(self) -> None:
        with self.lock:
            if self.phase != "on":
                raise UserError("Monitoring was not started from this app.")
            self.phase = "stopping"
        threading.Thread(target=self._stop, daemon=True).start()

    def _stop(self) -> None:
        self.proc.stdin.close()  # neurocrop_live.py then saves the unfinished 15 minutes and ends
        note = ""
        try:
            self.proc.wait(60)   # it may be in the middle of a photo
        except subprocess.TimeoutExpired:
            self.proc.kill()
            note = "Monitoring did not stop by itself and was closed. The last few minutes may be missing."
        with self.lock:
            self.phase, self.error = "off", note

    # node tests
    def start_test(self, test: str, zone: str, minutes: int) -> None:
        cfg = read_config()
        if test not in ("check", "calibrate", "faults") or zone not in cfg["live"]["soil_calibration"]:
            raise UserError("Unknown test.")
        minutes = _whole(minutes, "Minutes", 2, 240)
        with self.lock:
            self.require_free()
            self.job = {"test": test, "zone": zone, "minutes": minutes, "state": "running", "prompt": "",
                        "step": "Looking for the node…", "readings": [], "results": [], "error": "",
                        "started": datetime.now().isoformat(timespec="seconds")}
        threading.Thread(target=self._test, args=(self.job, cfg), daemon=True).start()

    def _test(self, job: dict, cfg: dict) -> None:
        try:
            nodes, _ = find_nodes()
            if job["zone"] not in nodes:
                raise UserError(f"This node is not connected. Connected now: {', '.join(sorted(nodes))}.")
            if job["state"] != "running":
                return
            cmd = [sys.executable, "-u", str(BASE / "scripts/hardware_day.py"), job["test"], "--port", nodes[job["zone"]]]
            if job["test"] == "check":
                cmd += ["--minutes", str(job["minutes"])]
                if not cfg["live"].get("co2_installed"):
                    cmd.append("--no-co2")
            if job["test"] == "calibrate":
                cmd += ["--zone", job["zone"]]
            p = self.job_proc = subprocess.Popen(cmd, cwd=BASE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                 stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
                                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            job["step"] = "Reading the node…"
            buf, last = b"", ""
            while chunk := p.stdout.read1(4096):
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for raw in lines:
                    last = self._test_line(job, raw.decode("utf-8", errors="replace").strip()) or last
                rest = buf.decode("utf-8", errors="replace").strip()
                if "press Enter" in rest:  # input() prompt: no line end yet
                    job["prompt"] = clean_prompt(rest)
            code = p.wait()
            if job["state"] == "running":
                job["state"] = "done" if code == 0 else "failed"
                job["error"] = "" if code == 0 else last or "The test stopped early."
        except Exception as e:  # shown in the app
            if job["state"] == "running":
                job["state"], job["error"] = "failed", str(e)
        finally:
            job["prompt"] = ""

    @staticmethod
    def _test_line(job: dict, ln: str) -> str:
        if (at := ln.find("  node: ")) >= 0 or ln.startswith("node: "):
            m = parse(ln[max(at, 0):].strip().removeprefix("node: "))
            if m:
                job["readings"] = [*job["readings"], {k: m.get(k) for k in
                                   ("seq", "air_temp_c", "relative_humidity_pct", "soil_raw")}][-240:]
            return ""
        if hit := re.search(r"(PASS|CHECK) (H\d+)[^{]*(\{.*)", ln):
            try:
                issues = json.loads(hit[3]).get("issues", [])
            except json.JSONDecodeError:  # long results are cut in the console; the full one is in report.jsonl
                issues = ["See the saved report for details."]
            job["results"] = [*job["results"], {"test": TESTS.get(hit[2], hit[2]), "pass": hit[1] == "PASS",
                                                "issues": issues}]
        elif "Waiting for 3 steady" in ln:
            job["step"] = "Waiting for 3 steady readings. This takes 3 minutes or a little longer."
        return ln

    def answer(self) -> None:
        job, p = self.job, self.job_proc
        if not job or job["state"] != "running" or not job["prompt"] or not p:
            raise UserError("The test is not waiting for you right now.")
        job["prompt"], job["step"] = "", "Checking. This can take up to 3 minutes."
        p.stdin.write(b"\n")
        p.stdin.flush()

    def cancel_test(self) -> None:
        if self.job and self.job["state"] == "running":
            self.job["state"], self.job["error"] = "cancelled", ""
            if self.job_proc and self.job_proc.poll() is None:
                self.job_proc.kill()

    # settings, photos, observations
    def save_settings(self, new: dict) -> str:
        with self.lock:
            self.require_free()
            old = read_config()
            cfg = apply_settings(old, new)
            save_config(cfg, self.live_dir.parent / "config_backups")
            if cfg["live"].get("co2_installed", False) != old["live"].get("co2_installed", False):
                if restart_learning(self.live_dir):
                    return "Saved. The sensors changed, so the 7-day learning starts again next time."
        return "Saved. Used from the next start."

    def relearn(self) -> str:
        with self.lock:
            self.require_free()
            moved = restart_learning(self.live_dir)
        return "Learning starts again next time you start monitoring." if moved else "There is nothing learnt yet."

    def add_photo(self, zone: str, name: str, data: bytes) -> None:
        if self.status() != "on":
            raise UserError("Start monitoring or a practice run first. The photo is checked by the running system.")
        ext = Path(name).suffix.lower()
        if zone not in read_config()["live"]["soil_calibration"] or ext not in PHOTO_TYPES:
            raise UserError("Choose a JPG or PNG photo.")
        if not data.startswith((b"\xff\xd8", b"\x89PNG")):
            raise UserError("This file is not a JPG or PNG photo.")
        box = self.session / "inbox" / zone
        box.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:40] or "photo"
        final = box / f"{datetime.now():%Y%m%d_%H%M%S}_{stem}{ext}"
        part = final.with_suffix(".part")  # the live system ignores this name until the photo is complete
        part.write_bytes(data)
        part.rename(final)

    def observe(self, session: Path, zone: str, code: str, note: str) -> str:
        if zone not in read_config()["live"]["soil_calibration"] or code not in OBSERVATIONS:
            raise UserError("Choose a zone and what you see.")
        r = subprocess.run([sys.executable, str(BASE / "neurocrop_live.py"), "--out", str(session),
                            "--observe", zone, code, f"--note={str(note)[:300]}"], cwd=BASE, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            raise UserError("Could not save it: " + r.stderr.strip()[-200:])
        return "Saved."

    # phone page
    def toggle_phone(self) -> None:
        if self.phone:
            self.phone.shutdown()
            self.phone.server_close()
            self.phone = None
            return
        try:
            self.phone = Server(("0.0.0.0", PHONE_PORT), phone_handler(self))
        except OSError:
            raise UserError(f"Port {PHONE_PORT} is used by another program.") from None
        threading.Thread(target=self.phone.serve_forever, daemon=True).start()

    # everything the page shows
    def state(self, wanted: str = "") -> dict:
        cfg, status, all_sessions = read_config(), self.status(), self.sessions()
        newest = self.newest()[0]
        current = self.session if status in ("on", "stopping") else newest or self.live_dir
        shown = all_sessions.get(wanted, current)
        live = shown == current and status in ("on", "outside", "stopping")
        msgs = tail_jsonl(shown / "alerts_log.jsonl", 200_000)[-60:][::-1]
        photos = tail_jsonl(shown / "photo_log.jsonl", 200_000)[-12:][::-1]
        return {"now": datetime.now().isoformat(timespec="seconds"), "status": status, "error": self.error,
                "started": self.started if status == "on" else None, "nodes": self.nodes,
                "session": {"id": shown.relative_to(self.live_dir.parent.parent).as_posix(), "label": self.label(shown),
                            "real": shown == self.live_dir, "current": shown == current},
                "sessions": [{"id": k, "label": self.label(d)} for k, d in all_sessions.items()],
                "zones": zones_view(shown, cfg, datetime.now(), live),
                "messages": [{k: m.get(k) for k in ("kind", "zone_id", "urgency", "time", "text")} for m in msgs],
                "photos": [{"time": p.get("time"), "zone": p.get("zone_id"), "text": p.get("text"),
                            "kind": p.get("kind"), "confidence": p.get("confidence"), "photo": p.get("photo")}
                           for p in photos],
                "observations": tail_jsonl(shown / "observations.jsonl", 60_000)[-12:][::-1],
                "job": self.job, "tests": test_results(self.tests_root), "test_names": TESTS,
                "phone": phone_urls() if self.phone else None, "settings": settings_view(cfg)}

    def close(self) -> None:
        self.cancel_test()
        if self.phase == "on":
            self.phase = "stopping"
            self._stop()


def clean_prompt(text: str) -> str:
    """'[ZONE_1] Push the probe into DRY soil up to the line, then press Enter...' -> what to do."""
    text = re.sub(r"^\[\w+\]\s*", "", text.split("\n")[-1])
    return re.sub(r",?\s*then press Enter.*$", ".", text)


def phone_urls() -> list[str]:
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        ips = []
    ips = [i for i in ips if i.startswith(("192.168.", "10.", "172."))]
    ips.sort(key=lambda i: (i != "192.168.137.1", not i.startswith("192.168."), i))  # Windows hotspot first
    return [f"http://{i}:{PHONE_PORT}" for i in ips]


# ---------------- web servers ----------------
class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows "reuse" would let two apps share one port


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:
        pass

    def reply(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code: int = 200) -> None:
        self.reply(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")


def phone_handler(app: App):
    class Phone(Handler):
        def do_GET(self) -> None:
            if urlparse(self.path).path not in ("/", "/alerts.html"):
                return self.reply(404, b"Not found", "text/plain")
            d = app.session if app.phase == "on" else app.newest()[0]
            page = d / "alerts.html" if d else None
            if page and page.exists():
                return self.reply(200, page.read_bytes(), "text/html; charset=utf-8")
            self.reply(200, b"<meta http-equiv='refresh' content='30'><h2>NeuroCrop</h2><p>No messages yet.</p>",
                       "text/html; charset=utf-8")
    return Phone


def app_handler(app: App, port: int):
    class Main(Handler):
        def allowed(self) -> bool:  # other web pages must not be able to read or control the app
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self) -> None:
            if not self.allowed():
                return self.reply(403, b"Forbidden", "text/plain")
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                return self.reply(200, (BASE / "app/index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/icon.png":
                return self.reply(200, (BASE / "app/icon.png").read_bytes(), "image/png")
            if url.path == "/api/state":
                return self.json(app.state(q.get("session", "")))
            if url.path == "/photo":
                d = app.sessions().get(q.get("session", ""))
                name, zone = Path(q.get("name", "")).name, q.get("zone", "")
                if d and zone in read_config()["live"]["soil_calibration"] and Path(name).suffix.lower() in PHOTO_TYPES:
                    p = d / "photos_done" / zone / name
                    if p.is_file():
                        return self.reply(200, p.read_bytes(), "image/png" if p.suffix.lower() == ".png" else "image/jpeg")
            self.reply(404, b"Not found", "text/plain")

        def do_POST(self) -> None:
            # a page from another site cannot add this header without permission, which is never given
            if not self.allowed() or self.headers.get("X-NeuroCrop") != "1":
                return self.reply(403, b"Forbidden", "text/plain")
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 <= n <= MAX_PHOTO:
                    self.close_connection = True
                    raise UserError("The photo is too large (20 MB at most).")
                raw = self.rfile.read(n)
                if url.path == "/api/photo":
                    app.add_photo(q.get("zone", ""), q.get("name", ""), raw)
                    return self.json({"ok": True, "message": "Photo sent. The answer appears below in under a minute."})
                b = json.loads(raw or b"{}")
                if not isinstance(b, dict):
                    raise UserError("Unexpected request.")
                message = self.act(url.path, b)
                self.json({"ok": True, "message": message or ""})
            except UserError as e:
                self.json({"ok": False, "message": str(e)}, 400)
            except json.JSONDecodeError:
                self.json({"ok": False, "message": "Unexpected request."}, 400)

        def act(self, path: str, b: dict) -> str | None:
            if path == "/api/start":
                return app.start(b.get("kind"))
            if path == "/api/stop":
                return app.stop()
            if path == "/api/test":
                return app.start_test(b.get("test"), b.get("zone"), b.get("minutes", 30))
            if path == "/api/test/continue":
                return app.answer()
            if path == "/api/test/cancel":
                return app.cancel_test()
            if path == "/api/settings":
                return app.save_settings(b)
            if path == "/api/relearn":
                return app.relearn()
            if path == "/api/phone":
                return app.toggle_phone()
            if path in ("/api/observe", "/api/folder"):
                d = app.sessions().get(b.get("session"))
                if not d:
                    raise UserError("Start monitoring or a practice run first.")
                if path == "/api/observe":
                    return app.observe(d, b.get("zone"), b.get("code"), b.get("note") or "")
                os.startfile(d)
                return "Opened the folder."
            if path == "/api/quit":
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return "NeuroCrop is closing."
            raise UserError("Unknown request.")
    return Main


def open_window(url: str) -> None:
    for root in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        edge = Path(root or "") / "Microsoft/Edge/Application/msedge.exe"
        if root and edge.exists():
            subprocess.Popen([str(edge), f"--app={url}", "--window-size=1280,860"])
            return
    webbrowser.open(url)


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroCrop app")
    ap.add_argument("--port", type=int, default=APP_PORT)
    ap.add_argument("--no-window", action="store_true", help="start the server only")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/"
    app = App()
    try:
        server = Server(("127.0.0.1", a.port), app_handler(app, a.port))
    except OSError:  # already open: show that one
        urllib.request.urlopen(url + "api/state", timeout=10).close()
        open_window(url)
        return
    print(f"NeuroCrop is running at {url}\nKeep this window open. Closing it stops monitoring.")
    if not a.no_window:
        open_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    print("Closing...")
    app.close()


if __name__ == "__main__":
    main()
