"""NeuroCrop live system: ESP32 nodes + phone photos -> SNNs -> offline alerts.

Per zone, the ESP32 prints one JSON line a minute on USB serial
(firmware/neurocrop_node). This program:
  1. timestamps each line with the laptop clock, logs it raw
     (data/live/raw_readings.jsonl), converts soil_raw with the zone's
     calibration and flags faults (DHT/CO2 errors, disconnected soil probe,
     sequence gaps = lost lines or node restart);
  2. averages each zone into --bucket-min rows (15 = the models' timescale)
     appended to data/live/readings.csv (same schema as the simulation CSVs);
  3. runs every row through the shared Pipeline (validation, event detector,
     event context, alert queue) and the spiking sensor SNN for early stress
     warning. Default model: input = change vs the same time yesterday; each zone's
     first 7 days are its site baseline (no early warnings yet; needs healthy plants);
     then an alert when P(stress) >= p_min for k consecutive windows, at most one per
     6 h per zone, with the sensors that moved as the reason. A missing row means no
     decision for that window (nothing is filled in);
     Next to it, a plain soil-dryness rule (scripts/soil_rule.py) warns of slow
     drying the SNN misses, and flags a sudden drop as a probe problem;
  4. classifies photos dropped into data/live/inbox/<ZONE>/ with the converted
     spiking ResNet-18 (scripts/predict_image.py), fused with that zone's humidity
     and stress state;
  5. writes every farmer alert (localized) to the store-and-forward outbox and
     to data/live/alerts.html, which a phone on the laptop's hotspot can open
     without internet: python -m http.server 8000 -d data/live
A node silent for offline_after_s, or a USB cable pulled, raises an operator
message; the serial port is retried every 5 s. Restarting resumes from
readings.csv without re-raising old alerts. Decision support only.

Run (hardware):  python neurocrop_live.py --port COM5 --port COM6
Run (no hardware, labelled data_origin=replay): python neurocrop_live.py --replay tests/data/replay_two_zones.jsonl --out <dir>
Record what you see:  python neurocrop_live.py --observe ZONE_2 wilting --note "lower leaves droop"
Paired dataset + symptom lead report: python scripts/build_paired_dataset.py --live data/live
"""
from __future__ import annotations

import _thread
import argparse
import csv
import html
import json
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from neurocrop import Pipeline, load_config, load_rows, make_observation, sensor_keys
from scripts.offline_msgs import enqueue
from scripts.soil_rule import SoilDryRule
from scripts.spike_encode import fit_site_thresholds, sod_encode
from scripts.train_sensor_snn import load_sensor_model

BASE = Path(__file__).resolve().parent
WINDOW = 8
# same-time-yesterday send-on-delta SNN with 7-day site baseline (scripts/ew_adapt.py, runs/run_ew_adapt/);
# previous: runs/run_sensor_snn_sod (simulator-only; ~33 alerts/week on real greenhouse data), runs/run_sensor_snn_delta
SENSOR_RUN = "runs/run_sensor_snn_resid"
PHOTO_TYPES = {".jpg", ".jpeg", ".png"}
ERR_CODE = {"co2_ppm": "co2"}  # firmware error code of a sensor that may be not installed yet


class SerialSource:
    """One USB serial port; reconnects after unplugging without crashing."""

    def __init__(self, port: str):
        self.port, self.conn, self.next_try, self.reported = port, None, 0.0, False

    def readline(self) -> str | None:
        import serial
        if self.conn is None:
            if time.time() < self.next_try:
                return None
            try:
                # COM5 opens as a normal serial port; socket://host:port = emulated node (scripts/fake_esp32.py)
                self.conn = serial.serial_for_url(self.port, 115200, timeout=0.2)
                print(f"[{self.port}] connected")
                self.reported = False
            except serial.SerialException as e:
                self.next_try = time.time() + 5
                if not self.reported:
                    print(f"[{self.port}] not available ({e}); retrying every 5 s")
                    self.reported = True
                return None
        try:
            line = self.conn.readline()
        except serial.SerialException as e:
            print(f"[{self.port}] disconnected ({e}); retrying every 5 s")
            self.conn.close()
            self.conn, self.next_try, self.reported = None, time.time() + 5, True
            return None
        return line.decode("utf-8", errors="replace").strip() or None


class Live:
    def __init__(self, config: dict, out: Path, language: str, bucket_min: int, origin: str,
                 sensor_run: str = SENSOR_RUN):
        self.cfg, self.lc = config, config["live"]
        self.keys = sensor_keys(config)
        self.absent = set(config.get("not_installed", []))  # e.g. --no-co2: column left empty, not a fault
        self.out, self.language, self.bucket_min, self.origin = out, language, bucket_min, origin
        self.zones = list(self.lc["soil_calibration"])
        self.pipeline = Pipeline(config, out, fresh=False)
        self.readings_csv = out / "readings.csv"
        self.raw_log = out / "raw_readings.jsonl"
        self.alert_log = out / "alerts_log.jsonl"
        self.alerts = self._read_alerts()
        self.buckets: dict[str, dict] = {}
        self.last_seen: dict[str, datetime] = {}
        self.last_seq: dict[str, int] = {}
        self.offline: set[str] = set()
        self.faulty: dict[str, str] = {}
        self.fire_streak: dict[str, int] = {}
        self.warned: set[str] = set()
        self.snn, self.encode = load_sensor_model(BASE / sensor_run)
        # alert rule tuned on held-out data (scripts/ew_calibrate.py or scripts/ew_adapt.py)
        rule_file = BASE / sensor_run / "alert_rule.json"
        rule = json.loads(rule_file.read_text(encoding="utf-8")) if rule_file.exists() else {}
        self.p_min, self.k_alert = rule.get("p_min", 0.5), rule.get("consecutive_windows", 2)
        meta = json.loads((BASE / sensor_run / "metrics_sensor_snn.json").read_text(encoding="utf-8"))
        # "sod_resid" model (scripts/ew_adapt.py): input = change vs the same time yesterday,
        # spike thresholds + alert strictness learnt from each zone's own first days (site baseline)
        self.resid = meta.get("encoding") == "sod_resid"
        if self.resid:
            if bucket_min != 15:
                raise SystemExit("the same-time-yesterday sensor model needs --bucket-min 15")
            self.rule = rule
            self.target = np.array(meta["target_spike_rate"])
            self.baseline = timedelta(days=meta.get("baseline_days", 7))
            self.cooldown = timedelta(minutes=bucket_min * rule.get("cooldown_windows", 24))
            self.site_file = out / "site_baseline.json"
            self.site = json.loads(self.site_file.read_text(encoding="utf-8")) if self.site_file.exists() else {}
            self.history: dict[str, dict[datetime, np.ndarray]] = {}
            self.last_alert: dict[str, datetime] = {}
        # threshold rule next to the SNN for slow soil drying (scripts/soil_rule.py); state survives restarts
        sd, self.soil_file = self.lc.get("soil_dry_rule"), out / "soil_rule_state.json"
        self.soil_rule = SoilDryRule(
            sd["share"], sd["k"], bucket_min, quantile=sd["quantile"], lag_days=sd["lag_days"],
            window_days=sd["window_days"], min_days=sd["min_days"], jump_share=sd["jump_share"],
            state=json.loads(self.soil_file.read_text(encoding="utf-8")) if self.soil_file.exists() else None) if sd else None
        self.image_net = None
        self._restore()

    def _read_alerts(self) -> list[dict]:
        if not self.alert_log.exists():
            return []
        return [json.loads(l) for l in self.alert_log.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _restore(self) -> None:
        if not self.readings_csv.exists():
            return
        rows = load_rows(self.readings_csv)
        for row in rows[-len(self.zones) * self.cfg["buffer_size"]:]:
            self.pipeline.prime(make_observation(row, self.cfg))
        if self.resid:  # measured rows only; enough for "yesterday" and an unfinished baseline
            for row in rows:
                o = make_observation(row, self.cfg)
                if o["valid"]:
                    self.history.setdefault(o["zone_id"], {})[o["timestamp"]] = o["sensor_vector"]
        print(f"resumed: primed buffers from the last rows of {self.readings_csv}")

    # ---------- output ----------
    def _publish(self, rec: dict) -> None:
        self.alerts.append(rec)
        with self.alert_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        why = f" (why: {', '.join(f'{k} {v}' for k, v in rec['reason'].items())})" if rec.get("reason") else ""
        print(f"ALERT [{rec['urgency']}] {rec['text']}{why}" if rec["kind"] != "system" else f"SYSTEM {rec['text']}")
        items = "".join(
            f"<li class='{html.escape(a['urgency'].replace(' ', '-'))}'><b>{html.escape(a['time'][:16])}</b> "
            f"{html.escape(a['text'])}</li>" for a in reversed(self.alerts[-30:]))
        (self.out / "alerts.html").write_text(
            "<!DOCTYPE html><html><head><meta charset='utf-8'><meta http-equiv='refresh' content='30'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'><title>NeuroCrop</title>"
            "<style>body{font-family:sans-serif;margin:1em;font-size:1.1em}li{list-style:none;margin:.6em 0;"
            "padding:.5em;border-left:6px solid #888}.act-soon{border-color:#c0392b}.review-soon{border-color:#e67e22}"
            ".monitor{border-color:#27ae60}.system{border-color:#7f8c8d;color:#555}</style></head><body>"
            f"<h2>NeuroCrop</h2><ul>{items}</ul></body></html>", encoding="utf-8")

    def farmer_alert(self, kind: str, zone: str, when: datetime, text: str, urgency: str,
                     codes: list[str] | None = None, ref: str = "", reason: dict | None = None) -> None:
        rec = {"id": f"{kind}-{zone}-{when.isoformat(timespec='minutes')}{'-' + ref if ref else ''}", "zone_id": zone,
               "timestamp": when.isoformat(timespec="seconds"), "kind": kind, "codes": codes or [],
               "lang": self.language, "text": text}
        enqueue(self.pipeline.outbox, rec)
        self._publish({**rec, "urgency": urgency, "time": rec["timestamp"], **({"reason": reason} if reason else {})})

    def system(self, when: datetime, text: str) -> None:
        self._publish({"kind": "system", "urgency": "system", "time": when.isoformat(timespec="seconds"),
                       "text": text})

    # ---------- sensor path ----------
    def handle_line(self, line: str, now: datetime) -> None:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            print(f"ignored non-JSON serial line: {line[:60]!r}")  # boot messages, noise
            return
        zone = msg.get("zone")
        if zone not in self.zones:
            print(f"ignored line from unknown zone {zone!r}; add it to live.soil_calibration")
            return
        when = datetime.fromisoformat(msg["timestamp"]) if "timestamp" in msg else now
        with self.raw_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**msg, "received": when.isoformat(timespec="seconds")}) + "\n")
        seq, last = msg.get("seq"), self.last_seq.get(zone)
        if last is not None and seq is not None and seq != last + 1:
            self.system(when, f"{zone}: node restarted" if seq <= last else f"{zone}: {seq - last - 1} reading(s) lost")
        self.last_seq[zone] = seq
        self.last_seen[zone] = when
        if zone in self.offline:
            self.offline.discard(zone)
            self.system(when, f"{zone}: node back online")

        errors = list(msg.get("err", []))
        cal, (lo, hi) = self.lc["soil_calibration"][zone], self.lc["soil_raw_valid"]
        raw = msg.get("soil_raw")
        vwc = None
        if raw is None or not lo <= raw <= hi:
            errors.append("soil_disconnected")
        else:
            vwc = cal["dry_vwc"] + (raw - cal["dry_raw"]) * (cal["wet_vwc"] - cal["dry_vwc"]) / (cal["wet_raw"] - cal["dry_raw"])
        values = {"air_temp_c": msg.get("air_temp_c"), "relative_humidity_pct": msg.get("relative_humidity_pct"),
                  "soil_moisture_vwc_pct": vwc, "co2_ppm": msg.get("co2_ppm")}

        start = when.replace(second=0, microsecond=0)
        start -= timedelta(minutes=start.minute % self.bucket_min)
        if zone in self.buckets and self.buckets[zone]["start"] != start:
            self.flush(zone)
        b = self.buckets.setdefault(zone, {"start": start, "samples": [], "errors": set()})
        b["samples"].append(values)
        b["errors"] |= set(errors)

    def flush(self, zone: str) -> None:
        b = self.buckets.pop(zone)
        row = {"timestamp": b["start"].isoformat(timespec="seconds"), "field_id": self.lc["field_id"],
               "zone_id": zone, "crop_type": self.lc["crop_type"], "growth_stage": self.lc["growth_stage"],
               "language": self.language}
        missing = []
        for k in self.keys:
            vals = [s[k] for s in b["samples"] if s[k] is not None]
            row[k] = round(sum(vals) / len(vals), 2) if vals else ""
            if not vals and k not in self.absent:
                missing.append(k)
        errors = sorted(b["errors"] - {ERR_CODE[k] for k in self.absent if k in ERR_CODE})
        # A sensor with no valid sample in the bucket is left empty (never
        # invented); the row is then invalid and stays out of model context.
        row["sensor_status"] = "ok" if not missing else "fault:" + "|".join(errors or missing)
        row.update(calibration_date=self.lc["calibration_date"], data_origin=self.origin,
                   scenario="", expected_transition_state="")
        new = not self.readings_csv.exists()
        with self.readings_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

        if row["sensor_status"] != self.faulty.get(zone, "ok"):
            self.system(b["start"], f"{zone}: sensors OK" if row["sensor_status"] == "ok"
                        else f"{zone}: sensor problem ({row['sensor_status']}) — check wiring")
            self.faulty[zone] = row["sensor_status"]

        if self.soil_rule:
            v = row["soil_moisture_vwc_pct"]
            event = self.soil_rule.update(zone, b["start"], None if v == "" else float(v))
            self.soil_file.write_text(json.dumps(self.soil_rule.state), encoding="utf-8")
            if event == "learnt":
                self.system(b["start"], f"{zone}: normal soil moisture learnt; soil-dryness alerts on")
            elif event in ("alert", "probe"):  # probe: sudden drop, so check the sensor, not the watering
                kind = "soil_dry" if event == "alert" else "soil_probe"
                text = self.cfg["advisory_templates"][self.language][kind].format(zone_id=zone)
                self.farmer_alert(kind, zone, b["start"], text, "review soon", codes=["soil_moisture_vwc_pct"])

        obs = make_observation(row, self.cfg)
        for adv in self.pipeline.process(obs):  # already queued by the pipeline
            self._publish({"id": f"E{adv['event_id']}", "kind": "event", "zone_id": zone, "lang": adv["language"],
                           "urgency": adv["urgency"], "time": b["start"].isoformat(timespec="seconds"),
                           "text": adv["message"]})
        if obs["valid"] and self.resid:
            self.history.setdefault(zone, {})[b["start"]] = obs["sensor_vector"]
            self.early_warning_resid(zone, b["start"])
        elif obs["valid"]:
            self.early_warning(zone, b["start"])
        self.pipeline.save()

    def early_warning(self, zone: str, when: datetime) -> None:
        buf = list(self.pipeline.buffers.get(zone, []))[-WINDOW:]
        if len(buf) < WINDOW:
            return
        x = torch.from_numpy(self.encode(np.stack([o["sensor_vector"] for o in buf])))[None]
        with torch.no_grad():
            fired = int(torch.softmax(self.snn(x)[0], 1)[0, 1].item() >= self.p_min)
        self.fire_streak[zone] = self.fire_streak.get(zone, 0) + 1 if fired else 0
        if self.fire_streak[zone] >= self.k_alert and zone not in self.warned:
            self.warned.add(zone)
            text = self.cfg["advisory_templates"][self.language]["early_warning"].format(zone_id=zone)
            self.farmer_alert("early", zone, when, text, "review soon")
        if self.fire_streak[zone] == 0:
            self.warned.discard(zone)

    # ---------- same-time-yesterday early warning with site baseline ----------
    def _resid_window(self, zone: str, end: datetime) -> np.ndarray | None:
        """[WINDOW, 4] change vs 24 h earlier for the rows ending at `end`; None if any of the
        16 measured rows is missing (nothing is filled in)."""
        h, step, day = self.history.get(zone, {}), timedelta(minutes=self.bucket_min), timedelta(days=1)
        ts = [end - i * step for i in range(WINDOW - 1, -1, -1)]
        if not all(t in h and t - day in h for t in ts):
            return None
        return np.stack([h[t] - h[t - day] for t in ts])

    def _p_stress(self, x: np.ndarray, th) -> float:
        with torch.no_grad():
            return float(torch.softmax(self.snn(torch.from_numpy(sod_encode(x, np.asarray(th))))[0], 1)[0, 1])

    def _learn_site(self, zone: str, start: datetime, now: datetime) -> bool:
        """Site baseline: spike thresholds from this zone's normal changes, then the global alert
        rule made stricter (never looser) until it alerts <= 1x/week on these days. Assumes the
        baseline days were healthy; needs >= 3 days of complete windows, else keeps learning."""
        h, step = self.history.get(zone, {}), timedelta(minutes=self.bucket_min)
        grid, wins = [], []
        t = start + timedelta(days=1)
        while t <= now:
            x = self._resid_window(zone, t)
            grid.append(x is not None)
            if x is not None:
                wins.append(x)
            t += step
        if len(wins) < 3 * 96:
            return False
        th = fit_site_thresholds(np.concatenate([w[-1:] for w in wins]), self.target)
        p = np.array([self._p_stress(w[None], th) for w in wins])
        it = iter(p)
        seq = [next(it) if ok else None for ok in grid]  # None = gap: a firing run cannot cross it
        weeks = len(wins) * self.bucket_min / (60 * 24 * 7)
        g = (self.rule.get("p_min", 0.9), self.rule.get("consecutive_windows", 2))
        order = sorted({(pm, k) for pm in self.rule.get("p_grid", [g[0]]) for k in self.rule.get("k_grid", [g[1]])
                        if (pm, k) >= g})
        cd = self.rule.get("cooldown_windows", 24)
        for pm, k in order:
            alerts, streak, warned, last = 0, 0, False, -10 ** 9
            for i, v in enumerate(seq):
                streak = streak + 1 if v is not None and v >= pm else 0
                warned = warned and streak > 0
                if streak >= k and not warned and i - last > cd:
                    alerts, warned, last = alerts + 1, True, i
            if alerts / weeks <= 1.0:
                break
        self.site[zone] = {**self.site[zone], "th": np.round(th, 4).tolist(), "p_min": pm, "k": k,
                           "baseline_windows": len(wins), "baseline_alerts_per_week": round(alerts / weeks, 2),
                           "learnt_at": now.isoformat(timespec="seconds")}
        self.site_file.write_text(json.dumps(self.site, indent=1), encoding="utf-8")
        self.system(now, f"{zone}: site baseline learnt from {len(wins)} windows; early warnings on "
                         f"(P>={pm}, {k} windows)")
        return True

    def early_warning_resid(self, zone: str, when: datetime) -> None:
        st = self.site.get(zone)
        if st is None:
            st = self.site[zone] = {"start": when.isoformat(timespec="seconds")}
            self.site_file.write_text(json.dumps(self.site, indent=1), encoding="utf-8")
            self.system(when, f"{zone}: learning this zone's normal pattern; early warnings start after "
                              f"{(when + self.baseline):%Y-%m-%d %H:%M} (needs the plants healthy meanwhile)")
        if "th" not in st:
            start = datetime.fromisoformat(st["start"])
            if when - start < self.baseline or not self._learn_site(zone, start, when):
                return
            st = self.site[zone]
        h = self.history[zone]
        if len(h) > 4 * 96:  # after the baseline only the last 2 days are needed
            for t in [t for t in h if t < when - timedelta(days=2)]:
                del h[t]
        x = self._resid_window(zone, when)
        if x is None:  # yesterday or a recent row missing: no decision, and no run across the gap
            self.fire_streak[zone] = 0
            self.warned.discard(zone)
            return
        fired = self._p_stress(x[None], st["th"]) >= st["p_min"]
        self.fire_streak[zone] = self.fire_streak.get(zone, 0) + 1 if fired else 0
        last = self.last_alert.get(zone)
        if (self.fire_streak[zone] >= st["k"] and zone not in self.warned
                and (last is None or when - last >= self.cooldown)):
            self.warned.add(zone)
            self.last_alert[zone] = when
            spk = sod_encode(x[None], np.asarray(st["th"]))[0]
            n = len(self.keys)
            net = spk[:, :n].sum(0) - spk[:, n:].sum(0)
            reason = {k: ("up" if v > 0 else "down") for k, v in zip(self.keys, net) if v != 0}
            text = self.cfg["advisory_templates"][self.language]["early_warning"].format(zone_id=zone)
            self.farmer_alert("early", zone, when, text, "review soon", codes=list(reason), reason=reason)
        if self.fire_streak[zone] == 0:
            self.warned.discard(zone)

    def check_offline(self, now: datetime) -> None:
        for zone, seen in self.last_seen.items():
            if zone not in self.offline and (now - seen).total_seconds() > self.lc["offline_after_s"]:
                self.offline.add(zone)
                self.system(now, f"{zone}: no data for {self.lc['offline_after_s']} s — check USB cable / node power")

    # ---------- photo path ----------
    def check_inbox(self, min_age_s: float = 2.0) -> None:
        from scripts.predict_image import assess, classify, load_model
        for zone in self.zones:
            inbox, done = self.out / "inbox" / zone, self.out / "photos_done" / zone
            inbox.mkdir(parents=True, exist_ok=True)
            for p in sorted(inbox.iterdir()):
                # skip files still being copied from the phone
                if p.suffix.lower() not in PHOTO_TYPES or time.time() - p.stat().st_mtime < min_age_s:
                    continue
                done.mkdir(parents=True, exist_ok=True)
                now = datetime.now()
                try:
                    if self.image_net is None:
                        self.image_net = load_model()
                    result = classify(self.image_net, p)
                except OSError as e:
                    self.system(now, f"{zone}: could not read photo {p.name} ({e})")
                    shutil.move(str(p), done / p.name)
                    continue
                buf = self.pipeline.buffers.get(zone)
                rh = float(buf[-1]["sensor_vector"][self.keys.index("relative_humidity_pct")]) if buf else None
                stress = self.pipeline.zone_under_stress(zone) or zone in self.warned
                a = assess(result, zone, self.language, self.cfg, rh, stress)
                # paired record for Obj-3 fusion data: photo + the zone's last
                # 2 h of valid readings (as measured, never filled) + state
                window = [{"timestamp": o["timestamp"].isoformat(timespec="seconds"),
                           **{k: None if np.isnan(v) else float(v) for k, v in zip(self.keys, o["sensor_vector"])}}
                          for o in list(buf or [])[-WINDOW:]]
                with (self.out / "photo_log.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"time": now.isoformat(timespec="seconds"), "photo": p.name,
                                        "photo_path": f"photos_done/{zone}/{p.name}",
                                        "photo_mtime": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                                        "sensor_window": window, "zone_under_stress": bool(stress),
                                        "early_warning_active": zone in self.warned, "data_origin": self.origin,
                                        **result, **a}, ensure_ascii=False) + "\n")
                self.farmer_alert("photo", zone, now, a["text"], a["urgency"], ref=p.stem)
                shutil.move(str(p), done / p.name)

    def close(self) -> None:
        for zone in list(self.buckets):
            self.flush(zone)
        self.pipeline.save()


OBSERVATION_CODES = ["healthy", "wilting", "yellowing", "spots", "pests", "curling", "disease_confirmed", "other"]


def record_observation(out: Path, zone: str, code: str, note: str = "", photo: str = "",
                       label: str = "", when: datetime | None = None) -> dict:
    """What a person SAW on the plants (ground truth for photos + symptom times
    for Obj-4). Appended to observations.jsonl; never generated by the system."""
    if code not in OBSERVATION_CODES:
        raise ValueError(f"code must be one of {OBSERVATION_CODES}")
    rec = {"time": (when or datetime.now()).isoformat(timespec="seconds"), "zone_id": zone, "code": code,
           "note": note, "photo": photo, "label": label, "source": "human"}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "observations.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(description="NeuroCrop live system (ESP32 serial + phone photos).")
    ap.add_argument("--port", action="append", default=[], help="serial port of one node, e.g. COM5 (repeat)")
    ap.add_argument("--replay", type=Path, help="JSONL of node lines with 'timestamp' (no hardware; labelled replay)")
    ap.add_argument("--config", type=Path, default=BASE / "neurocrop_config.json")
    ap.add_argument("--out", type=Path, default=BASE / "data/live")
    ap.add_argument("--lang", help="alert language (en/hi/mr/te/ja); default live.language")
    ap.add_argument("--bucket-min", type=int, default=15, help="minutes averaged into one row (15 = model timescale)")
    ap.add_argument("--sensor-model", default=SENSOR_RUN, help="run folder of the early-warning sensor SNN")
    ap.add_argument("--observe", nargs=2, metavar=("ZONE", "CODE"),
                    help=f"record what you see on the plants, CODE in {OBSERVATION_CODES}; then exit")
    ap.add_argument("--no-co2", action="store_true",
                    help="CO2 sensor not installed yet: its column stays empty (never filled in) and is not a "
                         "fault; the early warning runs on temperature, humidity and soil (runs/run_ew_no_co2/)")
    ap.add_argument("--stop-on-stdin-close", action="store_true",
                    help="stop cleanly when stdin closes (used by neurocrop_app.py, also if the app itself dies)")
    ap.add_argument("--note", default="", help="with --observe: free text")
    ap.add_argument("--photo", default="", help="with --observe: photo file name this observation labels")
    ap.add_argument("--label", default="", help="with --observe: confirmed class (e.g. Tomato___Early_blight)")
    ap.add_argument("--when", help="with --observe: ISO time if not now, e.g. 2027-01-10T08:30")
    a = ap.parse_args()
    if a.observe:
        rec = record_observation(a.out, a.observe[0], a.observe[1], a.note, a.photo, a.label,
                                 datetime.fromisoformat(a.when) if a.when else None)
        print(f"recorded: {rec}")
        return
    if not a.port and not a.replay:
        ap.error("give --port (hardware) or --replay (simulation)")
    config = load_config(a.config)
    if a.no_co2:
        config["not_installed"] = ["co2_ppm"]
    lang = a.lang or config["live"]["language"]
    if lang not in config["advisory_templates"]:
        ap.error(f"unknown language {lang}")
    a.out.mkdir(parents=True, exist_ok=True)
    live = Live(config, a.out, lang, a.bucket_min,
                f"replay:{a.replay.name}" if a.replay
                else "emulated_esp32" if any(p.startswith("socket://") for p in a.port) else "esp32_live",
                a.sensor_model)
    if a.no_co2:
        live.system(datetime.now(), "CO2 sensor not installed (--no-co2): its readings stay empty; early warnings "
                                    "use temperature, humidity and soil moisture")

    if a.replay:
        for line in a.replay.read_text(encoding="utf-8").splitlines():
            if line.strip():
                live.handle_line(line, datetime.now())
        live.close()
        live.check_inbox(min_age_s=0)
        return

    if a.stop_on_stdin_close:
        def wait_for_close() -> None:
            while os.read(0, 64):  # empty = the app closed the pipe
                pass
            _thread.interrupt_main()
        threading.Thread(target=wait_for_close, daemon=True).start()
    sources = [SerialSource(p) for p in a.port]
    print(f"listening on {', '.join(a.port)}; photos -> {a.out / 'inbox'}/<ZONE>/; "
          f"alerts page: python -m http.server 8000 -d {a.out}  (Ctrl+C to stop)")
    try:
        while True:
            for s in sources:
                while (line := s.readline()) is not None:
                    live.handle_line(line, datetime.now())
            live.check_offline(datetime.now())
            live.check_inbox()
            time.sleep(0.5)
    except KeyboardInterrupt:
        live.close()
        print("stopped; partial bucket saved")


if __name__ == "__main__":
    main()
