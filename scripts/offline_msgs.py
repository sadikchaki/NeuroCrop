"""Obj-6 offline delivery: store-and-forward farmer advisories for low-network areas.

Flow: pipeline/live runner -> enqueue() a localized message to outbox.jsonl
(survives restarts, duplicates by id skipped) -> pack() gives a <=160-char
ASCII SMS-style payload -> flush() moves messages to the sent log when a
link exists, else bumps retries and keeps them. The radio is not built
(decision: no GSM/LoRa hardware in the prototype); the farmer reads alerts
offline on the laptop page served over the local hotspot (neurocrop_live.py).
Stdlib only.
"""
from __future__ import annotations

import json
from pathlib import Path

CODES = {
    "air_temp_c": "AT", "relative_humidity_pct": "RH",
    "soil_moisture_vwc_pct": "SM", "co2_ppm": "CO2",
}


def _read(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def enqueue(outbox: str | Path, msg: dict) -> dict | None:
    """Queue one localized message {id, zone_id, timestamp, kind, codes, lang, text}.

    Returns the queued record, or None if that id is already waiting.
    """
    if any(m["id"] == msg["id"] for m in _read(outbox)):
        return None
    record = {**msg, "status": "queued", "retries": 0}
    with open(outbox, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def pack(msg: dict) -> str:
    """Compact <=160-char ASCII wire payload: id, zone, time, sensor codes, language."""
    codes = ",".join(CODES.get(c, c[:3].upper()) for c in msg.get("codes", []))
    return f"NC {msg['id']} {msg['zone_id']} {msg.get('timestamp', '')} {msg.get('kind', '')} {codes} {msg.get('lang', 'en')}"[:160]


def flush(outbox: str | Path, sent: str | Path, online: bool) -> dict:
    """If online: move all queued to sent log. Else: bump retries, keep all."""
    msgs = _read(outbox)
    if online:
        with open(sent, "a", encoding="utf-8") as f:
            for m in msgs:
                m["status"] = "sent"
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        Path(outbox).write_text("", encoding="utf-8")
        return {"sent": len(msgs), "queued": 0}
    for m in msgs:
        m["retries"] += 1
    Path(outbox).write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in msgs),
                            encoding="utf-8")
    return {"sent": 0, "queued": len(msgs)}
