"""Offline message system tests (Obj-6): store-and-forward localized alerts
for low-network areas, deduplicated by id, packed to <=160 ASCII chars.

Transport is simulated (queue logic real, no radio): documented in docs.
Run: python -m pytest tests/test_offline_msgs_6_1.py -v
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.offline_msgs import enqueue, flush, pack

MSG = {"id": "E7", "zone_id": "ZONE_2", "timestamp": "2026-09-06T06:30:00",
       "kind": "event", "codes": ["air_temp_c", "soil_moisture_vwc_pct"],
       "lang": "hi", "text": "ज़ोन ZONE_2 में बदलाव"}


def _lines(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_enqueue_creates_queued_entry(tmp_path):
    outbox = tmp_path / "outbox.jsonl"
    m = enqueue(outbox, MSG)
    assert m["status"] == "queued" and m["retries"] == 0 and m["lang"] == "hi"
    assert _lines(outbox)[0]["text"] == MSG["text"], "localized text must survive round-trip"


def test_duplicate_id_is_skipped(tmp_path):
    outbox = tmp_path / "outbox.jsonl"
    assert enqueue(outbox, MSG) is not None
    assert enqueue(outbox, MSG) is None
    assert enqueue(outbox, {**MSG, "id": "E8"}) is not None
    assert [m["id"] for m in _lines(outbox)] == ["E7", "E8"]


def test_pack_compact_ascii_160():
    p = pack({**MSG, "status": "queued", "retries": 0})
    assert len(p) <= 160 and p.isascii(), p
    assert "ZONE_2" in p and "AT,SM" in p and p.startswith("NC E7 ")


def test_flush_offline_retries_online_sends(tmp_path):
    outbox, sent = tmp_path / "o.jsonl", tmp_path / "s.jsonl"
    enqueue(outbox, MSG)
    enqueue(outbox, {**MSG, "id": "E8", "lang": "te"})
    assert flush(outbox, sent, online=False) == {"sent": 0, "queued": 2}
    assert all(m["retries"] == 1 for m in _lines(outbox))
    assert flush(outbox, sent, online=True) == {"sent": 2, "queued": 0}
    assert len(_lines(sent)) == 2 and _lines(outbox) == []


def test_real_event_archive_entry_packs():
    arch = Path("runs/run_output/event_archive.json")
    assert arch.exists()
    recs = json.loads(arch.read_text(encoding="utf-8"))
    rec = recs[0] if isinstance(recs, list) else recs
    p = pack({"id": f"E{rec.get('event_id', 1)}", "zone_id": rec["zone_id"],
              "timestamp": rec.get("event_timestamp", ""), "kind": "event",
              "codes": ["co2_ppm"], "lang": "te"})
    assert len(p) <= 160 and p.isascii()
