"""Turn a live run's logs into (1) a paired image+sensor dataset for Obj-3
fusion training and (2) an Obj-4 symptom-lead report.

Inputs (all written by neurocrop_live.py in --live):
  photo_log.jsonl     photo + the zone's last 2 h of measured readings + model output
  observations.jsonl  what a PERSON saw (--observe): the only source of labels
  alerts_log.jsonl    early / event alerts with times

(1) paired_dataset.jsonl: one row per photo. label = the observation that names
    the photo (--photo), else none. Photos without a human label stay unlabelled:
    model predictions are NEVER used as labels.
(2) symptom_leads.json: for each first symptom observation in a zone (wilting,
    yellowing, spots, pests, curling, disease_confirmed after >=24 h without
    one), the earliest early/event alert in the preceding --lookback-h hours
    -> lead time. No alert in the window = missed (lead 0).

Run: python scripts/build_paired_dataset.py --live data/live
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

SYMPTOMS = {"wilting", "yellowing", "spots", "pests", "curling", "disease_confirmed"}


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def paired_rows(photos: list[dict], obs: list[dict]) -> list[dict]:
    by_photo = {o["photo"]: o for o in obs if o.get("photo")}
    rows = []
    for p in photos:
        o = by_photo.get(p["photo"])
        rows.append({"zone_id": p["zone_id"], "time": p["time"], "photo_path": p.get("photo_path", p["photo"]),
                     "sensor_window": p.get("sensor_window", []), "n_readings": len(p.get("sensor_window", [])),
                     "model_label": p["label"], "model_confidence": p["confidence"],
                     "label": (o.get("label") or o["code"]) if o else None,
                     "label_source": "human" if o else None, "data_origin": p.get("data_origin", "")})
    return rows


def symptom_leads(obs: list[dict], alerts: list[dict], lookback_h: float = 72.0) -> list[dict]:
    out, last_symptom = [], {}
    for o in sorted(obs, key=lambda r: r["time"]):
        if o["code"] not in SYMPTOMS:
            continue
        t, z = datetime.fromisoformat(o["time"]), o["zone_id"]
        prev = last_symptom.get(z)
        last_symptom[z] = t
        if prev and t - prev < timedelta(hours=24):
            continue  # same episode
        times = [datetime.fromisoformat(a.get("timestamp") or a["time"]) for a in alerts
                 if a.get("zone_id") == z and a.get("kind") in ("early", "event")]
        cands = [w for w in times if t - timedelta(hours=lookback_h) <= w <= t]
        first = min(cands) if cands else None
        out.append({"zone_id": z, "symptom_time": o["time"], "symptom": o["code"],
                    "first_alert": first.isoformat() if first else None,
                    "lead_h": round((t - first).total_seconds() / 3600, 2) if first else 0.0,
                    "warned": first is not None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired dataset + symptom lead report from live logs.")
    ap.add_argument("--live", type=Path, default=Path("data/live"))
    ap.add_argument("--lookback-h", type=float, default=72.0)
    a = ap.parse_args()
    photos = _jsonl(a.live / "photo_log.jsonl")
    obs = _jsonl(a.live / "observations.jsonl")
    alerts = _jsonl(a.live / "alerts_log.jsonl")
    rows = paired_rows(photos, obs)
    (a.live / "paired_dataset.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    leads = symptom_leads(obs, alerts, a.lookback_h)
    (a.live / "symptom_leads.json").write_text(json.dumps(leads, indent=1), encoding="utf-8")
    labelled = sum(r["label"] is not None for r in rows)
    print(f"photos={len(rows)} labelled_by_human={labelled} with_full_sensor_window="
          f"{sum(r['n_readings'] == 8 for r in rows)} | symptom episodes={len(leads)} "
          f"warned={sum(l['warned'] for l in leads)} -> {a.live}")


if __name__ == "__main__":
    main()
