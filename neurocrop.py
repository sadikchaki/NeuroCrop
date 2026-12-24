"""NeuroCrop sensor pipeline: ingest, validate, detect events, draft advisories.

Decision support only: nothing here controls farm equipment. Readings come
from CSV/JSON files (batch) or from the ESP32 nodes via neurocrop_live.py
(one observation at a time); both paths use the same Pipeline object.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from scripts.offline_msgs import enqueue

SCRIPT_DIRECTORY = Path(__file__).resolve().parent


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_config(path: Path) -> dict[str, Any]:
    config = load_json(path)
    required = {"buffer_size", "post_event_length", "event_detection", "sensors", "advisory_templates"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Configuration is missing: {', '.join(sorted(missing))}")
    n = len(config["sensors"])
    if len(config["event_detection"]["absolute_change_thresholds"]) != n:
        raise ValueError(f"absolute_change_thresholds must have one value per sensor ({n}).")
    return config


def sensor_keys(config: dict[str, Any]) -> list[str]:
    return [s["key"] for s in config["sensors"]]


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load either a CSV table or a JSON list / {"readings": [...]} document."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    if suffix == ".json":
        content = load_json(path)
        rows = content.get("readings", content) if isinstance(content, dict) else content
        if not isinstance(rows, list):
            raise ValueError("JSON input must be a list or contain a 'readings' list.")
        return rows
    raise ValueError("Input must be a .csv or .json file.")


def parse_timestamp(value: Any) -> datetime:
    text = str(value).strip().replace("Z", "+00:00")
    return datetime.fromisoformat(text)


def parse_number(value: Any, key: str, errors: list[str]) -> float:
    if value is None or str(value).strip() == "":
        errors.append(f"Missing {key}")
        return float("nan")
    try:
        number = float(value)
    except (TypeError, ValueError):
        errors.append(f"Invalid number for {key}")
        return float("nan")
    if not np.isfinite(number):
        errors.append(f"Non-finite number for {key}")
    return number


def make_observation(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Map one dataset row into the fixed NumPy vector plus traceable metadata."""
    errors: list[str] = []
    for key in ["field_id", "zone_id", "crop_type", "growth_stage", "language"]:
        if not str(row.get(key, "")).strip():
            errors.append(f"Missing {key}")

    try:
        timestamp = parse_timestamp(row.get("timestamp"))
    except (TypeError, ValueError):
        timestamp = datetime.min
        errors.append("Invalid timestamp; expected ISO-8601, e.g. 2026-09-06T06:00:00")

    vector_values: list[float] = []
    absent = set(config.get("not_installed", []))  # set by the live system, e.g. --no-co2
    for sensor in config["sensors"]:
        key = sensor["key"]
        if key in absent and str(row.get(key) if row.get(key) is not None else "").strip() == "":
            vector_values.append(float("nan"))  # sensor not installed: left empty, never filled in
            continue
        value = parse_number(row.get(key), key, errors)
        if np.isfinite(value) and not sensor["minimum"] <= value <= sensor["maximum"]:
            errors.append(
                f"{key}={value:g} outside physical range "
                f"{sensor['minimum']}-{sensor['maximum']} {sensor['unit']}"
            )
        vector_values.append(value)

    sensor_status = str(row.get("sensor_status", "ok")).strip().lower()
    if sensor_status not in {"ok", ""}:
        errors.append(f"Sensor status is '{sensor_status}'")

    metadata_keys = ["growth_stage", "language", "sensor_status", "calibration_date",
                     "data_origin", "scenario", "expected_transition_state"]
    return {
        "field_id": str(row.get("field_id", "")).strip(),
        "zone_id": str(row.get("zone_id", "")).strip(),
        "crop_type": str(row.get("crop_type", "")).strip(),
        "timestamp": timestamp,
        "sensor_vector": np.array(vector_values, dtype=float),
        "valid": not errors,
        "validation_errors": errors,
        "metadata": {key: row.get(key, "") for key in metadata_keys},
    }


def detect_event(previous: np.ndarray, current: np.ndarray, config: dict[str, Any],
                 crop_type: str | None = None):
    """Development-only percentage-change event detector with absolute guards.

    A sensor counts as significant only if BOTH:
    - percentage change > threshold (or previous == 0 with large absolute jump), AND
    - absolute change > per-sensor absolute guard.
    Per-crop overrides in config event_detection.per_crop fall back to global.
    """
    absolute_change = np.abs(current - previous)
    percentage_change = np.zeros_like(current, dtype=float)
    non_zero_previous = previous != 0
    percentage_change[non_zero_previous] = (
        absolute_change[non_zero_previous] / np.abs(previous[non_zero_previous])
    ) * 100
    detector = config["event_detection"]
    crop = (detector.get("per_crop", {}) or {}).get(crop_type or "", {})
    pct_threshold = crop.get("percentage_change_threshold", detector["percentage_change_threshold"])
    guards = np.array(crop.get("absolute_change_thresholds", detector["absolute_change_thresholds"]),
                      dtype=float)
    abs_exceeds = absolute_change > guards
    # previous == 0: % is undefined; treat as exceeding % iff absolute jump is large
    pct_exceeds = (percentage_change > pct_threshold) | ((previous == 0) & abs_exceeds)
    significant_mask = pct_exceeds & abs_exceeds
    changes = int(np.sum(significant_mask))
    if changes == 0:
        return "NORMAL", percentage_change, significant_mask
    if changes <= detector["watch_max_significant"]:
        return "WATCH", percentage_change, significant_mask
    return "EVENT", percentage_change, significant_mask


def sensor_labels(mask: np.ndarray, config: dict[str, Any], language: str = "en") -> list[str]:
    return [sensor.get("labels", {}).get(language, sensor["label"])
            for sensor, is_significant in zip(config["sensors"], mask) if is_significant]


def pick_language(language: str, config: dict[str, Any]) -> str:
    return language if language in config["advisory_templates"] else "en"


def start_event(event_id, observation, before_event, change, percentage, mask, config):
    return {
        "event_id": event_id,
        "field_id": observation["field_id"],
        "zone_id": observation["zone_id"],
        "crop_type": observation["crop_type"],
        "growth_stage": observation["metadata"]["growth_stage"],
        "language": observation["metadata"]["language"],
        "event_timestamp": observation["timestamp"],
        "change_vector": change.copy(),
        "percentage_change": percentage.copy(),
        "significant_mask": mask.copy(),
        "context": {"before_event": list(before_event), "event": [observation], "after_event": []},
        "remaining_after_observations": config["post_event_length"],
        "complete": False,
    }


def record_active_event(event, observation, transition_state, config, mask=None):
    """Keep repeated EVENT transitions in one event and restart post-event capture.

    On overlap (another EVENT while active), OR the new mask into the stored
    mask so advisory lists all triggering sensors, not just the first ones.
    """
    if transition_state == "EVENT":
        event["context"]["event"].append(observation)
        if mask is not None:
            event["significant_mask"] = event["significant_mask"] | np.asarray(mask, dtype=bool)
        event["remaining_after_observations"] = config["post_event_length"]
        return "continued"
    event["context"]["after_event"].append(observation)
    event["remaining_after_observations"] -= 1
    if event["remaining_after_observations"] <= 0:
        event["complete"] = True
    return "after"


def build_advisory(event: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Build a safe review request, not an unvalidated crop-control instruction."""
    language = pick_language(event["language"], config)
    triggers = ", ".join(sensor_labels(event["significant_mask"], config, language))
    message = config["advisory_templates"][language]["event_review"].format(
        zone_id=event["zone_id"], sensors=triggers)
    return {
        "event_id": event["event_id"],
        "zone_id": event["zone_id"],
        "timestamp": event["event_timestamp"],
        "sensors": [k for k, m in zip(sensor_keys(config), event["significant_mask"]) if m],
        "language": language,
        "urgency": "review soon",
        "confidence": "development only",
        "action": "Inspect the zone and sensor installation before acting.",
        "message": message,
    }


def build_watch_advisory(zone_id, timestamp, sensors, language, config):
    """Monitor-grade advisory for WATCH transitions: log + digest, never actuation."""
    language = pick_language(language, config)
    return {
        "language": language,
        "urgency": "monitor",
        "confidence": "development only",
        "action": "Continue routine monitoring; escalate if repeated.",
        "message": config["advisory_templates"][language]["watch_review"].format(
            zone_id=zone_id, sensors=sensors),
        "zone_id": zone_id,
        "timestamp": timestamp,
    }


def json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, float) and value != value:
        return None  # an empty reading is written as null, not NaN (not valid JSON)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(json_ready(record), ensure_ascii=False) + "\n")


class Pipeline:
    """Per-zone rolling buffers + event lifecycle, fed one observation at a time.

    fresh=False keeps existing logs and continues event numbering, so a
    restarted live session does not overwrite earlier evidence.
    """

    def __init__(self, config: dict[str, Any], output_directory: Path, fresh: bool = True):
        self.config = config
        self.out = output_directory
        self.out.mkdir(parents=True, exist_ok=True)
        self.observation_log = self.out / "processed_observations.jsonl"
        self.notification_log = self.out / "notification_log.jsonl"
        self.watch_log = self.out / "watch_log.jsonl"
        self.outbox = self.out / "outbox.jsonl"
        self.archive_path = self.out / "event_archive.json"
        if fresh:
            for path in (self.observation_log, self.notification_log, self.watch_log, self.outbox):
                path.write_text("", encoding="utf-8")
            self.archive: list[dict[str, Any]] = []
        else:
            self.archive = load_json(self.archive_path) if self.archive_path.exists() else []
        self.next_event_id = max((e["event_id"] for e in self.archive), default=0) + 1
        self.buffers: dict[str, deque] = {}
        self.active: dict[str, dict[str, Any]] = {}
        self.last_state: dict[str, str] = {}
        self.stats: dict[str, dict[str, int]] = {}

    def _buffer(self, zone_id: str) -> deque:
        return self.buffers.setdefault(zone_id, deque(maxlen=self.config["buffer_size"]))

    def prime(self, observation: dict[str, Any]) -> None:
        """Restore temporal context after a restart without re-raising alerts."""
        if observation["valid"]:
            self._buffer(observation["zone_id"]).append(observation)

    def _notify(self, event: dict[str, Any]) -> dict[str, Any]:
        """Alert the farmer as soon as an event starts (not after context capture)."""
        adv = build_advisory(event, self.config)
        append_jsonl(self.notification_log, adv)
        enqueue(self.outbox, {"id": f"E{adv['event_id']}", "zone_id": adv["zone_id"],
                              "timestamp": json_ready(adv["timestamp"]), "kind": "event",
                              "codes": adv["sensors"], "lang": adv["language"],
                              "text": adv["message"]})
        return adv

    def _archive(self, event: dict[str, Any], cut_short: bool) -> None:
        """Store the full BEFORE/EVENT/AFTER context; the advisory lists every
        sensor that triggered during the event (merged mask)."""
        event["complete"] = True
        event["cut_short"] = cut_short
        event["advisory"] = build_advisory(event, self.config)
        self.archive.append(json_ready(event))
        self.stats[event["zone_id"]]["n_archived"] += 1

    def process(self, observation: dict[str, Any]) -> list[dict[str, Any]]:
        """Run one observation; returns the farmer advisories it raised."""
        append_jsonl(self.observation_log, observation)
        zone_id = observation["zone_id"]
        stats = self.stats.setdefault(zone_id, {"n_observations": 0, "n_invalid": 0, "n_normal": 0,
                                                "n_watch": 0, "n_event_transitions": 0,
                                                "n_archived": 0})
        stats["n_observations"] += 1
        # Invalid readings never enter temporal context, so a sensor fault
        # cannot look like crop stress.
        if not observation["valid"]:
            stats["n_invalid"] += 1
            print(f"SKIPPED {zone_id} at {observation['timestamp']}: "
                  f"{'; '.join(observation['validation_errors'])}")
            return []

        buffer = self._buffer(zone_id)
        previous = buffer[-1] if buffer else None
        before_current = list(buffer)
        buffer.append(observation)
        if previous is None:
            return []

        change = observation["sensor_vector"] - previous["sensor_vector"]
        state, percentage, mask = detect_event(previous["sensor_vector"], observation["sensor_vector"],
                                               self.config, crop_type=observation.get("crop_type"))
        self.last_state[zone_id] = state
        expected = observation["metadata"]["expected_transition_state"]
        if expected and expected != state:
            print(f"TEST LABEL MISMATCH {zone_id} at {observation['timestamp']}: expected {expected}, got {state}")

        if zone_id in self.active:
            event = self.active[zone_id]
            record_active_event(event, observation, state, self.config, mask)
            if event["complete"]:
                del self.active[zone_id]
                self._archive(event, cut_short=False)
            return []

        stats[{"NORMAL": "n_normal", "WATCH": "n_watch", "EVENT": "n_event_transitions"}[state]] += 1
        if state == "WATCH":
            language = observation["metadata"].get("language", "en")
            triggers = ", ".join(sensor_labels(mask, self.config, pick_language(language, self.config)))
            append_jsonl(self.watch_log, build_watch_advisory(
                zone_id, observation["timestamp"], triggers, language, self.config))
        if state == "EVENT":
            event = start_event(self.next_event_id, observation, before_current,
                                change, percentage, mask, self.config)
            self.active[zone_id] = event
            print(f"EVENT {self.next_event_id} detected in {zone_id}; collecting post-event context.")
            self.next_event_id += 1
            return [self._notify(event)]
        return []

    def zone_under_stress(self, zone_id: str) -> bool:
        return zone_id in self.active or self.last_state.get(zone_id) == "EVENT"

    def save(self) -> None:
        self.archive_path.write_text(json.dumps(self.archive, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        # Heartbeat: silence means healthy zones + live sensors, not dead ones.
        (self.out / "zone_summary.json").write_text(
            json.dumps(self.stats, ensure_ascii=False, indent=2), encoding="utf-8")

    def finish(self) -> None:
        """Archive events still collecting context (end of a batch file)."""
        for event in self.active.values():
            self._archive(event, cut_short=True)
            print(f"INCOMPLETE EVENT {event['event_id']} saved for {event['zone_id']}.")
        self.active.clear()
        self.save()


def run_pipeline(observations, config, output_directory: Path):
    pipeline = Pipeline(config, output_directory)
    for observation in observations:
        for advisory in pipeline.process(observation):
            print(f"NOTIFICATION (simulation): {advisory['message']}")
    pipeline.finish()
    print(f"Processed {len(observations)} observations and saved {len(pipeline.archive)} event record(s).")
    return pipeline


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description="Run the NeuroCrop sensor event pipeline on a file.")
    parser.add_argument("--input", required=True, type=Path, help="CSV or JSON readings file")
    parser.add_argument("--config", type=Path, default=SCRIPT_DIRECTORY / "neurocrop_config.json")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIRECTORY / "runs/run_output")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    observations = [make_observation(row, config) for row in load_rows(arguments.input)]
    observations.sort(key=lambda item: (item["timestamp"], item["zone_id"]))
    run_pipeline(observations, config, arguments.output_dir)


if __name__ == "__main__":
    main()
