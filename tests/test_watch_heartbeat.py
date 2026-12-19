"""WATCH advisories + heartbeat tests: graded response, no silent health.

WATCH transitions append monitor-grade advisories to watch_log.jsonl (all 5
langs, no placeholders); every run writes zone_summary.json so silence means
healthy, not dead sensors. Run:
  ~/.venvs/neurocrop/bin/python -c "import sys; sys.path.insert(0,'tests'); import test_watch_heartbeat"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_watch_advisory_renders_all_langs():
    import json
    import neurocrop as nc
    cfg = nc.load_config(Path("neurocrop_config.json"))
    assert "watch_review" in cfg["advisory_templates"]["ja"]
    for lang in ("en", "hi", "mr", "te", "ja"):
        adv = nc.build_watch_advisory("ZONE_1", "2026-09-06T06:15:00",
                                      "Air temperature", lang, cfg)
        assert adv["urgency"] == "monitor" and "ZONE_1" in adv["message"]
        assert "{" not in adv["message"], lang


def test_pipeline_writes_watch_log_and_summary(tmp_path):
    import json
    import neurocrop as nc
    cfg = nc.load_config(Path("neurocrop_config.json"))
    rows = nc.load_rows(Path("data/sim/pcse_bridge_readings.csv"))
    obs = [nc.make_observation(r, cfg) for r in rows]
    obs.sort(key=lambda o: (o["timestamp"], o["zone_id"]))
    nc.run_pipeline(obs, cfg, tmp_path)
    assert (tmp_path / "watch_log.jsonl").exists()
    watch = (tmp_path / "watch_log.jsonl").read_text(encoding="utf-8").strip()
    for line in watch.splitlines():
        w = json.loads(line)
        assert w["urgency"] == "monitor" and "zone_id" in w and "message" in w
    summary = json.loads((tmp_path / "zone_summary.json").read_text(encoding="utf-8"))
    assert summary["ZONE_1"]["n_observations"] == 288
    assert summary["ZONE_1"]["n_archived"] >= 1


def test_heartbeat_counts_sample_zones(tmp_path):
    import json
    import neurocrop as nc
    cfg = nc.load_config(Path("neurocrop_config.json"))
    rows = nc.load_rows(Path("data/sim/sample_sensor_readings.csv"))
    obs = [nc.make_observation(r, cfg) for r in rows]
    obs.sort(key=lambda o: (o["timestamp"], o["zone_id"]))
    nc.run_pipeline(obs, cfg, tmp_path)
    summary = json.loads((tmp_path / "zone_summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"ZONE_1", "ZONE_2"}
    assert sum(z["n_observations"] for z in summary.values()) == 16
