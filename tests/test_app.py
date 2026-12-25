"""neurocrop_app.py: settings, results and the whole start/stop/test flow, with emulated nodes (no hardware)."""
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

import neurocrop_app as na


class FakeNode:
    """Accepts any number of connections; each one gets boot text and then a reading every 0.6 s."""

    def __init__(self, zone, soil=1500):
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.zone, self.soil = zone, soil
        self.url = f"socket://127.0.0.1:{self.srv.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self._send, args=(c,), daemon=True).start()

    def _send(self, c):
        try:
            time.sleep(0.3)
            c.sendall(b"ets Jul 29 2019 12:21:46\r\n")
            for seq in range(10_000):
                m = {"zone": self.zone, "seq": seq, "uptime_s": seq * 60, "air_temp_c": 27.5,
                     "relative_humidity_pct": 64.0, "soil_raw": self.soil, "co2_ppm": None, "err": ["co2"]}
                c.sendall((json.dumps(m) + "\r\n").encode())
                time.sleep(0.6)  # slower than the 0.2 s read timeout, or node 1 would keep the reader busy
        except OSError:
            pass


@pytest.fixture
def config(tmp_path, monkeypatch):
    p = tmp_path / "neurocrop_config.json"
    p.write_bytes(na.CONFIG.read_bytes())
    monkeypatch.setattr(na, "CONFIG", p)
    return p


@pytest.fixture
def served(tmp_path, config, monkeypatch):
    monkeypatch.setenv("NEUROCROP_REPORTS", str(tmp_path / "runs/hardware_day"))
    nodes = [FakeNode("ZONE_1"), FakeNode("ZONE_2")]
    monkeypatch.setenv("NEUROCROP_PORTS", ",".join(n.url for n in nodes))
    app = na.App(tmp_path)
    server = na.Server(("127.0.0.1", 0), na.Handler)
    port = server.server_address[1]
    server.RequestHandlerClass = na.app_handler(app, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, body=None, headers=None):
        data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                     headers={"X-NeuroCrop": "1"} if headers is None else headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            raw = e.read()
            return e.code, json.loads(raw) if raw.startswith(b"{") else raw
    yield app, call
    app.close()
    server.shutdown()
    server.server_close()
    for n in nodes:
        n.srv.close()


def wait(fn, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if v := fn():
            return v
        time.sleep(0.2)
    raise AssertionError("timed out")


def test_settings_change_only_what_was_asked(config, tmp_path):
    old = na.read_config()
    new = na.apply_settings(old, {"language": "mr", "soil_alert_pct": 65, "zone_names": {"ZONE_2": "Dry pot"}})
    assert old == na.read_config()
    na.save_config(new, tmp_path / "backups")
    got = na.read_config()
    assert (got["live"]["language"], got["live"]["soil_dry_rule"]["share"]) == ("mr", 0.65)
    assert na.settings_view(got)["zone_names"] == {"ZONE_1": "Zone 1", "ZONE_2": "Dry pot"}
    assert got["advisory_templates"] == old["advisory_templates"]
    assert got["live"]["soil_calibration"] == old["live"]["soil_calibration"]
    assert json.loads(next((tmp_path / "backups").iterdir()).read_text(encoding="utf-8")) == old


@pytest.mark.parametrize("bad", [{"language": "xx"}, {"soil_alert_pct": 95}, {"soil_alert_pct": "70"}, {"field_id": " "},
                                 {"offline_after_min": 0}, {"co2_installed": "yes"}, {"zone_names": {"ZONE_9": "x"}}])
def test_wrong_settings_are_refused(config, bad):
    with pytest.raises(na.UserError):
        na.apply_settings(na.read_config(), bad)


def test_adding_co2_restarts_learning_without_deleting(config, tmp_path):
    app = na.App(tmp_path)
    app.live_dir.mkdir(parents=True)
    (app.live_dir / "site_baseline.json").write_text('{"ZONE_1": {"start": "2026-12-25T10:00:00"}}')
    app.save_settings({"language": "en"})
    assert (app.live_dir / "site_baseline.json").exists()
    app.save_settings({"co2_installed": True})
    kept = list(app.live_dir.glob("site_baseline*.json"))
    assert len(kept) == 1 and ".until_" in kept[0].name and "2026-12-25T10:00:00" in kept[0].read_text()


def test_old_records_get_the_zone_of_the_board_that_was_connected(tmp_path):
    d = tmp_path / "2026-12-25"
    d.mkdir()
    rows = [("H3 soil", "ZONE_1", False), ("H8 node restart", None, False), ("H8 node restart", None, True),
            ("H1 node check", "ZONE_2", True), ("H5 DHT22", None, True)]
    (d / "report.jsonl").write_text("\n".join(json.dumps(
        {"step": s, "port": "COM7", "pass": ok, "time": "t", **({"zone": z} if z else {})}) for s, z, ok in rows))
    r = na.test_results(tmp_path)
    assert (r["ZONE_1"]["H8"]["pass"], r["ZONE_1"]["H8"]["tries"], r["ZONE_1"]["H3"]["pass"]) == (True, 2, False)
    assert set(r["ZONE_2"]) == {"H1", "H5"}


def test_missing_values_stay_missing():
    cal = {"dry_raw": 2500, "dry_vwc": 5.0, "wet_raw": 1300, "wet_vwc": 45.0}
    assert na.soil_pct(1300, cal, (500, 3900)) == 45.0 and na.soil_pct(2500, cal, (500, 3900)) == 5.0
    assert na.soil_pct(None, cal, (500, 3900)) is None and na.soil_pct(4095, cal, (500, 3900)) is None


def test_other_websites_cannot_control_it(served):
    _, call = served
    assert call("/api/stop", {}, headers={})[0] == 403
    assert call("/api/state", headers={"Host": "evil.example"})[0] == 403


def test_practice_run_from_start_to_stop(served):
    app, call = served
    assert call("/api/start", {"kind": "practice"})[0] == 200
    s = wait(lambda: (s := call("/api/state")[1])["status"] == "on" and all(z["online"] for z in s["zones"]) and s, 90)
    assert s["zones"][0]["values"]["temp"] == 27.5 and s["zones"][0]["values"]["co2"] is None
    assert not s["session"]["real"] and set(s["nodes"]) == {"ZONE_1", "ZONE_2"}
    assert call("/api/settings", {"language": "en"})[0] == 400          # not while it runs
    assert call("/api/test", {"test": "check", "zone": "ZONE_1"})[0] == 400
    assert call("/api/photo?zone=ZONE_1&name=a.jpg", b"not a photo")[0] == 400
    proc = app.proc
    call("/api/stop", {})
    wait(lambda: call("/api/state")[1]["status"] == "off", 30)
    assert proc.returncode == 0
    assert len((app.session / "readings.csv").read_text().splitlines()) == 3  # unfinished 15 min of both zones saved
    assert not app.live_dir.exists()                                         # real data untouched


def test_calibration_asks_and_a_failed_one_changes_nothing(served, config):
    app, call = served
    before = config.read_bytes()
    call("/api/test", {"test": "calibrate", "zone": "ZONE_2"})
    for word in ("DRY", "WET"):
        wait(lambda: word in call("/api/state")[1]["job"]["prompt"], 30)
        assert call("/api/test/continue", {})[0] == 200
    job = wait(lambda: (j := call("/api/state")[1]["job"])["state"] != "running" and j, 30)
    assert job["state"] == "done" and [r["pass"] for r in job["results"]] == [False]  # same soil twice
    assert config.read_bytes() == before
    rec = json.loads(next(app.tests_root.glob("*/report.jsonl")).read_text(encoding="utf-8"))
    assert rec["evidence"] == "emulated node" and rec["zone"] == "ZONE_2"
