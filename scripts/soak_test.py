"""Long-run (soak) test of neurocrop_live.py with two emulated ESP32 nodes.

Streams --days of one-minute firmware lines per zone (scripts/fake_esp32.py,
simulated clock, SIMULATED sensor values) through the real SerialSource socket
path as fast as possible, and records process memory, throughput and output
file sizes once per simulated day: a slow leak or an unbounded file shows up
as steady growth. Software only; no hardware involved.

Run: python scripts/soak_test.py --days 7 --out runs/run_soak
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))
from fake_esp32 import serve  # noqa: E402
from neurocrop import load_config  # noqa: E402
from neurocrop_live import Live, SerialSource  # noqa: E402


def rss_mb() -> float:
    """Resident memory of this process (Windows: working set; Linux: /proc)."""
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + \
                       [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                       "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                       "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = PMC()
        c.cb = ctypes.sizeof(c)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p  # 64-bit handle
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WorkingSetSize / 2 ** 20
    return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = a.out / "live"
    out.mkdir(parents=True, exist_ok=True)
    feeds = {"ZONE_1": BASE / "data/sim/earlywarn_holdout.csv", "ZONE_2": BASE / "data/sim/scenarios/s01_new_weather.csv"}
    srcs = []
    for zone, csv_path in feeds.items():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        threading.Thread(target=serve, daemon=True, kwargs=dict(
            port=port, zone=zone, csv_path=csv_path, minutes=a.days * 1440, faults=False, realtime=False,
            interval=0, drop_s=0)).start()
        srcs.append(SerialSource(f"socket://127.0.0.1:{port}"))
    time.sleep(0.3)
    live = Live(load_config(BASE / "neurocrop_config.json"), out, "en", 15, "emulated_esp32")
    samples, lines, t0, idle_since = [], 0, time.time(), None
    while True:
        got = False
        for s in srcs:
            while (line := s.readline()) is not None:
                live.handle_line(line, datetime.now())
                lines, got = lines + 1, True
                if lines % (1440 * len(srcs)) == 0:  # one simulated day of both zones
                    samples.append({"sim_day": lines // (1440 * len(srcs)), "rss_mb": round(rss_mb(), 1),
                                    "wall_s": round(time.time() - t0, 1),
                                    "files_kb": {p.name: round(p.stat().st_size / 1024, 1) for p in out.iterdir() if p.is_file()}})
                    print(samples[-1], flush=True)
        if got:
            idle_since = None
        elif idle_since is None:
            idle_since = time.time()
        elif time.time() - idle_since > 3:
            break
        time.sleep(0.01)
    live.close()
    wall = time.time() - t0
    growth = samples[-1]["rss_mb"] - samples[1]["rss_mb"] if len(samples) > 2 else None
    res = {"days": a.days, "zones": len(srcs), "lines": lines, "wall_s": round(wall, 1),
           "lines_per_s": round(lines / wall, 1), "realtime_factor": round(lines / len(srcs) * 60 / wall),
           "rss_growth_mb_day2_to_end": growth, "samples": samples,
           "readings_rows": sum(1 for _ in open(out / "readings.csv", encoding="utf-8")) - 1,
           "note": "SIMULATED values via emulated ESP32 (socket); software only"}
    (a.out / "soak.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    main()
