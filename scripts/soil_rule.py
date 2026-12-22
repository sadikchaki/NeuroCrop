"""Soil-dryness alert: a plain threshold rule that runs next to the spiking early-warning model.

The SNN is built for fast stress and mostly misses slow, soil-only drying (runs/run_ew_drought/).
This rule covers that case and is reported as a threshold rule, never as SNN evidence:

- usual low: the `quantile` of the zone's valid soil-moisture readings from `lag_days` + `window_days`
  ago up to `lag_days` ago (needs at least `min_days` of readings there). A low quantile is the level
  the soil normally reaches just before watering, so a pot that swings between waterings does not
  look dry. The window follows slow changes such as plant growth or the season, and the lag keeps a
  drought of a few days from lowering its own reference much;
- alert: soil below `share` x usual low for `k` readings in a row (a gap longer than one reading, or
  a missing value, restarts the count), sent once; re-armed once soil is back above the midpoint
  between that threshold and the usual low (watered);
- probe check: soil never dries by `jump_share` of its usual low within one reading (greenhouse data:
  at most ~6 % in 15 min). A drop that sudden means the probe moved or came out of the soil, so the
  rule reports "probe" and sends no dry alert until the reading jumps back up (probe pushed back in,
  or watering).

Settings are chosen by scripts/ew_soil_rule.py.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import datetime, timedelta


class SoilDryRule:
    def __init__(self, share: float, k: int, bucket_min: int, quantile: float = 0.5, lag_days: float = 3,
                 window_days: float = 7, min_days: float = 3, jump_share: float = 0.2, state: dict | None = None):
        self.share, self.k, self.q, self.jump = share, k, quantile, jump_share
        self.step, self.lag, self.window = timedelta(minutes=bucket_min), timedelta(days=lag_days), timedelta(days=window_days)
        self.min_n = int(min_days * 24 * 60 / bucket_min)
        self.state = state if state is not None else {}  # zone -> JSON-safe dict, saved by the caller

    def level(self, zone: str, when: datetime) -> float | None:
        """Usual low soil moisture for this zone at `when`, or None while there are too few readings."""
        h = self.state.get(zone, {}).get("history", [])
        lo = bisect_left(h, (when - self.lag - self.window).isoformat(), key=lambda x: x[0])
        hi = bisect_left(h, (when - self.lag).isoformat(), key=lambda x: x[0])
        if hi - lo < self.min_n:
            return None
        v = sorted(x for _, x in h[lo:hi])
        return v[round(self.q * (len(v) - 1))]

    def update(self, zone: str, when: datetime, vwc: float | None) -> str | None:
        """One reading (None = missing). Returns "learnt" (first time a usual low exists), "alert",
        "probe" (sudden drop: check the probe) or None."""
        st = self.state.setdefault(zone, {"history": [], "streak": 0, "warned": False, "learnt": False})
        last, now = st.get("last"), when.isoformat(timespec="seconds")
        st["last"] = now
        if last is not None and when - datetime.fromisoformat(last) > self.step:
            st["streak"] = 0
        if vwc is None:
            st["streak"] = 0
            return None
        prev, st["prev"] = st.get("prev"), float(vwc)
        level = self.level(zone, when)
        if level is not None and prev is not None and abs(vwc - prev) > self.jump * level:
            st["probe"] = vwc < prev  # sudden drop: suspect the probe; sudden rise: probe back in / watered
            if st["probe"]:
                st["streak"] = 0
                return "probe"
        if st.get("probe"):
            return None  # probe readings are not soil readings: keep them out of the usual low
        h = st["history"]
        del h[:bisect_left(h, (when - self.lag - self.window).isoformat(), key=lambda x: x[0])]
        h.append([now, round(float(vwc), 2)])
        if level is None:
            return None
        if not st["learnt"]:
            st["learnt"] = True
            return "learnt"
        if vwc >= level * (1 + self.share) / 2:
            st["warned"] = False
        st["streak"] = st["streak"] + 1 if vwc < self.share * level else 0
        if st["streak"] >= self.k and not st["warned"]:
            st["warned"] = True
            return "alert"
        return None
