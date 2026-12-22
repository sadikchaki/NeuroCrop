"""Soil-dryness alert: a plain threshold rule that runs next to the spiking early-warning model.

The SNN is built for fast stress and mostly misses slow, soil-only drying (runs/run_ew_drought/).
This rule covers that case and is reported as a threshold rule, never as SNN evidence:

- normal level: the median of the zone's valid soil-moisture readings from `lag_days` + `window_days`
  ago up to `lag_days` ago (needs at least `min_days` of readings there). It follows slow changes such
  as plant growth or the season (greenhouse slabs fell from ~93 % to ~75 % after planting), while
  the lag keeps a drought of a few days from lowering its own reference much;
- alert: soil below `share` x normal level for `k` readings in a row (a gap longer than one reading,
  or a missing value, restarts the count), sent once;
- re-arm: once soil is back above the midpoint between that threshold and the normal level (watered).

Settings are chosen on the training greenhouses by scripts/ew_soil_rule.py.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import datetime, timedelta
from statistics import median


class SoilDryRule:
    def __init__(self, share: float, k: int, bucket_min: int, lag_days: float = 3, window_days: float = 7,
                 min_days: float = 3, state: dict | None = None):
        self.share, self.k, self.step = share, k, timedelta(minutes=bucket_min)
        self.lag, self.window = timedelta(days=lag_days), timedelta(days=window_days)
        self.min_n = int(min_days * 24 * 60 / bucket_min)
        self.state = state if state is not None else {}  # zone -> JSON-safe dict, saved by the caller

    def level(self, zone: str, when: datetime) -> float | None:
        """Normal soil moisture for this zone at `when`, or None while there are too few readings."""
        h = self.state.get(zone, {}).get("history", [])
        lo = bisect_left(h, (when - self.lag - self.window).isoformat(), key=lambda x: x[0])
        hi = bisect_left(h, (when - self.lag).isoformat(), key=lambda x: x[0])
        return median(v for _, v in h[lo:hi]) if hi - lo >= self.min_n else None

    def update(self, zone: str, when: datetime, vwc: float | None) -> str | None:
        """One reading (None = missing). Returns "learnt" (first time a normal level exists), "alert" or None."""
        st = self.state.setdefault(zone, {"history": [], "streak": 0, "warned": False, "learnt": False})
        last, now = st.get("last"), when.isoformat(timespec="seconds")
        st["last"] = now
        if last is not None and when - datetime.fromisoformat(last) > self.step:
            st["streak"] = 0
        if vwc is None:
            st["streak"] = 0
            return None
        h = st["history"]
        del h[:bisect_left(h, (when - self.lag - self.window).isoformat(), key=lambda x: x[0])]
        h.append([now, round(float(vwc), 2)])
        level = self.level(zone, when)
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
