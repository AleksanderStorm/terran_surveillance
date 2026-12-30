"""Stateful live traffic thinning with kinematic bypasses and AIS spoofing jump detection (Spec §6.6 #6)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

__all__ = ["StatefulTrackThinner"]

_EARTH_RADIUS_M: float = 6_371_000.0
_KNOTS_TO_MPS: float = 0.514444
_MAX_TRACKED_ENTITIES: int = 200_000


@dataclass(slots=True)
class _TrackState:
    ts_s: float
    lon: float
    lat: float
    course_deg: float | None
    speed_mps: float | None
    on_ground: bool | None


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _circular_angle_diff_deg(a: float, b: float) -> float:
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def _to_epoch_s(ts_val: Any) -> float:
    if isinstance(ts_val, datetime):
        dt = ts_val.replace(tzinfo=UTC) if ts_val.tzinfo is None else ts_val.astimezone(UTC)
        return dt.timestamp()
    if isinstance(ts_val, str):
        raw = ts_val.strip()
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return dt.timestamp()
    return float(ts_val)


class StatefulTrackThinner:
    """In-memory per-entity live stream thinner enforcing interval caps and kinematic bypasses."""

    def __init__(
        self,
        ais_interval_s: float = 30.0,
        adsb_interval_s: float = 15.0,
        course_delta_deg: float = 15.0,
        speed_rel_delta: float = 0.20,
        ais_max_jump_kn: float = 50.0,
    ) -> None:
        self.ais_interval_s = float(ais_interval_s)
        self.adsb_interval_s = float(adsb_interval_s)
        self.course_delta_deg = float(course_delta_deg)
        self.speed_rel_delta = float(speed_rel_delta)
        self.ais_max_jump_kn = float(ais_max_jump_kn)
        self._ais_max_jump_mps = self.ais_max_jump_kn * _KNOTS_TO_MPS
        self._state: dict[tuple[str, int | str], _TrackState] = {}

    def _evict_if_oversized(self) -> None:
        if len(self._state) >= _MAX_TRACKED_ENTITIES:
            oldest_key = min(self._state, key=lambda k: self._state[k].ts_s)
            del self._state[oldest_key]

    def should_emit(
        self,
        domain: Literal["ais", "adsb"],
        row: dict[str, Any],
    ) -> tuple[bool, bool]:
        """Decide whether to emit a live ping and whether an AIS kinematic jump anomaly occurred.

        Returns `(emit, anomaly_flag)`.
        """
        if domain not in ("ais", "adsb"):
            raise ValueError(f"Unsupported traffic domain: {domain!r} (expected 'ais' or 'adsb')")

        if domain == "ais":
            entity_key: tuple[str, int | str] = ("ais", int(row["mmsi"]))
            course = row.get("cog_deg")
            speed = row.get("sog_mps")
            on_ground: bool | None = None
            interval_s = self.ais_interval_s
        else:
            entity_key = ("adsb", str(row["icao24"]).lower())
            course = row.get("track_deg")
            speed = row.get("gs_mps")
            on_ground = row.get("on_ground")
            interval_s = self.adsb_interval_s

        ts_s = _to_epoch_s(row["ts_utc"])
        lon = float(row["lon"])
        lat = float(row["lat"])
        course_f = float(course) if course is not None else None
        speed_f = float(speed) if speed is not None else None
        on_ground_b = bool(on_ground) if on_ground is not None else None

        prev = self._state.get(entity_key)
        if prev is None:
            self._evict_if_oversized()
            self._state[entity_key] = _TrackState(ts_s, lon, lat, course_f, speed_f, on_ground_b)
            return (True, False)

        dt_s = ts_s - prev.ts_s
        anomaly = False
        if domain == "ais":
            dist_m = _haversine_m(prev.lon, prev.lat, lon, lat)
            if dt_s > 0.0:
                if (dist_m / dt_s) > self._ais_max_jump_mps:
                    anomaly = True
            elif dt_s == 0.0 and dist_m > 1_000.0:
                anomaly = True

        emit = anomaly
        if not emit:
            if dt_s >= interval_s:
                emit = True
            elif course_f is not None and prev.course_deg is not None:
                if _circular_angle_diff_deg(course_f, prev.course_deg) > self.course_delta_deg:
                    emit = True
            if (
                not emit
                and speed_f is not None
                and prev.speed_mps is not None
                and (abs(speed_f - prev.speed_mps) / max(prev.speed_mps, 1.0)) > self.speed_rel_delta
            ):
                emit = True
            if (
                not emit
                and domain == "adsb"
                and on_ground_b is not None
                and prev.on_ground is not None
                and on_ground_b != prev.on_ground
            ):
                emit = True

        if emit and dt_s >= 0.0:
            self._state[entity_key] = _TrackState(ts_s, lon, lat, course_f, speed_f, on_ground_b)

        return (emit, anomaly)
