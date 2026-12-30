"""Aerial ADS-B adapters (adsb.fi, adsb.lol, local RTL-SDR) and 250 NM circle coalescing (Spec §6.3)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from terran.config import LicenseTier, Settings
from terran.db.repositories import AoiRecord
from terran.traffic.adapters.base import DailyQuotaTracker, TokenBucket

__all__ = [
    "AdsbFiAdapter",
    "AdsbLolAdapter",
    "LocalRtlSdrAdapter",
    "coalesce_aoi_circles",
]

_EARTH_RADIUS_M: float = 6_371_000.0
_NM_TO_METERS: float = 1852.0


def _haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    dist_m = 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))
    return dist_m / _NM_TO_METERS


def _aoi_corners(aoi: AoiRecord) -> list[tuple[float, float]]:
    min_lon, min_lat, max_lon, max_lat = aoi.bbox
    return [
        (min_lat, min_lon),
        (min_lat, max_lon),
        (max_lat, min_lon),
        (max_lat, max_lon),
    ]


def _aoi_centroid(aoi: AoiRecord) -> tuple[float, float]:
    min_lon, min_lat, max_lon, max_lat = aoi.bbox
    return ((min_lat + max_lat) / 2.0, (min_lon + max_lon) / 2.0)


def _enclosing_circle(group: list[AoiRecord]) -> tuple[float, float, float]:
    """Compute enclosing (center_lat, center_lon, radius_nm) covering all corners of `group`."""
    all_lats = [lat for aoi in group for lat, _ in _aoi_corners(aoi)]
    all_lons = [lon for aoi in group for _, lon in _aoi_corners(aoi)]
    center_lat = (min(all_lats) + max(all_lats)) / 2.0
    center_lon = (min(all_lons) + max(all_lons)) / 2.0
    max_dist = max(
        _haversine_nm(center_lat, center_lon, lat, lon) for aoi in group for lat, lon in _aoi_corners(aoi)
    )
    return (center_lat, center_lon, max(1.0, max_dist))


def coalesce_aoi_circles(
    aois: list[AoiRecord],
    max_radius_nm: float = 250.0,
) -> list[tuple[float, float, float]]:
    """Greedily coalesce AOI bboxes into minimum polling circles of radius <= max_radius_nm.

    Returns a list of `(center_lat, center_lon, radius_nm)` tuples suitable for
    `adsb.fi` / `adsb.lol` `/lat/{lat}/lon/{lon}/dist/{dist}` endpoints.
    """
    if max_radius_nm <= 0.0:
        raise ValueError(f"max_radius_nm must be > 0, got {max_radius_nm}")
    if not aois:
        return []

    ordered = sorted(aois, key=lambda a: (*_aoi_centroid(a), a.slug))
    clusters: list[list[AoiRecord]] = []

    for aoi in ordered:
        best_idx: int | None = None
        best_radius = math.inf
        for idx, cluster in enumerate(clusters):
            _, _, cand_radius = _enclosing_circle([*cluster, aoi])
            if cand_radius <= max_radius_nm and cand_radius < best_radius:
                best_idx = idx
                best_radius = cand_radius
        if best_idx is not None:
            clusters[best_idx].append(aoi)
        else:
            clusters.append([aoi])

    result: list[tuple[float, float, float]] = []
    for cluster in clusters:
        clat, clon, rad = _enclosing_circle(cluster)
        padded = min(float(max_radius_nm), math.ceil(rad) + 1.0 if rad + 1.0 <= max_radius_nm else float(max_radius_nm))
        result.append((round(clat, 5), round(clon, 5), round(padded, 2)))
    return result


def _stamp_readsb_records(payload: dict[str, Any], fallback_now: datetime) -> list[dict[str, Any]]:
    raw_list = payload.get("aircraft")
    if raw_list is None:
        raw_list = payload.get("ac")
    if not isinstance(raw_list, list):
        return []

    now_epoch = payload.get("now")
    ts_utc: Any = (
        datetime.fromtimestamp(float(now_epoch), tz=UTC)
        if isinstance(now_epoch, (int, float)) and not isinstance(now_epoch, bool)
        else fallback_now
    )

    stamped: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        row.setdefault("ts_utc", ts_utc)
        stamped.append(row)
    return stamped


class AdsbFiAdapter:
    """`adsb.fi` live REST poller (NON_COMMERCIAL, hard-throttled <= 0.5 req/s to prevent IP bans)."""

    BASE_URL: str = "https://opendata.adsb.fi/api/v3/lat/{lat:.4f}/lon/{lon:.4f}/dist/{dist}"

    adapter_name: str = "adsb_fi"
    domain: Literal["ais", "adsb"] = "adsb"
    license_tier: LicenseTier = LicenseTier.NON_COMMERCIAL
    privacy_filtered_source: bool = False

    def __init__(
        self,
        settings: Settings,
        *,
        rate_per_sec: float = 0.5,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.rate_limiter = TokenBucket(rate_per_sec=min(float(rate_per_sec), 0.5), capacity=1.0)
        self._http_client = http_client

    async def poll_circle(
        self,
        lat: float,
        lon: float,
        dist_nm: float,
        *,
        now_utc: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Poll a single <=250 NM circle while strictly obeying the 0.5 req/s token bucket."""
        clamped_dist = max(1, min(250, int(math.ceil(dist_nm))))
        await self.rate_limiter.acquire()

        url = self.BASE_URL.format(lat=lat, lon=lon, dist=clamped_dist)
        owns_client = self._http_client is None
        client = self._http_client if self._http_client is not None else httpx.AsyncClient(timeout=15.0)
        try:
            resp = await client.get(url, headers={"Accept": "application/json"})
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if owns_client:
                await client.aclose()

        ts_fallback = now_utc if now_utc is not None else datetime.now(UTC)
        return _stamp_readsb_records(payload, ts_fallback) if isinstance(payload, dict) else []


class AdsbLolAdapter:
    """`adsb.lol` live REST poller (SHARE_ALIKE_ODBL, 500 keyless / 1000 adhoc / 7200 feeder daily cap)."""

    BASE_URL: str = "https://api.adsb.lol/v2/lat/{lat:.4f}/lon/{lon:.4f}/dist/{dist}"
    QUOTA_LIMITS: dict[str, int] = {
        "keyless": 500,
        "adhoc": 1000,
        "feeder": 7200,
    }

    adapter_name: str = "adsb_lol"
    domain: Literal["ais", "adsb"] = "adsb"
    license_tier: LicenseTier = LicenseTier.SHARE_ALIKE_ODBL
    privacy_filtered_source: bool = False

    def __init__(
        self,
        settings: Settings,
        *,
        quota_tier: Literal["keyless", "adhoc", "feeder"] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        resolved_tier = quota_tier if quota_tier is not None else ("adhoc" if settings.adsb_lol_api_key else "keyless")
        if resolved_tier not in self.QUOTA_LIMITS:
            raise ValueError(f"Unsupported adsb.lol quota_tier: {resolved_tier!r}")
        self.quota_tier = resolved_tier
        self.quota_tracker = DailyQuotaTracker(daily_limit=self.QUOTA_LIMITS[resolved_tier])
        self._http_client = http_client

    async def poll_circle(
        self,
        lat: float,
        lon: float,
        dist_nm: float,
        *,
        now_utc: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Poll a single <=250 NM circle if daily quota permits."""
        ts_fallback = now_utc if now_utc is not None else datetime.now(UTC)
        if not self.quota_tracker.consume(now_utc=ts_fallback):
            return []

        clamped_dist = max(1, min(250, int(math.ceil(dist_nm))))
        url = self.BASE_URL.format(lat=lat, lon=lon, dist=clamped_dist)
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.settings.adsb_lol_api_key:
            headers["Authorization"] = f"Bearer {self.settings.adsb_lol_api_key}"

        owns_client = self._http_client is None
        client = self._http_client if self._http_client is not None else httpx.AsyncClient(timeout=15.0)
        try:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if owns_client:
                await client.aclose()

        return _stamp_readsb_records(payload, ts_fallback) if isinstance(payload, dict) else []


class LocalRtlSdrAdapter:
    """Local self-owned RTL-SDR receiver adapter (`readsb` / `AIS-catcher`, SELF_OWNED_RF)."""

    adapter_name: str = "rtl_sdr"
    license_tier: LicenseTier = LicenseTier.SELF_OWNED_RF
    privacy_filtered_source: bool = False

    def __init__(
        self,
        settings: Settings,
        *,
        domain: Literal["ais", "adsb"] = "adsb",
        aircraft_json_path: Path | None = None,
    ) -> None:
        if domain not in ("ais", "adsb"):
            raise ValueError(f"Unsupported domain for LocalRtlSdrAdapter: {domain!r}")
        self.settings = settings
        self.domain: Literal["ais", "adsb"] = domain
        self.aircraft_json_path = aircraft_json_path

    def read_aircraft_json(
        self,
        path: Path | None = None,
        *,
        now_utc: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Read local readsb/adsb.im `aircraft.json` snapshot into raw ADS-B records."""
        target = path if path is not None else self.aircraft_json_path
        if target is None or not target.is_file():
            return []
        payload = json.loads(target.read_text(encoding="utf-8"))
        ts_fallback = now_utc if now_utc is not None else datetime.now(UTC)
        return _stamp_readsb_records(payload, ts_fallback) if isinstance(payload, dict) else []
