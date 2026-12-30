"""AIS and ADS-B ingestion normalization, sentinel cleaning, and GDPR Class B filtering (Spec §6.6)."""

from __future__ import annotations

import logging
import math
import re
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
from shapely import wkb
from shapely.geometry import Point

from terran.config import LicenseTier
from terran.geo_utils import compute_h3_cells_uint64

logger = logging.getLogger(__name__)

__all__ = [
    "is_private_class_b_vessel",
    "normalize_adsb_record",
    "normalize_ais_record",
    "normalize_batch",
]

KNOTS_TO_MPS: float = 0.514444
FEET_TO_METERS: float = 0.3048
FPM_TO_MPS: float = 0.00508

_ICAO24_RE = re.compile(r"^[0-9a-f]{6}$")
_VALID_AIS_CLASSES = frozenset({"A", "B", "SAT", "UNKNOWN"})


def _parse_utc_timestamp(value: Any) -> datetime | None:
    """Parse datetime, ISO-8601 string, or numeric epoch (s or ms) into aware UTC datetime."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return None
        epoch_s = float(value) / 1000.0 if abs(float(value)) > 1e12 else float(value)
        try:
            return datetime.fromtimestamp(epoch_s, tz=UTC)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return None


def _parse_finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _parse_int16(value: Any) -> int | None:
    parsed = _parse_int(value)
    if parsed is None or not (-32768 <= parsed <= 32767):
        return None
    return parsed


def _parse_clean_str(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None


def _normalize_ais_class(value: Any) -> str:
    if value is None:
        return "UNKNOWN"
    cleaned = str(value).strip().upper()
    if cleaned in _VALID_AIS_CLASSES:
        return cleaned
    if cleaned in ("CLASS A", "CLASS_A"):
        return "A"
    if cleaned in ("CLASS B", "CLASS_B"):
        return "B"
    return "UNKNOWN"


def _make_point_bbox(lon: float, lat: float) -> dict[str, float]:
    fx = float(np.float32(lon))
    fy = float(np.float32(lat))
    return {"xmin": fx, "ymin": fy, "xmax": fx, "ymax": fy}


def is_private_class_b_vessel(
    ship_type_code: int | None,
    ais_class: str,
    length_m: float | None,
) -> bool:
    """Return True iff the vessel matches the Spec §6.6 #4 GDPR private Class B leisure drop rule."""
    if ship_type_code in (36, 37):
        return True
    norm_class = _normalize_ais_class(ais_class)
    effective_type = 0 if ship_type_code is None else ship_type_code
    effective_length = 0.0 if (length_m is None or not math.isfinite(length_m)) else length_m
    return norm_class == "B" and effective_type == 0 and effective_length < 15.0


def normalize_ais_record(
    raw: dict[str, Any],
    *,
    source_adapter: str,
    license_tier: LicenseTier,
    privacy_filtered_source: bool,
    strip_private_class_b: bool = True,
) -> dict[str, Any] | None:
    """Validate and normalize one raw AIS position record to the canonical Spec §7.3A schema."""
    if not isinstance(raw, dict):
        return None

    ts_utc = _parse_utc_timestamp(raw.get("ts_utc"))
    if ts_utc is None:
        return None

    mmsi = _parse_int(raw.get("mmsi"))
    if mmsi is None or mmsi <= 0 or mmsi > 999_999_999:
        return None

    lat = _parse_finite_float(raw.get("lat"))
    lon = _parse_finite_float(raw.get("lon"))
    if lat is None or lon is None or abs(lat) > 90.0 or abs(lon) > 180.0:
        return None

    ais_class = _normalize_ais_class(raw.get("ais_class"))
    ship_type_raw = raw.get("ship_type_code") if "ship_type_code" in raw else raw.get("ship_type")
    ship_type_code = _parse_int16(ship_type_raw)

    length_m = _parse_finite_float(raw.get("length_m"))
    if length_m is not None and length_m < 0.0:
        length_m = None

    if strip_private_class_b and is_private_class_b_vessel(ship_type_code, ais_class, length_m):
        return None

    draught_m = _parse_finite_float(raw.get("draught_m"))
    if draught_m is not None and draught_m < 0.0:
        draught_m = None

    imo = _parse_int(raw.get("imo"))
    if imo is not None and imo <= 0:
        imo = None

    vessel_name_raw = raw.get("vessel_name") if "vessel_name" in raw else raw.get("name")
    vessel_name = _parse_clean_str(vessel_name_raw)

    # Speed over ground: accept SI sog_mps directly or convert sog_kn / sog (*0.514444); sentinel >= 102.2 kn -> None
    sog_mps: float | None = None
    if raw.get("sog_mps") is not None:
        sog_val = _parse_finite_float(raw.get("sog_mps"))
        if sog_val is not None and 0.0 <= sog_val < 102.2 * KNOTS_TO_MPS:
            sog_mps = sog_val
    else:
        sog_kn_raw = raw.get("sog_kn") if "sog_kn" in raw else raw.get("sog")
        sog_kn = _parse_finite_float(sog_kn_raw)
        if sog_kn is not None and 0.0 <= sog_kn < 102.2:
            sog_mps = sog_kn * KNOTS_TO_MPS

    # Course over ground: sentinel >= 360.0 -> None
    cog_raw = raw.get("cog_deg") if "cog_deg" in raw else raw.get("cog")
    cog_val = _parse_finite_float(cog_raw)
    cog_deg = cog_val if (cog_val is not None and 0.0 <= cog_val < 360.0) else None

    # True heading: sentinel 511 (or >= 360.0) -> None
    hdg_raw = raw.get("heading_deg") if "heading_deg" in raw else raw.get("heading")
    hdg_val = _parse_finite_float(hdg_raw)
    heading_deg = hdg_val if (hdg_val is not None and hdg_val != 511.0 and 0.0 <= hdg_val < 360.0) else None

    # Rate of turn: sentinels +-128 -> None
    rot_raw = raw.get("rot_deg_min") if "rot_deg_min" in raw else raw.get("rot")
    rot_val = _parse_finite_float(rot_raw)
    rot_deg_min = rot_val if (rot_val is not None and abs(rot_val) < 128.0) else None

    nav_raw = raw.get("nav_status") if "nav_status" in raw else raw.get("status")
    nav_status = _parse_int16(nav_raw)

    r5, r8 = compute_h3_cells_uint64(lon, lat)
    return {
        "ts_utc": ts_utc,
        "mmsi": mmsi,
        "imo": imo,
        "vessel_name": vessel_name,
        "ship_type_code": ship_type_code,
        "ais_class": ais_class,
        "lon": lon,
        "lat": lat,
        "sog_mps": sog_mps,
        "cog_deg": cog_deg,
        "heading_deg": heading_deg,
        "rot_deg_min": rot_deg_min,
        "nav_status": nav_status,
        "length_m": length_m,
        "draught_m": draught_m,
        "source_adapter": str(source_adapter),
        "license_tier": LicenseTier(license_tier).value,
        "privacy_filtered_source": bool(privacy_filtered_source),
        "gnss_anomaly_flag": bool(raw.get("gnss_anomaly_flag", False)),
        "h3_r5": r5,
        "h3_r8": r8,
        "bbox": _make_point_bbox(lon, lat),
        "geometry": wkb.dumps(Point(lon, lat)),
    }


def normalize_adsb_record(
    raw: dict[str, Any],
    *,
    source_adapter: str,
    license_tier: LicenseTier,
) -> dict[str, Any] | None:
    """Validate and normalize one raw ADS-B record to the canonical Spec §7.3B schema."""
    if not isinstance(raw, dict):
        return None

    ts_utc = _parse_utc_timestamp(raw.get("ts_utc"))
    if ts_utc is None:
        return None

    icao_raw = raw.get("icao24") if "icao24" in raw else raw.get("hex")
    icao_clean = _parse_clean_str(icao_raw)
    if icao_clean is None:
        return None
    icao24 = icao_clean.lower()
    if not _ICAO24_RE.fullmatch(icao24):
        return None

    lat = _parse_finite_float(raw.get("lat"))
    lon = _parse_finite_float(raw.get("lon"))
    if lat is None or lon is None or abs(lat) > 90.0 or abs(lon) > 180.0:
        return None

    callsign_raw = raw.get("callsign") if "callsign" in raw else raw.get("flight")
    callsign = _parse_clean_str(callsign_raw)

    reg_raw = raw.get("registration") if "registration" in raw else raw.get("r")
    registration = _parse_clean_str(reg_raw)

    ac_type_raw = raw.get("aircraft_type") if "aircraft_type" in raw else raw.get("t")
    aircraft_type = _parse_clean_str(ac_type_raw)

    category_clean = _parse_clean_str(raw.get("category"))
    category = category_clean.upper() if category_clean is not None else None

    squawk = _parse_clean_str(raw.get("squawk"))

    # Polymorphic alt_baro handling (Spec §6.6 #1): "ground" -> on_ground=True, alt_baro_m=None
    on_ground = bool(raw.get("on_ground", False))
    alt_baro_m: float | None = None
    if "alt_baro" in raw and raw["alt_baro"] is not None:
        alt_baro_raw = raw["alt_baro"]
        if isinstance(alt_baro_raw, str) and alt_baro_raw.strip().lower() == "ground":
            on_ground = True
            alt_baro_m = None
        else:
            alt_baro_ft = _parse_finite_float(alt_baro_raw)
            if alt_baro_ft is not None and not on_ground:
                alt_baro_m = alt_baro_ft * FEET_TO_METERS
    elif "alt_baro_m" in raw and raw["alt_baro_m"] is not None:
        alt_baro_val = _parse_finite_float(raw["alt_baro_m"])
        if alt_baro_val is not None and not on_ground:
            alt_baro_m = alt_baro_val

    if on_ground:
        alt_baro_m = None

    alt_geom_m: float | None = None
    if "alt_geom_m" in raw and raw["alt_geom_m"] is not None:
        alt_geom_m = _parse_finite_float(raw["alt_geom_m"])
    elif "alt_geom" in raw and raw["alt_geom"] is not None:
        alt_geom_raw = raw["alt_geom"]
        if not (isinstance(alt_geom_raw, str) and alt_geom_raw.strip().lower() == "ground"):
            alt_geom_ft = _parse_finite_float(alt_geom_raw)
            if alt_geom_ft is not None:
                alt_geom_m = alt_geom_ft * FEET_TO_METERS

    gs_mps: float | None = None
    if "gs_mps" in raw and raw["gs_mps"] is not None:
        gs_val = _parse_finite_float(raw["gs_mps"])
        if gs_val is not None and gs_val >= 0.0:
            gs_mps = gs_val
    elif "gs" in raw and raw["gs"] is not None:
        gs_kn = _parse_finite_float(raw["gs"])
        if gs_kn is not None and gs_kn >= 0.0:
            gs_mps = gs_kn * KNOTS_TO_MPS

    track_raw = raw.get("track_deg") if "track_deg" in raw else raw.get("track")
    track_val = _parse_finite_float(track_raw)
    track_deg = (track_val % 360.0) if (track_val is not None and 0.0 <= track_val <= 360.0) else None

    baro_rate_mps: float | None = None
    if "baro_rate_mps" in raw and raw["baro_rate_mps"] is not None:
        baro_rate_mps = _parse_finite_float(raw["baro_rate_mps"])
    elif "baro_rate" in raw and raw["baro_rate"] is not None:
        baro_rate_fpm = _parse_finite_float(raw["baro_rate"])
        if baro_rate_fpm is not None:
            baro_rate_mps = baro_rate_fpm * FPM_TO_MPS

    nic = _parse_int16(raw.get("nic"))
    nac_p = _parse_int16(raw.get("nac_p"))
    sil = _parse_int16(raw.get("sil"))

    mlat_field = raw.get("mlat")
    is_mlat = bool(raw.get("is_mlat", False)) or raw.get("type") == "mlat" or (
        isinstance(mlat_field, list) and len(mlat_field) > 0
    )

    db_flags = _parse_int(raw.get("dbFlags"))
    is_military_hint = bool(raw.get("is_military_hint", False)) or bool(db_flags is not None and (db_flags & 1))

    gnss_anomaly_flag = (
        bool(raw.get("gnss_anomaly_flag", False))
        or (nic is not None and nic <= 4)
        or (nac_p is not None and nac_p <= 4)
    )

    r5, r8 = compute_h3_cells_uint64(lon, lat)
    return {
        "ts_utc": ts_utc,
        "icao24": icao24,
        "callsign": callsign,
        "registration": registration,
        "aircraft_type": aircraft_type,
        "category": category,
        "lon": lon,
        "lat": lat,
        "on_ground": on_ground,
        "alt_baro_m": alt_baro_m,
        "alt_geom_m": alt_geom_m,
        "gs_mps": gs_mps,
        "track_deg": track_deg,
        "baro_rate_mps": baro_rate_mps,
        "squawk": squawk,
        "nic": nic,
        "nac_p": nac_p,
        "sil": sil,
        "is_mlat": is_mlat,
        "is_military_hint": is_military_hint,
        "source_adapter": str(source_adapter),
        "license_tier": LicenseTier(license_tier).value,
        "gnss_anomaly_flag": gnss_anomaly_flag,
        "h3_r5": r5,
        "h3_r8": r8,
        "bbox": _make_point_bbox(lon, lat),
        "geometry": wkb.dumps(Point(lon, lat)),
    }


def normalize_batch(
    records: list[dict[str, Any]],
    domain: Literal["ais", "adsb"],
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Normalize a batch of raw traffic records with strict per-row exception isolation."""
    if domain not in ("ais", "adsb"):
        raise ValueError(f"Unsupported traffic domain: {domain!r} (expected 'ais' or 'adsb')")

    # Validate caller kwargs upfront so programming errors fail fast instead of silently dropping all rows.
    source_adapter = kwargs["source_adapter"]
    license_tier = LicenseTier(kwargs["license_tier"])

    if domain == "ais":
        privacy_filtered_source = bool(kwargs["privacy_filtered_source"])
        strip_private_class_b = bool(kwargs.get("strip_private_class_b", True))
        extra = set(kwargs) - {"source_adapter", "license_tier", "privacy_filtered_source", "strip_private_class_b"}
    else:
        extra = set(kwargs) - {"source_adapter", "license_tier"}

    if extra:
        raise TypeError(f"Unexpected keyword arguments for domain={domain!r}: {sorted(extra)}")

    valid: list[dict[str, Any]] = []
    dropped = 0
    for rec in records:
        try:
            if domain == "ais":
                norm = normalize_ais_record(
                    rec,
                    source_adapter=source_adapter,
                    license_tier=license_tier,
                    privacy_filtered_source=privacy_filtered_source,
                    strip_private_class_b=strip_private_class_b,
                )
            else:
                norm = normalize_adsb_record(
                    rec,
                    source_adapter=source_adapter,
                    license_tier=license_tier,
                )
        except Exception as exc:
            logger.debug("Dropping malformed %s record during batch normalization: %s", domain, exc)
            dropped += 1
            continue

        if norm is None:
            dropped += 1
        else:
            valid.append(norm)

    return (valid, dropped)
