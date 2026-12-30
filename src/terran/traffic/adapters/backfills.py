"""Historical AIS backfill ingesters for Kystverket HAIS Parquet and DMA CSV zips (Spec §6.2 & §6.6 #4)."""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from shapely import wkb

from terran.config import LicenseTier, Settings
from terran.db.duckdb_client import AIS_TRACK_SCHEMA
from terran.db.repositories import AoiRecord
from terran.geo_utils import write_geoparquet_1_1
from terran.traffic.normalize import normalize_batch

__all__ = [
    "ingest_dma_csv_zip",
    "ingest_hais_parquet",
]

_DMA_SHIP_TYPE_NAME_MAP: dict[str, int] = {
    "fishing": 30,
    "towing": 31,
    "dredging": 33,
    "diving": 34,
    "military": 35,
    "sailing": 36,
    "pleasure": 37,
    "hsc": 40,
    "pilot": 50,
    "sar": 51,
    "tug": 52,
    "port tender": 53,
    "law enforcement": 55,
    "passenger": 60,
    "cargo": 70,
    "tanker": 80,
}

_RICHNESS_FIELDS: tuple[str, ...] = (
    "imo",
    "vessel_name",
    "ship_type_code",
    "sog_mps",
    "cog_deg",
    "heading_deg",
    "rot_deg_min",
    "nav_status",
    "length_m",
    "draught_m",
)


def _in_bbox(lon: Any, lat: Any, bbox: tuple[float, float, float, float]) -> bool:
    if lon is None or lat is None:
        return False
    try:
        x = float(lon)
        y = float(lat)
    except (TypeError, ValueError):
        return False
    min_lon, min_lat, max_lon, max_lat = bbox
    return min_lon <= x <= max_lon and min_lat <= y <= max_lat


def _parse_dma_timestamp(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    for fmt in ("%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S.%f"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(iso)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except ValueError:
        return None


def _parse_dma_ship_type(raw: str | None) -> int | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("undefined", "unknown", "other"):
        return None
    try:
        return int(cleaned)
    except ValueError:
        return _DMA_SHIP_TYPE_NAME_MAP.get(cleaned.lower())


def _clean_dma_unknown(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("unknown", "undefined", "null", "na", "n/a"):
        return None
    return cleaned


def _row_richness(row: dict[str, Any]) -> int:
    return sum(1 for field in _RICHNESS_FIELDS if row.get(field) is not None)


def _staging_prefix(rows: list[dict[str, Any]]) -> str:
    if rows and isinstance(rows[0].get("ts_utc"), datetime):
        return rows[0]["ts_utc"].astimezone(UTC).strftime("%Y%m%d_%H")
    return datetime.now(UTC).strftime("%Y%m%d_%H")


def ingest_hais_parquet(
    parquet_path: Path,
    aoi: AoiRecord,
    settings: Settings,
) -> Path:
    """Ingest a Kystverket HAIS historical Parquet export filtered to `aoi.bbox` into staging GeoParquet 1.1."""
    table = pq.read_table(parquet_path)
    bbox = aoi.bbox
    candidates: list[dict[str, Any]] = []

    for row in table.to_pylist():
        lon = row.get("lon") if "lon" in row else row.get("longitude")
        lat = row.get("lat") if "lat" in row else row.get("latitude")
        if (lon is None or lat is None) and row.get("geometry") is not None:
            try:
                geom = wkb.loads(bytes(row["geometry"]))
                if not geom.is_empty:
                    lon, lat = geom.x, geom.y
            except Exception:
                continue
        if not _in_bbox(lon, lat, bbox):
            continue

        ts_val = (
            row.get("ts_utc")
            or row.get("date_time_utc")
            or row.get("timestamp")
            or row.get("msgtime")
        )
        raw_rec: dict[str, Any] = {
            "ts_utc": ts_val,
            "mmsi": row.get("mmsi"),
            "imo": row.get("imo"),
            "vessel_name": row.get("vessel_name") if "vessel_name" in row else row.get("name"),
            "ship_type_code": row.get("ship_type_code") if "ship_type_code" in row else row.get("ship_type"),
            "ais_class": row.get("ais_class") or "UNKNOWN",
            "lon": lon,
            "lat": lat,
            "sog_mps": row.get("sog_mps"),
            "sog_kn": row.get("sog_kn") if "sog_kn" in row else row.get("sog"),
            "cog_deg": row.get("cog_deg") if "cog_deg" in row else row.get("cog"),
            "heading_deg": (
                row.get("heading_deg")
                if "heading_deg" in row
                else (row.get("true_heading") if "true_heading" in row else row.get("heading"))
            ),
            "rot_deg_min": row.get("rot_deg_min") if "rot_deg_min" in row else row.get("rot"),
            "nav_status": (
                row.get("nav_status") if "nav_status" in row else row.get("navigational_status")
            ),
            "length_m": row.get("length_m") if "length_m" in row else row.get("length"),
            "draught_m": row.get("draught_m") if "draught_m" in row else row.get("draught"),
        }
        candidates.append(raw_rec)

    valid_rows, _ = normalize_batch(
        candidates,
        "ais",
        source_adapter="hais",
        license_tier=LicenseTier.PERMISSIVE,
        privacy_filtered_source=True,
        strip_private_class_b=settings.strip_private_class_b,
    )

    out_table = (
        pa.Table.from_pylist(valid_rows, schema=AIS_TRACK_SCHEMA)
        if valid_rows
        else AIS_TRACK_SCHEMA.empty_table()
    )
    out_path = settings.tracks_staging_dir / "ais" / f"{_staging_prefix(valid_rows)}_hais_{aoi.slug}.parquet"
    return write_geoparquet_1_1(out_table, out_path)


def ingest_dma_csv_zip(
    zip_path: Path,
    aoi: AoiRecord,
    settings: Settings,
) -> Path:
    """Ingest a Danish Maritime Authority (DMA) daily CSV zip into staging GeoParquet 1.1.

    Filters to `aoi.bbox`, hard-drops private Class B leisure vessels under
    `settings.strip_private_class_b`, and deduplicates simultaneous multi-station
    `(mmsi, ts_utc)` pings keeping the richest row (Spec §6.6 #4).
    """
    bbox = aoi.bbox
    candidates: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [name for name in sorted(zf.namelist()) if name.lower().endswith(".csv")]
        for member in csv_members:
            with zf.open(member, "r") as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8-sig", errors="replace", newline="")
                reader = csv.DictReader(text_stream)
                for row in reader:
                    lowered = {k.strip().lstrip("#").strip().lower(): v for k, v in row.items() if k is not None}
                    lon = lowered.get("longitude") or lowered.get("lon")
                    lat = lowered.get("latitude") or lowered.get("lat")
                    if not _in_bbox(lon, lat, bbox):
                        continue

                    ts_dt = _parse_dma_timestamp(lowered.get("timestamp") or lowered.get("ts_utc"))
                    if ts_dt is None:
                        continue

                    candidates.append(
                        {
                            "ts_utc": ts_dt,
                            "mmsi": lowered.get("mmsi"),
                            "imo": _clean_dma_unknown(lowered.get("imo")),
                            "vessel_name": _clean_dma_unknown(lowered.get("name") or lowered.get("vessel_name")),
                            "ship_type_code": _parse_dma_ship_type(
                                lowered.get("ship type") or lowered.get("ship_type_code")
                            ),
                            "ais_class": lowered.get("type of mobile") or lowered.get("ais_class") or "UNKNOWN",
                            "lon": lon,
                            "lat": lat,
                            "sog_kn": lowered.get("sog") or lowered.get("sog_kn"),
                            "cog_deg": lowered.get("cog") or lowered.get("cog_deg"),
                            "heading_deg": lowered.get("heading") or lowered.get("heading_deg"),
                            "rot_deg_min": lowered.get("rot") or lowered.get("rot_deg_min"),
                            "nav_status": lowered.get("navigational status") or lowered.get("nav_status"),
                            "length_m": lowered.get("length") or lowered.get("length_m"),
                            "draught_m": lowered.get("draught") or lowered.get("draught_m"),
                        }
                    )

    valid_rows, _ = normalize_batch(
        candidates,
        "ais",
        source_adapter="dma",
        license_tier=LicenseTier.PERMISSIVE,
        privacy_filtered_source=False,
        strip_private_class_b=settings.strip_private_class_b,
    )

    # Deduplicate simultaneous multi-station (mmsi, ts_utc) rows keeping the richest row
    best_by_key: dict[tuple[int, datetime], dict[str, Any]] = {}
    for rec in valid_rows:
        key = (int(rec["mmsi"]), rec["ts_utc"])
        existing = best_by_key.get(key)
        if existing is None or _row_richness(rec) > _row_richness(existing):
            best_by_key[key] = rec

    deduped = sorted(best_by_key.values(), key=lambda r: (r["ts_utc"], r["mmsi"]))
    out_table = (
        pa.Table.from_pylist(deduped, schema=AIS_TRACK_SCHEMA)
        if deduped
        else AIS_TRACK_SCHEMA.empty_table()
    )
    out_path = settings.tracks_staging_dir / "ais" / f"{_staging_prefix(deduped)}_dma_{aoi.slug}.parquet"
    return write_geoparquet_1_1(out_table, out_path)
