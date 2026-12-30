"""Dual-CRS, vertical datum, H3 indexing, UUIDv7, and GeoParquet 1.1 utilities."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

import h3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
from shapely import wkb
from shapely.geometry import box

logger = logging.getLogger(__name__)

_UUID7_LOCK = threading.Lock()
_UUID7_LAST_MS = 0
_UUID7_SEQ = 0

_BBOX_STRUCT_TYPE = pa.struct(
    [
        ("xmin", pa.float32()),
        ("ymin", pa.float32()),
        ("xmax", pa.float32()),
        ("ymax", pa.float32()),
    ]
)

# Compact deterministic EGM2008 geoid undulation (N = h_ellip - H_ortho, meters) fallback tables.
# Used strictly when offline PROJ vertical grids (EPSG:3855) are not installed locally.
_NORDIC_LATS: tuple[float, ...] = (56.0, 60.0, 64.0, 68.0, 72.0, 76.0, 80.0)
_NORDIC_LONS: tuple[float, ...] = (0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0)
_NORDIC_EGM2008_M: tuple[tuple[float, ...], ...] = (
    (44.0, 42.0, 36.0, 26.0, 20.0, 15.0, 12.0),  # 56N
    (47.0, 44.0, 38.0, 26.0, 19.0, 15.0, 13.0),  # 60N
    (50.0, 44.0, 36.0, 29.0, 22.0, 18.0, 16.0),  # 64N
    (52.0, 46.0, 39.0, 34.0, 28.0, 24.0, 21.0),  # 68N
    (51.0, 45.0, 38.0, 33.0, 28.0, 25.0, 22.0),  # 72N
    (46.0, 41.0, 35.0, 31.0, 28.0, 25.0, 23.0),  # 76N
    (39.0, 35.0, 32.0, 29.0, 27.0, 24.0, 22.0),  # 80N
)

_GLOBAL_LATS: tuple[float, ...] = (-90.0, -60.0, -30.0, 0.0, 30.0, 45.0, 60.0, 75.0, 90.0)
_GLOBAL_LONS: tuple[float, ...] = (
    -180.0,
    -150.0,
    -120.0,
    -90.0,
    -60.0,
    -30.0,
    0.0,
    30.0,
    60.0,
    90.0,
    120.0,
    150.0,
    180.0,
)
_GLOBAL_EGM2008_M: tuple[tuple[float, ...], ...] = (
    (-30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0),  # -90
    (-40.0, -45.0, -40.0, -10.0, 15.0, 20.0, 25.0, 35.0, 40.0, 10.0, -25.0, -35.0, -40.0),  # -60
    (5.0, -10.0, -15.0, 15.0, 10.0, -10.0, 20.0, 30.0, 10.0, -20.0, -15.0, 25.0, 5.0),  # -30
    (15.0, 5.0, -10.0, 10.0, -15.0, 15.0, 20.0, -15.0, -60.0, -75.0, 55.0, 65.0, 15.0),  # 0
    (-5.0, -20.0, -35.0, -25.0, -45.0, 35.0, 35.0, 20.0, -30.0, -40.0, 10.0, 20.0, -5.0),  # 30
    (-5.0, -10.0, -25.0, -35.0, -20.0, 50.0, 48.0, 30.0, -10.0, -35.0, 20.0, 25.0, -5.0),  # 45
    (10.0, 10.0, -25.0, -45.0, -30.0, 55.0, 47.0, 15.0, -15.0, -25.0, 0.0, 15.0, 10.0),  # 60
    (5.0, 0.0, -15.0, -25.0, 15.0, 45.0, 46.0, 25.0, 10.0, 5.0, -5.0, 5.0, 5.0),  # 75
    (14.0, 14.0, 14.0, 14.0, 14.0, 14.0, 14.0, 14.0, 14.0, 14.0, 14.0, 14.0, 14.0),  # 90
)

_PROJ_GEOID_CHECKED = False
_PROJ_GEOID_TRANSFORMER: Transformer | None = None
_PROJ_GEOID_LOCK = threading.Lock()


def new_uuid7() -> str:
    """Generate an RFC 9562 monotonically ordered UUIDv7 string (36 chars)."""
    global _UUID7_LAST_MS, _UUID7_SEQ
    with _UUID7_LOCK:
        now_ms = time.time_ns() // 1_000_000
        if now_ms > _UUID7_LAST_MS:
            _UUID7_LAST_MS = now_ms
            _UUID7_SEQ = int.from_bytes(os.urandom(2), "big") & 0x0FFF
        else:
            _UUID7_SEQ = (_UUID7_SEQ + 1) & 0x0FFF
            if _UUID7_SEQ == 0:
                _UUID7_LAST_MS += 1
        ts_ms = _UUID7_LAST_MS
        seq = _UUID7_SEQ

    rand_b = int.from_bytes(os.urandom(8), "big") & ((1 << 62) - 1)
    value = (ts_ms << 80) | (0x7 << 76) | (seq << 64) | (0b10 << 62) | rand_b
    return str(uuid.UUID(int=value))


def _validate_bbox(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    min_lon, min_lat, max_lon, max_lat = bbox
    if not all(math.isfinite(v) for v in (min_lon, min_lat, max_lon, max_lat)):
        raise ValueError(f"Non-finite bbox coordinates: {bbox}")
    if not (-180.0 <= min_lon <= max_lon <= 180.0 and -90.0 <= min_lat <= max_lat <= 90.0):
        raise ValueError(f"Invalid OGC:CRS84 bbox bounds: {bbox}")
    return (float(min_lon), float(min_lat), float(max_lon), float(max_lat))


def select_metric_crs(
    bbox: tuple[float, float, float, float],
    region_profile: Literal["nordic", "global"],
) -> str:
    """Select canonical metric CRS: EPSG:25833 for Nordics or local UTM EPSG:326xx/327xx globally."""
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    if region_profile == "nordic":
        return "EPSG:25833"
    if region_profile == "global":
        centroid_lon = (min_lon + max_lon) / 2.0
        centroid_lat = (min_lat + max_lat) / 2.0
        zone = min(max(int(math.floor((centroid_lon + 180.0) / 6.0)) + 1, 1), 60)
        prefix = 32600 if centroid_lat >= 0.0 else 32700
        return f"EPSG:{prefix + zone}"
    raise ValueError(f"Unsupported region_profile: {region_profile!r}")


def snap_grid_origin(x: float, y: float, res_m: float = 10.0) -> tuple[float, float]:
    """Floor-snap metric coordinates (x, y) to integer multiples of res_m."""
    if not math.isfinite(res_m) or res_m <= 0.0:
        raise ValueError(f"res_m must be finite and > 0, got {res_m}")
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"Coordinates must be finite, got ({x}, {y})")
    return (math.floor(x / res_m) * res_m, math.floor(y / res_m) * res_m)


def _bilinear_lookup(
    lon: float,
    lat: float,
    lons: tuple[float, ...],
    lats: tuple[float, ...],
    grid: tuple[tuple[float, ...], ...],
) -> float:
    clamped_lon = min(max(lon, lons[0]), lons[-1])
    clamped_lat = min(max(lat, lats[0]), lats[-1])

    ix = 0
    for i in range(len(lons) - 1):
        if lons[i] <= clamped_lon <= lons[i + 1]:
            ix = i
            break
    iy = 0
    for j in range(len(lats) - 1):
        if lats[j] <= clamped_lat <= lats[j + 1]:
            iy = j
            break

    tx = (clamped_lon - lons[ix]) / (lons[ix + 1] - lons[ix])
    ty = (clamped_lat - lats[iy]) / (lats[iy + 1] - lats[iy])

    v00 = grid[iy][ix]
    v10 = grid[iy][ix + 1]
    v01 = grid[iy + 1][ix]
    v11 = grid[iy + 1][ix + 1]

    v0 = v00 * (1.0 - tx) + v10 * tx
    v1 = v01 * (1.0 - tx) + v11 * tx
    return float(v0 * (1.0 - ty) + v1 * ty)


def _get_offline_proj_geoid_transformer() -> Transformer | None:
    global _PROJ_GEOID_CHECKED, _PROJ_GEOID_TRANSFORMER
    with _PROJ_GEOID_LOCK:
        if _PROJ_GEOID_CHECKED:
            return _PROJ_GEOID_TRANSFORMER
        _PROJ_GEOID_CHECKED = True
        prev_network = pyproj.network.is_network_enabled()
        try:
            pyproj.network.set_network_enabled(False)
            transformer = Transformer.from_crs(
                "EPSG:4979",
                "EPSG:4326+3855",
                always_xy=True,
                allow_ballpark=False,
            )
            definition = (transformer.definition or "").lower()
            if "vgridshift" in definition:
                _PROJ_GEOID_TRANSFORMER = transformer
        except ProjError:
            _PROJ_GEOID_TRANSFORMER = None
        finally:
            pyproj.network.set_network_enabled(prev_network)
        return _PROJ_GEOID_TRANSFORMER


def compute_geoid_undulation_m(lon: float, lat: float) -> float:
    """Compute EGM2008 geoid undulation N (meters, h_ellip - H_ortho) at (lon, lat)."""
    if not (math.isfinite(lon) and math.isfinite(lat)):
        raise ValueError(f"Coordinates must be finite, got ({lon}, {lat})")
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        raise ValueError(f"Coordinates out of range: ({lon}, {lat})")

    transformer = _get_offline_proj_geoid_transformer()
    if transformer is not None:
        try:
            _, _, h_ortho = transformer.transform(lon, lat, 0.0)
            if math.isfinite(h_ortho):
                return float(-h_ortho)
        except ProjError:
            pass

    logger.warning(
        "Offline PROJ EGM2008 vertical grid unavailable; using deterministic bilinear fallback table for (%.4f, %.4f).",
        lon,
        lat,
    )
    if _NORDIC_LONS[0] <= lon <= _NORDIC_LONS[-1] and _NORDIC_LATS[0] <= lat <= _NORDIC_LATS[-1]:
        return _bilinear_lookup(lon, lat, _NORDIC_LONS, _NORDIC_LATS, _NORDIC_EGM2008_M)
    return _bilinear_lookup(lon, lat, _GLOBAL_LONS, _GLOBAL_LATS, _GLOBAL_EGM2008_M)


def compute_h3_cells_uint64(lon: float, lat: float) -> tuple[int, int]:
    """Compute (h3_r5, h3_r8) as unsigned 64-bit integers for (lon, lat)."""
    if not (math.isfinite(lon) and math.isfinite(lat)):
        raise ValueError(f"Coordinates must be finite, got ({lon}, {lat})")
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        raise ValueError(f"Coordinates out of range: ({lon}, {lat})")
    r5 = h3.str_to_int(h3.latlng_to_cell(lat, lon, 5))
    r8 = h3.str_to_int(h3.latlng_to_cell(lat, lon, 8))
    return (r5, r8)


def h3_uint64_to_hex(cell: int) -> str:
    """Convert a uint64 H3 cell integer to its canonical 15-character lowercase hex string."""
    if cell <= 0:
        raise ValueError(f"Invalid H3 uint64 cell: {cell}")
    return h3.int_to_str(cell).lower()


def bbox_to_h3_r5_cover(bbox: tuple[float, float, float, float], k_ring: int = 1) -> list[int]:
    """Return sorted unique uint64 H3 r5 cells covering bbox expanded by k_ring."""
    if k_ring < 0:
        raise ValueError(f"k_ring must be >= 0, got {k_ring}")
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    mid_lon = (min_lon + max_lon) / 2.0
    mid_lat = (min_lat + max_lat) / 2.0

    poly = h3.LatLngPoly(
        [
            (min_lat, min_lon),
            (min_lat, max_lon),
            (max_lat, max_lon),
            (max_lat, min_lon),
        ]
    )
    seed_cells: set[str] = set(h3.polygon_to_cells(poly, 5))
    # Ensure small bboxes (smaller than one r5 hexagon) still capture all boundary and interior cells.
    for sample_lat, sample_lon in (
        (min_lat, min_lon),
        (min_lat, max_lon),
        (max_lat, min_lon),
        (max_lat, max_lon),
        (mid_lat, mid_lon),
        (min_lat, mid_lon),
        (max_lat, mid_lon),
        (mid_lat, min_lon),
        (mid_lat, max_lon),
    ):
        seed_cells.add(h3.latlng_to_cell(sample_lat, sample_lon, 5))

    covered: set[str] = set()
    for cell in seed_cells:
        if k_ring > 0:
            covered.update(h3.grid_disk(cell, k_ring))
        else:
            covered.add(cell)

    return sorted(h3.str_to_int(c) for c in covered)


def bbox_to_wkt(bbox: tuple[float, float, float, float]) -> str:
    """Convert an OGC:CRS84 (min_lon, min_lat, max_lon, max_lat) bbox to Polygon WKT."""
    min_lon, min_lat, max_lon, max_lat = _validate_bbox(bbox)
    return box(min_lon, min_lat, max_lon, max_lat).wkt


def compute_alt_msl_m(
    alt_geom_m: float | None,
    alt_baro_m: float | None,
    geoid_undulation_m: float,
) -> float:
    """Compute orthometric MSL altitude: COALESCE(alt_geom_m - geoid_undulation_m, alt_baro_m, 0.0)."""
    if alt_geom_m is not None and math.isfinite(alt_geom_m):
        return float(alt_geom_m - geoid_undulation_m)
    if alt_baro_m is not None and math.isfinite(alt_baro_m):
        return float(alt_baro_m)
    return 0.0


def write_geoparquet_1_1(
    table: pa.Table,
    path: Path,
    geometry_column: str = "geometry",
    crs: str = "OGC:CRS84",
) -> Path:
    """Write a PyArrow table atomically as GeoParquet 1.1.0 with float32 bbox covering and Zstd-3."""
    if geometry_column not in table.column_names:
        raise ValueError(f"Geometry column {geometry_column!r} not found in table columns {table.column_names}")

    geom_values = table[geometry_column].to_pylist()
    geom_types: set[str] = set()
    bbox_rows: list[dict[str, float] | None] = []
    overall_xmin = math.inf
    overall_ymin = math.inf
    overall_xmax = -math.inf
    overall_ymax = -math.inf

    for raw_wkb in geom_values:
        if raw_wkb is None:
            bbox_rows.append(None)
            continue
        geom = wkb.loads(bytes(raw_wkb))
        if geom.is_empty:
            bbox_rows.append(None)
            continue
        geom_types.add(geom.geom_type)
        xmin, ymin, xmax, ymax = geom.bounds
        overall_xmin = min(overall_xmin, xmin)
        overall_ymin = min(overall_ymin, ymin)
        overall_xmax = max(overall_xmax, xmax)
        overall_ymax = max(overall_ymax, ymax)
        bbox_rows.append(
            {
                "xmin": float(np.float32(xmin)),
                "ymin": float(np.float32(ymin)),
                "xmax": float(np.float32(xmax)),
                "ymax": float(np.float32(ymax)),
            }
        )

    out_table = table
    if "bbox" not in out_table.column_names:
        bbox_array = pa.array(bbox_rows, type=_BBOX_STRUCT_TYPE)
        geom_idx = out_table.schema.get_field_index(geometry_column)
        out_table = out_table.add_column(geom_idx, "bbox", bbox_array)
    elif out_table.schema.field("bbox").type != _BBOX_STRUCT_TYPE:
        bbox_idx = out_table.schema.get_field_index("bbox")
        out_table = out_table.set_column(bbox_idx, "bbox", out_table["bbox"].cast(_BBOX_STRUCT_TYPE))

    col_meta: dict[str, object] = {
        "encoding": "WKB",
        "geometry_types": sorted(geom_types),
        "crs": CRS.from_user_input(crs).to_json_dict(),
        "covering": {
            "bbox": {
                "xmin": ["bbox", "xmin"],
                "ymin": ["bbox", "ymin"],
                "xmax": ["bbox", "xmax"],
                "ymax": ["bbox", "ymax"],
            }
        },
    }
    if math.isfinite(overall_xmin):
        col_meta["bbox"] = [overall_xmin, overall_ymin, overall_xmax, overall_ymax]

    geo_metadata = {
        "version": "1.1.0",
        "primary_column": geometry_column,
        "columns": {geometry_column: col_meta},
    }

    existing_meta = dict(out_table.schema.metadata or {})
    existing_meta[b"geo"] = json.dumps(geo_metadata, separators=(",", ":")).encode("utf-8")
    out_table = out_table.replace_schema_metadata(existing_meta)

    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.name}.", suffix=".tmp", dir=target_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(out_table, tmp_path, compression="zstd", compression_level=3)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return target_path
