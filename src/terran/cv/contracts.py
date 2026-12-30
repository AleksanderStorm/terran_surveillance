"""Pluggable CV detector contracts, COG writer, change-mask vectorizer, and Zarr grid helpers (Spec §9.1–§9.2)."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa
import rasterio
import rasterio.features
import zarr
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine
from shapely import transform as shapely_transform
from shapely import wkb
from shapely.geometry import shape

from terran.config import POSITIVE_CHANGE_LABELS
from terran.geo_utils import compute_h3_cells_uint64, new_uuid7

_BBOX_STRUCT_TYPE = pa.struct(
    [
        ("xmin", pa.float32()),
        ("ymin", pa.float32()),
        ("xmax", pa.float32()),
        ("ymax", pa.float32()),
    ]
)

RAW_EVENTS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("event_id", pa.string(), nullable=False),
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("aoi_id", pa.string(), nullable=False),
        pa.field("detector_name", pa.string(), nullable=False),
        pa.field("t0_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("t1_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("orbit_direction", pa.string(), nullable=False),
        pa.field("confidence", pa.float32(), nullable=False),
        pa.field("change_type_pred", pa.string(), nullable=False),
        pa.field("area_m2", pa.float64(), nullable=False),
        pa.field("event_elev_m", pa.float32(), nullable=False),
        pa.field("features_json", pa.string(), nullable=True),
        pa.field("h3_r5", pa.uint64(), nullable=False),
        pa.field("h3_r8", pa.uint64(), nullable=False),
        pa.field("bbox", _BBOX_STRUCT_TYPE, nullable=False),
        pa.field("geometry", pa.binary(), nullable=False),
    ]
)


@dataclass(frozen=True)
class DetectorSpec:
    """Static metadata describing a pluggable CV change detector (Spec §9.2)."""

    name: str
    tier: Literal[1, 2, 3]
    version: str
    required_modalities: tuple[str, ...]
    orbit_policy: Literal["separate_orbit_and_catalog", "optical_only", "multimodal_fused"]
    requires_gpu: bool
    license_tier: Literal["PERMISSIVE", "SHARE_ALIKE_ODBL", "NON_COMMERCIAL"]


@dataclass(frozen=True)
class DetectorContext:
    """Per-run execution context supplied to ChangeDetector.run() (Spec §9.2)."""

    run_id: str
    aoi_id: str
    aoi_slug: str
    metric_crs: str
    zarr_uri: str
    source_catalog: str
    orbit_direction: Literal["ASCENDING", "DESCENDING", "OPTICAL", "FUSED"]
    relative_orbit: int | None
    t0_utc: str
    t1_utc: str
    output_dir: Path
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectorResult:
    """Immutable artifact bundle produced by ChangeDetector.run() (Spec §9.2)."""

    score_cog_path: Path
    mask_cog_path: Path
    raw_events_parquet_path: Path
    sar_change_pair_cog_path: Path | None
    embeddings_parquet_path: Path | None
    metrics: dict[str, Any]


@runtime_checkable
class ChangeDetector(Protocol):
    """Unified interface for Tier 1, Tier 2, and Tier 3 change detectors (Spec §9.2)."""

    spec: DetectorSpec

    def run(self, ctx: DetectorContext) -> DetectorResult: ...


def parse_utc_iso(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    text = ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def open_cube_root(zarr_uri: str) -> zarr.Group:
    """Open a local Zarr v3 ARD cube read-only with zarrs enabled when installed."""
    if importlib.util.find_spec("zarrs") is not None:
        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
    cube_path = Path(zarr_uri)
    if not cube_path.exists():
        raise FileNotFoundError(f"Zarr ARD cube not found: {cube_path}")
    return zarr.open_group(store=zarr.storage.LocalStore(cube_path), mode="r")


def cube_grid_transform_and_elev(
    root: zarr.Group,
    height: int,
    width: int,
) -> tuple[Affine, np.ndarray]:
    """Derive north-up Affine transform and static elevation array from an ARD cube root."""
    origin_x = float(root.attrs.get("grid_origin_x", 0.0))
    origin_y = float(root.attrs.get("grid_origin_y", 0.0))
    res = float(root.attrs.get("grid_res_m", 10.0))
    transform = Affine(res, 0.0, origin_x, 0.0, -res, origin_y + height * res)

    if "static_terrain" in root:
        st = root["static_terrain"]
        if st.ndim == 3 and st.shape[0] >= 1 and st.shape[1:] == (height, width):
            return transform, np.asarray(st[0], dtype=np.float32)

    return transform, np.zeros((height, width), dtype=np.float32)


def safe_nanmedian_axis0(stack: np.ndarray) -> np.ndarray:
    """Compute pixel-wise nanmedian along axis 0 without emitting All-NaN RuntimeWarnings."""
    arr = np.asarray(stack, dtype=np.float32)
    any_valid = np.any(np.isfinite(arr), axis=0)
    if not np.any(any_valid):
        return np.full(arr.shape[1:], np.nan, dtype=np.float32)
    out = np.full(arr.shape[1:], np.nan, dtype=np.float32)
    valid_cols = arr[:, any_valid]
    out[any_valid] = np.nanmedian(valid_cols, axis=0).astype(np.float32)
    return out


def safe_nanmean_std_axis0(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pixel-wise nanmean and nanstd along axis 0 without All-NaN RuntimeWarnings."""
    arr = np.asarray(stack, dtype=np.float32)
    any_valid = np.any(np.isfinite(arr), axis=0)
    mean_out = np.full(arr.shape[1:], np.nan, dtype=np.float32)
    std_out = np.full(arr.shape[1:], np.nan, dtype=np.float32)
    if np.any(any_valid):
        valid_cols = arr[:, any_valid]
        mean_out[any_valid] = np.nanmean(valid_cols, axis=0).astype(np.float32)
        std_out[any_valid] = np.nanstd(valid_cols, axis=0).astype(np.float32)
    return mean_out, std_out


def write_cog(
    arr: np.ndarray,
    path: Path,
    transform: Affine,
    crs: str,
    nodata: float | int,
    band_descriptions: tuple[str, ...] | None = None,
) -> Path:
    """Atomically write a tiled GeoTIFF with internal [2, 4, 8] overviews."""
    data = np.asarray(arr)
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    elif data.ndim != 3:
        raise ValueError(f"write_cog expects 2D (H, W) or 3D (C, H, W) array, got shape {data.shape}")

    count, height, width = data.shape
    if band_descriptions is not None and len(band_descriptions) != count:
        raise ValueError(
            f"band_descriptions length ({len(band_descriptions)}) must match band count ({count})"
        )

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tif", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    is_int = np.issubdtype(data.dtype, np.integer)
    resampling = Resampling.nearest if is_int else Resampling.average
    overview_factors = [f for f in (2, 4, 8) if min(height, width) // f >= 1]

    try:
        with rasterio.open(
            tmp_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=count,
            dtype=str(data.dtype),
            crs=crs,
            transform=transform,
            nodata=nodata,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
        ) as dst:
            dst.write(data)
            if band_descriptions is not None:
                for idx, desc in enumerate(band_descriptions, start=1):
                    dst.set_band_description(idx, desc)
            if overview_factors:
                dst.build_overviews(overview_factors, resampling)
                dst.update_tags(ns="rio_overview", resampling=resampling.name)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return target


def vectorize_change_mask(
    mask: np.ndarray,
    score: np.ndarray,
    transform: Affine,
    metric_crs: str,
    *,
    run_id: str,
    aoi_id: str,
    detector_name: str,
    t0_utc: str,
    t1_utc: str,
    orbit_direction: str,
    static_elev: np.ndarray,
    min_area_m2: float = 300.0,
    simplify_m: float = 2.0,
    default_change_type: str = "other_change",
) -> pa.Table:
    """Vectorize mask==1 polygons, filter min_area_m2, sample elevation, and reproject to OGC:CRS84."""
    if default_change_type not in POSITIVE_CHANGE_LABELS:
        raise ValueError(
            f"default_change_type must be in {POSITIVE_CHANGE_LABELS}, got {default_change_type!r}"
        )

    mask_u8 = np.asarray(mask, dtype=np.uint8)
    score_f32 = np.asarray(score, dtype=np.float32)
    elev_f32 = np.asarray(static_elev, dtype=np.float32)
    if mask_u8.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask_u8.shape}")
    if score_f32.shape != mask_u8.shape:
        raise ValueError(f"score shape {score_f32.shape} must match mask shape {mask_u8.shape}")
    if elev_f32.shape != mask_u8.shape:
        raise ValueError(f"static_elev shape {elev_f32.shape} must match mask shape {mask_u8.shape}")

    t0_dt = parse_utc_iso(t0_utc)
    t1_dt = parse_utc_iso(t1_utc)
    transformer = Transformer.from_crs(metric_crs, "OGC:CRS84", always_xy=True)

    rows: dict[str, list[Any]] = {field.name: [] for field in RAW_EVENTS_SCHEMA}

    change_bool = mask_u8 == 1
    if np.any(change_bool):
        height, width = mask_u8.shape
        for geom_dict, val in rasterio.features.shapes(
            mask_u8,
            mask=change_bool,
            connectivity=4,
            transform=transform,
        ):
            if int(val) != 1:
                continue
            poly_metric = shape(geom_dict)
            if poly_metric.is_empty:
                continue
            area_m2 = float(poly_metric.area)
            if area_m2 < float(min_area_m2):
                continue

            # Sample score & elevation on the unsimplified metric footprint pixels
            inside = (
                rasterio.features.rasterize(
                    [(poly_metric, 1)],
                    out_shape=(height, width),
                    transform=transform,
                    fill=0,
                    dtype=np.uint8,
                )
                == 1
            )
            pixel_count = int(np.count_nonzero(inside))
            finite_scores = score_f32[inside & np.isfinite(score_f32)]
            if finite_scores.size > 0:
                mean_score = float(np.mean(finite_scores))
                max_score = float(np.max(finite_scores))
            else:
                mean_score = 0.0
                max_score = 0.0
            confidence = float(np.clip(mean_score, 0.0, 1.0))

            finite_elev = elev_f32[inside & np.isfinite(elev_f32)]
            event_elev_m = float(np.median(finite_elev)) if finite_elev.size > 0 else 0.0

            poly_out_metric = (
                poly_metric.simplify(float(simplify_m), preserve_topology=True)
                if simplify_m > 0.0
                else poly_metric
            )
            if poly_out_metric.is_empty or not poly_out_metric.is_valid:
                poly_out_metric = poly_metric

            def _reproject_coords(coords: np.ndarray) -> np.ndarray:
                xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
                return np.column_stack([xs, ys])

            geom_wgs84 = shapely_transform(poly_out_metric, _reproject_coords)
            centroid = geom_wgs84.centroid
            h3_r5, h3_r8 = compute_h3_cells_uint64(float(centroid.x), float(centroid.y))
            xmin, ymin, xmax, ymax = geom_wgs84.bounds

            rows["event_id"].append(new_uuid7())
            rows["run_id"].append(run_id)
            rows["aoi_id"].append(aoi_id)
            rows["detector_name"].append(detector_name)
            rows["t0_utc"].append(t0_dt)
            rows["t1_utc"].append(t1_dt)
            rows["orbit_direction"].append(orbit_direction)
            rows["confidence"].append(np.float32(confidence))
            rows["change_type_pred"].append(default_change_type)
            rows["area_m2"].append(area_m2)
            rows["event_elev_m"].append(np.float32(event_elev_m))
            rows["features_json"].append(
                json.dumps(
                    {
                        "mean_score": round(mean_score, 6),
                        "max_score": round(max_score, 6),
                        "pixel_count": pixel_count,
                    },
                    sort_keys=True,
                )
            )
            rows["h3_r5"].append(h3_r5)
            rows["h3_r8"].append(h3_r8)
            rows["bbox"].append(
                {
                    "xmin": float(np.float32(xmin)),
                    "ymin": float(np.float32(ymin)),
                    "xmax": float(np.float32(xmax)),
                    "ymax": float(np.float32(ymax)),
                }
            )
            rows["geometry"].append(wkb.dumps(geom_wgs84))

    arrays = [pa.array(rows[f.name], type=f.type) for f in RAW_EVENTS_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=RAW_EVENTS_SCHEMA)
