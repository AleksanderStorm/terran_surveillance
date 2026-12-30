"""Zarr v3 time=1 sharded ARD cube builder, S2 BOA offset normalization, OmniCloudMask, and S1 RTC isolation."""

from __future__ import annotations

import importlib.util
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import odc.stac
import xarray as xr
import zarr
import zarr.codecs

from terran.config import Settings
from terran.db.repositories import AoiRecord, CubeSliceRecord, TerranRepository
from terran.eo.stac import S2_ALL_12_BANDS
from terran.geo_utils import new_uuid7

STATIC_TERRAIN_VARS: tuple[str, ...] = (
    "elev_egm2008_m",
    "slope_deg",
    "aspect_deg",
    "water_mask",
    "bathy_lat_m",
)

_S2_NODATA: int = 65535
_S1_NODATA: int = -32768
_MASK_NODATA: int = 255
_ALPHAEARTH_NODATA: int = -128
_S1_VALID_ORBITS: dict[str, str] = {
    "ASCENDING": "asc",
    "DESCENDING": "desc",
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _enable_zarrs_codec_pipeline() -> None:
    if importlib.util.find_spec("zarrs") is not None:
        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})


def _zstd_level3() -> zarr.codecs.ZstdCodec:
    return zarr.codecs.ZstdCodec(level=3)


def _align_axis_to_origin(coords: np.ndarray, origin: float, res: float) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.size == 0:
        return arr
    snapped_first = origin + math.floor((float(arr[0]) - origin) / res + 0.5) * res
    shift = snapped_first - float(arr[0])
    return arr + shift


def load_stac_item_to_aoi_grid(
    item: Any,
    aoi: AoiRecord,
    bands: tuple[str, ...],
) -> xr.Dataset:
    """Load STAC item bands via odc-stac onto the AOI's snapped metric grid."""
    items_arg = list(item) if isinstance(item, (list, tuple)) else [item]
    bbox = tuple(float(v) for v in json.loads(aoi.bbox_json))
    ds = odc.stac.load(
        items_arg,
        bands=list(bands),
        crs=aoi.metric_crs,
        resolution=aoi.grid_res_m,
        bbox=bbox,
        groupby="solar_day",
    )

    coord_updates: dict[str, np.ndarray] = {}
    if "x" in ds.coords and ds.coords["x"].size > 0:
        coord_updates["x"] = _align_axis_to_origin(
            ds.coords["x"].to_numpy(),
            aoi.grid_origin_x,
            aoi.grid_res_m,
        )
    if "y" in ds.coords and ds.coords["y"].size > 0:
        coord_updates["y"] = _align_axis_to_origin(
            ds.coords["y"].to_numpy(),
            aoi.grid_origin_y,
            aoi.grid_res_m,
        )
    if coord_updates:
        ds = ds.assign_coords(coord_updates)

    ds.attrs.update(
        {
            "crs": aoi.metric_crs,
            "grid_origin_x": aoi.grid_origin_x,
            "grid_origin_y": aoi.grid_origin_y,
            "grid_res_m": aoi.grid_res_m,
        }
    )
    return ds


def normalize_s2_boa_offset(
    raw_dn: np.ndarray,
    *,
    is_collection1: bool = True,
    processing_baseline: float | None = None,
    stac_offset: float | None = None,
) -> np.ndarray:
    """Normalize Sentinel-2 L2A DN to uint16 [0..10000] (nodata=65535) without uint16 underflow.

    Preserves raw pixel 0 as 65535 nodata, subtracts +1000 BOA_ADD_OFFSET for Collection 1
    and PB >= 4.00 (preferring explicit STAC raster:bands offset when supplied), and clamps
    valid low-reflectance water/shadow pixels (DN 1..999) cleanly to 0.
    """
    arr = np.asarray(raw_dn)
    if np.issubdtype(arr.dtype, np.floating):
        nodata = (~np.isfinite(arr)) | (arr == 0)
        work = np.where(nodata, 0, np.rint(arr)).astype(np.int32)
    else:
        nodata = arr == 0
        work = arr.astype(np.int32)

    if stac_offset is not None:
        work += round(float(stac_offset) * 10000)
    elif is_collection1 or (processing_baseline is not None and processing_baseline >= 4.0):
        work -= 1000

    out = np.clip(work, 0, 10000).astype(np.uint16)
    out[nodata] = np.uint16(_S2_NODATA)
    return out


def compute_omni_mask(
    bands_12: np.ndarray,
    scl: np.ndarray | None = None,
) -> np.ndarray:
    """Compute cloud/shadow mask (0=clear, 1=thick, 2=thin, 3=shadow, 255=nodata).

    Invokes `omnicloudmask.predict_from_array` on (R=B04, G=B03, NIR=B08) when the optional
    `ml` extra is installed; otherwise falls back deterministically to ESA SCL mapping.
    """
    bands = np.asarray(bands_12)
    if bands.ndim != 3 or bands.shape[0] != 12:
        raise ValueError(f"Expected bands_12 shape (12, H, W), got {bands.shape}")

    height, width = bands.shape[1], bands.shape[2]
    scl_arr: np.ndarray | None = None
    if scl is not None:
        scl_arr = np.asarray(scl, dtype=np.uint8)
        if scl_arr.shape != (height, width):
            raise ValueError(f"Expected scl shape {(height, width)}, got {scl_arr.shape}")

    try:
        import omnicloudmask  # type: ignore[import-not-found]
    except ImportError:
        omnicloudmask = None

    if omnicloudmask is not None and hasattr(omnicloudmask, "predict_from_array"):
        # Band order in S2_ALL_12_BANDS: idx 3 = B04 (R), idx 2 = B03 (G), idx 7 = B08 (NIR)
        rg_nir = bands[[3, 2, 7]]
        pred = np.asarray(omnicloudmask.predict_from_array(rg_nir))
        if pred.ndim == 3 and pred.shape[0] == 1:
            pred = pred[0]
        mask = pred.astype(np.uint8)
        nodata_px = (bands == _S2_NODATA).all(axis=0)
        if scl_arr is not None:
            nodata_px |= (scl_arr == 0) | (scl_arr == _MASK_NODATA)
        mask[nodata_px] = np.uint8(_MASK_NODATA)
        return mask

    mask = np.zeros((height, width), dtype=np.uint8)
    if scl_arr is not None:
        mask[(scl_arr == 8) | (scl_arr == 9)] = np.uint8(1)
        mask[scl_arr == 10] = np.uint8(2)
        mask[scl_arr == 3] = np.uint8(3)
        mask[(scl_arr == 0) | (scl_arr == _MASK_NODATA)] = np.uint8(_MASK_NODATA)
        return mask

    nodata_px = (bands == _S2_NODATA).all(axis=0)
    mask[nodata_px] = np.uint8(_MASK_NODATA)
    return mask


def quantize_s1_db_int16(gamma0: np.ndarray, *, is_linear: bool = True) -> np.ndarray:
    """Quantize Sentinel-1 Gamma0 backscatter into int16 (dB * 100, nodata=-32768)."""
    arr = np.asarray(gamma0, dtype=np.float64)
    if is_linear:
        nodata = (~np.isfinite(arr)) | (arr <= 0.0)
        safe_lin = np.where(nodata, 1.0, arr)
        db = 10.0 * np.log10(safe_lin)
    else:
        nodata = ~np.isfinite(arr)
        db = np.where(nodata, 0.0, arr)

    scaled = np.rint(db * 100.0)
    clipped = np.clip(scaled, -32767.0, 32767.0).astype(np.int16)
    clipped[nodata] = np.int16(_S1_NODATA)
    return clipped


def dequantize_s1_int16_db(arr: np.ndarray) -> np.ndarray:
    """Dequantize int16 (dB * 100, nodata=-32768) back to float32 dB with NaN nodata."""
    raw = np.asarray(arr)
    out = raw.astype(np.float32) / np.float32(100.0)
    out[raw == _S1_NODATA] = np.nan
    return out


def s1_group_path(
    source_catalog: str,
    orbit_direction: Literal["ASCENDING", "DESCENDING"],
    relative_orbit: int,
) -> str:
    """Build canonical catalog/orbit/relative-orbit isolated Zarr group path for Sentinel-1 RTC."""
    catalog = source_catalog.strip().lower()
    if not catalog or "/" in catalog:
        raise ValueError(f"Invalid source_catalog: {source_catalog!r}")
    if orbit_direction not in _S1_VALID_ORBITS:
        raise ValueError(
            f"orbit_direction must be 'ASCENDING' or 'DESCENDING', got {orbit_direction!r}"
        )
    if isinstance(relative_orbit, bool) or not isinstance(relative_orbit, int) or relative_orbit <= 0:
        raise ValueError(f"relative_orbit must be a positive integer, got {relative_orbit!r}")
    prefix = _S1_VALID_ORBITS[orbit_direction]
    return f"s1_rtc/{catalog}/{prefix}_rel{relative_orbit:03d}"


class ArdCubeBuilder:
    """Builds and updates per-AOI Zarr v3 time=1 sharded ARD cubes and SQLite cube_slices rows."""

    def __init__(self, settings: Settings, repo: TerranRepository) -> None:
        self.settings = settings
        self.repo = repo
        _enable_zarrs_codec_pipeline()

    def _cube_path(self, aoi: AoiRecord) -> Path:
        return self.settings.cubes_dir / f"{aoi.slug}.zarr"

    def _open_root(self, aoi: AoiRecord) -> tuple[Path, zarr.Group]:
        cube_path = self._cube_path(aoi)
        cube_path.parent.mkdir(parents=True, exist_ok=True)
        store = zarr.storage.LocalStore(cube_path)
        root = zarr.open_group(store=store, mode="a", zarr_format=3)
        return cube_path, root

    def _grid_coords(self, aoi: AoiRecord, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        res = float(aoi.grid_res_m)
        y_coords = aoi.grid_origin_y + np.arange(height - 1, -1, -1, dtype=np.float64) * res
        x_coords = aoi.grid_origin_x + np.arange(width, dtype=np.float64) * res
        return y_coords, x_coords

    def ensure_cube_structure(self, aoi: AoiRecord) -> Path:
        """Create or update the AOI's Zarr v3 root and top-level modality groups idempotently."""
        cube_path, root = self._open_root(aoi)
        root.attrs.update(
            {
                "aoi_id": aoi.aoi_id,
                "aoi_slug": aoi.slug,
                "metric_crs": aoi.metric_crs,
                "grid_origin_x": float(aoi.grid_origin_x),
                "grid_origin_y": float(aoi.grid_origin_y),
                "grid_res_m": float(aoi.grid_res_m),
                "geoid_undulation_m": float(aoi.geoid_undulation_m),
                "bbox": list(aoi.bbox),
            }
        )
        s2_grp = root.require_group("s2_l2a")
        s2_grp.attrs.update(
            {
                "bands": list(S2_ALL_12_BANDS),
                "crs": aoi.metric_crs,
                "scale": 1e-4,
                "nodata": _S2_NODATA,
            }
        )
        root.require_group("s1_rtc")
        return cube_path

    def append_s2_slice(
        self,
        aoi: AoiRecord,
        acquisition_utc: str,
        bands_12_raw: np.ndarray,
        scl: np.ndarray,
        *,
        solar_zenith_deg: float,
        omni_mask: np.ndarray | None = None,
        is_collection1: bool = True,
        processing_baseline: float | None = None,
    ) -> CubeSliceRecord:
        """Normalize and append a Sentinel-2 L2A 12-band slice + sibling omni_mask/scl arrays."""
        raw = np.asarray(bands_12_raw)
        if raw.ndim != 3 or raw.shape[0] != 12:
            raise ValueError(f"Expected bands_12_raw shape (12, H, W), got {raw.shape}")
        height, width = raw.shape[1], raw.shape[2]

        scl_u8 = np.asarray(scl, dtype=np.uint8)
        if scl_u8.shape != (height, width):
            raise ValueError(f"Expected scl shape {(height, width)}, got {scl_u8.shape}")

        bands_norm = normalize_s2_boa_offset(
            raw,
            is_collection1=is_collection1,
            processing_baseline=processing_baseline,
        )
        if omni_mask is None:
            omni_u8 = compute_omni_mask(bands_norm, scl=scl_u8)
        else:
            omni_u8 = np.asarray(omni_mask, dtype=np.uint8)
            if omni_u8.shape != (height, width):
                raise ValueError(f"Expected omni_mask shape {(height, width)}, got {omni_u8.shape}")

        self.ensure_cube_structure(aoi)
        _, root = self._open_root(aoi)
        grp = root.require_group("s2_l2a")
        zstd = _zstd_level3()

        if "bands" not in grp:
            time_index = 0
            bands_arr = grp.create_array(
                "bands",
                shape=(1, 12, height, width),
                chunks=(1, 1, 256, 256),
                shards=(1, 12, 1024, 1024),
                dtype="uint16",
                fill_value=_S2_NODATA,
                compressors=zstd,
                dimension_names=["time", "band", "y", "x"],
                attributes={
                    "scale": 1e-4,
                    "nodata": _S2_NODATA,
                    "bands": list(S2_ALL_12_BANDS),
                    "crs": aoi.metric_crs,
                },
            )
            omni_arr = grp.create_array(
                "omni_mask",
                shape=(1, height, width),
                chunks=(1, 256, 256),
                shards=(1, 1024, 1024),
                dtype="uint8",
                fill_value=_MASK_NODATA,
                compressors=zstd,
                dimension_names=["time", "y", "x"],
                attributes={
                    "nodata": _MASK_NODATA,
                    "legend": {"0": "clear", "1": "thick_cloud", "2": "thin_cloud", "3": "shadow"},
                },
            )
            scl_arr = grp.create_array(
                "scl",
                shape=(1, height, width),
                chunks=(1, 256, 256),
                shards=(1, 1024, 1024),
                dtype="uint8",
                fill_value=_MASK_NODATA,
                compressors=zstd,
                dimension_names=["time", "y", "x"],
                attributes={"nodata": _MASK_NODATA},
            )
            time_arr = grp.create_array("time", shape=(1,), chunks=(1024,), dtype=str, dimension_names=["time"])
            sz_arr = grp.create_array(
                "solar_zenith_deg", shape=(1,), chunks=(1024,), dtype="float32", dimension_names=["time"]
            )
            band_arr = grp.create_array("band", shape=(12,), chunks=(12,), dtype=str, dimension_names=["band"])
            band_arr[:] = np.array(S2_ALL_12_BANDS, dtype=object)
            y_coords, x_coords = self._grid_coords(aoi, height, width)
            y_arr = grp.create_array("y", shape=(height,), chunks=(1024,), dtype="float64", dimension_names=["y"])
            x_arr = grp.create_array("x", shape=(width,), chunks=(1024,), dtype="float64", dimension_names=["x"])
            y_arr[:] = y_coords
            x_arr[:] = x_coords
        else:
            bands_arr = grp["bands"]
            omni_arr = grp["omni_mask"]
            scl_arr = grp["scl"]
            time_arr = grp["time"]
            sz_arr = grp["solar_zenith_deg"]
            if bands_arr.shape[2:] != (height, width):
                raise ValueError(
                    f"S2 spatial grid mismatch: expected {bands_arr.shape[2:]}, got {(height, width)}"
                )
            existing_times = [str(t) for t in time_arr[:]]
            if acquisition_utc in existing_times:
                time_index = existing_times.index(acquisition_utc)
            else:
                time_index = bands_arr.shape[0]
                new_t = time_index + 1
                bands_arr.resize((new_t, 12, height, width))
                omni_arr.resize((new_t, height, width))
                scl_arr.resize((new_t, height, width))
                time_arr.resize((new_t,))
                sz_arr.resize((new_t,))

        bands_arr[time_index] = bands_norm
        omni_arr[time_index] = omni_u8
        scl_arr[time_index] = scl_u8
        time_arr[time_index] = acquisition_utc
        sz_arr[time_index] = np.float32(solar_zenith_deg)

        rec = CubeSliceRecord(
            slice_id=new_uuid7(),
            aoi_id=aoi.aoi_id,
            sensor_group="s2_l2a",
            time_index=time_index,
            acquisition_utc=acquisition_utc,
            shard_relpath=f"s2_l2a/bands/c/{time_index}",
            local_present=1,
            r2_synced=0,
            last_accessed_at=_utc_now_iso(),
        )
        self.repo.upsert_cube_slice(rec)
        return rec

    def append_s1_slice(
        self,
        aoi: AoiRecord,
        source_catalog: str,
        orbit_direction: Literal["ASCENDING", "DESCENDING"],
        relative_orbit: int,
        acquisition_utc: str,
        vv_vh: np.ndarray,
        *,
        is_linear: bool = True,
        ls_mask: np.ndarray | None = None,
        platform: str = "sentinel-1c",
        stac_item_id: str = "",
    ) -> CubeSliceRecord:
        """Quantize and append an orbit/catalog-isolated Sentinel-1 RTC slice + per-orbit ls_mask."""
        group_path = s1_group_path(source_catalog, orbit_direction, relative_orbit)
        raw = np.asarray(vv_vh)
        if raw.ndim != 3 or raw.shape[0] != 2:
            raise ValueError(f"Expected vv_vh shape (2, H, W), got {raw.shape}")
        height, width = raw.shape[1], raw.shape[2]

        ls_u8: np.ndarray | None = None
        if ls_mask is not None:
            ls_u8 = np.asarray(ls_mask, dtype=np.uint8)
            if ls_u8.shape != (height, width):
                raise ValueError(f"Expected ls_mask shape {(height, width)}, got {ls_u8.shape}")

        q_backscatter = quantize_s1_db_int16(raw, is_linear=is_linear)

        self.ensure_cube_structure(aoi)
        _, root = self._open_root(aoi)
        grp = root.require_group(group_path)
        grp.attrs.update(
            {
                "source_catalog": source_catalog.strip().lower(),
                "orbit_direction": orbit_direction,
                "relative_orbit": int(relative_orbit),
                "crs": aoi.metric_crs,
                "pol": ["VV", "VH"],
                "scale": 0.01,
                "nodata": _S1_NODATA,
            }
        )
        zstd = _zstd_level3()

        created_ls = False
        if "backscatter" not in grp:
            time_index = 0
            bs_arr = grp.create_array(
                "backscatter",
                shape=(1, 2, height, width),
                chunks=(1, 1, 256, 256),
                shards=(1, 2, 1024, 1024),
                dtype="int16",
                fill_value=_S1_NODATA,
                compressors=zstd,
                dimension_names=["time", "pol", "y", "x"],
                attributes={
                    "scale": 0.01,
                    "units": "dB",
                    "nodata": _S1_NODATA,
                    "pol": ["VV", "VH"],
                    "source_catalog": source_catalog.strip().lower(),
                    "orbit_direction": orbit_direction,
                    "relative_orbit": int(relative_orbit),
                },
            )
            ls_arr = grp.create_array(
                "ls_mask",
                shape=(height, width),
                chunks=(256, 256),
                shards=(1024, 1024),
                dtype="uint8",
                fill_value=_MASK_NODATA,
                compressors=zstd,
                dimension_names=["y", "x"],
                attributes={
                    "nodata": _MASK_NODATA,
                    "legend": {"0": "valid", "1": "shadow", "2": "layover", "3": "both"},
                },
            )
            created_ls = True
            time_arr = grp.create_array("time", shape=(1,), chunks=(1024,), dtype=str, dimension_names=["time"])
            pol_arr = grp.create_array("pol", shape=(2,), chunks=(2,), dtype=str, dimension_names=["pol"])
            pol_arr[:] = np.array(["VV", "VH"], dtype=object)
            plat_arr = grp.create_array("platform", shape=(1,), chunks=(1024,), dtype=str, dimension_names=["time"])
            item_arr = grp.create_array(
                "stac_item_id", shape=(1,), chunks=(1024,), dtype=str, dimension_names=["time"]
            )
            y_coords, x_coords = self._grid_coords(aoi, height, width)
            y_arr = grp.create_array("y", shape=(height,), chunks=(1024,), dtype="float64", dimension_names=["y"])
            x_arr = grp.create_array("x", shape=(width,), chunks=(1024,), dtype="float64", dimension_names=["x"])
            y_arr[:] = y_coords
            x_arr[:] = x_coords
        else:
            bs_arr = grp["backscatter"]
            ls_arr = grp["ls_mask"]
            time_arr = grp["time"]
            plat_arr = grp["platform"]
            item_arr = grp["stac_item_id"]
            if bs_arr.shape[2:] != (height, width):
                raise ValueError(
                    f"S1 spatial grid mismatch in {group_path}: expected {bs_arr.shape[2:]}, got {(height, width)}"
                )
            existing_times = [str(t) for t in time_arr[:]]
            if acquisition_utc in existing_times:
                time_index = existing_times.index(acquisition_utc)
            else:
                time_index = bs_arr.shape[0]
                new_t = time_index + 1
                bs_arr.resize((new_t, 2, height, width))
                time_arr.resize((new_t,))
                plat_arr.resize((new_t,))
                item_arr.resize((new_t,))

        bs_arr[time_index] = q_backscatter
        time_arr[time_index] = acquisition_utc
        plat_arr[time_index] = platform
        item_arr[time_index] = stac_item_id

        if ls_u8 is not None:
            ls_arr[:] = ls_u8
        elif created_ls:
            ls_arr[:] = np.zeros((height, width), dtype=np.uint8)

        rec = CubeSliceRecord(
            slice_id=new_uuid7(),
            aoi_id=aoi.aoi_id,
            sensor_group=group_path,
            time_index=time_index,
            acquisition_utc=acquisition_utc,
            shard_relpath=f"{group_path}/backscatter/c/{time_index}",
            local_present=1,
            r2_synced=0,
            last_accessed_at=_utc_now_iso(),
        )
        self.repo.upsert_cube_slice(rec)
        return rec

    def write_static_terrain(self, aoi: AoiRecord, layers: dict[str, np.ndarray]) -> Path:
        """Write static terrain layers to /static_terrain (float32, 5 vars); strictly rejects ls_mask."""
        if not layers:
            raise ValueError("layers must contain at least one static terrain variable")
        if "ls_mask" in layers:
            raise ValueError(
                "ls_mask is orbit-dependent and forbidden in /static_terrain; "
                "store per-orbit ls_mask under /s1_rtc/{catalog}/{asc|desc}_rel{NNN}/ls_mask."
            )
        unknown = sorted(set(layers) - set(STATIC_TERRAIN_VARS))
        if unknown:
            raise ValueError(
                f"Unknown static terrain layer(s) {unknown}; allowed: {STATIC_TERRAIN_VARS}"
            )

        shapes: set[tuple[int, int]] = set()
        converted: dict[str, np.ndarray] = {}
        for name, data in layers.items():
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Static terrain layer {name!r} must be 2D (H, W), got shape {arr.shape}")
            shapes.add((arr.shape[0], arr.shape[1]))
            converted[name] = arr
        if len(shapes) != 1:
            raise ValueError(f"All static terrain layers must share identical (H, W) shape, got {sorted(shapes)}")

        height, width = next(iter(shapes))
        cube_path = self.ensure_cube_structure(aoi)
        _, root = self._open_root(aoi)
        zstd = _zstd_level3()

        if "static_terrain" in root and root["static_terrain"].shape == (len(STATIC_TERRAIN_VARS), height, width):
            st_arr = root["static_terrain"]
            stack = np.asarray(st_arr[:], dtype=np.float32)
        else:
            st_arr = root.create_array(
                "static_terrain",
                shape=(len(STATIC_TERRAIN_VARS), height, width),
                chunks=(1, 256, 256),
                shards=(len(STATIC_TERRAIN_VARS), 1024, 1024),
                dtype="float32",
                fill_value=np.nan,
                compressors=zstd,
                overwrite=True,
                dimension_names=["var", "y", "x"],
                attributes={
                    "vars": list(STATIC_TERRAIN_VARS),
                    "elevation_datum": "EGM2008",
                    "bathymetry_datum": "LAT",
                    "crs": aoi.metric_crs,
                    "grid_origin_x": float(aoi.grid_origin_x),
                    "grid_origin_y": float(aoi.grid_origin_y),
                    "grid_res_m": float(aoi.grid_res_m),
                },
            )
            stack = np.full((len(STATIC_TERRAIN_VARS), height, width), np.nan, dtype=np.float32)

        for idx, var_name in enumerate(STATIC_TERRAIN_VARS):
            if var_name in converted:
                stack[idx] = converted[var_name]

        st_arr[:] = stack
        return cube_path

    def append_alphaearth_slice(
        self,
        aoi: AoiRecord,
        year: int,
        emb_64_int8: np.ndarray,
    ) -> CubeSliceRecord:
        """Append an annual 64-D int8 AlphaEarth embedding slice under /alphaearth with time=1 sharding."""
        if isinstance(year, bool) or not isinstance(year, int) or not (1900 <= year <= 2200):
            raise ValueError(f"Invalid AlphaEarth year: {year!r}")
        emb = np.asarray(emb_64_int8, dtype=np.int8)
        if emb.ndim != 3 or emb.shape[0] != 64:
            raise ValueError(f"Expected emb_64_int8 shape (64, H, W), got {emb.shape}")
        height, width = emb.shape[1], emb.shape[2]

        self.ensure_cube_structure(aoi)
        _, root = self._open_root(aoi)
        zstd = _zstd_level3()

        if "alphaearth" not in root:
            time_index = 0
            ae_arr = root.create_array(
                "alphaearth",
                shape=(1, 64, height, width),
                chunks=(1, 64, 256, 256),
                shards=(1, 64, 1024, 1024),
                dtype="int8",
                fill_value=_ALPHAEARTH_NODATA,
                compressors=zstd,
                dimension_names=["year", "dim", "y", "x"],
                attributes={
                    "years": [int(year)],
                    "nodata": _ALPHAEARTH_NODATA,
                    "crs": aoi.metric_crs,
                },
            )
            years = [int(year)]
        else:
            ae_arr = root["alphaearth"]
            if ae_arr.shape[2:] != (height, width):
                raise ValueError(
                    f"AlphaEarth spatial grid mismatch: expected {ae_arr.shape[2:]}, got {(height, width)}"
                )
            years = [int(y) for y in ae_arr.attrs.get("years", [])]
            if int(year) in years:
                time_index = years.index(int(year))
            else:
                time_index = ae_arr.shape[0]
                ae_arr.resize((time_index + 1, 64, height, width))
                years.append(int(year))
                ae_arr.attrs["years"] = years

        ae_arr[time_index] = emb
        acquisition_utc = f"{int(year):04d}-01-01T00:00:00Z"

        rec = CubeSliceRecord(
            slice_id=new_uuid7(),
            aoi_id=aoi.aoi_id,
            sensor_group="alphaearth",
            time_index=time_index,
            acquisition_utc=acquisition_utc,
            shard_relpath=f"alphaearth/c/{time_index}",
            local_present=1,
            r2_synced=0,
            last_accessed_at=_utc_now_iso(),
        )
        self.repo.upsert_cube_slice(rec)
        return rec
