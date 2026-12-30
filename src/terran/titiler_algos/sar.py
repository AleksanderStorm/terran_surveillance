"""Named server-side TiTiler SAR algorithms (Spec §10.2) and ASGI app factory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from fastapi import FastAPI
from pydantic import model_validator
from rio_tiler.models import ImageData
from titiler.core.algorithm import Algorithms, BaseAlgorithm
from titiler.core.algorithm import algorithms as default_titiler_algorithms
from titiler.core.errors import DEFAULT_STATUS_CODES, add_exception_handlers
from titiler.core.factory import AlgorithmFactory, TilerFactory
from titiler.xarray.factory import TilerFactory as XarrayTilerFactory

S1_INT16_NODATA = -32768
LINEAR_EPSILON = 1e-6


def _rescale_to_uint8(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Clip float array to [vmin, vmax] and linearly scale to uint8 [0, 255] without NaN warnings."""
    safe = np.where(np.isfinite(values), values, vmin)
    scaled = (np.clip(safe, vmin, vmax) - vmin) / (vmax - vmin)
    return np.rint(scaled * 255.0).astype(np.uint8)


class SarDualPolRGB(BaseAlgorithm):
    """Human-readable Sentinel-1 dual-pol (VV, VH) false-color RGB (Spec §10.2).

    Channel mapping:
      - R = VV clipped to [-25, 0] dB
      - G = VH clipped to [-30, -5] dB
      - B = (VV - VH) clipped to [0, 15] dB

    Visual semantics: calm water renders dark blue/black, forest green, and
    vessels / urban metal structures bright yellow-white.
    """

    title: str = "SAR Dual-Pol False-Color RGB"
    description: str = (
        "Render Sentinel-1 dual-pol (VV, VH) Gamma0 RTC backscatter as RGB: "
        "R=VV[-25,0] dB, G=VH[-30,-5] dB, B=(VV-VH)[0,15] dB."
    )

    input_scale: Literal["linear", "db", "db_int16"] = "linear"
    vv_min: float = -25.0
    vv_max: float = 0.0
    vh_min: float = -30.0
    vh_max: float = -5.0
    diff_min: float = 0.0
    diff_max: float = 15.0

    # BaseAlgorithm metadata
    input_nbands: int = 2
    output_nbands: int = 3
    output_dtype: str = "uint8"
    output_min: Sequence[int] = (0, 0, 0)
    output_max: Sequence[int] = (255, 255, 255)

    @model_validator(mode="after")
    def _validate_ranges(self) -> SarDualPolRGB:
        if self.vv_max <= self.vv_min:
            raise ValueError("vv_max must be strictly greater than vv_min")
        if self.vh_max <= self.vh_min:
            raise ValueError("vh_max must be strictly greater than vh_min")
        if self.diff_max <= self.diff_min:
            raise ValueError("diff_max must be strictly greater than diff_min")
        return self

    def __call__(self, img: ImageData) -> ImageData:
        """Transform a 2+ band (VV, VH) SAR ImageData into a 3-band uint8 RGB ImageData."""
        arr = img.array
        if arr.ndim != 3 or arr.shape[0] < 2:
            raise ValueError(f"SarDualPolRGB requires at least 2 bands (VV, VH), got shape {arr.shape}.")

        vv_raw = np.ma.getdata(arr[0])
        vh_raw = np.ma.getdata(arr[1])
        mask_arr = np.ma.getmaskarray(arr)
        combined_mask = np.asarray(mask_arr[0] | mask_arr[1], dtype=bool)

        if self.input_scale == "linear":
            vv_f = vv_raw.astype(np.float32, copy=False)
            vh_f = vh_raw.astype(np.float32, copy=False)
            invalid = ~np.isfinite(vv_f) | ~np.isfinite(vh_f)
            combined_mask = combined_mask | invalid
            vv_db = 10.0 * np.log10(np.maximum(np.where(invalid, LINEAR_EPSILON, vv_f), LINEAR_EPSILON))
            vh_db = 10.0 * np.log10(np.maximum(np.where(invalid, LINEAR_EPSILON, vh_f), LINEAR_EPSILON))
        elif self.input_scale == "db_int16":
            invalid = (vv_raw == S1_INT16_NODATA) | (vh_raw == S1_INT16_NODATA)
            combined_mask = combined_mask | invalid
            vv_db = vv_raw.astype(np.float32) / 100.0
            vh_db = vh_raw.astype(np.float32) / 100.0
        else:  # "db"
            vv_db = vv_raw.astype(np.float32, copy=False)
            vh_db = vh_raw.astype(np.float32, copy=False)

        combined_mask = combined_mask | ~np.isfinite(vv_db) | ~np.isfinite(vh_db)

        r = _rescale_to_uint8(vv_db, self.vv_min, self.vv_max)
        g = _rescale_to_uint8(vh_db, self.vh_min, self.vh_max)
        b = _rescale_to_uint8(vv_db - vh_db, self.diff_min, self.diff_max)

        rgb_data = np.stack([r, g, b], axis=0)
        rgb_data[:, combined_mask] = 0
        rgb_mask = np.broadcast_to(combined_mask, rgb_data.shape).copy()
        rgb = np.ma.MaskedArray(rgb_data, mask=rgb_mask)

        return ImageData(
            rgb,
            assets=img.assets,
            crs=img.crs,
            bounds=img.bounds,
            band_descriptions=["sar_vv_r", "sar_vh_g", "sar_vv_minus_vh_b"],
            metadata=img.metadata,
        )


class SarChangeRGB(BaseAlgorithm):
    """Multi-temporal same-orbit SAR Cyan-Red Change RGB (Spec §10.2).

    Reads pre-materialized Tier 1B ``sar_change_pair.tif`` COGs with band order
    ``[VV_t0_dB, VV_t1_dB]`` or ``[VV_t0_dB, VV_t1_dB, VH_t0_dB, VH_t1_dB]``.

    Channel mapping (uniform ``[-25, 0] dB`` clip):
      - R = T0 dB
      - G = T1 dB
      - B = T1 dB

    Visual semantics: static terrain renders neutral grayscale, new structures
    or arrivals glow bright cyan ``[0, 255, 255]``, and demolitions or
    departures glow bright red ``[255, 0, 0]``.
    """

    title: str = "SAR Multi-Temporal Cyan-Red Change RGB"
    description: str = (
        "Render same-orbit T0/T1 SAR dB pair as Cyan-Red RGB: R=T0, G=T1, B=T1 "
        "clipped to [-25, 0] dB (arrivals=cyan, departures=red, static=gray)."
    )

    pol: Literal["vv", "vh"] = "vv"
    db_min: float = -25.0
    db_max: float = 0.0

    # Supports both 2-band (VV only) and 4-band (VV + VH) sar_change_pair.tif rasters
    input_nbands: int | None = None
    output_nbands: int = 3
    output_dtype: str = "uint8"
    output_min: Sequence[int] = (0, 0, 0)
    output_max: Sequence[int] = (255, 255, 255)

    @model_validator(mode="after")
    def _validate_ranges(self) -> SarChangeRGB:
        if self.db_max <= self.db_min:
            raise ValueError("db_max must be strictly greater than db_min")
        return self

    def __call__(self, img: ImageData) -> ImageData:
        """Transform a T0/T1 SAR dB pair ImageData into a 3-band uint8 Cyan-Red RGB ImageData."""
        arr = img.array
        t0_idx, t1_idx = (0, 1) if self.pol == "vv" else (2, 3)
        required_bands = t1_idx + 1
        if arr.ndim != 3 or arr.shape[0] < required_bands:
            raise ValueError(
                f"SarChangeRGB(pol={self.pol!r}) requires at least {required_bands} bands, got shape {arr.shape}."
            )

        t0 = np.ma.getdata(arr[t0_idx]).astype(np.float32, copy=False)
        t1 = np.ma.getdata(arr[t1_idx]).astype(np.float32, copy=False)
        mask_arr = np.ma.getmaskarray(arr)
        combined_mask = np.asarray(
            mask_arr[t0_idx] | mask_arr[t1_idx] | ~np.isfinite(t0) | ~np.isfinite(t1),
            dtype=bool,
        )

        r = _rescale_to_uint8(t0, self.db_min, self.db_max)
        gb = _rescale_to_uint8(t1, self.db_min, self.db_max)

        rgb_data = np.stack([r, gb, gb], axis=0)
        rgb_data[:, combined_mask] = 0
        rgb_mask = np.broadcast_to(combined_mask, rgb_data.shape).copy()
        rgb = np.ma.MaskedArray(rgb_data, mask=rgb_mask)

        return ImageData(
            rgb,
            assets=img.assets,
            crs=img.crs,
            bounds=img.bounds,
            band_descriptions=[f"sar_{self.pol}_t0_r", f"sar_{self.pol}_t1_g", f"sar_{self.pol}_t1_b"],
            metadata=img.metadata,
        )


TERRAN_ALGORITHMS: Algorithms = default_titiler_algorithms.register(
    {
        "sar_dualpol_rgb": SarDualPolRGB,
        "sar_change_rgb": SarChangeRGB,
    }
)


def create_titiler_app() -> FastAPI:
    """Create the stateless local-mount TiTiler FastAPI app (/cog, /zarr, /algorithms)."""
    app = FastAPI(
        title="Terran Surveillance TiTiler",
        description="Dynamic local COG and Zarr v3 tile server with named SAR visualization algorithms.",
        version="0.1.0",
    )

    cog_tiler = TilerFactory(
        router_prefix="/cog",
        process_dependency=TERRAN_ALGORITHMS.dependency,
    )
    app.include_router(cog_tiler.router, prefix="/cog", tags=["Cloud Optimized GeoTIFF"])

    zarr_tiler = XarrayTilerFactory(
        router_prefix="/zarr",
        process_dependency=TERRAN_ALGORITHMS.dependency,
    )
    app.include_router(zarr_tiler.router, prefix="/zarr", tags=["Zarr v3 ARD Cube"])

    algo_factory = AlgorithmFactory(supported_algorithm=TERRAN_ALGORITHMS)
    app.include_router(algo_factory.router, tags=["Algorithms"])

    add_exception_handlers(app, DEFAULT_STATUS_CODES)

    @app.get("/healthz", tags=["Health"])
    def healthz() -> dict[str, object]:
        return {
            "status": "ok",
            "algorithms": ["sar_dualpol_rgb", "sar_change_rgb"],
        }

    return app
