"""Tier 1A CPU optical change detector (s2_omni_cva) using OmniCloudMask and 3-pass clear median baseline."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_opening

from terran.cv.contracts import (
    DetectorContext,
    DetectorResult,
    DetectorSpec,
    cube_grid_transform_and_elev,
    open_cube_root,
    safe_nanmedian_axis0,
    vectorize_change_mask,
    write_cog,
)
from terran.eo.stac import S2_ALL_12_BANDS
from terran.geo_utils import write_geoparquet_1_1

_IDX_B03 = S2_ALL_12_BANDS.index("B03")
_IDX_B04 = S2_ALL_12_BANDS.index("B04")
_IDX_B08 = S2_ALL_12_BANDS.index("B08")
_IDX_B12 = S2_ALL_12_BANDS.index("B12")
_S2_NODATA = 65535
_EPS = 1e-6


def _spectral_indices(refl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b03 = refl[_IDX_B03]
    b04 = refl[_IDX_B04]
    b08 = refl[_IDX_B08]
    b12 = refl[_IDX_B12]
    ndvi = (b08 - b04) / (b08 + b04 + _EPS)
    ndwi = (b03 - b08) / (b03 + b08 + _EPS)
    nbr = (b08 - b12) / (b08 + b12 + _EPS)
    return ndvi, ndwi, nbr


class S2OmniCvaDetector:
    """Tier 1A Sentinel-2 optical Change Vector Analysis (dNDVI/dNDWI/dNBR) with OmniCloudMask."""

    spec: DetectorSpec = DetectorSpec(
        name="s2_omni_cva",
        tier=1,
        version="1.0.0",
        required_modalities=("s2_l2a/bands", "s2_l2a/omni_mask"),
        orbit_policy="optical_only",
        requires_gpu=False,
        license_tier="PERMISSIVE",
    )

    def run(self, ctx: DetectorContext) -> DetectorResult:
        t_start = time.perf_counter()
        root = open_cube_root(ctx.zarr_uri)
        if "s2_l2a" not in root or "bands" not in root["s2_l2a"]:
            raise ValueError(f"Missing /s2_l2a/bands in cube {ctx.zarr_uri}")

        grp = root["s2_l2a"]
        bands_arr = grp["bands"]
        omni_arr = grp["omni_mask"]
        times = [str(t) for t in grp["time"][:]]
        sz_vals = (
            np.asarray(grp["solar_zenith_deg"][:], dtype=np.float32)
            if "solar_zenith_deg" in grp
            else np.zeros(len(times), dtype=np.float32)
        )

        _, _, height, width = bands_arr.shape
        transform, static_elev = cube_grid_transform_and_elev(root, height, width)

        min_clear_frac = float(ctx.params.get("min_clear_frac", 0.70))
        z_thresh = float(ctx.params.get("z_threshold", 3.5))
        min_area_m2 = float(ctx.params.get("min_area_m2", 300.0))

        # Select passes <= ctx.t1_utc (preferring [t0_utc, t1_utc] when >=2 passes exist)
        in_window = [i for i, t in enumerate(times) if ctx.t0_utc <= t <= ctx.t1_utc]
        candidates = in_window if len(in_window) >= 2 else [i for i, t in enumerate(times) if t <= ctx.t1_utc]
        if not candidates:
            candidates = list(range(len(times)))

        clear_idxs: list[int] = []
        clear_fracs: dict[int, float] = {}
        for idx in candidates:
            om = np.asarray(omni_arr[idx], dtype=np.uint8)
            frac = float(np.mean(om == 0))
            clear_fracs[idx] = frac
            if frac >= min_clear_frac:
                clear_idxs.append(idx)

        latest_idx = clear_idxs[-1] if clear_idxs else candidates[-1]
        latest_sz = float(sz_vals[latest_idx]) if latest_idx < len(sz_vals) else 0.0
        polar_or_cloud_gap = latest_sz > 80.0

        output_dir = Path(ctx.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        score_path = output_dir / "change_score.tif"
        mask_path = output_dir / "change_mask.tif"
        raw_events_path = output_dir / "raw_events.parquet"

        if len(clear_idxs) < 2:
            polar_or_cloud_gap = True
            score_f32 = np.full((height, width), np.nan, dtype=np.float32)
            mask_u8 = np.full((height, width), 255, dtype=np.uint8)
            write_cog(score_f32, score_path, transform, ctx.metric_crs, nodata=np.nan)
            write_cog(mask_u8, mask_path, transform, ctx.metric_crs, nodata=255)
            raw_tbl = vectorize_change_mask(
                mask_u8,
                score_f32,
                transform,
                ctx.metric_crs,
                run_id=ctx.run_id,
                aoi_id=ctx.aoi_id,
                detector_name=self.spec.name,
                t0_utc=ctx.t0_utc,
                t1_utc=ctx.t1_utc,
                orbit_direction=ctx.orbit_direction,
                static_elev=static_elev,
                min_area_m2=min_area_m2,
            )
            write_geoparquet_1_1(raw_tbl, raw_events_path)
            return DetectorResult(
                score_cog_path=score_path,
                mask_cog_path=mask_path,
                raw_events_parquet_path=raw_events_path,
                sar_change_pair_cog_path=None,
                embeddings_parquet_path=None,
                metrics={
                    "optical_polar_night_or_cloud_gap": True,
                    "solar_zenith_deg": latest_sz,
                    "clear_overlap_frac": 0.0,
                    "baseline_passes": 0,
                    "event_count": 0,
                    "runtime_s": round(time.perf_counter() - t_start, 4),
                },
            )

        t1_idx = clear_idxs[-1]
        base_idxs = clear_idxs[-4:-1]  # up to 3 preceding clear passes
        t0_effective = times[base_idxs[0]]
        t1_effective = times[t1_idx]

        def _load_masked_refl(idx: int) -> tuple[np.ndarray, np.ndarray]:
            raw = np.asarray(bands_arr[idx], dtype=np.uint16)
            om = np.asarray(omni_arr[idx], dtype=np.uint8)
            refl = raw.astype(np.float32) * np.float32(1e-4)
            bad = (raw == _S2_NODATA) | (om != 0)[np.newaxis, :, :]
            refl[bad] = np.nan
            return refl, om == 0

        base_stack = np.stack([_load_masked_refl(i)[0] for i in base_idxs], axis=0)
        b0 = safe_nanmedian_axis0(base_stack)
        b1, t1_clear = _load_masked_refl(t1_idx)

        key_bands = (_IDX_B03, _IDX_B04, _IDX_B08, _IDX_B12)
        valid = (
            t1_clear
            & np.all(np.isfinite(b0[list(key_bands)]), axis=0)
            & np.all(np.isfinite(b1[list(key_bands)]), axis=0)
        )
        clear_overlap_frac = float(np.mean(valid))
        if clear_overlap_frac < 0.20:
            polar_or_cloud_gap = True

        score_f32 = np.full((height, width), np.nan, dtype=np.float32)
        mask_u8 = np.full((height, width), 255, dtype=np.uint8)

        if clear_overlap_frac >= 0.20 and np.any(valid):
            ndvi0, ndwi0, nbr0 = _spectral_indices(b0)
            ndvi1, ndwi1, nbr1 = _spectral_indices(b1)
            cva = np.sqrt((ndvi1 - ndvi0) ** 2 + (ndwi1 - ndwi0) ** 2 + (nbr1 - nbr0) ** 2).astype(np.float32)

            valid_vals = cva[valid]
            med = float(np.median(valid_vals))
            mad = float(np.median(np.abs(valid_vals - med)))
            sigma = max(1.4826 * mad, 0.05)

            z_map = np.zeros((height, width), dtype=np.float32)
            z_map[valid] = np.maximum(cva[valid] - med, 0.0) / sigma

            score_f32[valid] = np.clip(z_map[valid] / (2.0 * z_thresh), 0.0, 1.0)
            cand = (z_map > z_thresh) & valid
            opened = binary_opening(cand, structure=np.ones((3, 3), dtype=bool)) & valid

            mask_u8[valid] = 0
            mask_u8[opened] = 1

        write_cog(score_f32, score_path, transform, ctx.metric_crs, nodata=np.nan)
        write_cog(mask_u8, mask_path, transform, ctx.metric_crs, nodata=255)

        raw_tbl = vectorize_change_mask(
            mask_u8,
            score_f32,
            transform,
            ctx.metric_crs,
            run_id=ctx.run_id,
            aoi_id=ctx.aoi_id,
            detector_name=self.spec.name,
            t0_utc=t0_effective,
            t1_utc=t1_effective,
            orbit_direction=ctx.orbit_direction,
            static_elev=static_elev,
            min_area_m2=min_area_m2,
        )
        write_geoparquet_1_1(raw_tbl, raw_events_path)

        return DetectorResult(
            score_cog_path=score_path,
            mask_cog_path=mask_path,
            raw_events_parquet_path=raw_events_path,
            sar_change_pair_cog_path=None,
            embeddings_parquet_path=None,
            metrics={
                "optical_polar_night_or_cloud_gap": polar_or_cloud_gap,
                "solar_zenith_deg": latest_sz,
                "clear_overlap_frac": round(clear_overlap_frac, 4),
                "baseline_passes": len(base_idxs),
                "event_count": int(raw_tbl.num_rows),
                "t0_effective_utc": t0_effective,
                "t1_effective_utc": t1_effective,
                "runtime_s": round(time.perf_counter() - t_start, 4),
            },
        )
