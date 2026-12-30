"""Tier 1B CPU SAR change detector (s1_rtc_cusum) with strict orbit/catalog isolation and wet-snow guardrail."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_opening, uniform_filter

from terran.cv.contracts import (
    DetectorContext,
    DetectorResult,
    DetectorSpec,
    cube_grid_transform_and_elev,
    open_cube_root,
    safe_nanmean_std_axis0,
    safe_nanmedian_axis0,
    vectorize_change_mask,
    write_cog,
)
from terran.eo.cube import dequantize_s1_int16_db, s1_group_path
from terran.geo_utils import write_geoparquet_1_1


def _lee_filter_3x3(img: np.ndarray) -> np.ndarray:
    """Apply a NaN-safe 3x3 Lee speckle filter preserving sharp target edges."""
    arr = np.asarray(img, dtype=np.float64)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.full(arr.shape, np.nan, dtype=np.float32)

    safe = np.where(valid, arr, 0.0)
    cnt = uniform_filter(valid.astype(np.float64), size=3, mode="nearest") * 9.0
    denom = np.maximum(cnt, 1.0)
    mean = uniform_filter(safe, size=3, mode="nearest") * 9.0 / denom
    mean_sq = uniform_filter(safe * safe, size=3, mode="nearest") * 9.0 / denom
    local_var = np.maximum(mean_sq - mean * mean, 0.0)

    noise_var = max(float(np.median(local_var[valid])), 1e-4)
    weight = local_var / (local_var + noise_var)
    filtered = mean + weight * (arr - mean)
    filtered[~valid] = np.nan
    return filtered.astype(np.float32)


class S1RtcCusumDetector:
    """Tier 1B stateless rolling Sentinel-1 RTC dual-pol CUSUM detector with wet-snow & layover guardrails."""

    spec: DetectorSpec = DetectorSpec(
        name="s1_rtc_cusum",
        tier=1,
        version="1.0.0",
        required_modalities=("s1_rtc",),
        orbit_policy="separate_orbit_and_catalog",
        requires_gpu=False,
        license_tier="PERMISSIVE",
    )

    def run(self, ctx: DetectorContext) -> DetectorResult:
        t_start = time.perf_counter()
        if ctx.orbit_direction not in ("ASCENDING", "DESCENDING"):
            raise ValueError(
                f"s1_rtc_cusum requires ASCENDING or DESCENDING orbit_direction, got {ctx.orbit_direction!r}"
            )
        if ctx.relative_orbit is None:
            raise ValueError("s1_rtc_cusum requires relative_orbit to be set for strict SAR orbit isolation")

        group_path = s1_group_path(ctx.source_catalog, ctx.orbit_direction, ctx.relative_orbit)
        root = open_cube_root(ctx.zarr_uri)
        if group_path not in root or "backscatter" not in root[group_path]:
            raise ValueError(f"Missing isolated SAR group {group_path!r} in cube {ctx.zarr_uri}")

        grp = root[group_path]
        bs_arr = grp["backscatter"]
        times = [str(t) for t in grp["time"][:]]
        _, _, height, width = bs_arr.shape
        ls_mask = (
            np.asarray(grp["ls_mask"][:], dtype=np.uint8)
            if "ls_mask" in grp
            else np.zeros((height, width), dtype=np.uint8)
        )
        transform, static_elev = cube_grid_transform_and_elev(root, height, width)

        max_passes = int(ctx.params.get("max_passes", 12))
        z_thresh = float(ctx.params.get("z_threshold", 3.5))
        min_area_m2 = float(ctx.params.get("min_area_m2", 300.0))

        eligible = [i for i, t in enumerate(times) if t <= ctx.t1_utc]
        if len(eligible) < 2:
            raise ValueError(
                f"s1_rtc_cusum requires at least 2 passes <= {ctx.t1_utc} in {group_path}, found {len(eligible)}"
            )
        selected = eligible[-max_passes:]
        t0_effective = times[selected[0]]
        t1_effective = times[selected[-1]]

        # Dequantize int16 (dB * 100) and apply 3x3 Lee filter to each pass/pol
        filtered_passes = np.empty((len(selected), 2, height, width), dtype=np.float32)
        for out_i, src_i in enumerate(selected):
            pass_db = dequantize_s1_int16_db(np.asarray(bs_arr[src_i], dtype=np.int16))
            filtered_passes[out_i, 0] = _lee_filter_3x3(pass_db[0])
            filtered_passes[out_i, 1] = _lee_filter_3x3(pass_db[1])

        baseline_stack = filtered_passes[:-1]
        ref_vv = safe_nanmedian_axis0(baseline_stack[:, 0])
        ref_vh = safe_nanmedian_axis0(baseline_stack[:, 1])
        t1_vv = filtered_passes[-1, 0].copy()
        t1_vh = filtered_passes[-1, 1].copy()

        valid_ls = ls_mask == 0
        valid_vv = valid_ls & np.isfinite(ref_vv) & np.isfinite(t1_vv)
        valid_vh = valid_ls & np.isfinite(ref_vh) & np.isfinite(t1_vh)
        valid = valid_vv & valid_vh

        shift_vv = float(np.median(t1_vv[valid_vv] - ref_vv[valid_vv])) if np.any(valid_vv) else 0.0
        shift_vh = float(np.median(t1_vh[valid_vh] - ref_vh[valid_vh])) if np.any(valid_vh) else 0.0
        regional_db_shift = shift_vv if abs(shift_vv) >= abs(shift_vh) else shift_vh
        wet_snow_risk = abs(shift_vv) >= 3.0 or abs(shift_vh) >= 3.0

        if wet_snow_risk:
            t1_vv = t1_vv - np.float32(shift_vv)
            t1_vh = t1_vh - np.float32(shift_vh)

        _, base_std_vv = safe_nanmean_std_axis0(baseline_stack[:, 0])
        _, base_std_vh = safe_nanmean_std_axis0(baseline_stack[:, 1])
        sd_vv = np.maximum(np.where(np.isfinite(base_std_vv), base_std_vv, 1.0), 1.0)
        sd_vh = np.maximum(np.where(np.isfinite(base_std_vh), base_std_vh, 1.0), 1.0)

        delta_vv = t1_vv - ref_vv
        delta_vh = t1_vh - ref_vh
        z_vv = np.abs(delta_vv) / sd_vv
        z_vh = np.abs(delta_vh) / sd_vh
        cusum_z = np.sqrt(0.5 * (z_vv * z_vv + z_vh * z_vh)).astype(np.float32)

        score_f32 = np.full((height, width), np.nan, dtype=np.float32)
        mask_u8 = np.full((height, width), 255, dtype=np.uint8)

        if np.any(valid):
            score_f32[valid] = np.clip(cusum_z[valid] / (2.0 * z_thresh), 0.0, 1.0)
            cand = (cusum_z > z_thresh) & valid
            opened = binary_opening(cand, structure=np.ones((3, 3), dtype=bool)) & valid
            mask_u8[valid] = 0
            mask_u8[opened] = 1

        output_dir = Path(ctx.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        score_path = output_dir / "change_score.tif"
        mask_path = output_dir / "change_mask.tif"
        sar_pair_path = output_dir / "sar_change_pair.tif"
        raw_events_path = output_dir / "raw_events.parquet"

        sar_pair = np.stack([ref_vv, t1_vv, ref_vh, t1_vh], axis=0).astype(np.float32)
        write_cog(
            sar_pair,
            sar_pair_path,
            transform,
            ctx.metric_crs,
            nodata=np.nan,
            band_descriptions=("VV_t0_dB", "VV_t1_dB", "VH_t0_dB", "VH_t1_dB"),
        )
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
            sar_change_pair_cog_path=sar_pair_path,
            embeddings_parquet_path=None,
            metrics={
                "wet_snow_or_freeze_thaw_risk": wet_snow_risk,
                "regional_db_shift": round(regional_db_shift, 4),
                "regional_db_shift_vv": round(shift_vv, 4),
                "regional_db_shift_vh": round(shift_vh, 4),
                "passes_used": len(selected),
                "event_count": int(raw_tbl.num_rows),
                "t0_effective_utc": t0_effective,
                "t1_effective_utc": t1_effective,
                "runtime_s": round(time.perf_counter() - t_start, 4),
            },
        )
