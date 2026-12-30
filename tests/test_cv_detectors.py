"""Unit tests for Task 9: Pluggable CV contracts, Tier 1 optical/SAR, Tier 2 embeddings/manifest/probe, and runner."""

from __future__ import annotations

import json
from pathlib import Path

import h3
import joblib
import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import Affine
from rio_tiler.models import ImageData
from shapely import wkb
from shapely.geometry import Point

from terran.config import LicenseProfile, LicenseTier
from terran.cv.contracts import (
    ChangeDetector,
    DetectorContext,
    DetectorResult,
    DetectorSpec,
    vectorize_change_mask,
    write_cog,
)
from terran.cv.runner import DETECTOR_REGISTRY, run_detector
from terran.cv.tier1_optical import S2OmniCvaDetector
from terran.cv.tier1_sar import S1RtcCusumDetector
from terran.cv.tier2_embeddings import (
    AlphaEarthCosineDetector,
    compute_spatial_split,
    export_sample_manifest,
    train_tier2_probe,
)
from terran.db.repositories import (
    AoiRecord,
    DetectorRunRecord,
    IncidentRecord,
    ReviewEventRecord,
    TerranRepository,
)
from terran.db.sqlite import init_sqlite_db
from terran.eo.cube import ArdCubeBuilder
from terran.geo_utils import compute_h3_cells_uint64, h3_uint64_to_hex
from terran.titiler_algos.sar import SarChangeRGB

SPEC_9_1_RAW_EVENT_COLS = {
    "event_id",
    "run_id",
    "aoi_id",
    "detector_name",
    "t0_utc",
    "t1_utc",
    "orbit_direction",
    "confidence",
    "change_type_pred",
    "area_m2",
    "event_elev_m",
    "features_json",
    "h3_r5",
    "h3_r8",
    "bbox",
    "geometry",
}

SPEC_9_1_MANIFEST_COLS = {
    "sample_id",
    "aoi_id",
    "incident_id",
    "t0_utc",
    "t1_utc",
    "source_catalog",
    "orbit_direction",
    "relative_orbit",
    "zarr_uri",
    "stac_refs_json",
    "tile_bounds_metric",
    "h3_r6",
    "h3_r8",
    "geology_context_json",
    "traffic_context_json",
    "tier1_features_json",
    "review_status",
    "true_label",
    "source_license_tiers_json",
    "split",
}


def _setup_aoi_and_cube(tmp_settings, narvik_bbox) -> tuple[TerranRepository, AoiRecord, ArdCubeBuilder, Path]:
    init_sqlite_db(tmp_settings.sqlite_path)
    repo = TerranRepository(tmp_settings.sqlite_path)
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", narvik_bbox, "nordic")
    builder = ArdCubeBuilder(tmp_settings, repo)
    cube_path = builder.write_static_terrain(
        aoi,
        {
            "elev_egm2008_m": np.full((64, 64), 15.0, dtype=np.float32),
            "slope_deg": np.full((64, 64), 3.0, dtype=np.float32),
        },
    )
    return repo, aoi, builder, cube_path


def test_write_cog_and_vectorize_change_mask_contracts(tmp_settings, narvik_bbox, tmp_path):
    _, aoi, _, _ = _setup_aoi_and_cube(tmp_settings, narvik_bbox)
    transform = Affine(10.0, 0.0, aoi.grid_origin_x, 0.0, -10.0, aoi.grid_origin_y + 640.0)

    # 1) write_cog writes tiled GeoTIFF with [2, 4, 8] overviews and band descriptions
    cog_path = write_cog(
        np.full((2, 64, 64), -12.0, dtype=np.float32),
        tmp_path / "pair.tif",
        transform,
        aoi.metric_crs,
        nodata=np.nan,
        band_descriptions=("VV_t0_dB", "VV_t1_dB"),
    )
    assert cog_path.exists()
    with rasterio.open(cog_path) as src:
        assert src.profile["tiled"] is True
        assert src.overviews(1) == [2, 4, 8]
        assert src.descriptions == ("VV_t0_dB", "VV_t1_dB")
        assert src.crs.to_string() == aoi.metric_crs

    # 2) vectorize_change_mask drops <300 m2 blobs, keeps 10x10 (10,000 m2), samples elevation
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[2:3, 2:4] = 1        # 2 pixels = 200 m2 -> must be dropped (< 300 m2)
    mask[20:30, 20:30] = 1    # 100 pixels = 10,000 m2 -> must be kept
    score = np.full((64, 64), 0.1, dtype=np.float32)
    score[20:30, 20:30] = 0.85
    elev = np.full((64, 64), 22.5, dtype=np.float32)

    tbl = vectorize_change_mask(
        mask,
        score,
        transform,
        aoi.metric_crs,
        run_id="run-vec-1",
        aoi_id=aoi.aoi_id,
        detector_name="s1_rtc_cusum",
        t0_utc="2026-11-01T00:00:00Z",
        t1_utc="2026-11-15T00:00:00Z",
        orbit_direction="ASCENDING",
        static_elev=elev,
    )
    assert tbl.num_rows == 1
    assert SPEC_9_1_RAW_EVENT_COLS.issubset(set(tbl.column_names))
    row = tbl.to_pylist()[0]
    assert row["area_m2"] == pytest.approx(10_000.0, rel=0.05)
    assert row["event_elev_m"] == pytest.approx(22.5, abs=0.1)
    assert row["confidence"] == pytest.approx(0.85, abs=0.01)
    assert row["h3_r5"] > 0 and row["h3_r8"] > 0
    geom = wkb.loads(row["geometry"])
    assert 17.0 <= geom.centroid.x <= 18.0 and 68.0 <= geom.centroid.y <= 69.0

    # 3) Empty mask returns valid 0-row typed Arrow table
    empty_tbl = vectorize_change_mask(
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((64, 64), dtype=np.float32),
        transform,
        aoi.metric_crs,
        run_id="run-empty",
        aoi_id=aoi.aoi_id,
        detector_name="s1_rtc_cusum",
        t0_utc="2026-11-01T00:00:00Z",
        t1_utc="2026-11-15T00:00:00Z",
        orbit_direction="ASCENDING",
        static_elev=elev,
    )
    assert empty_tbl.num_rows == 0
    assert SPEC_9_1_RAW_EVENT_COLS.issubset(set(empty_tbl.column_names))


def test_tier1_sar_optical_and_tier2_detectors_with_guardrails(tmp_settings, narvik_bbox):
    repo, aoi, builder, cube_path = _setup_aoi_and_cube(tmp_settings, narvik_bbox)

    # ------------------------------------------------------------------
    # 1) S1 RTC CUSUM: 9 passes on Asc rel139; pass 8 adds -4 dB wet-snow drop
    #    + 10x10 +10 dB target + anomaly inside ls_mask=2 (must be masked!)
    # ------------------------------------------------------------------
    ls_mask = np.zeros((64, 64), dtype=np.uint8)
    ls_mask[44:56, 44:56] = 2  # layover zone

    rng = np.random.default_rng(7)
    for i in range(9):
        vv = np.full((64, 64), -12.0, dtype=np.float32) + rng.normal(0.0, 0.25, (64, 64)).astype(np.float32)
        vh = np.full((64, 64), -18.0, dtype=np.float32) + rng.normal(0.0, 0.25, (64, 64)).astype(np.float32)
        if i == 8:
            vv -= 4.0  # regional wet-snow drop (-4 dB)
            vh -= 4.0
            vv[20:30, 20:30] += 10.0  # real 10x10 (+10 dB) target on valid terrain
            vh[20:30, 20:30] += 10.0
            vv[45:55, 45:55] += 12.0  # layover anomaly inside ls_mask=2 (must be masked)
            vh[45:55, 45:55] += 12.0
        builder.append_s1_slice(
            aoi,
            "planetary_computer",
            "ASCENDING",
            139,
            f"2026-11-{i + 1:02d}T05:00:00Z",
            np.stack([vv, vh], axis=0),
            is_linear=False,
            ls_mask=ls_mask if i == 0 else None,
            platform="sentinel-1c",
            stac_item_id=f"S1C_REL139_{i}",
        )

    ctx_s1 = DetectorContext(
        run_id="run-s1-001",
        aoi_id=aoi.aoi_id,
        aoi_slug=aoi.slug,
        metric_crs=aoi.metric_crs,
        zarr_uri=str(cube_path),
        source_catalog="planetary_computer",
        orbit_direction="ASCENDING",
        relative_orbit=139,
        t0_utc="2026-11-01T05:00:00Z",
        t1_utc="2026-11-09T05:00:00Z",
        output_dir=tmp_settings.detections_dir / aoi.slug / "run-s1-001",
        params={},
    )
    run_s1, res_s1 = run_detector("s1_rtc_cusum", aoi, ctx_s1, repo)
    assert run_s1.status == "succeeded"
    assert res_s1.score_cog_path.exists() and res_s1.mask_cog_path.exists()
    assert res_s1.sar_change_pair_cog_path is not None and res_s1.sar_change_pair_cog_path.exists()
    assert res_s1.metrics["wet_snow_or_freeze_thaw_risk"] is True
    assert res_s1.metrics["regional_db_shift"] <= -3.0

    # sar_change_pair.tif must be 4-band float32 compatible with Task 7 SarChangeRGB
    with rasterio.open(res_s1.sar_change_pair_cog_path) as src:
        assert src.count == 4 and src.descriptions == ("VV_t0_dB", "VV_t1_dB", "VH_t0_dB", "VH_t1_dB")
        pair_arr = src.read()
    rgb_vv = SarChangeRGB(pol="vv")(ImageData(np.ma.array(pair_arr)))
    rgb_vh = SarChangeRGB(pol="vh")(ImageData(np.ma.array(pair_arr)))
    assert rgb_vv.array.shape == (3, 64, 64) and rgb_vh.array.shape == (3, 64, 64)

    # Mask inside ls_mask=2 must be 255 (nodata/masked)
    with rasterio.open(res_s1.mask_cog_path) as msrc:
        mask_data = msrc.read(1)
    assert int(mask_data[50, 50]) == 255

    raw_s1 = pq.read_table(res_s1.raw_events_parquet_path)
    assert raw_s1.num_rows == 1  # layover masked; 10,000 m2 target detected
    assert SPEC_9_1_RAW_EVENT_COLS.issubset(set(raw_s1.column_names))
    row_s1 = raw_s1.to_pylist()[0]
    assert row_s1["event_elev_m"] == pytest.approx(15.0, abs=0.1)
    assert row_s1["area_m2"] == pytest.approx(10_000.0, rel=0.05)

    # S1 detector must reject missing relative_orbit
    with pytest.raises(ValueError, match="relative_orbit"):
        bad_ctx = DetectorContext(
            run_id="run-s1-bad",
            aoi_id=aoi.aoi_id,
            aoi_slug=aoi.slug,
            metric_crs=aoi.metric_crs,
            zarr_uri=str(cube_path),
            source_catalog="planetary_computer",
            orbit_direction="ASCENDING",
            relative_orbit=None,
            t0_utc="2026-11-01T05:00:00Z",
            t1_utc="2026-11-09T05:00:00Z",
            output_dir=tmp_settings.detections_dir / aoi.slug / "run-s1-bad",
            params={},
        )
        run_detector("s1_rtc_cusum", aoi, bad_ctx, repo)

    # ------------------------------------------------------------------
    # 2) S2 Optical CVA: 4 clear passes, pass 3 drops B08 NIR & raises B04 Red on 10x10 patch
    #    Plus solar_zenith_deg=85.0 sets optical_polar_night_or_cloud_gap=True
    # ------------------------------------------------------------------
    scl_clear = np.full((64, 64), 4, dtype=np.uint8)
    for i in range(4):
        s2_raw = np.full((12, 64, 64), 2000, dtype=np.uint16)
        s2_raw[2] = 1600  # B03 Green
        s2_raw[3] = 1500  # B04 Red
        s2_raw[7] = 5500  # B08 NIR
        s2_raw[11] = 2000  # B12 SWIR2
        if i == 3:
            s2_raw[7, 15:25, 15:25] = 1800  # drop NIR
            s2_raw[3, 15:25, 15:25] = 4500  # raise Red
            s2_raw[11, 15:25, 15:25] = 4200  # raise SWIR2
        builder.append_s2_slice(
            aoi,
            f"2026-09-{i * 5 + 1:02d}T10:20:00Z",
            s2_raw,
            scl_clear,
            solar_zenith_deg=55.0,
            is_collection1=True,
        )

    ctx_s2 = DetectorContext(
        run_id="run-s2-001",
        aoi_id=aoi.aoi_id,
        aoi_slug=aoi.slug,
        metric_crs=aoi.metric_crs,
        zarr_uri=str(cube_path),
        source_catalog="earth_search",
        orbit_direction="OPTICAL",
        relative_orbit=None,
        t0_utc="2026-09-01T10:20:00Z",
        t1_utc="2026-09-16T10:20:00Z",
        output_dir=tmp_settings.detections_dir / aoi.slug / "run-s2-001",
        params={},
    )
    run_s2, res_s2 = run_detector("s2_omni_cva", aoi, ctx_s2, repo)
    assert run_s2.status == "succeeded"
    assert res_s2.sar_change_pair_cog_path is None
    assert res_s2.metrics["optical_polar_night_or_cloud_gap"] is False
    raw_s2 = pq.read_table(res_s2.raw_events_parquet_path)
    assert raw_s2.num_rows >= 1
    assert raw_s2.to_pylist()[0]["event_elev_m"] == pytest.approx(15.0, abs=0.1)

    # Polar night pass (solar_zenith_deg = 85.0 > 80.0) flags optical_polar_night_or_cloud_gap=True
    s2_polar = np.full((12, 64, 64), 2000, dtype=np.uint16)
    s2_polar[3] = 1500
    s2_polar[7] = 5500
    s2_polar[7, 15:25, 15:25] = 1800
    s2_polar[3, 15:25, 15:25] = 4500
    builder.append_s2_slice(
        aoi,
        "2026-12-10T10:20:00Z",
        s2_polar,
        scl_clear,
        solar_zenith_deg=85.0,
        is_collection1=True,
    )
    ctx_s2_polar = DetectorContext(
        run_id="run-s2-polar",
        aoi_id=aoi.aoi_id,
        aoi_slug=aoi.slug,
        metric_crs=aoi.metric_crs,
        zarr_uri=str(cube_path),
        source_catalog="earth_search",
        orbit_direction="OPTICAL",
        relative_orbit=None,
        t0_utc="2026-09-01T10:20:00Z",
        t1_utc="2026-12-10T10:20:00Z",
        output_dir=tmp_settings.detections_dir / aoi.slug / "run-s2-polar",
        params={},
    )
    _, res_s2_polar = run_detector("s2_omni_cva", aoi, ctx_s2_polar, repo)
    assert res_s2_polar.metrics["optical_polar_night_or_cloud_gap"] is True

    # High-cloud window (<2 clear passes) flags optical_polar_night_or_cloud_gap=True & emits 0 events cleanly
    builder.append_s2_slice(
        aoi,
        "2026-12-20T10:20:00Z",
        s2_polar,
        np.full((64, 64), 9, dtype=np.uint8),  # 100% thick cloud
        solar_zenith_deg=70.0,
        is_collection1=True,
    )
    builder.append_s2_slice(
        aoi,
        "2026-12-25T10:20:00Z",
        s2_polar,
        np.full((64, 64), 9, dtype=np.uint8),  # 100% thick cloud
        solar_zenith_deg=70.0,
        is_collection1=True,
    )
    ctx_s2_cloud = DetectorContext(
        run_id="run-s2-cloud",
        aoi_id=aoi.aoi_id,
        aoi_slug=aoi.slug,
        metric_crs=aoi.metric_crs,
        zarr_uri=str(cube_path),
        source_catalog="earth_search",
        orbit_direction="OPTICAL",
        relative_orbit=None,
        t0_utc="2026-12-19T00:00:00Z",
        t1_utc="2026-12-26T00:00:00Z",
        output_dir=tmp_settings.detections_dir / aoi.slug / "run-s2-cloud",
        params={},
    )
    _, res_s2_cloud = run_detector("s2_omni_cva", aoi, ctx_s2_cloud, repo)
    assert res_s2_cloud.metrics["optical_polar_night_or_cloud_gap"] is True
    assert pq.read_table(res_s2_cloud.raw_events_parquet_path).num_rows == 0

    # ------------------------------------------------------------------
    # 3) Tier 2 AlphaEarth cosine: 2024 vs 2025 orthogonal 64-D vector flip on 10x10 patch
    # ------------------------------------------------------------------
    emb_2024 = np.zeros((64, 64, 64), dtype=np.int8)
    emb_2024[0] = 100
    emb_2025 = emb_2024.copy()
    emb_2025[0, 30:40, 30:40] = 0
    emb_2025[1, 30:40, 30:40] = 100  # orthogonal flip -> cosine distance = 1.0

    builder.append_alphaearth_slice(aoi, 2024, emb_2024)
    builder.append_alphaearth_slice(aoi, 2025, emb_2025)

    ctx_ae = DetectorContext(
        run_id="run-ae-001",
        aoi_id=aoi.aoi_id,
        aoi_slug=aoi.slug,
        metric_crs=aoi.metric_crs,
        zarr_uri=str(cube_path),
        source_catalog="alphaearth",
        orbit_direction="FUSED",
        relative_orbit=None,
        t0_utc="2024-01-01T00:00:00Z",
        t1_utc="2025-01-01T00:00:00Z",
        output_dir=tmp_settings.detections_dir / aoi.slug / "run-ae-001",
        params={},
    )
    run_ae, res_ae = run_detector("alphaearth_cosine", aoi, ctx_ae, repo)
    assert run_ae.status == "succeeded"
    raw_ae = pq.read_table(res_ae.raw_events_parquet_path)
    assert raw_ae.num_rows == 1
    assert raw_ae.to_pylist()[0]["event_elev_m"] == pytest.approx(15.0, abs=0.1)


def test_spatial_split_deterministic_and_tier2_probe_trains_on_25_labels(tmp_settings, narvik_bbox):
    repo, aoi, _, _ = _setup_aoi_and_cube(tmp_settings, narvik_bbox)

    # Deterministic xxhash64(h3_r6) % 10 split
    assert compute_spatial_split(604123456789) == compute_spatial_split(604123456789)
    splits = {compute_spatial_split(604123456000 + i) for i in range(200)}
    assert splits == {"train", "val", "test"}

    # Seed detector run + incident + 28 reviewed events (14 confirmed_change, 14 false_positive) + 1 unreviewed
    run_id = "run-seed-probe"
    repo.create_detector_run(
        DetectorRunRecord(
            run_id=run_id,
            aoi_id=aoi.aoi_id,
            detector_name="s1_rtc_cusum",
            detector_tier=1,
            model_version="1.0.0",
            source_catalog="planetary_computer",
            orbit_direction="ASCENDING",
            relative_orbit=139,
            t0_utc="2026-11-01T00:00:00Z",
            t1_utc="2026-11-15T00:00:00Z",
            status="succeeded",
            created_at="2026-11-15T01:00:00Z",
        )
    )
    _, r8_base = compute_h3_cells_uint64(17.43, 68.44)
    inc_id = "inc-seed-1"
    repo.create_incident(
        IncidentRecord(
            incident_id=inc_id,
            aoi_id=aoi.aoi_id,
            h3_r8=r8_base,
            geom_wkb=wkb.dumps(Point(17.43, 68.44)),
            first_seen_utc="2026-11-01T00:00:00Z",
            last_seen_utc="2026-11-15T00:00:00Z",
            status="open",
            corroborating_run_count=1,
            corroborating_sensors_json=json.dumps(["s1_pc_asc_rel139"]),
            source_license_tiers_json=json.dumps([str(LicenseTier.PERMISSIVE)]),
            updated_at="2026-11-15T01:00:00Z",
        )
    )

    for idx in range(28):
        is_pos = idx < 14
        lon = 17.30 + (idx % 7) * 0.03
        lat = 68.38 + (idx // 7) * 0.03
        _, r8 = compute_h3_cells_uint64(lon, lat)
        ev_id = f"ev-probe-{idx:02d}"
        repo.upsert_review_event(
            ReviewEventRecord(
                event_id=ev_id,
                run_id=run_id,
                incident_id=inc_id,
                aoi_id=aoi.aoi_id,
                detector_name="s1_rtc_cusum",
                t0_utc="2026-11-01T00:00:00Z",
                t1_utc="2026-11-15T00:00:00Z",
                centroid_lon=lon,
                centroid_lat=lat,
                event_elev_m=15.0 if is_pos else 120.0,
                area_m2=8000.0 + idx * 100.0 if is_pos else 450.0 + idx * 10.0,
                h3_r8=r8,
                confidence=0.88 if is_pos else 0.22,
                change_type_pred="construction" if is_pos else "other_change",
                caveat_flags_json=json.dumps({"wet_snow_or_freeze_thaw_risk": not is_pos}),
                correlation_status="final",
                correlated_at="2026-11-16T01:00:00Z",
                correlation_summary_json=json.dumps(
                    {
                        "dominant_bedrock_en": "Gneiss",
                        "unique_vessels": 2 if is_pos else 0,
                    }
                ),
                source_license_tiers_json=json.dumps(
                    [str(LicenseTier.PERMISSIVE)] if idx < 27 else [str(LicenseTier.NON_COMMERCIAL)]
                ),
                review_status="confirmed_change" if is_pos else "false_positive",
                true_label="construction" if is_pos else "false_positive_sar_speckle",
                reviewed_at="2026-11-16T02:00:00Z",
            )
        )

    # Add 1 unreviewed event (must be omitted from training manifest)
    repo.upsert_review_event(
        ReviewEventRecord(
            event_id="ev-unreviewed",
            run_id=run_id,
            incident_id=inc_id,
            aoi_id=aoi.aoi_id,
            detector_name="s1_rtc_cusum",
            t0_utc="2026-11-01T00:00:00Z",
            t1_utc="2026-11-15T00:00:00Z",
            centroid_lon=17.43,
            centroid_lat=68.44,
            event_elev_m=15.0,
            area_m2=1000.0,
            h3_r8=r8_base,
            confidence=0.5,
            change_type_pred="other_change",
            caveat_flags_json="{}",
            source_license_tiers_json=json.dumps([str(LicenseTier.PERMISSIVE)]),
            review_status="unreviewed",
        )
    )

    manifest_path = export_sample_manifest(aoi, repo, tmp_settings)
    assert manifest_path.exists()
    mtbl = pq.read_table(manifest_path)
    assert mtbl.num_rows == 28
    assert SPEC_9_1_MANIFEST_COLS.issubset(set(mtbl.column_names))

    # Verify h3_r6 is the exact parent of h3_r8 and split is valid
    sample0 = mtbl.to_pylist()[0]
    expected_r6 = h3.str_to_int(h3.cell_to_parent(h3_uint64_to_hex(sample0["h3_r8"]), 6))
    assert sample0["h3_r6"] == expected_r6
    assert sample0["split"] in {"train", "val", "test"}

    # Train Tier 2 sklearn probe
    model_path = tmp_settings.detections_dir / "probe.joblib"
    metrics = train_tier2_probe(manifest_path, model_path, min_labels=25)
    assert metrics["n_samples"] == 28
    assert metrics["train_accuracy"] >= 0.8
    assert model_path.exists()
    bundle = joblib.load(model_path)
    assert "model" in bundle and "feature_names" in bundle

    # Enforces min_labels floor
    with pytest.raises(ValueError, match="min_labels"):
        train_tier2_probe(manifest_path, model_path, min_labels=50)

    # Commercial license profile filters out NON_COMMERCIAL-tainted sample during manifest export
    commercial_settings = tmp_settings.model_copy(
        update={"license_profile": LicenseProfile.commercial_permissive_only}
    )
    comm_manifest = export_sample_manifest(aoi, repo, commercial_settings)
    assert pq.read_table(comm_manifest).num_rows == 27


def test_detector_registry_and_failed_run_status(tmp_settings, narvik_bbox):
    repo, aoi, _, _ = _setup_aoi_and_cube(tmp_settings, narvik_bbox)

    assert set(DETECTOR_REGISTRY.keys()) >= {"s2_omni_cva", "s1_rtc_cusum", "alphaearth_cosine"}
    assert isinstance(DETECTOR_REGISTRY["s2_omni_cva"], S2OmniCvaDetector)
    assert isinstance(DETECTOR_REGISTRY["s1_rtc_cusum"], S1RtcCusumDetector)
    assert isinstance(DETECTOR_REGISTRY["alphaearth_cosine"], AlphaEarthCosineDetector)

    # Verify protocol conformance of spec attributes
    for det in DETECTOR_REGISTRY.values():
        assert isinstance(det.spec, DetectorSpec)
        assert callable(det.run)
        assert isinstance(det, ChangeDetector)

    ctx_fail = DetectorContext(
        run_id="run-missing-cube",
        aoi_id=aoi.aoi_id,
        aoi_slug=aoi.slug,
        metric_crs=aoi.metric_crs,
        zarr_uri=str(tmp_settings.cubes_dir / "does-not-exist.zarr"),
        source_catalog="earth_search",
        orbit_direction="OPTICAL",
        relative_orbit=None,
        t0_utc="2026-11-01T00:00:00Z",
        t1_utc="2026-11-15T00:00:00Z",
        output_dir=tmp_settings.detections_dir / aoi.slug / "run-missing-cube",
        params={},
    )
    with pytest.raises(KeyError):
        run_detector("nonexistent_detector", aoi, ctx_fail, repo)

    with pytest.raises(FileNotFoundError):
        run_detector("s2_omni_cva", aoi, ctx_fail, repo)

    failed_rec = repo.get_detector_run("run-missing-cube")
    assert failed_rec is not None and failed_rec.status == "failed"
    assert isinstance(DetectorResult, type)
