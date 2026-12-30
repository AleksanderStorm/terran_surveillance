"""End-to-end offline Phase 0 + Phase 1 vertical slice and CLI/Marimo triage tests (Task 12)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from pyproj import Transformer
from shapely import wkb
from shapely.geometry import LineString, Point, Polygon, mapping
from typer.testing import CliRunner

from terran.api.app import create_app
from terran.cli import app as cli_app
from terran.config import LicenseTier, Settings
from terran.correlation.lifecycle import correlate_detector_run, run_deferred_recorrelation
from terran.db.duckdb_client import ADSB_TRACK_SCHEMA, AIS_TRACK_SCHEMA
from terran.db.repositories import TerranRepository, VesselRecord
from terran.eo.cube import ArdCubeBuilder
from terran.geo_utils import compute_h3_cells_uint64, write_geoparquet_1_1
from terran.geology.etl import GeologySourceSpec, run_geology_etl
from terran.ui.triage_app import build_event_chip_urls, load_triage_queue, submit_triage_verdict


def _write_geojson(path: Path, features: list[dict]) -> Path:
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    return path


def test_cli_help_lists_all_commands() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["--help"])
    assert res.exit_code == 0
    for cmd in (
        "init",
        "aoi",
        "geology",
        "stac",
        "cube",
        "backfill",
        "tracks",
        "cv",
        "re-correlate",
        "manifest",
        "probe",
        "backup",
        "serve",
    ):
        assert cmd in res.output


def test_full_offline_phase0_phase1_vertical_slice(
    tmp_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERRAN_DATA_DIR", str(tmp_settings.data_dir))
    monkeypatch.setenv("TERRAN_LICENSE_PROFILE", "personal_research")
    runner = CliRunner()

    # 1) CLI `terran init` + `terran aoi add` + `terran aoi list`
    res_init = runner.invoke(cli_app, ["init"])
    assert res_init.exit_code == 0, res_init.output

    res_add = runner.invoke(
        cli_app,
        ["aoi", "add", "narvik-fjord", "--bbox", "17.20,68.35,17.65,68.55", "--region", "nordic"],
    )
    assert res_add.exit_code == 0, res_add.output
    res_list = runner.invoke(cli_app, ["aoi", "list"])
    assert res_list.exit_code == 0 and "narvik-fjord" in res_list.output

    repo = TerranRepository(tmp_settings.sqlite_path)
    aoi = repo.get_aoi_by_slug("narvik-fjord")
    assert aoi is not None and aoi.metric_crs == "EPSG:25833"

    # Compute exact metric and CRS84 location of the 10x10 change target (rows 20:30, cols 20:30 in 64x64 cube)
    height, width = 64, 64
    tx = aoi.grid_origin_x + 25.0 * aoi.grid_res_m
    ty = aoi.grid_origin_y + (height - 25.0) * aoi.grid_res_m
    to_crs84 = Transformer.from_crs(aoi.metric_crs, "OGC:CRS84", always_xy=True)
    target_lon, target_lat = to_crs84.transform(tx, ty)

    # 2) Run geology ETL (NGU gneis bedrock + nearby fault line <= 250 m in EPSG:25833)
    bedrock_poly = Polygon(
        [
            (tx - 500.0, ty - 500.0),
            (tx + 500.0, ty - 500.0),
            (tx + 500.0, ty + 500.0),
            (tx - 500.0, ty + 500.0),
        ]
    )
    fault_line = LineString([(tx + 120.0, ty - 300.0), (tx + 120.0, ty + 300.0)])
    bedrock_gj = _write_geojson(
        tmp_path / "gneis.geojson",
        [
            {
                "type": "Feature",
                "id": "NGU-GNEIS-1",
                "properties": {"hovedbergart": "gneis", "age": "Precambrian"},
                "geometry": mapping(bedrock_poly),
            }
        ],
    )
    fault_gj = _write_geojson(
        tmp_path / "fault.geojson",
        [
            {
                "type": "Feature",
                "id": "NGU-FLT-1",
                "properties": {"line_type": "fault", "label_en": "Narvik Shear Fault"},
                "geometry": mapping(fault_line),
            }
        ],
    )
    run_geology_etl(
        [
            GeologySourceSpec(
                path=bedrock_gj,
                domain="bedrock",
                source_dataset="ngu_berggrunn",
                source_crs="EPSG:25833",
                lith_field="hovedbergart",
                age_field="age",
            ),
            GeologySourceSpec(
                path=fault_gj,
                domain="line",
                source_dataset="ngu_berggrunn",
                source_crs="EPSG:25833",
                line_type_field="line_type",
            ),
        ],
        tmp_settings,
    )

    # 3) Build synthetic Zarr v3 cube (static_terrain + 8 S1 Asc rel139 passes w/ 10x10 change target)
    builder = ArdCubeBuilder(tmp_settings, repo)
    builder.ensure_cube_structure(aoi)
    builder.write_static_terrain(
        aoi,
        {
            "elev_egm2008_m": np.full((height, width), 25.0, dtype=np.float32),
            "slope_deg": np.full((height, width), 2.0, dtype=np.float32),
            "aspect_deg": np.zeros((height, width), dtype=np.float32),
            "water_mask": np.zeros((height, width), dtype=np.float32),
            "bathy_lat_m": np.full((height, width), np.nan, dtype=np.float32),
        },
    )

    rng = np.random.default_rng(42)
    t1_dt = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    ls_mask = np.zeros((height, width), dtype=np.uint8)
    for idx in range(8):
        acq_dt = t1_dt - timedelta(days=6 * (7 - idx))
        vv_db = np.full((height, width), -12.0, dtype=np.float32) + rng.normal(0.0, 0.25, (height, width)).astype(
            np.float32
        )
        vh_db = np.full((height, width), -18.0, dtype=np.float32) + rng.normal(0.0, 0.25, (height, width)).astype(
            np.float32
        )
        if idx == 7:
            vv_db[20:30, 20:30] += 12.0
            vh_db[20:30, 20:30] += 10.0
        builder.append_s1_slice(
            aoi,
            source_catalog="planetary_computer",
            orbit_direction="ASCENDING",
            relative_orbit=139,
            acquisition_utc=acq_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            vv_vh=np.stack([vv_db, vh_db], axis=0),
            is_linear=False,
            ls_mask=ls_mask if idx == 0 else None,
        )

    # Run Tier 1B `s1_rtc_cusum` via CLI (without immediate correlation so we stage traffic first)
    t0_s = (t1_dt - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1_s = t1_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    res_cv = runner.invoke(
        cli_app,
        [
            "cv",
            "run",
            "narvik-fjord",
            "--detector",
            "s1_rtc_cusum",
            "--t0",
            t0_s,
            "--t1",
            t1_s,
            "--source-catalog",
            "planetary_computer",
            "--orbit",
            "ASCENDING",
            "--relative-orbit",
            "139",
            "--no-correlate",
        ],
    )
    assert res_cv.exit_code == 0, res_cv.output
    runs = repo.list_detector_runs(aoi_id=aoi.aoi_id)
    assert len(runs) == 1 and runs[0].status == "succeeded"
    run_rec = runs[0]

    # 4) Ingest compacted AIS dredger (PERMISSIVE, enriched via registry mirror) + staging landed heli (NON_COMMERCIAL)
    r5, r8 = compute_h3_cells_uint64(target_lon, target_lat)
    repo.upsert_vessel(
        VesselRecord(
            mmsi=257999001,
            vessel_name="NARVIK DREDGER",
            ship_type_code=33,
            ais_class="A",
            length_m=52.0,
            source_adapter="kystverket_msg5",
            updated_at=t1_s,
        )
    )
    repo.export_registry_mirrors(tmp_settings.metadata_dir)

    ais_rows = [
        {
            "ts_utc": t1_dt - timedelta(minutes=4),
            "mmsi": 257999001,
            "imo": None,
            "vessel_name": None,
            "ship_type_code": None,
            "ais_class": "A",
            "lon": target_lon - 0.0005,
            "lat": target_lat,
            "sog_mps": 0.3,
            "cog_deg": 90.0,
            "heading_deg": 90.0,
            "rot_deg_min": 0.0,
            "nav_status": 0,
            "length_m": None,
            "draught_m": None,
            "source_adapter": "kystverket_tcp",
            "license_tier": str(LicenseTier.PERMISSIVE),
            "privacy_filtered_source": True,
            "gnss_anomaly_flag": False,
            "h3_r5": r5,
            "h3_r8": r8,
            "bbox": {"xmin": target_lon - 0.0005, "ymin": target_lat, "xmax": target_lon - 0.0005, "ymax": target_lat},
            "geometry": wkb.dumps(Point(target_lon - 0.0005, target_lat)),
        },
        {
            "ts_utc": t1_dt + timedelta(minutes=4),
            "mmsi": 257999001,
            "imo": None,
            "vessel_name": None,
            "ship_type_code": None,
            "ais_class": "A",
            "lon": target_lon + 0.0005,
            "lat": target_lat,
            "sog_mps": 0.3,
            "cog_deg": 90.0,
            "heading_deg": 90.0,
            "rot_deg_min": 0.0,
            "nav_status": 0,
            "length_m": None,
            "draught_m": None,
            "source_adapter": "kystverket_tcp",
            "license_tier": str(LicenseTier.PERMISSIVE),
            "privacy_filtered_source": True,
            "gnss_anomaly_flag": False,
            "h3_r5": r5,
            "h3_r8": r8,
            "bbox": {"xmin": target_lon + 0.0005, "ymin": target_lat, "xmax": target_lon + 0.0005, "ymax": target_lat},
            "geometry": wkb.dumps(Point(target_lon + 0.0005, target_lat)),
        },
    ]
    ais_tbl = pa.table(
        {f.name: pa.array([r[f.name] for r in ais_rows], type=f.type) for f in AIS_TRACK_SCHEMA},
        schema=AIS_TRACK_SCHEMA,
    )
    write_geoparquet_1_1(ais_tbl, tmp_settings.tracks_staging_dir / "ais" / "20261210_12_kystverket_tcp.parquet")
    res_compact = runner.invoke(cli_app, ["tracks", "compact", "--domain", "ais"])
    assert res_compact.exit_code == 0, res_compact.output

    # Staging ADS-B landed helicopter (NON_COMMERCIAL) left in staging/ to exercise staging + compacted union
    adsb_rows = [
        {
            "ts_utc": t1_dt - timedelta(minutes=2),
            "icao24": "478hel",
            "callsign": "LNHEL",
            "registration": "LN-OHE",
            "aircraft_type": "S92",
            "category": "A7",
            "lon": target_lon,
            "lat": target_lat,
            "on_ground": True,
            "alt_baro_m": None,
            "alt_geom_m": None,
            "gs_mps": 0.0,
            "track_deg": 0.0,
            "baro_rate_mps": 0.0,
            "squawk": "7000",
            "nic": 3,
            "nac_p": 4,
            "sil": 2,
            "is_mlat": False,
            "is_military_hint": False,
            "source_adapter": "adsb_fi",
            "license_tier": str(LicenseTier.NON_COMMERCIAL),
            "gnss_anomaly_flag": True,
            "h3_r5": r5,
            "h3_r8": r8,
            "bbox": {"xmin": target_lon, "ymin": target_lat, "xmax": target_lon, "ymax": target_lat},
            "geometry": wkb.dumps(Point(target_lon, target_lat)),
        }
    ]
    adsb_tbl = pa.table(
        {f.name: pa.array([r[f.name] for r in adsb_rows], type=f.type) for f in ADSB_TRACK_SCHEMA},
        schema=ADSB_TRACK_SCHEMA,
    )
    write_geoparquet_1_1(adsb_tbl, tmp_settings.tracks_staging_dir / "adsb" / "20261210_12_adsb_fi.parquet")

    # 5) Correlate provisional -> promote final at t1 + 25h -> verify Marimo triage helpers
    correlate_detector_run(run_rec.run_id, tmp_settings, repo, mode="provisional")
    events = repo.list_review_events(aoi_id=aoi.aoi_id)
    assert len(events) == 1
    ev_id = events[0].event_id
    assert "NON_COMMERCIAL" in json.loads(events[0].source_license_tiers_json)

    assert run_deferred_recorrelation(tmp_settings, repo, now_utc=t1_dt + timedelta(hours=25)) == 1
    ev_final = repo.get_review_event(ev_id)
    assert ev_final is not None and ev_final.correlation_status == "final"

    queue = load_triage_queue(repo, aoi_slug="narvik-fjord")
    assert len(queue) == 1 and queue[0]["event_id"] == ev_id
    assert queue[0]["correlation_summary"]["dominant_bedrock_en"] == "Gneiss"

    refreshed_run = repo.get_detector_run(run_rec.run_id)
    assert refreshed_run is not None
    chips = build_event_chip_urls(refreshed_run, ev_final)
    assert chips["sar_change_rgb"].startswith("/cog/") and "sig=" not in chips["sar_change_rgb"]
    assert chips["change_score"].startswith("/cog/")

    verdict = submit_triage_verdict(
        repo, ev_id, "confirmed_change", "coastal_maritime", "Confirmed dredger work on gneiss headland"
    )
    assert verdict.review_status == "confirmed_change" and verdict.true_label == "coastal_maritime"
    assert repo.list_incidents(aoi_id=aoi.aoi_id)[0].status == "confirmed_change"

    # 6) FastAPI GET /api/v1/events/{id}/context full dossier
    client = TestClient(create_app(tmp_settings, start_scheduler=False))
    ctx_resp = client.get(f"/api/v1/events/{ev_id}/context")
    assert ctx_resp.status_code == 200
    dossier = ctx_resp.json()
    assert dossier["correlation_summary"]["dominant_bedrock_en"] == "Gneiss"
    assert dossier["correlation_summary"]["workboat_or_dredger_present"] is True
    assert dossier["correlation_summary"]["landed_aircraft_present"] is True
    assert dossier["correlation_summary"]["nearest_fault_m"] is not None
    assert dossier["correlation_summary"]["nearest_fault_m"] <= 250.0
    assert len(dossier["overpass_matches"]["ais"]) >= 1
    assert dossier["preview_chips"]["sar_change_rgb"].startswith("/cog/")

    # 7) CLI `terran re-correlate --license-profile commercial_permissive_only` strips NON_COMMERCIAL
    res_recorr = runner.invoke(
        cli_app, ["re-correlate", "--license-profile", "commercial_permissive_only"]
    )
    assert res_recorr.exit_code == 0, res_recorr.output
    ev_clean = repo.get_review_event(ev_id)
    assert ev_clean is not None
    assert "NON_COMMERCIAL" not in json.loads(ev_clean.source_license_tiers_json)
    assert ev_clean.review_status == "confirmed_change"  # Human verdict preserved!
    assert json.loads(ev_clean.correlation_summary_json or "{}")["unique_low_alt_aircraft"] == 0

    # Export HITL manifest via CLI
    res_manifest = runner.invoke(cli_app, ["manifest", "export", "narvik-fjord"])
    assert res_manifest.exit_code == 0, res_manifest.output
    manifest_pq = tmp_settings.manifests_dir / "narvik-fjord_samples.parquet"
    assert manifest_pq.exists() and pq.read_table(manifest_pq).num_rows == 1

    # 8) CLI `terran backup` creates verified SQLite snapshot
    res_backup = runner.invoke(cli_app, ["backup"])
    assert res_backup.exit_code == 0, res_backup.output
    backups = list(tmp_settings.backups_dir.glob("terran-*.db"))
    assert len(backups) == 1
    assert TerranRepository(backups[0]).get_aoi_by_slug("narvik-fjord") is not None
