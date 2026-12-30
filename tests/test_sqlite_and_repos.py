"""Unit tests for Task 2: SQLite WAL schema, online backup, repositories, and registry mirrors."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pyarrow.parquet as pq
import pytest
from shapely import wkb
from shapely.geometry import Point

from terran.config import LicenseTier, Settings
from terran.db.repositories import (
    AircraftRecord,
    CollectorStateRecord,
    CubeSliceRecord,
    DetectorRunRecord,
    IncidentRecord,
    ReviewEventRecord,
    TerranRepository,
    VesselRecord,
)
from terran.db.sqlite import SCHEMA_SQL, backup_sqlite_db, init_sqlite_db, open_sqlite


def test_schema_pragmas_tables_indexes_and_sar_orbit_check(tmp_settings: Settings) -> None:
    db_path = init_sqlite_db(tmp_settings.sqlite_path)
    # Idempotent re-initialization must succeed cleanly
    assert init_sqlite_db(db_path) == db_path
    assert "CREATE TABLE aois" in SCHEMA_SQL

    con = open_sqlite(db_path)
    try:
        assert con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert con.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
        assert con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert con.execute("PRAGMA busy_timeout").fetchone()[0] == 5000

        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {
            "aois",
            "collector_state",
            "vessel_registry",
            "aircraft_registry",
            "cube_slices",
            "ingestion_jobs",
            "detector_runs",
            "incidents",
            "review_events",
            "alerts",
        }.issubset(tables)

        idxs = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert {
            "idx_incidents_aoi_h3",
            "idx_review_events_queue",
            "idx_review_events_recorr",
            "idx_detector_runs_aoi",
            "idx_cube_slices_lru",
            "idx_jobs_status",
            "idx_alerts_unacked",
        }.issubset(idxs)
    finally:
        con.close()

    repo = TerranRepository(db_path)
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")
    assert aoi.metric_crs == "EPSG:25833"
    assert aoi.grid_origin_x % 10.0 == 0.0
    assert aoi.grid_origin_y % 10.0 == 0.0
    assert 25.0 <= aoi.geoid_undulation_m <= 48.0
    assert len(json.loads(aoi.h3_r5_cells_json)) >= 1
    assert repo.get_aoi(aoi.aoi_id) == aoi
    assert repo.get_aoi_by_slug("narvik-fjord") == aoi

    aoi_global = repo.create_aoi("sf-bay", "SF Bay", (-122.5, 37.7, -122.3, 37.8), "global")
    assert aoi_global.metric_crs == "EPSG:32610"
    assert len(repo.list_aois()) == 2
    updated_aoi = repo.update_aoi(aoi_global.aoi_id, name="San Francisco Bay", active=False)
    assert updated_aoi is not None and updated_aoi.name == "San Francisco Bay" and updated_aoi.active == 0
    assert [a.slug for a in repo.list_aois(active_only=True)] == ["narvik-fjord"]

    # SAR ASCENDING/DESCENDING without relative_orbit rejected by SQLite CHECK constraint
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_detector_run(
            DetectorRunRecord(
                run_id="r1",
                aoi_id=aoi.aoi_id,
                detector_name="s1_rtc_cusum",
                detector_tier=1,
                model_version="1.0",
                source_catalog="planetary_computer",
                orbit_direction="ASCENDING",
                relative_orbit=None,
                t0_utc="2026-11-01T00:00:00Z",
                t1_utc="2026-11-15T00:00:00Z",
                status="queued",
                created_at="2026-11-15T01:00:00Z",
            )
        )

    # OPTICAL run with relative_orbit=None succeeds
    repo.create_detector_run(
        DetectorRunRecord(
            run_id="r_opt",
            aoi_id=aoi.aoi_id,
            detector_name="s2_omni_cva",
            detector_tier=1,
            model_version="1.0",
            source_catalog="earth_search",
            orbit_direction="OPTICAL",
            relative_orbit=None,
            t0_utc="2026-11-01T00:00:00Z",
            t1_utc="2026-11-15T00:00:00Z",
            status="queued",
            created_at="2026-11-15T01:00:00Z",
        )
    )
    repo.update_detector_run(
        "r_opt",
        "succeeded",
        mask_cog_uri="/data/detections/narvik-fjord/r_opt/change_mask.tif",
        metrics_json='{"event_count": 2}',
    )
    run_loaded = repo.get_detector_run("r_opt")
    assert run_loaded is not None and run_loaded.status == "succeeded"
    assert run_loaded.mask_cog_uri == "/data/detections/narvik-fjord/r_opt/change_mask.tif"
    assert len(repo.list_detector_runs(aoi_id=aoi.aoi_id)) == 1


def test_registry_mirrors_review_rollup_alerts_and_online_backup(tmp_settings: Settings) -> None:
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))

    # Empty mirrors must still produce valid typed Parquet files
    v0, a0 = repo.export_registry_mirrors(tmp_settings.metadata_dir)
    assert pq.read_table(v0).num_rows == 0 and "mmsi" in pq.read_schema(v0).names
    assert pq.read_table(a0).num_rows == 0 and "icao24" in pq.read_schema(a0).names

    # Collector state upsert + list
    repo.upsert_collector_state(
        CollectorStateRecord(
            adapter_name="kystverket_tcp",
            license_tier=LicenseTier.PERMISSIVE,
            status="running",
            last_heartbeat_at="2026-12-01T00:00:00Z",
            rows_buffered=12,
            rows_flushed_total=500,
        )
    )
    states = repo.list_collector_states()
    assert len(states) == 1 and states[0].adapter_name == "kystverket_tcp"

    # Vessel & aircraft upserts (including partial update preservation) + Parquet mirrors
    repo.upsert_vessel(
        VesselRecord(
            mmsi=257123456,
            vessel_name="KV NORDKAPP",
            ship_type_code=52,
            ais_class="A",
            length_m=45.0,
            source_adapter="kystverket_msg5",
            updated_at="2026-12-01T00:00:00Z",
        )
    )
    repo.upsert_vessel(
        VesselRecord(
            mmsi=257123456,
            draught_m=4.2,
            source_adapter="barentswatch_static",
            updated_at="2026-12-01T01:00:00Z",
        )
    )
    repo.upsert_aircraft(
        AircraftRecord(
            icao24="478123",
            registration="LN-OHE",
            aircraft_type="S92",
            category="A7",
            is_military_hint=0,
            source_adapter="adsb_lol",
            updated_at="2026-12-01T00:00:00Z",
        )
    )
    v1, a1 = repo.export_registry_mirrors(tmp_settings.metadata_dir)
    vtbl, atbl = pq.read_table(v1), pq.read_table(a1)
    assert vtbl.num_rows == 1 and atbl.num_rows == 1
    vrow = vtbl.to_pylist()[0]
    assert vrow["vessel_name"] == "KV NORDKAPP" and vrow["ship_type_code"] == 52
    assert vrow["draught_m"] == pytest.approx(4.2, rel=1e-4)

    # Seed AOI + cube slices + ingestion jobs
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")
    repo.upsert_cube_slice(
        CubeSliceRecord(
            slice_id="sl1",
            aoi_id=aoi.aoi_id,
            sensor_group="s2_l2a",
            time_index=0,
            acquisition_utc="2026-06-01T10:00:00Z",
            shard_relpath="s2_l2a/bands/c/0",
            local_present=1,
            r2_synced=0,
            last_accessed_at="2026-06-02T00:00:00Z",
        )
    )
    # Not evictable until r2_synced=1
    assert repo.get_evictable_slices("2026-10-01T00:00:00Z") == []
    repo.mark_slice_r2_synced("sl1")
    evictable = repo.get_evictable_slices("2026-10-01T00:00:00Z")
    assert [s.slice_id for s in evictable] == ["sl1"]
    repo.mark_slice_evicted("sl1")
    assert repo.list_cube_slices(aoi_id=aoi.aoi_id, sensor_group="s2_l2a")[0].local_present == 0
    repo.mark_slice_hydrated("sl1", "2026-12-10T12:00:00Z")
    hydrated = repo.list_cube_slices(aoi_id=aoi.aoi_id)[0]
    assert hydrated.local_present == 1 and hydrated.last_accessed_at == "2026-12-10T12:00:00Z"

    job = repo.create_job("cv_run", {"detector": "s2_omni_cva"}, aoi_id=aoi.aoi_id)
    assert job.status == "queued"
    repo.update_job_status(job.job_id, "running", attempt=1)
    repo.update_job_status(job.job_id, "succeeded", artifact_uri="/data/detections/x")
    jobs = repo.list_jobs(status="succeeded")
    assert len(jobs) == 1 and jobs[0].started_at is not None and jobs[0].finished_at is not None

    # Seed run + incident + 2 review_events -> verify review verdict & incident rollup
    repo.create_detector_run(
        DetectorRunRecord(
            run_id="run1",
            aoi_id=aoi.aoi_id,
            detector_name="s1_rtc_cusum",
            detector_tier=1,
            model_version="1.0",
            source_catalog="planetary_computer",
            orbit_direction="ASCENDING",
            relative_orbit=139,
            t0_utc="2026-11-01T00:00:00Z",
            t1_utc="2026-11-15T00:00:00Z",
            status="succeeded",
            created_at="2026-11-15T01:00:00Z",
        )
    )
    inc = IncidentRecord(
        incident_id="inc1",
        aoi_id=aoi.aoi_id,
        h3_r8=612708280000000000,
        geom_wkb=wkb.dumps(Point(17.43, 68.44)),
        first_seen_utc="2026-11-15T00:00:00Z",
        last_seen_utc="2026-11-15T00:00:00Z",
        status="open",
        corroborating_run_count=1,
        corroborating_sensors_json='["s1_pc_asc_rel139"]',
        source_license_tiers_json='["PERMISSIVE"]',
        updated_at="2026-11-15T01:00:00Z",
    )
    repo.create_incident(inc)
    assert len(repo.find_open_incidents_in_cells(aoi.aoi_id, [612708280000000000], "2026-11-01T00:00:00Z")) == 1
    repo.update_incident("inc1", corroborating_run_count=2, last_seen_utc="2026-11-16T00:00:00Z")

    for eid, conf, corr_status in (("ev1", 0.91, "provisional"), ("ev2", 0.65, "final")):
        repo.upsert_review_event(
            ReviewEventRecord(
                event_id=eid,
                run_id="run1",
                incident_id="inc1",
                aoi_id=aoi.aoi_id,
                detector_name="s1_rtc_cusum",
                t0_utc="2026-11-01T00:00:00Z",
                t1_utc="2026-11-15T00:00:00Z",
                centroid_lon=17.43,
                centroid_lat=68.44,
                event_elev_m=15.0,
                area_m2=1200.0,
                h3_r8=612708280000000000,
                confidence=conf,
                change_type_pred="construction",
                caveat_flags_json='{"ais_privacy_gap_possible":false}',
                correlation_status=corr_status,
                source_license_tiers_json='["PERMISSIVE"]',
            )
        )

    assert [e.event_id for e in repo.find_provisional_events_ready_for_final("2026-11-16T00:00:00Z")] == ["ev1"]
    assert len(repo.list_review_events(aoi_id=aoi.aoi_id, min_confidence=0.8)) == 1

    # Marking only ev1 false_positive leaves incident open (ev2 still unreviewed)
    r1 = repo.record_review_verdict("ev1", "false_positive", "false_positive_sar_speckle", "speckle")
    assert r1.reviewed_at is not None and r1.true_label == "false_positive_sar_speckle"
    assert repo.list_incidents(aoi_id=aoi.aoi_id)[0].status == "open"

    # Marking ev2 false_positive too rolls up incident to false_positive
    repo.record_review_verdict("ev2", "false_positive", "false_positive_sar_speckle", "also speckle")
    assert repo.list_incidents(aoi_id=aoi.aoi_id)[0].status == "false_positive"

    # Confirming ev1 overrides incident status to confirmed_change (precedence rule)
    repo.record_review_verdict("ev1", "confirmed_change", "construction", "new pier")
    assert repo.list_incidents(aoi_id=aoi.aoi_id)[0].status == "confirmed_change"

    # Host-wide system_health alert (aoi_id=None) + acknowledge
    alert = repo.create_alert(
        "system_health",
        "warning",
        "Disk usage above 80%",
        details={"used_pct": 82.5},
    )
    assert alert.aoi_id is None and alert.acknowledged == 0
    assert len(repo.list_alerts(unacked_only=True, category="system_health")) == 1
    acked = repo.acknowledge_alert(alert.alert_id)
    assert acked is not None and acked.acknowledged == 1 and acked.acknowledged_at is not None
    assert repo.list_alerts(unacked_only=True) == []

    # Online SQLite .backup + retention pruning
    now = datetime(2026, 12, 30, 3, 0, tzinfo=UTC)
    stale_backup = tmp_settings.backups_dir / f"terran-{(now - timedelta(days=10)).strftime('%Y%m%d')}.db"
    recent_backup = tmp_settings.backups_dir / f"terran-{(now - timedelta(days=3)).strftime('%Y%m%d')}.db"
    stale_backup.write_bytes(b"stale")
    recent_backup.write_bytes(b"recent")

    snap = backup_sqlite_db(tmp_settings.sqlite_path, tmp_settings.backups_dir, retain_days=7, now_utc=now)
    assert snap.exists() and snap.name == "terran-20261230.db"
    assert not stale_backup.exists()
    assert recent_backup.exists()
    # Backup snapshot must be a valid readable SQLite database containing our AOI
    backup_repo = TerranRepository(snap)
    assert backup_repo.get_aoi_by_slug("narvik-fjord") is not None
