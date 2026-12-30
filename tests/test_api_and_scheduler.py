"""Unit tests for Task 11: FastAPI API contract, GeoArrow points/trips IPC, APScheduler & disk watchdog."""

from __future__ import annotations

import asyncio
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import h3
import httpx
import pyarrow as pa
import pyarrow.ipc as ipc
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from shapely import wkb
from shapely.geometry import Point

import terran.api.app as api_app_mod
from terran.api.app import create_app
from terran.api.arrow_tracks import build_tracks_arrow_ipc
from terran.api.scheduler import (
    build_scheduler,
    dispatch_alert_webhook,
    hydrate_evicted_slice,
    run_disk_watchdog,
)
from terran.config import LicenseTier, Settings
from terran.db.duckdb_client import ADSB_TRACK_SCHEMA, AIS_TRACK_SCHEMA
from terran.db.repositories import (
    CubeSliceRecord,
    DetectorRunRecord,
    IncidentRecord,
    ReviewEventRecord,
    TerranRepository,
)
from terran.db.sqlite import init_sqlite_db
from terran.geo_utils import compute_h3_cells_uint64, write_geoparquet_1_1


def _adsb_ping(
    ts_utc: datetime,
    icao24: str,
    lon: float,
    lat: float,
    *,
    alt_geom_m: float | None = 535.0,
    alt_baro_m: float | None = 500.0,
    on_ground: bool = False,
) -> dict:
    r5, r8 = compute_h3_cells_uint64(lon, lat)
    return {
        "ts_utc": ts_utc,
        "icao24": icao24,
        "callsign": "LNHEL",
        "registration": "LN-OHE",
        "aircraft_type": "S92",
        "category": "A7",
        "lon": lon,
        "lat": lat,
        "on_ground": on_ground,
        "alt_baro_m": alt_baro_m,
        "alt_geom_m": alt_geom_m,
        "gs_mps": 40.0,
        "track_deg": 90.0,
        "baro_rate_mps": 0.0,
        "squawk": "7000",
        "nic": 8,
        "nac_p": 8,
        "sil": 3,
        "is_mlat": False,
        "is_military_hint": False,
        "source_adapter": "adsb_lol",
        "license_tier": str(LicenseTier.SHARE_ALIKE_ODBL),
        "gnss_anomaly_flag": False,
        "h3_r5": r5,
        "h3_r8": r8,
        "bbox": {"xmin": lon, "ymin": lat, "xmax": lon, "ymax": lat},
        "geometry": wkb.dumps(Point(lon, lat)),
    }


def _ais_ping(ts_utc: datetime, mmsi: int, lon: float, lat: float) -> dict:
    r5, r8 = compute_h3_cells_uint64(lon, lat)
    return {
        "ts_utc": ts_utc,
        "mmsi": mmsi,
        "imo": None,
        "vessel_name": "TEST VESSEL",
        "ship_type_code": 70,
        "ais_class": "A",
        "lon": lon,
        "lat": lat,
        "sog_mps": 5.0,
        "cog_deg": 90.0,
        "heading_deg": 90.0,
        "rot_deg_min": 0.0,
        "nav_status": 0,
        "length_m": 40.0,
        "draught_m": 4.0,
        "source_adapter": "kystverket_tcp",
        "license_tier": str(LicenseTier.PERMISSIVE),
        "privacy_filtered_source": True,
        "gnss_anomaly_flag": False,
        "h3_r5": r5,
        "h3_r8": r8,
        "bbox": {"xmin": lon, "ymin": lat, "xmax": lon, "ymax": lat},
        "geometry": wkb.dumps(Point(lon, lat)),
    }


def test_evicted_shard_202_hydrating_arrow_points_and_trips_gap_split_and_review_endpoints(
    tmp_settings: Settings,
) -> None:
    """Review Focus #5: evicted R2 shard -> HTTP 202 hydrating; trips Arrow splits >15m/>2m/>50km gaps."""
    app = create_app(tmp_settings, start_scheduler=False)
    client = TestClient(app)
    repo = TerranRepository(tmp_settings.sqlite_path)

    # POST /api/v1/aois -> 201, GET + PATCH -> 200
    create_resp = client.post(
        "/api/v1/aois",
        json={
            "slug": "narvik-fjord",
            "name": "Narvik Fjord",
            "bbox": [17.20, 68.35, 17.65, 68.55],
            "region_profile": "nordic",
        },
    )
    assert create_resp.status_code == 201
    aoi_data = create_resp.json()
    aoi_id = aoi_data["aoi_id"]
    assert aoi_data["metric_crs"] == "EPSG:25833"
    assert len(client.get("/api/v1/aois").json()) == 1
    patch_resp = client.patch(f"/api/v1/aois/{aoi_id}", json={"name": "Narvik Updated"})
    assert patch_resp.status_code == 200 and patch_resp.json()["name"] == "Narvik Updated"

    # Seed evicted R2-synced slice (local_present=0, r2_synced=1) + matching run/incident/event
    repo.upsert_cube_slice(
        CubeSliceRecord(
            slice_id="sl-evicted",
            aoi_id=aoi_id,
            sensor_group="s1_rtc/planetary_computer/asc_rel139",
            time_index=0,
            acquisition_utc="2026-12-09T12:00:00Z",
            shard_relpath="s1_rtc/planetary_computer/asc_rel139/backscatter/c/0/0/0/0",
            local_present=0,
            r2_synced=1,
            last_accessed_at="2026-06-01T00:00:00Z",
        )
    )
    sar_pair_path = tmp_settings.detections_dir / "narvik-fjord" / "run-1" / "sar_change_pair.tif"
    score_path = tmp_settings.detections_dir / "narvik-fjord" / "run-1" / "change_score.tif"
    sar_pair_path.parent.mkdir(parents=True, exist_ok=True)
    sar_pair_path.write_bytes(b"fake-tif")
    score_path.write_bytes(b"fake-score")

    repo.create_detector_run(
        DetectorRunRecord(
            run_id="run-1",
            aoi_id=aoi_id,
            detector_name="s1_rtc_cusum",
            detector_tier=1,
            model_version="1.0",
            source_catalog="planetary_computer",
            orbit_direction="ASCENDING",
            relative_orbit=139,
            t0_utc="2026-12-01T00:00:00Z",
            t1_utc="2026-12-10T00:00:00Z",
            status="succeeded",
            sar_change_pair_cog_uri=str(sar_pair_path),
            score_cog_uri=str(score_path),
            created_at="2026-12-10T01:00:00Z",
        )
    )
    _, r8 = compute_h3_cells_uint64(17.43, 68.44)
    repo.create_incident(
        IncidentRecord(
            incident_id="inc-hydr",
            aoi_id=aoi_id,
            h3_r8=r8,
            geom_wkb=wkb.dumps(Point(17.43, 68.44)),
            first_seen_utc="2026-12-10T00:00:00Z",
            last_seen_utc="2026-12-10T00:00:00Z",
            status="open",
            corroborating_run_count=1,
            corroborating_sensors_json='["s1_planetary_computer_asc_rel139"]',
            source_license_tiers_json='["PERMISSIVE"]',
            updated_at="2026-12-10T01:00:00Z",
        )
    )
    repo.upsert_review_event(
        ReviewEventRecord(
            event_id="ev-hydr",
            run_id="run-1",
            incident_id="inc-hydr",
            aoi_id=aoi_id,
            detector_name="s1_rtc_cusum",
            t0_utc="2026-12-01T00:00:00Z",
            t1_utc="2026-12-10T00:00:00Z",
            centroid_lon=17.43,
            centroid_lat=68.44,
            event_elev_m=15.0,
            area_m2=1200.0,
            h3_r8=r8,
            confidence=0.9,
            change_type_pred="construction",
            caveat_flags_json='{"ais_privacy_gap_possible":true}',
            correlation_status="provisional",
            correlation_summary_json='{"dominant_bedrock_en":"Granite","unique_vessels":1}',
            source_license_tiers_json='["PERMISSIVE"]',
        )
    )

    resp_202 = client.get("/api/v1/events/ev-hydr/context")
    assert resp_202.status_code == 202
    assert resp_202.json()["status"] == "hydrating"
    assert resp_202.json()["retry_after_s"] == 5

    # After hydration completes -> HTTP 200 with plain relative /cog/ chip URLs (no sig=)
    repo.mark_slice_hydrated("sl-evicted", "2026-12-10T00:00:00Z")
    ok = client.get("/api/v1/events/ev-hydr/context")
    assert ok.status_code == 200
    dossier = ok.json()
    assert dossier["preview_chips"]["sar_change_rgb"].startswith("/cog/")
    assert "sig=" not in dossier["preview_chips"]["sar_change_rgb"]
    assert dossier["preview_chips"]["change_score"].startswith("/cog/")
    assert dossier["correlation_summary"]["dominant_bedrock_en"] == "Granite"

    # Stage 5 ADS-B pings with a 5-min gap (>2m) and a >50 km jump -> 3 LineStringZ trips
    t0_dt = datetime(2026, 12, 10, 10, 0, tzinfo=UTC)
    t1_dt = datetime(2026, 12, 10, 11, 0, tzinfo=UTC)
    aoi_rec = repo.get_aoi(aoi_id)
    assert aoi_rec is not None

    def _hav_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
        r = 6_371_000.0
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * r * math.asin(math.sqrt(a))

    far_lon, far_lat = 17.21, 68.36
    best_d = 0.0
    for cell_int in aoi_rec.h3_r5_cells:
        clat, clon = h3.cell_to_latlng(h3.int_to_str(cell_int))
        d = _hav_m(17.21, 68.36, clon, clat)
        if d > best_d:
            best_d = d
            far_lon, far_lat = clon, clat

    if best_d <= 50_000.0:
        wide_resp = client.post(
            "/api/v1/aois",
            json={
                "slug": "nordland-wide",
                "name": "Nordland Wide",
                "bbox": [16.50, 68.00, 19.50, 69.20],
                "region_profile": "nordic",
            },
        )
        assert wide_resp.status_code == 201
        tracks_aoi_id = wide_resp.json()["aoi_id"]
        jump_lon, jump_lat = 19.20, 69.00
    else:
        tracks_aoi_id = aoi_id
        jump_lon, jump_lat = far_lon, far_lat

    adsb_rows = [
        _adsb_ping(t0_dt + timedelta(seconds=10), "478abc", 17.21, 68.36, alt_geom_m=535.0),
        _adsb_ping(t0_dt + timedelta(seconds=40), "478abc", 17.22, 68.36, alt_geom_m=540.0),
        # +5 min gap (>120s)
        _adsb_ping(t0_dt + timedelta(seconds=340), "478abc", 17.23, 68.36, alt_geom_m=550.0),
        _adsb_ping(t0_dt + timedelta(seconds=370), "478abc", 17.24, 68.36, alt_geom_m=560.0),
        # >50 km spatial jump
        _adsb_ping(t0_dt + timedelta(seconds=400), "478abc", jump_lon, jump_lat, alt_geom_m=600.0),
    ]
    adsb_tbl = pa.table(
        {f.name: pa.array([r[f.name] for r in adsb_rows], type=f.type) for f in ADSB_TRACK_SCHEMA},
        schema=ADSB_TRACK_SCHEMA,
    )
    write_geoparquet_1_1(adsb_tbl, tmp_settings.tracks_staging_dir / "adsb" / "20261210_10_adsb_lol.parquet")

    t0_s = t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    t1_s = t1_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    r_pts = client.get(
        "/api/v1/tracks/arrow",
        params={"aoi_id": tracks_aoi_id, "domain": "adsb", "mode": "points", "t0": t0_s, "t1": t1_s},
    )
    assert r_pts.status_code == 200
    assert r_pts.headers["content-type"] == "application/vnd.apache.arrow.stream"
    pts_tbl = ipc.open_stream(r_pts.content).read_all()
    assert pts_tbl.num_rows == 5
    assert pts_tbl.schema.field("t_rel_s").type == pa.float32()
    assert pts_tbl.schema.field("alt_msl_m").type == pa.float32()
    t_rels = pts_tbl["t_rel_s"].to_pylist()
    assert t_rels == sorted(t_rels) and t_rels[0] == 10.0
    # alt_msl_m = 535.0 - geoid_undulation_m (~34m) -> ~500m
    assert 485.0 <= pts_tbl["alt_msl_m"][0].as_py() <= 515.0

    r_trp = client.get(
        "/api/v1/tracks/arrow",
        params={"aoi_id": tracks_aoi_id, "domain": "adsb", "mode": "trips", "t0": t0_s, "t1": t1_s},
    )
    assert r_trp.status_code == 200
    trp_tbl = ipc.open_stream(r_trp.content).read_all()
    assert trp_tbl.num_rows == 3
    assert trp_tbl.schema.field("t_rel_s").type == pa.list_(pa.float32())
    assert all(wkb.loads(g.as_py()).has_z for g in trp_tbl["geometry"])

    # Also verify AIS >15 min (900 s) gap splitting directly with z == 0.0
    ais_rows = [
        _ais_ping(t0_dt + timedelta(minutes=0), 257000001, 17.40, 68.44),
        _ais_ping(t0_dt + timedelta(minutes=5), 257000001, 17.41, 68.44),
        _ais_ping(t0_dt + timedelta(minutes=25), 257000001, 17.42, 68.44),  # 20 min gap > 15 min
    ]
    ais_tbl = pa.table(
        {f.name: pa.array([r[f.name] for r in ais_rows], type=f.type) for f in AIS_TRACK_SCHEMA},
        schema=AIS_TRACK_SCHEMA,
    )
    ais_ipc = build_tracks_arrow_ipc(
        ais_tbl, "ais", "trips", window_start_s=t0_dt.timestamp(), geoid_undulation_m=34.5
    )
    ais_trips = ipc.open_stream(ais_ipc).read_all()
    assert ais_trips.num_rows == 2
    g0 = wkb.loads(ais_trips["geometry"][0].as_py())
    assert g0.has_z and g0.coords[0][2] == 0.0

    # Incidents, Events (JSON & GeoJSON), Review PATCH, Alerts GET/ACK, Jobs Trigger, Health, WS
    assert client.get("/api/v1/incidents", params={"aoi_id": aoi_id}).status_code == 200
    inc_gj = client.get("/api/v1/incidents", params={"aoi_id": aoi_id, "format": "geojson"}).json()
    assert inc_gj["type"] == "FeatureCollection"
    assert len(client.get("/api/v1/events", params={"aoi_id": aoi_id}).json()) == 1
    ev_gj = client.get("/api/v1/events", params={"aoi_id": aoi_id, "format": "geojson"}).json()
    assert ev_gj["type"] == "FeatureCollection"

    rev_resp = client.patch(
        "/api/v1/events/ev-hydr/review",
        json={"review_status": "confirmed_change", "true_label": "construction", "reviewer_notes": "verified"},
    )
    assert rev_resp.status_code == 200 and rev_resp.json()["review_status"] == "confirmed_change"
    assert repo.list_incidents(aoi_id=aoi_id)[0].status == "confirmed_change"

    alert = repo.create_alert("system_health", "warning", "Test warning alert")
    assert len(client.get("/api/v1/alerts").json()) == 1
    ack_resp = client.post(f"/api/v1/alerts/{alert.alert_id}/ack")
    assert ack_resp.status_code == 200 and ack_resp.json()["acknowledged"] == 1
    assert client.get("/api/v1/alerts").json() == []

    trig_resp = client.post("/api/v1/jobs/trigger", json={"job_type": "registry_mirrors", "execute_sync": True})
    assert trig_resp.status_code == 200 and trig_resp.json()["status"] == "succeeded"
    assert (tmp_settings.metadata_dir / "vessel_registry.parquet").exists()

    health = client.get("/api/v1/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert isinstance(api_app_mod.app, FastAPI)

    with client.websocket_connect("/api/v1/live/traffic") as ws:
        msg = ws.receive_json()
        assert msg["status"] in ("connected", "collector_unavailable")


def test_disk_watchdog_75_warn_and_85_db_before_unlink(tmp_settings: Settings) -> None:
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")
    now = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)

    cube_dir = tmp_settings.cubes_dir / f"{aoi.slug}.zarr"
    shard_old_synced = cube_dir / "s2_l2a/bands/c/0/0/0/0"
    shard_old_unsynced = cube_dir / "s2_l2a/bands/c/1/0/0/0"
    shard_recent_synced = cube_dir / "s2_l2a/bands/c/2/0/0/0"
    for p in (shard_old_synced, shard_old_unsynced, shard_recent_synced):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"shard-bytes")

    repo.upsert_cube_slice(
        CubeSliceRecord(
            slice_id="old-synced",
            aoi_id=aoi.aoi_id,
            sensor_group="s2_l2a",
            time_index=0,
            acquisition_utc="2026-08-01T00:00:00Z",
            shard_relpath="s2_l2a/bands/c/0/0/0/0",
            local_present=1,
            r2_synced=1,
            last_accessed_at="2026-08-05T00:00:00Z",
        )
    )
    repo.upsert_cube_slice(
        CubeSliceRecord(
            slice_id="old-unsynced",
            aoi_id=aoi.aoi_id,
            sensor_group="s2_l2a",
            time_index=1,
            acquisition_utc="2026-08-02T00:00:00Z",
            shard_relpath="s2_l2a/bands/c/1/0/0/0",
            local_present=1,
            r2_synced=0,
            last_accessed_at="2026-08-05T00:00:00Z",
        )
    )
    repo.upsert_cube_slice(
        CubeSliceRecord(
            slice_id="recent-synced",
            aoi_id=aoi.aoi_id,
            sensor_group="s2_l2a",
            time_index=2,
            acquisition_utc="2026-12-15T00:00:00Z",
            shard_relpath="s2_l2a/bands/c/2/0/0/0",
            local_present=1,
            r2_synced=1,
            last_accessed_at="2026-12-20T00:00:00Z",
        )
    )

    # 78% usage -> warning alert emitted, zero slices evicted
    res_warn = run_disk_watchdog(tmp_settings, repo, usage_ratio_override=0.78, now_utc=now)
    assert res_warn.warned is True and res_warn.evicted_slice_ids == []
    assert shard_old_synced.exists()

    # 88% usage -> verify local_present=0 is written to SQLite BEFORE unlink is called!
    observed_db_state_at_unlink: list[int] = []
    orig_unlink = Path.unlink

    def _spy_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == shard_old_synced:
            sl = next(s for s in repo.list_cube_slices(aoi_id=aoi.aoi_id) if s.slice_id == "old-synced")
            observed_db_state_at_unlink.append(sl.local_present)
        orig_unlink(self, missing_ok=missing_ok)

    with patch.object(Path, "unlink", _spy_unlink):
        res_evict = run_disk_watchdog(tmp_settings, repo, usage_ratio_override=0.88, now_utc=now)

    assert res_evict.evicted_slice_ids == ["old-synced"]
    assert observed_db_state_at_unlink == [0]  # DB flipped local_present=0 BEFORE unlinking file!
    assert not shard_old_synced.exists()
    assert shard_old_unsynced.exists()
    assert shard_recent_synced.exists()
    slices_by_id = {s.slice_id: s for s in repo.list_cube_slices(aoi_id=aoi.aoi_id)}
    assert slices_by_id["old-synced"].local_present == 0
    assert slices_by_id["old-unsynced"].local_present == 1
    assert slices_by_id["recent-synced"].local_present == 1


def test_hydrate_evicted_slice_webhook_and_scheduler_jobs(tmp_settings: Settings) -> None:
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")
    sl = CubeSliceRecord(
        slice_id="sl-r2",
        aoi_id=aoi.aoi_id,
        sensor_group="s2_l2a",
        time_index=0,
        acquisition_utc="2026-08-01T00:00:00Z",
        shard_relpath="s2_l2a/bands/c/0/0/0/0",
        local_present=0,
        r2_synced=1,
        last_accessed_at="2026-08-05T00:00:00Z",
    )
    repo.upsert_cube_slice(sl)

    def _fake_download(remote_key: str, local_path: Path) -> None:
        assert remote_key.endswith("s2_l2a/bands/c/0/0/0/0")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"hydrated-shard")

    assert hydrate_evicted_slice(sl, tmp_settings, repo, downloader=_fake_download) is True
    assert repo.list_cube_slices(aoi_id=aoi.aoi_id)[0].local_present == 1
    assert (tmp_settings.cubes_dir / f"{aoi.slug}.zarr" / sl.shard_relpath).read_bytes() == b"hydrated-shard"

    # Webhook dispatch: skips info / None URL, POSTs warning
    info_alert = repo.create_alert("system_health", "info", "All good")
    warn_alert = repo.create_alert("system_health", "warning", "Disk high")
    assert dispatch_alert_webhook(warn_alert, None) is False
    assert dispatch_alert_webhook(info_alert, "https://hooks.example.test/terran") is False
    with respx.mock(assert_all_called=True) as mock_http:
        route = mock_http.post("https://hooks.example.test/terran").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        assert dispatch_alert_webhook(warn_alert, "https://hooks.example.test/terran") is True
        assert route.called
        body = json.loads(route.calls[0].request.content.decode())
        assert body["alert_id"] == warn_alert.alert_id and body["severity"] == "warning"

    # APScheduler registers all Spec §11.1 jobs with compute_lock & io_lock
    sched = build_scheduler(tmp_settings, repo)
    job_ids = {j.id for j in sched.get_jobs()}
    assert {
        "registry_mirror_refresh",
        "stac_sync_and_cube_update",
        "daily_cv_and_provisional_correlation",
        "deferred_final_recorrelation",
        "nightly_parquet_compaction",
        "nightly_backup_and_r2_sync",
        "hourly_disk_watchdog",
    }.issubset(job_ids)
    assert isinstance(sched.compute_lock, asyncio.Lock)
    assert isinstance(sched.io_lock, asyncio.Lock)
