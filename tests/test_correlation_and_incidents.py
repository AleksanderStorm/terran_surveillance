"""Unit tests for Task 10: DuckDB Patterns 1-3 correlation, caveat flags, incident dedup, and re-correlation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyproj import Transformer
from shapely import wkb
from shapely.geometry import LineString, Point, Polygon, box

from terran.config import LicenseProfile, LicenseTier, Settings
from terran.correlation.engine import (
    build_caveat_flags,
    correlate_geology_pattern1,
    correlate_traffic_pattern2,
    interpolate_overpass_pattern3,
)
from terran.correlation.lifecycle import (
    correlate_detector_run,
    recorrelate_for_license_profile,
    run_deferred_recorrelation,
)
from terran.db.duckdb_client import ADSB_TRACK_SCHEMA, AIS_TRACK_SCHEMA, open_duckdb
from terran.db.repositories import DetectorRunRecord, TerranRepository
from terran.db.sqlite import init_sqlite_db
from terran.geo_utils import compute_h3_cells_uint64, write_geoparquet_1_1


def _write_raw_events(path: Path, rows: list[dict]) -> Path:
    schema = pa.schema(
        [
            pa.field("event_id", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("aoi_id", pa.string(), nullable=False),
            pa.field("detector_name", pa.string(), nullable=False),
            pa.field("t0_utc", pa.string(), nullable=False),
            pa.field("t1_utc", pa.string(), nullable=False),
            pa.field("orbit_direction", pa.string(), nullable=False),
            pa.field("confidence", pa.float32(), nullable=False),
            pa.field("change_type_pred", pa.string(), nullable=False),
            pa.field("area_m2", pa.float32(), nullable=False),
            pa.field("event_elev_m", pa.float32(), nullable=False),
            pa.field("features_json", pa.string(), nullable=True),
            pa.field("h3_r5", pa.uint64(), nullable=False),
            pa.field("h3_r8", pa.uint64(), nullable=False),
            pa.field("geometry", pa.binary(), nullable=False),
        ]
    )
    tbl = pa.table(
        {f.name: pa.array([r[f.name] for r in rows], type=f.type) for f in schema},
        schema=schema,
    )
    return write_geoparquet_1_1(tbl, path)


def _ais_row(
    ts_utc: datetime,
    mmsi: int,
    lon: float,
    lat: float,
    *,
    ship_type_code: int | None = 70,
    sog_mps: float | None = 4.0,
    source_adapter: str = "kystverket_tcp",
    license_tier: LicenseTier = LicenseTier.PERMISSIVE,
    privacy_filtered_source: bool = True,
    gnss_anomaly_flag: bool = False,
) -> dict:
    r5, r8 = compute_h3_cells_uint64(lon, lat)
    return {
        "ts_utc": ts_utc,
        "mmsi": mmsi,
        "imo": None,
        "vessel_name": f"VESSEL-{mmsi}",
        "ship_type_code": ship_type_code,
        "ais_class": "A",
        "lon": lon,
        "lat": lat,
        "sog_mps": sog_mps,
        "cog_deg": 90.0,
        "heading_deg": 90.0,
        "rot_deg_min": 0.0,
        "nav_status": 0,
        "length_m": 40.0,
        "draught_m": 4.0,
        "source_adapter": source_adapter,
        "license_tier": str(license_tier),
        "privacy_filtered_source": privacy_filtered_source,
        "gnss_anomaly_flag": gnss_anomaly_flag,
        "h3_r5": r5,
        "h3_r8": r8,
        "bbox": {"xmin": lon, "ymin": lat, "xmax": lon, "ymax": lat},
        "geometry": wkb.dumps(Point(lon, lat)),
    }


def _adsb_row(
    ts_utc: datetime,
    icao24: str,
    lon: float,
    lat: float,
    *,
    on_ground: bool = False,
    alt_baro_m: float | None = 300.0,
    alt_geom_m: float | None = None,
    category: str | None = "A7",
    nic: int | None = 8,
    nac_p: int | None = 8,
    source_adapter: str = "adsb_fi",
    license_tier: LicenseTier = LicenseTier.NON_COMMERCIAL,
    gnss_anomaly_flag: bool = False,
) -> dict:
    r5, r8 = compute_h3_cells_uint64(lon, lat)
    return {
        "ts_utc": ts_utc,
        "icao24": icao24,
        "callsign": "LNHEL",
        "registration": "LN-OHE",
        "aircraft_type": "S92",
        "category": category,
        "lon": lon,
        "lat": lat,
        "on_ground": on_ground,
        "alt_baro_m": alt_baro_m,
        "alt_geom_m": alt_geom_m,
        "gs_mps": 0.0 if on_ground else 40.0,
        "track_deg": 180.0,
        "baro_rate_mps": 0.0,
        "squawk": "7000",
        "nic": nic,
        "nac_p": nac_p,
        "sil": 3,
        "is_mlat": False,
        "is_military_hint": False,
        "source_adapter": source_adapter,
        "license_tier": str(license_tier),
        "gnss_anomaly_flag": gnss_anomaly_flag,
        "h3_r5": r5,
        "h3_r8": r8,
        "bbox": {"xmin": lon, "ymin": lat, "xmax": lon, "ymax": lat},
        "geometry": wkb.dumps(Point(lon, lat)),
    }


def _write_staging(settings: Settings, domain: str, name: str, rows: list[dict]) -> Path:
    schema = AIS_TRACK_SCHEMA if domain == "ais" else ADSB_TRACK_SCHEMA
    tbl = pa.table(
        {f.name: pa.array([r[f.name] for r in rows], type=f.type) for f in schema},
        schema=schema,
    )
    return write_geoparquet_1_1(tbl, settings.tracks_staging_dir / domain / name)


def _metric_box_to_crs84(cx: float, cy: float, half_w: float, half_h: float) -> Polygon:
    to_crs84 = Transformer.from_crs("EPSG:25833", "OGC:CRS84", always_xy=True)
    x0, y0 = to_crs84.transform(cx - half_w, cy - half_h)
    x1, y1 = to_crs84.transform(cx + half_w, cy + half_h)
    return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def test_pattern1_subdivided_geology_area_sum_and_fault_proximity(tmp_settings: Settings) -> None:
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")

    to_m = Transformer.from_crs("OGC:CRS84", "EPSG:25833", always_xy=True)
    to_wgs = Transformer.from_crs("EPSG:25833", "OGC:CRS84", always_xy=True)
    cx, cy = to_m.transform(17.43, 68.44)

    # Event is a 100m x 100m square (10,000 m2): x in [cx-50, cx+50], y in [cy-50, cy+50]
    ev_poly = _metric_box_to_crs84(cx, cy, 50.0, 50.0)
    r5, r8 = compute_h3_cells_uint64(17.43, 68.44)
    raw_pq = _write_raw_events(
        tmp_settings.detections_dir / "narvik-fjord" / "run-geo" / "raw_events.parquet",
        [
            {
                "event_id": "ev-geo",
                "run_id": "run-geo",
                "aoi_id": aoi.aoi_id,
                "detector_name": "s2_omni_cva",
                "t0_utc": "2026-11-01T00:00:00Z",
                "t1_utc": "2026-11-10T00:00:00Z",
                "orbit_direction": "OPTICAL",
                "confidence": 0.85,
                "change_type_pred": "earthworks",
                "area_m2": 10000.0,
                "event_elev_m": 20.0,
                "features_json": None,
                "h3_r5": r5,
                "h3_r8": r8,
                "geometry": wkb.dumps(ev_poly),
            }
        ],
    )

    # 3 subdivided Granite fragments (each 20m x 100m = 2000 m2 -> total 6000 m2)
    # vs 1 intact Gneiss polygon (40m x 100m = 4000 m2).
    # Without SUM(overlap_m2) before arg_max, Gneiss (4000) would wrongly beat each Granite fragment (2000).
    def _poly_m(x0: float, y0: float, x1: float, y1: float) -> bytes:
        pts = [to_wgs.transform(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
        return wkb.dumps(Polygon(pts))

    units_rows = [
        (
            "g1", "NGU-G", "bedrock", "ngu_berggrunn", "NGU", "PERMISSIVE",
            "granitt", "Granite", "Precambrian", None, "#E88B8B",
            _poly_m(cx - 50, cy - 50, cx - 30, cy + 50),
        ),
        (
            "g2", "NGU-G", "bedrock", "ngu_berggrunn", "NGU", "PERMISSIVE",
            "granitt", "Granite", "Precambrian", None, "#E88B8B",
            _poly_m(cx - 30, cy - 50, cx - 10, cy + 50),
        ),
        (
            "g3", "NGU-G", "bedrock", "ngu_berggrunn", "NGU", "PERMISSIVE",
            "granitt", "Granite", "Precambrian", None, "#E88B8B",
            _poly_m(cx - 10, cy - 50, cx + 10, cy + 50),
        ),
        (
            "gn1", "NGU-N", "bedrock", "ngu_berggrunn", "NGU", "PERMISSIVE",
            "gneis", "Gneiss", "Precambrian", None, "#D9A7C7",
            _poly_m(cx + 10, cy - 50, cx + 50, cy + 50),
        ),
        (
            "q1", "LOS-1", "quaternary", "ngu_losmasser", "NGU", "PERMISSIVE",
            "morene", "Moraine / Till", None, None, "#C8D69B",
            _poly_m(cx - 50, cy - 50, cx + 50, cy + 50),
        ),
        (
            "h1", "HAZ-1", "geohazard", "ngu_mareano", "NGU", "PERMISSIVE",
            "quick_clay", "Quick Clay Hazard", None, "quick_clay", "#D67A7A",
            _poly_m(cx - 50, cy - 50, cx + 50, cy + 50),
        ),
    ]
    units_cols = [
        "sub_id", "parent_feature_id", "domain", "source_dataset", "source_attribution",
        "license_tier", "lith_code_orig", "lith_en", "age_en", "geohazard_class", "color_hex", "geometry",
    ]
    units_tbl = pa.table(
        {
            col: pa.array([r[i] for r in units_rows], type=pa.binary() if col == "geometry" else pa.string())
            for i, col in enumerate(units_cols)
        }
    )
    write_geoparquet_1_1(units_tbl, tmp_settings.geology_parquet_dir / "geology_units.parquet")

    near_fault = LineString([to_wgs.transform(cx + 150, cy - 50), to_wgs.transform(cx + 150, cy + 50)])
    far_shear = LineString([to_wgs.transform(cx + 800, cy - 50), to_wgs.transform(cx + 800, cy + 50)])
    lines_tbl = pa.table(
        {
            "line_id": pa.array(["f1", "f2"], type=pa.string()),
            "line_type": pa.array(["fault", "shear_zone"], type=pa.string()),
            "source_dataset": pa.array(["ngu_berggrunn", "ngu_berggrunn"], type=pa.string()),
            "source_attribution": pa.array(["NGU", "NGU"], type=pa.string()),
            "license_tier": pa.array(["PERMISSIVE", "PERMISSIVE"], type=pa.string()),
            "label_en": pa.array(["Near Fault", "Far Shear"], type=pa.string()),
            "geometry": pa.array([wkb.dumps(near_fault), wkb.dumps(far_shear)], type=pa.binary()),
        }
    )
    write_geoparquet_1_1(lines_tbl, tmp_settings.geology_parquet_dir / "geology_lines.parquet")

    con = open_duckdb(tmp_settings, load_h3=True)
    try:
        res = correlate_geology_pattern1(con, raw_pq, aoi, tmp_settings)
    finally:
        con.close()

    row = res["ev-geo"]
    assert row["dominant_bedrock_en"] == "Granite"
    assert row["dominant_quaternary_en"] == "Moraine / Till"
    assert row["overlapping_geohazards"] == ["quick_clay"]
    assert row["nearest_fault_m"] is not None and 90.0 <= row["nearest_fault_m"] <= 115.0
    assert row["nearby_line_types_250m"] == ["fault"]


def test_pattern2_no_fanout_landed_heli_365d_cap_and_license_recorrelation(tmp_settings: Settings) -> None:
    """Review Focus #4: AIS+ADSB never multiplies jamming pings; landed heli matches; 365d capped to 14d."""
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")

    t0 = datetime(2025, 12, 10, 0, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 10, 0, 0, tzinfo=UTC)
    lon, lat = 17.43, 68.44
    r5, r8 = compute_h3_cells_uint64(lon, lat)

    raw_pq = _write_raw_events(
        tmp_settings.detections_dir / "narvik-fjord" / "run-ann" / "raw_events.parquet",
        [
            {
                "event_id": "ev-1",
                "run_id": "run-ann",
                "aoi_id": aoi.aoi_id,
                "detector_name": "alphaearth_cosine",
                "t0_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "t1_utc": t1.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "orbit_direction": "FUSED",
                "confidence": 0.92,
                "change_type_pred": "coastal_maritime",
                "area_m2": 2500.0,
                "event_elev_m": 10.0,
                "features_json": None,
                "h3_r5": r5,
                "h3_r8": r8,
                "geometry": wkb.dumps(Point(lon, lat).buffer(0.0005)),
            }
        ],
    )
    raw_bytes_before = raw_pq.read_bytes()

    repo.create_detector_run(
        DetectorRunRecord(
            run_id="run-ann",
            aoi_id=aoi.aoi_id,
            detector_name="alphaearth_cosine",
            detector_tier=2,
            model_version="1.0",
            source_catalog="alphaearth",
            orbit_direction="FUSED",
            relative_orbit=None,
            t0_utc=t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
            t1_utc=t1.strftime("%Y-%m-%dT%H:%M:%SZ"),
            status="succeeded",
            raw_events_uri=str(raw_pq),
            metrics_json='{"event_count": 1}',
            created_at=t1.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
    )

    # 3 AIS vessels within 14d window (t1-2h, incl. dredger ship_type_code=33) + 1 vessel at t1-30d (excluded by cap)
    _write_staging(
        tmp_settings,
        "ais",
        "20261209_22_kystverket_tcp.parquet",
        [
            _ais_row(t1 - timedelta(hours=2), 257000001, lon, lat, ship_type_code=33, sog_mps=0.2),
            _ais_row(t1 - timedelta(hours=2), 257000002, lon + 0.001, lat, ship_type_code=70, sog_mps=5.0),
            _ais_row(t1 - timedelta(hours=2), 257000003, lon - 0.001, lat, ship_type_code=52, sog_mps=3.0),
            _ais_row(t1 - timedelta(days=30), 257000099, lon, lat, ship_type_code=33, sog_mps=0.1),
        ],
    )

    # 2 ADS-B pings at t1±5m from landed helicopter (on_ground=True, alt_baro_m=None,
    # category='A7', nic=3, NON_COMMERCIAL) + 1 FL350 airliner (excluded by 1500m AGL filter)
    _write_staging(
        tmp_settings,
        "adsb",
        "20261210_00_adsb_fi.parquet",
        [
            _adsb_row(
                t1 - timedelta(minutes=5),
                "478aaa",
                lon,
                lat,
                on_ground=True,
                alt_baro_m=None,
                alt_geom_m=None,
                category="A7",
                nic=3,
                nac_p=4,
                source_adapter="adsb_fi",
                license_tier=LicenseTier.NON_COMMERCIAL,
                gnss_anomaly_flag=True,
            ),
            _adsb_row(
                t1 + timedelta(minutes=5),
                "478aaa",
                lon + 0.0002,
                lat,
                on_ground=True,
                alt_baro_m=None,
                alt_geom_m=None,
                category="A7",
                nic=3,
                nac_p=4,
                source_adapter="adsb_fi",
                license_tier=LicenseTier.NON_COMMERCIAL,
                gnss_anomaly_flag=True,
            ),
            _adsb_row(
                t1,
                "478bbb",
                lon,
                lat,
                on_ground=False,
                alt_baro_m=10668.0,
                alt_geom_m=10700.0,
                category="A3",
                nic=8,
                nac_p=8,
                source_adapter="adsb_fi",
                license_tier=LicenseTier.NON_COMMERCIAL,
                gnss_anomaly_flag=False,
            ),
        ],
    )

    # Direct correlate_traffic_pattern2 check (also exercising load_h3=False Python fallback)
    con_no_h3 = open_duckdb(tmp_settings, load_h3=False)
    try:
        direct_p2 = correlate_traffic_pattern2(con_no_h3, raw_pq, aoi, tmp_settings)
    finally:
        con_no_h3.close()
    assert direct_p2["ev-1"]["low_nic_jamming_pings"] == 2
    assert direct_p2["ev-1"]["unique_vessels"] == 3

    corr_pq = correlate_detector_run("run-ann", tmp_settings, repo, mode="provisional")
    assert corr_pq.exists() and raw_pq.exists()
    assert raw_pq.read_bytes() == raw_bytes_before  # raw_events.parquet strictly immutable
    corr_tbl = pq.read_table(corr_pq)
    assert corr_tbl.num_rows == 1 and "incident_id" in corr_tbl.column_names

    ev = repo.get_review_event("ev-1")
    assert ev is not None and ev.correlation_status == "provisional"
    summary = json.loads(ev.correlation_summary_json or "{}")
    caveats = json.loads(ev.caveat_flags_json)
    assert summary["unique_vessels"] == 3 and summary["workboat_or_dredger_present"] is True
    assert summary["loitering_vessels"] == 1
    assert summary["unique_low_alt_aircraft"] == 1
    assert summary["landed_aircraft_present"] is True and summary["helicopter_present"] is True
    assert summary["low_nic_jamming_pings"] == 2  # NOT 6 (zero 3x AIS fan-out!)
    assert caveats["correlation_window_capped"] is True and caveats["gnss_jamming_risk"] is True
    assert "NON_COMMERCIAL" in json.loads(ev.source_license_tiers_json)

    # Deferred provisional -> final re-correlation after t1 + 24h
    assert run_deferred_recorrelation(tmp_settings, repo, now_utc=t1 + timedelta(hours=12)) == 0
    assert run_deferred_recorrelation(tmp_settings, repo, now_utc=t1 + timedelta(hours=25)) == 1
    ev_final = repo.get_review_event("ev-1")
    assert ev_final is not None and ev_final.correlation_status == "final"
    assert ev_final.overpass_matches_json is not None

    # Tightening license profile strips NON_COMMERCIAL from event, incident, and correlated_events.parquet
    assert recorrelate_for_license_profile(tmp_settings, repo, LicenseProfile.commercial_permissive_only) == 1
    ev_clean = repo.get_review_event("ev-1")
    assert ev_clean is not None and ev_clean.correlation_status == "final"
    assert "NON_COMMERCIAL" not in json.loads(ev_clean.source_license_tiers_json)
    assert json.loads(ev_clean.correlation_summary_json or "{}")["unique_low_alt_aircraft"] == 0
    assert json.loads(ev_clean.correlation_summary_json or "{}")["low_nic_jamming_pings"] == 0
    inc = repo.list_incidents(aoi_id=aoi.aoi_id)[0]
    assert "NON_COMMERCIAL" not in json.loads(inc.source_license_tiers_json)
    # Second call is idempotent (0 newly tainted runs)
    assert recorrelate_for_license_profile(tmp_settings, repo, LicenseProfile.commercial_permissive_only) == 0


def test_pattern3_overpass_gap_refusal_and_incident_clustering(tmp_settings: Settings) -> None:
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")

    t_sat = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    lon, lat = 17.43, 68.44

    # AIS vessel 1: t_sat ± 4m (480s <= 600s) -> interpolated match at (lon, lat)
    # AIS vessel 2: t_sat ± 8m (960s > 600s) -> MUST be refused
    _write_staging(
        tmp_settings,
        "ais",
        "20261210_12_kystverket_tcp.parquet",
        [
            _ais_row(t_sat - timedelta(minutes=4), 257111001, lon - 0.001, lat),
            _ais_row(t_sat + timedelta(minutes=4), 257111001, lon + 0.001, lat),
            _ais_row(t_sat - timedelta(minutes=8), 257111002, lon - 0.001, lat),
            _ais_row(t_sat + timedelta(minutes=8), 257111002, lon + 0.001, lat),
        ],
    )
    _write_staging(
        tmp_settings,
        "adsb",
        "20261210_12_adsb_lol.parquet",
        [
            _adsb_row(
                t_sat - timedelta(minutes=2),
                "478ccc",
                lon - 0.002,
                lat,
                source_adapter="adsb_lol",
                license_tier=LicenseTier.SHARE_ALIKE_ODBL,
            ),
            _adsb_row(
                t_sat + timedelta(minutes=2),
                "478ccc",
                lon + 0.002,
                lat,
                source_adapter="adsb_lol",
                license_tier=LicenseTier.SHARE_ALIKE_ODBL,
            ),
        ],
    )

    con = open_duckdb(tmp_settings, load_h3=True)
    try:
        matches = interpolate_overpass_pattern3(
            con,
            aoi,
            tmp_settings,
            t_sat_utc=t_sat.strftime("%Y-%m-%dT%H:%M:%SZ"),
            event_lon=lon,
            event_lat=lat,
        )
    finally:
        con.close()

    assert [m["mmsi"] for m in matches["ais"]] == [257111001]
    assert matches["ais"][0]["interp_gap_s"] == pytest.approx(480.0)
    assert matches["ais"][0]["interp_lon"] == pytest.approx(lon, abs=1e-5)
    assert [m["icao24"] for m in matches["adsb"]] == ["478ccc"]

    # Incident clustering: Run 1 (ASC rel139) -> Run 2 (same orbit 2d later, 40m away -> dedup + suppress alert)
    # -> Run 3 (DESC rel066 5d later, 40m away -> corroborate + escalate alert) -> Run 4 (500m away -> new incident)
    to_m = Transformer.from_crs("OGC:CRS84", "EPSG:25833", always_xy=True)
    to_wgs = Transformer.from_crs("EPSG:25833", "OGC:CRS84", always_xy=True)
    cx, cy = to_m.transform(lon, lat)

    def _seed_and_correlate(
        run_id: str,
        ev_id: str,
        orbit: str,
        rel_orbit: int,
        dx_m: float,
        day_offset: int,
    ) -> None:
        el, ea = to_wgs.transform(cx + dx_m, cy)
        r5_c, r8_c = compute_h3_cells_uint64(el, ea)
        t0_s = (t_sat + timedelta(days=day_offset - 5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        t1_s = (t_sat + timedelta(days=day_offset)).strftime("%Y-%m-%dT%H:%M:%SZ")
        raw_p = _write_raw_events(
            tmp_settings.detections_dir / "narvik-fjord" / run_id / "raw_events.parquet",
            [
                {
                    "event_id": ev_id,
                    "run_id": run_id,
                    "aoi_id": aoi.aoi_id,
                    "detector_name": "s1_rtc_cusum",
                    "t0_utc": t0_s,
                    "t1_utc": t1_s,
                    "orbit_direction": orbit,
                    "confidence": 0.88,
                    "change_type_pred": "construction",
                    "area_m2": 1500.0,
                    "event_elev_m": 15.0,
                    "features_json": None,
                    "h3_r5": r5_c,
                    "h3_r8": r8_c,
                    "geometry": wkb.dumps(_metric_box_to_crs84(cx + dx_m, cy, 10.0, 10.0)),
                }
            ],
        )
        repo.create_detector_run(
            DetectorRunRecord(
                run_id=run_id,
                aoi_id=aoi.aoi_id,
                detector_name="s1_rtc_cusum",
                detector_tier=1,
                model_version="1.0",
                source_catalog="planetary_computer",
                orbit_direction=orbit,
                relative_orbit=rel_orbit,
                t0_utc=t0_s,
                t1_utc=t1_s,
                status="succeeded",
                raw_events_uri=str(raw_p),
                created_at=t1_s,
            )
        )
        correlate_detector_run(run_id, tmp_settings, repo, mode="provisional")

    _seed_and_correlate("r-asc-1", "e-asc-1", "ASCENDING", 139, 0.0, 0)
    alerts_after_1 = repo.list_alerts(unacked_only=True, category="change_detection")
    assert len(alerts_after_1) == 1

    # Same sensor/orbit 2 days later within 50m -> attaches to same incident, suppresses duplicate alert
    _seed_and_correlate("r-asc-2", "e-asc-2", "ASCENDING", 139, 40.0, 2)
    ev1 = repo.get_review_event("e-asc-1")
    ev2 = repo.get_review_event("e-asc-2")
    assert ev1 is not None and ev2 is not None and ev1.incident_id == ev2.incident_id
    assert len(repo.list_alerts(unacked_only=True, category="change_detection")) == 1

    # Independent cross-orbit DESC rel066 within 50m -> attaches to same incident AND escalates alert
    _seed_and_correlate("r-desc-1", "e-desc-1", "DESCENDING", 66, 30.0, 5)
    ev3 = repo.get_review_event("e-desc-1")
    assert ev3 is not None and ev3.incident_id == ev1.incident_id
    inc = [i for i in repo.list_incidents(aoi_id=aoi.aoi_id) if i.incident_id == ev1.incident_id][0]
    assert inc.corroborating_run_count == 3
    assert len(json.loads(inc.corroborating_sensors_json)) == 2
    assert len(repo.list_alerts(unacked_only=True, category="change_detection")) == 2

    # Distant event (500m > 100m) creates a separate incident
    _seed_and_correlate("r-far", "e-far", "ASCENDING", 139, 500.0, 6)
    ev_far = repo.get_review_event("e-far")
    assert ev_far is not None and ev_far.incident_id != ev1.incident_id
    assert len(repo.list_incidents(aoi_id=aoi.aoi_id)) == 2


def test_build_caveat_flags_all_six_keys(tmp_settings: Settings) -> None:
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")
    flags = build_caveat_flags(
        aoi=aoi,
        traffic_row={"any_privacy_filtered_source": False, "low_nic_jamming_pings": 0, "any_gnss_anomaly": False},
        run_metrics={"regional_db_shift": -3.6, "solar_zenith_deg": 84.5},
        correlation_window_capped=True,
        overlaps_norway_12nm_deep=True,
    )
    assert set(flags.keys()) == {
        "ais_privacy_gap_possible",
        "gnss_jamming_risk",
        "wet_snow_or_freeze_thaw_risk",
        "optical_polar_night_or_cloud_gap",
        "correlation_window_capped",
        "bathymetry_security_resolution_cap",
    }
    assert flags["ais_privacy_gap_possible"] is True
    assert flags["gnss_jamming_risk"] is False
    assert flags["wet_snow_or_freeze_thaw_risk"] is True
    assert flags["optical_polar_night_or_cloud_gap"] is True
    assert flags["correlation_window_capped"] is True
    assert flags["bathymetry_security_resolution_cap"] is True
