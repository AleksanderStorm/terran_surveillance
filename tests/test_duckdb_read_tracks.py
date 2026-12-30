"""Unit tests for Task 3: DuckDB 2.0 Spatial client and unified read_tracks() helper.

Explicitly pins Review Focus #1 (empty Parquet globs must return an empty typed Arrow
table, never crash DuckDB), staging/compacted union, 5-second bucket deduplication with
deterministic source precedence, conditional registry mirror LEFT JOIN enrichment,
Hive partition `h3_r5_hex` vs interior `uint64 h3_r5` isolation, `geometry_always_xy`,
and `TERRAN_LICENSE_PROFILE` enforcement.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely import wkb
from shapely.geometry import Point

from terran.config import LicenseProfile, LicenseTier, Settings
from terran.db.duckdb_client import (
    ADSB_TRACK_SCHEMA,
    AIS_TRACK_SCHEMA,
    open_duckdb,
    read_tracks,
    register_tracks_view,
)
from terran.geo_utils import compute_h3_cells_uint64, h3_uint64_to_hex, write_geoparquet_1_1


def _make_ais_row(
    *,
    ts_utc: datetime,
    mmsi: int = 257123456,
    lon: float = 17.43,
    lat: float = 68.44,
    imo: int | None = None,
    vessel_name: str | None = None,
    ship_type_code: int | None = None,
    ais_class: str = "A",
    sog_mps: float | None = 4.5,
    cog_deg: float | None = 90.0,
    heading_deg: float | None = 90.0,
    rot_deg_min: float | None = 0.0,
    nav_status: int | None = 0,
    length_m: float | None = None,
    draught_m: float | None = None,
    source_adapter: str = "kystverket_tcp",
    license_tier: LicenseTier = LicenseTier.PERMISSIVE,
    privacy_filtered_source: bool = True,
    gnss_anomaly_flag: bool = False,
) -> dict[str, Any]:
    r5, r8 = compute_h3_cells_uint64(lon, lat)
    return {
        "ts_utc": ts_utc,
        "mmsi": mmsi,
        "imo": imo,
        "vessel_name": vessel_name,
        "ship_type_code": ship_type_code,
        "ais_class": ais_class,
        "lon": lon,
        "lat": lat,
        "sog_mps": sog_mps,
        "cog_deg": cog_deg,
        "heading_deg": heading_deg,
        "rot_deg_min": rot_deg_min,
        "nav_status": nav_status,
        "length_m": length_m,
        "draught_m": draught_m,
        "source_adapter": source_adapter,
        "license_tier": license_tier.value,
        "privacy_filtered_source": privacy_filtered_source,
        "gnss_anomaly_flag": gnss_anomaly_flag,
        "h3_r5": r5,
        "h3_r8": r8,
        "bbox": {"xmin": float(lon), "ymin": float(lat), "xmax": float(lon), "ymax": float(lat)},
        "geometry": wkb.dumps(Point(lon, lat)),
    }


def _make_adsb_row(
    *,
    ts_utc: datetime,
    icao24: str = "478abc",
    lon: float = 17.43,
    lat: float = 68.44,
    callsign: str | None = "LN123",
    registration: str | None = None,
    aircraft_type: str | None = None,
    category: str | None = None,
    on_ground: bool = False,
    alt_baro_m: float | None = 304.8,
    alt_geom_m: float | None = 340.0,
    gs_mps: float | None = 51.4,
    track_deg: float | None = 180.0,
    baro_rate_mps: float | None = 0.0,
    squawk: str | None = "7000",
    nic: int | None = 8,
    nac_p: int | None = 9,
    sil: int | None = 3,
    is_mlat: bool = False,
    is_military_hint: bool = False,
    source_adapter: str = "adsb_lol",
    license_tier: LicenseTier = LicenseTier.SHARE_ALIKE_ODBL,
    gnss_anomaly_flag: bool = False,
) -> dict[str, Any]:
    r5, r8 = compute_h3_cells_uint64(lon, lat)
    return {
        "ts_utc": ts_utc,
        "icao24": icao24,
        "callsign": callsign,
        "registration": registration,
        "aircraft_type": aircraft_type,
        "category": category,
        "lon": lon,
        "lat": lat,
        "on_ground": on_ground,
        "alt_baro_m": alt_baro_m,
        "alt_geom_m": alt_geom_m,
        "gs_mps": gs_mps,
        "track_deg": track_deg,
        "baro_rate_mps": baro_rate_mps,
        "squawk": squawk,
        "nic": nic,
        "nac_p": nac_p,
        "sil": sil,
        "is_mlat": is_mlat,
        "is_military_hint": is_military_hint,
        "source_adapter": source_adapter,
        "license_tier": license_tier.value,
        "gnss_anomaly_flag": gnss_anomaly_flag,
        "h3_r5": r5,
        "h3_r8": r8,
        "bbox": {"xmin": float(lon), "ymin": float(lat), "xmax": float(lon), "ymax": float(lat)},
        "geometry": wkb.dumps(Point(lon, lat)),
    }


def _write_compacted_tracks(
    settings: Settings,
    domain: str,
    rows: list[dict[str, Any]],
    *,
    license_tier: LicenseTier,
    ts: datetime,
    h3_r5: int,
    part_name: str = "part-000.parquet",
) -> Path:
    schema = AIS_TRACK_SCHEMA if domain == "ais" else ADSB_TRACK_SCHEMA
    h3_hex = h3_uint64_to_hex(h3_r5)
    target = (
        settings.tracks_compacted_dir
        / domain
        / f"license={license_tier.value}"
        / f"year={ts.year:04d}"
        / f"month={ts.month:02d}"
        / f"day={ts.day:02d}"
        / f"h3_r5_hex={h3_hex}"
        / part_name
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    return write_geoparquet_1_1(table, target)


def _write_staging_tracks(
    settings: Settings,
    domain: str,
    rows: list[dict[str, Any]],
    *,
    filename: str,
) -> Path:
    schema = AIS_TRACK_SCHEMA if domain == "ais" else ADSB_TRACK_SCHEMA
    target = settings.tracks_staging_dir / domain / filename
    table = pa.Table.from_pylist(rows, schema=schema)
    return write_geoparquet_1_1(table, target)


def test_open_duckdb_settings_spatial_always_xy_and_h3(tmp_settings: Settings) -> None:
    custom = tmp_settings.model_copy(update={"duckdb_memory_limit": "512MB", "duckdb_threads": 2})
    con = open_duckdb(custom, load_h3=True)
    try:
        assert con.execute("SELECT current_setting('geometry_always_xy')").fetchone()[0] is True
        assert con.execute("SELECT current_setting('threads')").fetchone()[0] == 2
        assert con.execute("SELECT current_setting('TimeZone')").fetchone()[0] == "UTC"
        # Spatial extension loaded and strict (lon, lat) -> EPSG:25833 Easting/Northing
        x_m, y_m = con.execute(
            "SELECT ST_X(p), ST_Y(p) FROM ("
            "SELECT ST_Transform(ST_Point(17.43, 68.44), 'OGC:CRS84', 'EPSG:25833', always_xy := true) AS p)"
        ).fetchone()
        assert 590_000.0 < x_m < 610_000.0
        assert 7_580_000.0 < y_m < 7_605_000.0
        # Community h3 extension loaded when load_h3=True
        r5, _ = compute_h3_cells_uint64(17.43, 68.44)
        disk = con.execute(f"SELECT h3_grid_disk(CAST({r5} AS UBIGINT), 1)").fetchone()[0]
        assert r5 in disk and len(disk) == 7
    finally:
        con.close()


def test_read_tracks_empty_compacted_and_staging_never_crashes(tmp_settings: Settings, tmp_path: Path) -> None:
    """Review Focus #1: empty staging and/or compacted globs return empty typed Arrow table."""
    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        assert con.execute("SELECT current_setting('geometry_always_xy')").fetchone()[0] is True
        for domain, expected_schema, key_col in (
            ("ais", AIS_TRACK_SCHEMA, "mmsi"),
            ("adsb", ADSB_TRACK_SCHEMA, "icao24"),
        ):
            tbl = read_tracks(
                con,
                tmp_settings,
                domain,
                start_utc="2026-12-01T00:00:00Z",
                end_utc="2026-12-02T00:00:00Z",
            )
            assert tbl.num_rows == 0
            assert key_col in tbl.column_names
            assert tbl.schema.equals(expected_schema)

            # Registered empty view also supports Pattern 2 ST_GeomFromWKB(geometry) cleanly
            vname = register_tracks_view(
                con,
                tmp_settings,
                domain,
                start_utc="2026-12-01T00:00:00Z",
                end_utc="2026-12-02T00:00:00Z",
            )
            assert vname == f"{domain}_tracks"
            cnt = con.execute(f"SELECT COUNT(*) FROM {vname} WHERE ST_GeomFromWKB(geometry) IS NOT NULL").fetchone()[0]
            assert cnt == 0

        # Non-existent data directories (without ensure_data_dirs) also return empty typed table cleanly
        bare_settings = Settings(_env_file=None, data_dir=tmp_path / "does_not_exist")
        empty_ais = read_tracks(
            con,
            bare_settings,
            "ais",
            start_utc="2026-12-01T00:00:00Z",
            end_utc="2026-12-02T00:00:00Z",
        )
        assert empty_ais.num_rows == 0 and empty_ais.schema.equals(AIS_TRACK_SCHEMA)
    finally:
        con.close()


def test_read_tracks_ais_compacted_only_staging_only_and_empty_h3_filter(tmp_settings: Settings) -> None:
    """Verify compacted-only, staging-only, Hive h3_r5_hex vs uint64 h3_r5, and view re-registration."""
    ts1 = datetime(2026, 12, 10, 12, 0, 1, tzinfo=UTC)
    ts2 = datetime(2026, 12, 10, 12, 1, 0, tzinfo=UTC)
    r5_narvik, _ = compute_h3_cells_uint64(17.43, 68.44)
    r5_oslo, _ = compute_h3_cells_uint64(10.75, 59.91)
    assert r5_narvik != r5_oslo

    # 1) Compacted-only (staging dir empty) with two distinct h3_r5_hex Hive partitions
    _write_compacted_tracks(
        tmp_settings,
        "ais",
        [_make_ais_row(ts_utc=ts1, mmsi=257000001, lon=17.43, lat=68.44, source_adapter="hais")],
        license_tier=LicenseTier.PERMISSIVE,
        ts=ts1,
        h3_r5=r5_narvik,
    )
    _write_compacted_tracks(
        tmp_settings,
        "ais",
        [_make_ais_row(ts_utc=ts1, mmsi=257000002, lon=10.75, lat=59.91, source_adapter="hais")],
        license_tier=LicenseTier.PERMISSIVE,
        ts=ts1,
        h3_r5=r5_oslo,
    )

    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        # Filter to Narvik H3 cell: verifies Hive h3_r5_hex does NOT collide with interior uint64 h3_r5
        out_compacted = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5_narvik],
        )
        assert out_compacted.num_rows == 1
        assert out_compacted.schema.equals(AIS_TRACK_SCHEMA)
        assert "h3_r5_hex" not in out_compacted.column_names
        assert out_compacted.schema.field("h3_r5").type == pa.uint64()
        row = out_compacted.to_pylist()[0]
        assert row["mmsi"] == 257000001 and row["h3_r5"] == r5_narvik
        assert wkb.loads(row["geometry"]).coords[0] == pytest.approx((17.43, 68.44))

        # Explicit empty h3_r5_cells=[] matches zero rows cleanly without crashing
        out_none = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[],
        )
        assert out_none.num_rows == 0 and out_none.schema.equals(AIS_TRACK_SCHEMA)

        # Registering same view name transitioning populated -> empty -> populated works without CatalogException
        vname = register_tracks_view(
            con,
            tmp_settings,
            "ais",
            view_name="ais_tracks",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
        )
        assert con.execute(f"SELECT COUNT(*) FROM {vname}").fetchone()[0] == 2
        register_tracks_view(
            con,
            tmp_settings,
            "ais",
            view_name="ais_tracks",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[],
        )
        assert con.execute(f"SELECT COUNT(*) FROM {vname}").fetchone()[0] == 0

        # 2) Staging-only mode (remove compacted files, write staging file; registry absent -> graceful skip)
        for p in (tmp_settings.tracks_compacted_dir / "ais").rglob("*.parquet"):
            p.unlink()
        _write_staging_tracks(
            tmp_settings,
            "ais",
            [_make_ais_row(ts_utc=ts2, mmsi=257000003, lon=17.43, lat=68.44, source_adapter="kystverket_tcp")],
            filename="20261210_12_kystverket_tcp.parquet",
        )
        out_staging = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5_narvik],
        )
        assert out_staging.num_rows == 1
        assert out_staging.to_pylist()[0]["mmsi"] == 257000003
        assert out_staging.to_pylist()[0]["vessel_name"] is None
    finally:
        con.close()


def test_read_tracks_ais_union_dedup_precedence_registry_enrichment_and_license(tmp_settings: Settings) -> None:
    """Test AIS union, 5s bucket dedup + precedence, vessel_registry LEFT JOIN, and license profiles."""
    r5, _ = compute_h3_cells_uint64(17.43, 68.44)
    ts_b1_a = datetime(2026, 12, 10, 12, 0, 1, tzinfo=UTC)
    ts_b1_b = datetime(2026, 12, 10, 12, 0, 3, tzinfo=UTC)
    ts_b1_c = datetime(2026, 12, 10, 12, 0, 4, tzinfo=UTC)
    ts_b2 = datetime(2026, 12, 10, 12, 0, 6, tzinfo=UTC)  # Separate 5s bucket
    ts_outside = datetime(2026, 12, 10, 14, 0, 0, tzinfo=UTC)  # Outside time window

    # Compacted: hais (prio 4, PERMISSIVE) at 12:00:01Z, plus an out-of-window ping
    _write_compacted_tracks(
        tmp_settings,
        "ais",
        [
            _make_ais_row(
                ts_utc=ts_b1_a,
                mmsi=257111111,
                ais_class="UNKNOWN",
                source_adapter="hais",
                license_tier=LicenseTier.PERMISSIVE,
            ),
            _make_ais_row(
                ts_utc=ts_outside,
                mmsi=257111111,
                source_adapter="hais",
                license_tier=LicenseTier.PERMISSIVE,
            ),
        ],
        license_tier=LicenseTier.PERMISSIVE,
        ts=ts_b1_a,
        h3_r5=r5,
    )
    # Compacted NON_COMMERCIAL partition (gfw) for a distinct vessel
    _write_compacted_tracks(
        tmp_settings,
        "ais",
        [
            _make_ais_row(
                ts_utc=ts_b1_b,
                mmsi=257999999,
                source_adapter="gfw",
                license_tier=LicenseTier.NON_COMMERCIAL,
            ),
        ],
        license_tier=LicenseTier.NON_COMMERCIAL,
        ts=ts_b1_b,
        h3_r5=r5,
    )
    # Staging: kystverket_tcp (prio 2, PERMISSIVE) at 12:00:03Z, digitraffic (prio 3, PERMISSIVE) at 12:00:04Z,
    # gfw (prio 4, NON_COMMERCIAL) at 12:00:03Z, and rtl_sdr (prio 1, SELF_OWNED_RF) in bucket 2 (12:00:06Z)
    _write_staging_tracks(
        tmp_settings,
        "ais",
        [
            _make_ais_row(
                ts_utc=ts_b1_b,
                mmsi=257111111,
                ais_class="UNKNOWN",
                source_adapter="kystverket_tcp",
                license_tier=LicenseTier.PERMISSIVE,
            ),
            _make_ais_row(
                ts_utc=ts_b1_c,
                mmsi=257111111,
                source_adapter="digitraffic",
                license_tier=LicenseTier.PERMISSIVE,
            ),
            _make_ais_row(
                ts_utc=ts_b1_b,
                mmsi=257888888,
                source_adapter="gfw",
                license_tier=LicenseTier.NON_COMMERCIAL,
            ),
            _make_ais_row(
                ts_utc=ts_b2,
                mmsi=257111111,
                vessel_name="INLINE OVERRIDE",
                source_adapter="rtl_sdr",
                license_tier=LicenseTier.SELF_OWNED_RF,
            ),
            # Same bucket 2, lower priority kystverket_tcp should lose to rtl_sdr
            _make_ais_row(
                ts_utc=datetime(2026, 12, 10, 12, 0, 8, tzinfo=UTC),
                mmsi=257111111,
                source_adapter="kystverket_tcp",
                license_tier=LicenseTier.PERMISSIVE,
            ),
        ],
        filename="20261210_12_mixed.parquet",
    )

    # Write vessel_registry.parquet using SQLite-like wider integer/float types (int64/float64)
    # to verify type normalization matches AIS_TRACK_SCHEMA without widening.
    reg_table = pa.table(
        {
            "mmsi": pa.array([257111111], type=pa.int64()),
            "imo": pa.array([9876543], type=pa.int64()),
            "vessel_name": pa.array(["DREDGER 1"], type=pa.string()),
            "ship_type_code": pa.array([33], type=pa.int64()),
            "ais_class": pa.array(["A"], type=pa.string()),
            "length_m": pa.array([62.5], type=pa.float64()),
            "draught_m": pa.array([4.2], type=pa.float64()),
            "source_adapter": pa.array(["kystverket_msg5"], type=pa.string()),
            "updated_at": pa.array(["2026-12-10T10:00:00Z"], type=pa.string()),
        }
    )
    pq.write_table(reg_table, tmp_settings.metadata_dir / "vessel_registry.parquet")

    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        # commercial_permissive_only excludes both compacted & staging NON_COMMERCIAL (gfw)
        out = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5],
            license_profile=LicenseProfile.commercial_permissive_only,
        )
        assert out.schema.equals(AIS_TRACK_SCHEMA)
        rows = sorted(out.to_pylist(), key=lambda r: r["ts_utc"])
        assert len(rows) == 2  # bucket 1 (kystverket_tcp) + bucket 2 (rtl_sdr); gfw & out-of-window excluded

        # Bucket 1: kystverket_tcp (prio 2) beats digitraffic (prio 3, even though 1s newer!) and hais (prio 4)
        b1 = rows[0]
        assert b1["mmsi"] == 257111111
        assert b1["source_adapter"] == "kystverket_tcp"
        assert b1["imo"] == 9876543
        assert b1["vessel_name"] == "DREDGER 1"
        assert b1["ship_type_code"] == 33
        assert b1["ais_class"] == "A"  # Enriched from 'UNKNOWN'
        assert b1["length_m"] == pytest.approx(62.5)
        assert b1["draught_m"] == pytest.approx(4.2)

        # Bucket 2: rtl_sdr (prio 1) beats kystverket_tcp (prio 2); inline vessel_name preserved
        b2 = rows[1]
        assert b2["source_adapter"] == "rtl_sdr"
        assert b2["vessel_name"] == "INLINE OVERRIDE"
        assert b2["ship_type_code"] == 33  # Still enriched where track value was NULL

        # personal_research includes both compacted & staging NON_COMMERCIAL vessels
        out_pr = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5],
            license_profile=LicenseProfile.personal_research,
        )
        assert {r["mmsi"] for r in out_pr.to_pylist()} == {257111111, 257888888, 257999999}
    finally:
        con.close()


def test_read_tracks_adsb_precedence_license_before_dedup_and_aircraft_registry(tmp_settings: Settings) -> None:
    """Test ADS-B union, precedence (rtl_sdr > adsb_lol > adsb_fi > opensky), license-before-dedup, and registry."""
    r5, _ = compute_h3_cells_uint64(17.43, 68.44)
    ts1 = datetime(2026, 12, 10, 12, 0, 1, tzinfo=UTC)
    ts2 = datetime(2026, 12, 10, 12, 0, 2, tzinfo=UTC)
    ts3 = datetime(2026, 12, 10, 12, 0, 3, tzinfo=UTC)
    ts4 = datetime(2026, 12, 10, 12, 0, 4, tzinfo=UTC)
    ts_b2 = datetime(2026, 12, 10, 12, 0, 7, tzinfo=UTC)

    # Compacted: adsb_lol (SHARE_ALIKE_ODBL, prio 2) + adsb_fi (NON_COMMERCIAL, prio 3) in same 5s bucket
    _write_compacted_tracks(
        tmp_settings,
        "adsb",
        [
            _make_adsb_row(
                ts_utc=ts1,
                icao24="478123",
                source_adapter="adsb_lol",
                license_tier=LicenseTier.SHARE_ALIKE_ODBL,
            ),
        ],
        license_tier=LicenseTier.SHARE_ALIKE_ODBL,
        ts=ts1,
        h3_r5=r5,
    )
    _write_compacted_tracks(
        tmp_settings,
        "adsb",
        [
            _make_adsb_row(
                ts_utc=ts2,
                icao24="478123",
                source_adapter="adsb_fi",
                license_tier=LicenseTier.NON_COMMERCIAL,
            ),
        ],
        license_tier=LicenseTier.NON_COMMERCIAL,
        ts=ts2,
        h3_r5=r5,
    )

    # Staging:
    # - 478123 opensky (NON_COMMERCIAL, prio 4) at ts3 AND permissive_partner (PERMISSIVE, prio 4) at ts4
    #   (verifies license filtering happens BEFORE dedup: under commercial_permissive_only,
    #    adsb_lol & adsb_fi are excluded so permissive_partner survives!)
    # - 478999 rtl_sdr (SELF_OWNED_RF, prio 1) vs adsb_lol (prio 2) in bucket 2
    _write_staging_tracks(
        tmp_settings,
        "adsb",
        [
            _make_adsb_row(
                ts_utc=ts3,
                icao24="478123",
                source_adapter="opensky",
                license_tier=LicenseTier.NON_COMMERCIAL,
            ),
            _make_adsb_row(
                ts_utc=ts4,
                icao24="478123",
                on_ground=True,
                alt_baro_m=None,
                alt_geom_m=None,
                source_adapter="permissive_feed",
                license_tier=LicenseTier.PERMISSIVE,
            ),
            _make_adsb_row(
                ts_utc=ts_b2,
                icao24="478999",
                source_adapter="rtl_sdr",
                license_tier=LicenseTier.SELF_OWNED_RF,
            ),
            _make_adsb_row(
                ts_utc=datetime(2026, 12, 10, 12, 0, 8, tzinfo=UTC),
                icao24="478999",
                source_adapter="adsb_lol",
                license_tier=LicenseTier.SHARE_ALIKE_ODBL,
            ),
        ],
        filename="20261210_12_adsb.parquet",
    )

    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        # 1) Without aircraft_registry.parquet: graceful skip, no error
        no_reg = read_tracks(
            con,
            tmp_settings,
            "adsb",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5],
            license_profile=LicenseProfile.personal_research,
        )
        assert no_reg.schema.equals(ADSB_TRACK_SCHEMA)
        by_icao = {r["icao24"]: r for r in no_reg.to_pylist()}
        assert by_icao["478123"]["source_adapter"] == "adsb_lol"  # prio 2 beats adsb_fi (3) & opensky (4)
        assert by_icao["478123"]["registration"] is None
        assert by_icao["478999"]["source_adapter"] == "rtl_sdr"  # prio 1 beats adsb_lol (2)

        # 2) Write aircraft_registry.parquet (is_military_hint stored as int64 0/1 like SQLite mirror)
        ac_reg = pa.table(
            {
                "icao24": pa.array(["478123", "478999"], type=pa.string()),
                "registration": pa.array(["LN-OHE", "330-SAR"], type=pa.string()),
                "aircraft_type": pa.array(["S92", "AW101"], type=pa.string()),
                "category": pa.array(["A7", "A7"], type=pa.string()),
                "is_military_hint": pa.array([0, 1], type=pa.int64()),
                "source_adapter": pa.array(["adsb_lol", "adsb_lol"], type=pa.string()),
                "updated_at": pa.array(["2026-12-10T10:00:00Z", "2026-12-10T10:00:00Z"], type=pa.string()),
            }
        )
        pq.write_table(ac_reg, tmp_settings.metadata_dir / "aircraft_registry.parquet")

        # odbl_compatible: allows adsb_lol (SHARE_ALIKE_ODBL) + rtl_sdr (SELF_OWNED_RF), drops adsb_fi/opensky
        odbl_out = read_tracks(
            con,
            tmp_settings,
            "adsb",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5],
            license_profile=LicenseProfile.odbl_compatible,
        )
        assert odbl_out.schema.equals(ADSB_TRACK_SCHEMA)
        odbl_by = {r["icao24"]: r for r in odbl_out.to_pylist()}
        assert odbl_by["478123"]["source_adapter"] == "adsb_lol"
        assert odbl_by["478123"]["registration"] == "LN-OHE"
        assert odbl_by["478123"]["aircraft_type"] == "S92"
        assert odbl_by["478123"]["category"] == "A7"
        assert odbl_by["478123"]["is_military_hint"] is False
        assert odbl_by["478999"]["source_adapter"] == "rtl_sdr"
        assert odbl_by["478999"]["is_military_hint"] is True  # Enriched from registry int64=1

        # commercial_permissive_only: excludes SHARE_ALIKE_ODBL & NON_COMMERCIAL BEFORE dedup,
        # so 478123 falls through to permissive_feed (PERMISSIVE) and 478999 keeps rtl_sdr (SELF_OWNED_RF)
        comm_settings = tmp_settings.model_copy(
            update={"license_profile": LicenseProfile.commercial_permissive_only}
        )
        comm_out = read_tracks(
            con,
            comm_settings,
            "adsb",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5],
        )
        comm_by = {r["icao24"]: r for r in comm_out.to_pylist()}
        assert comm_by["478123"]["source_adapter"] == "permissive_feed"
        assert comm_by["478123"]["on_ground"] is True
        assert comm_by["478123"]["alt_baro_m"] is None
        assert comm_by["478123"]["category"] == "A7"
        assert comm_by["478999"]["source_adapter"] == "rtl_sdr"
    finally:
        con.close()


def test_read_tracks_does_not_clobber_registered_view_and_supports_pattern2_sql(tmp_settings: Settings) -> None:
    """Verify read_tracks() leaves existing user views intact and registered views work with ST_GeomFromWKB."""
    r5, _ = compute_h3_cells_uint64(17.43, 68.44)
    ts = datetime(2026, 12, 10, 12, 0, 1, tzinfo=UTC)
    _write_staging_tracks(
        tmp_settings,
        "ais",
        [_make_ais_row(ts_utc=ts, mmsi=257555555, lon=17.43, lat=68.44)],
        filename="20261210_12_kystverket_tcp.parquet",
    )

    con = open_duckdb(tmp_settings, load_h3=True)
    try:
        vname = register_tracks_view(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
        )
        assert vname == "ais_tracks"

        # Calling read_tracks with a narrower window that returns 0 rows must NOT overwrite `ais_tracks`
        empty = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-11T00:00:00Z",
            end_utc="2026-12-11T01:00:00Z",
        )
        assert empty.num_rows == 0
        assert con.execute("SELECT COUNT(*) FROM ais_tracks").fetchone()[0] == 1

        # Verify Spec §8.2 Pattern 2 spatial transform + H3 grid disk join works directly on `ais_tracks`
        matched = con.execute(
            f"""
            SELECT a.mmsi,
                   ST_X(ST_Transform(ST_GeomFromWKB(a.geometry), 'OGC:CRS84', 'EPSG:25833', always_xy := true))
            FROM ais_tracks a
            WHERE a.h3_r5 IN (SELECT UNNEST(h3_grid_disk(CAST({r5} AS UBIGINT), 1)))
            """
        ).fetchall()
        assert len(matched) == 1
        assert matched[0][0] == 257555555
        assert 590_000.0 < matched[0][1] < 610_000.0
    finally:
        con.close()


def test_read_tracks_adsb_single_branch_modes_empty_registries_tiebreak_and_validation(
    tmp_settings: Settings,
) -> None:
    """Verify ADS-B compacted-only & staging-only, 0-row registry mirrors, same-prio ts_utc DESC, and stray .tmp."""
    r5, _ = compute_h3_cells_uint64(17.43, 68.44)
    ts1 = datetime(2026, 12, 10, 12, 0, 1, tzinfo=UTC)
    ts2 = datetime(2026, 12, 10, 12, 0, 4, tzinfo=UTC)

    # Write 0-row typed registry mirrors (as exported before first vessel/aircraft)
    pq.write_table(
        pa.table(
            {
                "mmsi": pa.array([], type=pa.int64()),
                "imo": pa.array([], type=pa.int64()),
                "vessel_name": pa.array([], type=pa.string()),
                "ship_type_code": pa.array([], type=pa.int16()),
                "ais_class": pa.array([], type=pa.string()),
                "length_m": pa.array([], type=pa.float32()),
                "draught_m": pa.array([], type=pa.float32()),
                "source_adapter": pa.array([], type=pa.string()),
                "updated_at": pa.array([], type=pa.string()),
            }
        ),
        tmp_settings.metadata_dir / "vessel_registry.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "icao24": pa.array([], type=pa.string()),
                "registration": pa.array([], type=pa.string()),
                "aircraft_type": pa.array([], type=pa.string()),
                "category": pa.array([], type=pa.string()),
                "is_military_hint": pa.array([], type=pa.int64()),
                "source_adapter": pa.array([], type=pa.string()),
                "updated_at": pa.array([], type=pa.string()),
            }
        ),
        tmp_settings.metadata_dir / "aircraft_registry.parquet",
    )

    # Stray in-flight .tmp and .jsonl spill files must never be read or cause errors
    (tmp_settings.tracks_staging_dir / "adsb" / ".20261210_12_adsb.parquet.tmp").write_bytes(b"corrupt")
    (tmp_settings.tracks_staging_dir / "adsb" / "spill.jsonl").write_text("{}\n", encoding="utf-8")

    # 1) ADS-B compacted-only mode
    _write_compacted_tracks(
        tmp_settings,
        "adsb",
        [
            _make_adsb_row(
                ts_utc=ts1,
                icao24="478001",
                source_adapter="adsb_lol",
                license_tier=LicenseTier.SHARE_ALIKE_ODBL,
            )
        ],
        license_tier=LicenseTier.SHARE_ALIKE_ODBL,
        ts=ts1,
        h3_r5=r5,
    )

    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        compacted_adsb = read_tracks(
            con,
            tmp_settings,
            "adsb",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5],
        )
        assert compacted_adsb.num_rows == 1
        assert compacted_adsb.schema.equals(ADSB_TRACK_SCHEMA)
        assert compacted_adsb.to_pylist()[0]["icao24"] == "478001"

        # 2) ADS-B staging-only mode
        for p in (tmp_settings.tracks_compacted_dir / "adsb").rglob("*.parquet"):
            p.unlink()
        _write_staging_tracks(
            tmp_settings,
            "adsb",
            [
                _make_adsb_row(
                    ts_utc=ts2,
                    icao24="478002",
                    source_adapter="rtl_sdr",
                    license_tier=LicenseTier.SELF_OWNED_RF,
                )
            ],
            filename="20261210_12_rtl_sdr.parquet",
        )
        staging_adsb = read_tracks(
            con,
            tmp_settings,
            "adsb",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
            h3_r5_cells=[r5],
        )
        assert staging_adsb.num_rows == 1
        assert staging_adsb.to_pylist()[0]["icao24"] == "478002"

        # 3) Same-priority AIS adapters in same 5s bucket: newer ts_utc DESC (barentswatch @ 12:00:04) wins
        _write_staging_tracks(
            tmp_settings,
            "ais",
            [
                _make_ais_row(
                    ts_utc=ts1,
                    mmsi=257777777,
                    source_adapter="kystverket_tcp",
                    license_tier=LicenseTier.PERMISSIVE,
                ),
                _make_ais_row(
                    ts_utc=ts2,
                    mmsi=257777777,
                    source_adapter="barentswatch",
                    license_tier=LicenseTier.PERMISSIVE,
                ),
            ],
            filename="20261210_12_tiebreak.parquet",
        )
        tie = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
        )
        assert tie.num_rows == 1
        assert tie.to_pylist()[0]["source_adapter"] == "barentswatch"
        assert tie.to_pylist()[0]["ts_utc"] == ts2

        # 4) Input validation guards
        with pytest.raises(ValueError, match="Unsupported track domain"):
            read_tracks(con, tmp_settings, "invalid", start_utc="2026-12-10T00:00:00Z", end_utc="2026-12-10T01:00:00Z")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Invalid SQL view identifier"):
            register_tracks_view(
                con,
                tmp_settings,
                "ais",
                view_name="bad; DROP TABLE x",
                start_utc="2026-12-10T00:00:00Z",
                end_utc="2026-12-10T01:00:00Z",
            )
        with pytest.raises(ValueError, match="Invalid H3 uint64 cell"):
            read_tracks(
                con,
                tmp_settings,
                "ais",
                start_utc="2026-12-10T00:00:00Z",
                end_utc="2026-12-10T01:00:00Z",
                h3_r5_cells=[0],
            )
    finally:
        con.close()
