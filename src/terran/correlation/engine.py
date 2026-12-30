"""DuckDB 2.0 Spatial cross-layer correlation Patterns 1-3 and mandatory caveat flags (Spec §8.2-8.3)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import h3
import pyarrow as pa
import pyarrow.parquet as pq

from terran.config import LicenseProfile, Settings
from terran.db.duckdb_client import register_tracks_view
from terran.db.repositories import AoiRecord
from terran.geo_utils import compute_h3_cells_uint64


def _parse_utc(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _has_h3_extension(con: duckdb.DuckDBPyConnection) -> bool:
    try:
        con.execute("SELECT h3_grid_disk(600000000000000000::UBIGINT, 0)").fetchone()
        return True
    except duckdb.Error:
        return False


def correlate_geology_pattern1(
    con: duckdb.DuckDBPyConnection,
    raw_events_parquet: Path,
    aoi: AoiRecord,
    settings: Settings,
) -> dict[str, dict[str, Any]]:
    """Pattern 1: exact subdivided geology overlap (summed before arg_max) + 250 m fault proximity."""
    raw_path = Path(raw_events_parquet)
    raw_meta = pq.read_table(raw_path, columns=["event_id"])
    event_ids = [str(eid) for eid in raw_meta["event_id"].to_pylist()]
    if not event_ids:
        return {}

    results: dict[str, dict[str, Any]] = {
        eid: {
            "dominant_bedrock_en": None,
            "dominant_quaternary_en": None,
            "dominant_seabed_en": None,
            "overlapping_geohazards": [],
            "nearest_fault_m": None,
            "nearby_line_types_250m": [],
            "source_license_tiers": [],
        }
        for eid in event_ids
    }
    license_sets: dict[str, set[str]] = {eid: set() for eid in event_ids}

    min_lon, min_lat, max_lon, max_lat = aoi.bbox
    units_path = settings.geology_parquet_dir / "geology_units.parquet"
    lines_path = settings.geology_parquet_dir / "geology_lines.parquet"

    if units_path.exists() and pq.read_metadata(units_path).num_rows > 0:
        units_rows = con.execute(
            """
            WITH events AS (
                SELECT
                    event_id,
                    ST_Transform(
                        ST_GeomFromWKB(CAST(geometry AS BLOB)),
                        'OGC:CRS84',
                        ?,
                        always_xy := true
                    ) AS geom_m
                FROM read_parquet(?)
            ),
            geo_aoibbox AS (
                SELECT
                    parent_feature_id,
                    domain,
                    lith_en,
                    geohazard_class,
                    license_tier,
                    ST_Transform(
                        ST_GeomFromWKB(CAST(geometry AS BLOB)),
                        'OGC:CRS84',
                        ?,
                        always_xy := true
                    ) AS geom_m
                FROM read_parquet(?)
                WHERE bbox.xmax >= ? AND bbox.xmin <= ?
                  AND bbox.ymax >= ? AND bbox.ymin <= ?
            ),
            geo_hits AS (
                SELECT
                    e.event_id,
                    g.domain,
                    g.lith_en,
                    g.geohazard_class,
                    g.license_tier,
                    ST_Area(ST_Intersection(e.geom_m, g.geom_m)) AS overlap_m2
                FROM events e
                JOIN geo_aoibbox g ON ST_Intersects(e.geom_m, g.geom_m)
            ),
            geo_summed AS (
                SELECT event_id, domain, lith_en, SUM(overlap_m2) AS total_overlap_m2
                FROM geo_hits
                GROUP BY event_id, domain, lith_en
            ),
            geohazards AS (
                SELECT
                    event_id,
                    list(DISTINCT geohazard_class) FILTER (WHERE geohazard_class IS NOT NULL) AS overlapping_geohazards,
                    list(DISTINCT license_tier) FILTER (WHERE license_tier IS NOT NULL) AS geo_licenses
                FROM geo_hits
                GROUP BY event_id
            )
            SELECT
                e.event_id,
                arg_max(s.lith_en, s.total_overlap_m2) FILTER (WHERE s.domain = 'bedrock') AS dominant_bedrock_en,
                arg_max(s.lith_en, s.total_overlap_m2) FILTER (WHERE s.domain = 'quaternary') AS dominant_quaternary_en,
                arg_max(s.lith_en, s.total_overlap_m2) FILTER (
                    WHERE s.domain = 'seabed_substrate'
                ) AS dominant_seabed_en,
                gh.overlapping_geohazards,
                gh.geo_licenses
            FROM events e
            LEFT JOIN geo_summed s ON s.event_id = e.event_id
            LEFT JOIN geohazards gh ON gh.event_id = e.event_id
            GROUP BY e.event_id, gh.overlapping_geohazards, gh.geo_licenses
            """,
            [
                aoi.metric_crs,
                str(raw_path),
                aoi.metric_crs,
                str(units_path),
                min_lon,
                max_lon,
                min_lat,
                max_lat,
            ],
        ).fetchall()

        for eid, bedrock, quat, seabed, hazards, licenses in units_rows:
            entry = results[str(eid)]
            entry["dominant_bedrock_en"] = bedrock
            entry["dominant_quaternary_en"] = quat
            entry["dominant_seabed_en"] = seabed
            entry["overlapping_geohazards"] = sorted(hazards or [])
            license_sets[str(eid)].update(licenses or [])

    if lines_path.exists() and pq.read_metadata(lines_path).num_rows > 0:
        lines_rows = con.execute(
            """
            WITH events AS (
                SELECT
                    event_id,
                    ST_Transform(
                        ST_GeomFromWKB(CAST(geometry AS BLOB)),
                        'OGC:CRS84',
                        ?,
                        always_xy := true
                    ) AS geom_m
                FROM read_parquet(?)
            ),
            fault_aoibbox AS (
                SELECT
                    line_type,
                    license_tier,
                    ST_Transform(
                        ST_GeomFromWKB(CAST(geometry AS BLOB)),
                        'OGC:CRS84',
                        ?,
                        always_xy := true
                    ) AS geom_m
                FROM read_parquet(?)
                WHERE bbox.xmax >= (? - 0.02) AND bbox.xmin <= (? + 0.02)
                  AND bbox.ymax >= (? - 0.01) AND bbox.ymin <= (? + 0.01)
            )
            SELECT
                e.event_id,
                MIN(ST_Distance(e.geom_m, f.geom_m)) AS nearest_fault_m,
                list(DISTINCT f.line_type) AS nearby_line_types_250m,
                list(DISTINCT f.license_tier) FILTER (WHERE f.license_tier IS NOT NULL) AS line_licenses
            FROM events e
            JOIN fault_aoibbox f ON ST_DWithin(e.geom_m, f.geom_m, 250.0)
            GROUP BY e.event_id
            """,
            [
                aoi.metric_crs,
                str(raw_path),
                aoi.metric_crs,
                str(lines_path),
                min_lon,
                max_lon,
                min_lat,
                max_lat,
            ],
        ).fetchall()

        for eid, nearest_m, line_types, line_licenses in lines_rows:
            entry = results[str(eid)]
            entry["nearest_fault_m"] = float(nearest_m) if nearest_m is not None else None
            entry["nearby_line_types_250m"] = sorted(line_types or [])
            license_sets[str(eid)].update(line_licenses or [])

    for eid, tiers in license_sets.items():
        results[eid]["source_license_tiers"] = sorted(tiers)

    return results


def correlate_traffic_pattern2(
    con: duckdb.DuckDBPyConnection,
    raw_events_parquet: Path,
    aoi: AoiRecord,
    settings: Settings,
    *,
    license_profile: LicenseProfile | None = None,
) -> dict[str, dict[str, Any]]:
    """Pattern 2: AIS & ADS-B traffic summary with separate agg CTEs (zero fan-out), 14d cap, and on-ground match."""
    raw_path = Path(raw_events_parquet)
    raw_meta = pq.read_table(raw_path, columns=["event_id", "t0_utc", "t1_utc", "h3_r5"])
    if raw_meta.num_rows == 0:
        return {}

    event_ids = raw_meta["event_id"].to_pylist()
    t0_vals = raw_meta["t0_utc"].to_pylist()
    t1_vals = raw_meta["t1_utc"].to_pylist()
    h3_r5_vals = raw_meta["h3_r5"].to_pylist()

    min_start: datetime | None = None
    max_end: datetime | None = None
    all_disk_cells: set[int] = set()
    disk_pairs: list[tuple[str, int]] = []

    for eid, t0_raw, t1_raw, r5_raw in zip(event_ids, t0_vals, t1_vals, h3_r5_vals, strict=True):
        t0_dt = _parse_utc(t0_raw)
        t1_dt = _parse_utc(t1_raw)
        span_s = (t1_dt - t0_dt).total_seconds()
        corr_start = (t1_dt - timedelta(days=14)) if span_s > 14 * 86400 else (t0_dt - timedelta(hours=24))
        corr_end = t1_dt + timedelta(hours=24)
        min_start = corr_start if min_start is None else min(min_start, corr_start)
        max_end = corr_end if max_end is None else max(max_end, corr_end)

        r5_int = int(r5_raw)
        for cell_str in h3.grid_disk(h3.int_to_str(r5_int), 1):
            c_int = h3.str_to_int(cell_str)
            all_disk_cells.add(c_int)
            disk_pairs.append((str(eid), c_int))

    assert min_start is not None and max_end is not None
    effective_profile = license_profile or settings.license_profile
    token = uuid.uuid4().hex[:8]
    ais_view = f"_corr_ais_{token}"
    adsb_view = f"_corr_adsb_{token}"
    disks_rel = f"_corr_disks_{token}"

    register_tracks_view(
        con,
        settings,
        "ais",
        view_name=ais_view,
        start_utc=_fmt_utc(min_start),
        end_utc=_fmt_utc(max_end),
        h3_r5_cells=sorted(all_disk_cells),
        license_profile=effective_profile,
    )
    register_tracks_view(
        con,
        settings,
        "adsb",
        view_name=adsb_view,
        start_utc=_fmt_utc(min_start),
        end_utc=_fmt_utc(max_end),
        h3_r5_cells=sorted(all_disk_cells),
        license_profile=effective_profile,
    )

    use_sql_h3 = _has_h3_extension(con)
    try:
        if use_sql_h3:
            events_cte = """
                events AS (
                    SELECT DISTINCT
                        event_id,
                        event_elev_m,
                        CASE
                            WHEN (epoch(CAST(t1_utc AS TIMESTAMPTZ)) - epoch(CAST(t0_utc AS TIMESTAMPTZ))) > 1209600.0
                            THEN CAST(t1_utc AS TIMESTAMPTZ) - INTERVAL '14 DAYS'
                            ELSE CAST(t0_utc AS TIMESTAMPTZ) - INTERVAL '24 HOURS'
                        END AS corr_start_utc,
                        (CAST(t1_utc AS TIMESTAMPTZ) + INTERVAL '24 HOURS') AS corr_end_utc,
                        ((epoch(CAST(t1_utc AS TIMESTAMPTZ)) - epoch(CAST(t0_utc AS TIMESTAMPTZ))) > 1209600.0)
                            AS correlation_window_capped,
                        ST_Transform(
                            ST_GeomFromWKB(CAST(geometry AS BLOB)),
                            'OGC:CRS84',
                            ?,
                            always_xy := true
                        ) AS geom_m,
                        UNNEST(h3_grid_disk(CAST(h3_r5 AS UBIGINT), 1)) AS disk_h3_r5
                    FROM read_parquet(?)
                )
            """
        else:
            disks_tbl = pa.table(
                {
                    "event_id": pa.array([p[0] for p in disk_pairs], type=pa.string()),
                    "disk_h3_r5": pa.array([p[1] for p in disk_pairs], type=pa.uint64()),
                }
            )
            con.register(disks_rel, disks_tbl)
            events_cte = f"""
                events AS (
                    SELECT DISTINCT
                        r.event_id,
                        r.event_elev_m,
                        CASE
                            WHEN (
                                epoch(CAST(r.t1_utc AS TIMESTAMPTZ)) - epoch(CAST(r.t0_utc AS TIMESTAMPTZ))
                            ) > 1209600.0
                            THEN CAST(r.t1_utc AS TIMESTAMPTZ) - INTERVAL '14 DAYS'
                            ELSE CAST(r.t0_utc AS TIMESTAMPTZ) - INTERVAL '24 HOURS'
                        END AS corr_start_utc,
                        (CAST(r.t1_utc AS TIMESTAMPTZ) + INTERVAL '24 HOURS') AS corr_end_utc,
                        ((
                            epoch(CAST(r.t1_utc AS TIMESTAMPTZ)) - epoch(CAST(r.t0_utc AS TIMESTAMPTZ))
                        ) > 1209600.0) AS correlation_window_capped,
                        ST_Transform(
                            ST_GeomFromWKB(CAST(r.geometry AS BLOB)),
                            'OGC:CRS84',
                            ?,
                            always_xy := true
                        ) AS geom_m,
                        d.disk_h3_r5
                    FROM read_parquet(?) r
                    JOIN {disks_rel} d ON d.event_id = r.event_id
                )
            """

        sql = f"""
            WITH {events_cte},
            ais_matched AS (
                SELECT
                    e.event_id,
                    a.mmsi,
                    a.ship_type_code,
                    a.sog_mps,
                    a.license_tier,
                    a.privacy_filtered_source,
                    a.gnss_anomaly_flag,
                    ST_Distance(
                        e.geom_m,
                        ST_Transform(
                            ST_GeomFromWKB(CAST(a.geometry AS BLOB)),
                            'OGC:CRS84',
                            ?,
                            always_xy := true
                        )
                    ) AS dist_m
                FROM events e
                JOIN {ais_view} a
                  ON a.h3_r5 = e.disk_h3_r5
                 AND a.ts_utc BETWEEN e.corr_start_utc AND e.corr_end_utc
                WHERE ST_DWithin(
                    e.geom_m,
                    ST_Transform(
                        ST_GeomFromWKB(CAST(a.geometry AS BLOB)),
                        'OGC:CRS84',
                        ?,
                        always_xy := true
                    ),
                    1000.0
                )
            ),
            adsb_matched AS (
                SELECT
                    e.event_id,
                    b.icao24,
                    b.category,
                    b.on_ground,
                    b.nic,
                    b.nac_p,
                    b.license_tier,
                    b.gnss_anomaly_flag,
                    ST_Distance(
                        e.geom_m,
                        ST_Transform(
                            ST_GeomFromWKB(CAST(b.geometry AS BLOB)),
                            'OGC:CRS84',
                            ?,
                            always_xy := true
                        )
                    ) AS dist_m
                FROM events e
                JOIN {adsb_view} b
                  ON b.h3_r5 = e.disk_h3_r5
                 AND b.ts_utc BETWEEN e.corr_start_utc AND e.corr_end_utc
                WHERE ST_DWithin(
                    e.geom_m,
                    ST_Transform(
                        ST_GeomFromWKB(CAST(b.geometry AS BLOB)),
                        'OGC:CRS84',
                        ?,
                        always_xy := true
                    ),
                    3000.0
                )
                  AND (
                    b.on_ground = TRUE
                    OR COALESCE(b.alt_geom_m - ?, b.alt_baro_m) - e.event_elev_m <= 1500.0
                  )
            ),
            ais_agg AS (
                SELECT
                    event_id,
                    COUNT(DISTINCT mmsi) AS unique_vessels,
                    MIN(dist_m) AS nearest_vessel_m,
                    BOOL_OR(ship_type_code IN (31, 32, 33, 34, 52, 53)) AS workboat_or_dredger_present,
                    COUNT(DISTINCT mmsi) FILTER (WHERE sog_mps < 0.5) AS loitering_vessels,
                    BOOL_OR(privacy_filtered_source) AS any_privacy_filtered_source,
                    BOOL_OR(gnss_anomaly_flag) AS ais_gnss_anomaly,
                    list(DISTINCT license_tier) FILTER (WHERE license_tier IS NOT NULL) AS ais_licenses
                FROM ais_matched
                GROUP BY event_id
            ),
            adsb_agg AS (
                SELECT
                    event_id,
                    COUNT(DISTINCT icao24) AS unique_low_alt_aircraft,
                    BOOL_OR(category = 'A7') AS helicopter_present,
                    BOOL_OR(on_ground) AS landed_aircraft_present,
                    COUNT(*) FILTER (WHERE nic <= 4 OR nac_p <= 4) AS low_nic_jamming_pings,
                    BOOL_OR(gnss_anomaly_flag) AS adsb_gnss_anomaly,
                    list(DISTINCT license_tier) FILTER (WHERE license_tier IS NOT NULL) AS adsb_licenses
                FROM adsb_matched
                GROUP BY event_id
            )
            SELECT
                e.event_id,
                e.correlation_window_capped,
                COALESCE(a.unique_vessels, 0) AS unique_vessels,
                a.nearest_vessel_m,
                COALESCE(a.workboat_or_dredger_present, FALSE) AS workboat_or_dredger_present,
                COALESCE(a.loitering_vessels, 0) AS loitering_vessels,
                COALESCE(b.unique_low_alt_aircraft, 0) AS unique_low_alt_aircraft,
                COALESCE(b.helicopter_present, FALSE) AS helicopter_present,
                COALESCE(b.landed_aircraft_present, FALSE) AS landed_aircraft_present,
                COALESCE(b.low_nic_jamming_pings, 0) AS low_nic_jamming_pings,
                COALESCE(a.any_privacy_filtered_source, FALSE) AS any_privacy_filtered_source,
                COALESCE(a.ais_gnss_anomaly, FALSE) OR COALESCE(b.adsb_gnss_anomaly, FALSE) AS any_gnss_anomaly,
                a.ais_licenses,
                b.adsb_licenses
            FROM (SELECT DISTINCT event_id, correlation_window_capped FROM events) e
            LEFT JOIN ais_agg a ON a.event_id = e.event_id
            LEFT JOIN adsb_agg b ON b.event_id = e.event_id
        """
        rows = con.execute(
            sql,
            [
                aoi.metric_crs,
                str(raw_path),
                aoi.metric_crs,
                aoi.metric_crs,
                aoi.metric_crs,
                aoi.metric_crs,
                float(aoi.geoid_undulation_m),
            ],
        ).fetchall()
    finally:
        con.execute(f"DROP VIEW IF EXISTS {ais_view}")
        con.execute(f"DROP VIEW IF EXISTS {adsb_view}")
        if not use_sql_h3:
            con.unregister(disks_rel)

    out: dict[str, dict[str, Any]] = {}
    for (
        eid,
        capped,
        unique_vessels,
        nearest_vessel_m,
        workboat,
        loitering,
        unique_aircraft,
        heli,
        landed,
        jamming_pings,
        priv_filtered,
        gnss_anom,
        ais_licenses,
        adsb_licenses,
    ) in rows:
        tiers = sorted(set(ais_licenses or []) | set(adsb_licenses or []))
        out[str(eid)] = {
            "unique_vessels": int(unique_vessels),
            "nearest_vessel_m": float(nearest_vessel_m) if nearest_vessel_m is not None else None,
            "workboat_or_dredger_present": bool(workboat),
            "loitering_vessels": int(loitering),
            "unique_low_alt_aircraft": int(unique_aircraft),
            "helicopter_present": bool(heli),
            "landed_aircraft_present": bool(landed),
            "low_nic_jamming_pings": int(jamming_pings),
            "any_privacy_filtered_source": bool(priv_filtered),
            "any_gnss_anomaly": bool(gnss_anom) or int(jamming_pings) > 0,
            "correlation_window_capped": bool(capped),
            "source_license_tiers": tiers,
        }
    return out


def interpolate_overpass_pattern3(
    con: duckdb.DuckDBPyConnection,
    aoi: AoiRecord,
    settings: Settings,
    *,
    t_sat_utc: str,
    event_lon: float,
    event_lat: float,
    license_profile: LicenseProfile | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Pattern 3: LEAD() linear interpolation over [t_sat - 15m, t_sat + 15m], refusing >600s gaps."""
    t_sat_dt = _parse_utc(t_sat_utc)
    t_sat_iso = _fmt_utc(t_sat_dt)
    start_iso = _fmt_utc(t_sat_dt - timedelta(minutes=15))
    end_iso = _fmt_utc(t_sat_dt + timedelta(minutes=15))

    r5, _ = compute_h3_cells_uint64(event_lon, event_lat)
    disk_cells = sorted(h3.str_to_int(c) for c in h3.grid_disk(h3.int_to_str(r5), 1))
    effective_profile = license_profile or settings.license_profile
    token = uuid.uuid4().hex[:8]
    ais_view = f"_ovp_ais_{token}"
    adsb_view = f"_ovp_adsb_{token}"

    register_tracks_view(
        con,
        settings,
        "ais",
        view_name=ais_view,
        start_utc=start_iso,
        end_utc=end_iso,
        h3_r5_cells=disk_cells,
        license_profile=effective_profile,
    )
    register_tracks_view(
        con,
        settings,
        "adsb",
        view_name=adsb_view,
        start_utc=start_iso,
        end_utc=end_iso,
        h3_r5_cells=disk_cells,
        license_profile=effective_profile,
    )

    try:
        ais_rows = con.execute(
            f"""
            WITH bracketing AS (
                SELECT
                    mmsi,
                    vessel_name,
                    ship_type_code,
                    license_tier,
                    ts_utc,
                    lon,
                    lat,
                    LEAD(ts_utc) OVER (PARTITION BY mmsi ORDER BY ts_utc) AS next_ts,
                    LEAD(lon)    OVER (PARTITION BY mmsi ORDER BY ts_utc) AS next_lon,
                    LEAD(lat)    OVER (PARTITION BY mmsi ORDER BY ts_utc) AS next_lat
                FROM {ais_view}
                WHERE ts_utc BETWEEN (CAST(? AS TIMESTAMPTZ) - INTERVAL '15 MINUTES')
                                 AND (CAST(? AS TIMESTAMPTZ) + INTERVAL '15 MINUTES')
            ),
            interpolated AS (
                SELECT
                    mmsi,
                    vessel_name,
                    ship_type_code,
                    license_tier,
                    CASE
                        WHEN next_ts IS NOT NULL AND next_ts >= CAST(? AS TIMESTAMPTZ)
                        THEN lon + COALESCE(
                            (next_lon - lon) * (
                                (epoch(CAST(? AS TIMESTAMPTZ)) - epoch(ts_utc))
                                / NULLIF(epoch(next_ts) - epoch(ts_utc), 0)
                            ),
                            0.0
                        )
                        ELSE lon
                    END AS interp_lon,
                    CASE
                        WHEN next_ts IS NOT NULL AND next_ts >= CAST(? AS TIMESTAMPTZ)
                        THEN lat + COALESCE(
                            (next_lat - lat) * (
                                (epoch(CAST(? AS TIMESTAMPTZ)) - epoch(ts_utc))
                                / NULLIF(epoch(next_ts) - epoch(ts_utc), 0)
                            ),
                            0.0
                        )
                        ELSE lat
                    END AS interp_lat,
                    CASE
                        WHEN next_ts IS NOT NULL AND next_ts >= CAST(? AS TIMESTAMPTZ)
                        THEN (epoch(next_ts) - epoch(ts_utc))
                        ELSE 0.0
                    END AS interp_gap_s
                FROM bracketing
                WHERE (
                    ts_utc <= CAST(? AS TIMESTAMPTZ)
                    AND next_ts >= CAST(? AS TIMESTAMPTZ)
                    AND (epoch(next_ts) - epoch(ts_utc)) <= 600.0
                ) OR ts_utc = CAST(? AS TIMESTAMPTZ)
                QUALIFY row_number() OVER (PARTITION BY mmsi ORDER BY ts_utc DESC) = 1
            ),
            measured AS (
                SELECT
                    *,
                    ST_Distance(
                        ST_Transform(ST_Point(interp_lon, interp_lat), 'OGC:CRS84', ?, always_xy := true),
                        ST_Transform(ST_Point(?, ?), 'OGC:CRS84', ?, always_xy := true)
                    ) AS distance_m
                FROM interpolated
            )
            SELECT mmsi, vessel_name, ship_type_code, license_tier, interp_lon, interp_lat, interp_gap_s, distance_m
            FROM measured
            WHERE distance_m <= 500.0
            ORDER BY distance_m ASC
            """,
            [
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                aoi.metric_crs,
                float(event_lon),
                float(event_lat),
                aoi.metric_crs,
            ],
        ).fetchall()

        adsb_rows = con.execute(
            f"""
            WITH bracketing AS (
                SELECT
                    icao24,
                    callsign,
                    category,
                    license_tier,
                    ts_utc,
                    lon,
                    lat,
                    LEAD(ts_utc) OVER (PARTITION BY icao24 ORDER BY ts_utc) AS next_ts,
                    LEAD(lon)    OVER (PARTITION BY icao24 ORDER BY ts_utc) AS next_lon,
                    LEAD(lat)    OVER (PARTITION BY icao24 ORDER BY ts_utc) AS next_lat
                FROM {adsb_view}
                WHERE ts_utc BETWEEN (CAST(? AS TIMESTAMPTZ) - INTERVAL '15 MINUTES')
                                 AND (CAST(? AS TIMESTAMPTZ) + INTERVAL '15 MINUTES')
            ),
            interpolated AS (
                SELECT
                    icao24,
                    callsign,
                    category,
                    license_tier,
                    CASE
                        WHEN next_ts IS NOT NULL AND next_ts >= CAST(? AS TIMESTAMPTZ)
                        THEN lon + COALESCE(
                            (next_lon - lon) * (
                                (epoch(CAST(? AS TIMESTAMPTZ)) - epoch(ts_utc))
                                / NULLIF(epoch(next_ts) - epoch(ts_utc), 0)
                            ),
                            0.0
                        )
                        ELSE lon
                    END AS interp_lon,
                    CASE
                        WHEN next_ts IS NOT NULL AND next_ts >= CAST(? AS TIMESTAMPTZ)
                        THEN lat + COALESCE(
                            (next_lat - lat) * (
                                (epoch(CAST(? AS TIMESTAMPTZ)) - epoch(ts_utc))
                                / NULLIF(epoch(next_ts) - epoch(ts_utc), 0)
                            ),
                            0.0
                        )
                        ELSE lat
                    END AS interp_lat,
                    CASE
                        WHEN next_ts IS NOT NULL AND next_ts >= CAST(? AS TIMESTAMPTZ)
                        THEN (epoch(next_ts) - epoch(ts_utc))
                        ELSE 0.0
                    END AS interp_gap_s
                FROM bracketing
                WHERE (
                    ts_utc <= CAST(? AS TIMESTAMPTZ)
                    AND next_ts >= CAST(? AS TIMESTAMPTZ)
                    AND (epoch(next_ts) - epoch(ts_utc)) <= 600.0
                ) OR ts_utc = CAST(? AS TIMESTAMPTZ)
                QUALIFY row_number() OVER (PARTITION BY icao24 ORDER BY ts_utc DESC) = 1
            ),
            measured AS (
                SELECT
                    *,
                    ST_Distance(
                        ST_Transform(ST_Point(interp_lon, interp_lat), 'OGC:CRS84', ?, always_xy := true),
                        ST_Transform(ST_Point(?, ?), 'OGC:CRS84', ?, always_xy := true)
                    ) AS distance_m
                FROM interpolated
            )
            SELECT icao24, callsign, category, license_tier, interp_lon, interp_lat, interp_gap_s, distance_m
            FROM measured
            WHERE distance_m <= 2000.0
            ORDER BY distance_m ASC
            """,
            [
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                t_sat_iso,
                aoi.metric_crs,
                float(event_lon),
                float(event_lat),
                aoi.metric_crs,
            ],
        ).fetchall()
    finally:
        con.execute(f"DROP VIEW IF EXISTS {ais_view}")
        con.execute(f"DROP VIEW IF EXISTS {adsb_view}")

    ais_matches = [
        {
            "mmsi": int(mmsi),
            "vessel_name": vessel_name,
            "ship_type_code": int(ship_type_code) if ship_type_code is not None else None,
            "overpass_utc": t_sat_iso,
            "interp_lon": float(ilon),
            "interp_lat": float(ilat),
            "interp_gap_s": float(gap_s),
            "distance_m": float(dist_m),
            "license_tier": str(ltier),
        }
        for mmsi, vessel_name, ship_type_code, ltier, ilon, ilat, gap_s, dist_m in ais_rows
    ]
    adsb_matches = [
        {
            "icao24": str(icao24),
            "callsign": callsign,
            "category": category,
            "overpass_utc": t_sat_iso,
            "interp_lon": float(ilon),
            "interp_lat": float(ilat),
            "interp_gap_s": float(gap_s),
            "distance_m": float(dist_m),
            "license_tier": str(ltier),
        }
        for icao24, callsign, category, ltier, ilon, ilat, gap_s, dist_m in adsb_rows
    ]
    return {"ais": ais_matches, "adsb": adsb_matches}


def _aoi_intersects_jamming_zone(bbox: tuple[float, float, float, float]) -> bool:
    min_lon, min_lat, max_lon, max_lat = bbox
    finnmark_barents = max_lat >= 69.0 and max_lon >= 22.0
    eastern_baltic = max_lat >= 54.0 and min_lat <= 61.0 and max_lon >= 19.0 and min_lon <= 30.0
    return finnmark_barents or eastern_baltic


def build_caveat_flags(
    *,
    aoi: AoiRecord,
    traffic_row: dict[str, Any],
    run_metrics: dict[str, Any],
    correlation_window_capped: bool,
    overlaps_norway_12nm_deep: bool = False,
) -> dict[str, bool]:
    """Assemble all 6 Spec §8.3 mandatory caveat & data-quality flags."""
    ais_privacy_gap = aoi.region_profile == "nordic" or bool(
        traffic_row.get("any_privacy_filtered_source")
    )

    gnss_jamming = (
        _aoi_intersects_jamming_zone(aoi.bbox)
        or int(traffic_row.get("low_nic_jamming_pings") or 0) > 0
        or bool(traffic_row.get("any_gnss_anomaly"))
    )

    regional_shift = run_metrics.get("regional_db_shift")
    wet_snow = bool(run_metrics.get("wet_snow_or_freeze_thaw_risk")) or (
        regional_shift is not None and abs(float(regional_shift)) >= 3.0
    )

    solar_zenith = run_metrics.get("solar_zenith_deg")
    cloud_pct = run_metrics.get("cloud_cover_pct")
    cloud_frac = run_metrics.get("cloud_frac")
    optical_gap = (
        bool(run_metrics.get("optical_polar_night_or_cloud_gap"))
        or (solar_zenith is not None and float(solar_zenith) > 80.0)
        or (cloud_pct is not None and float(cloud_pct) > 80.0)
        or (cloud_frac is not None and float(cloud_frac) > 0.80)
    )

    return {
        "ais_privacy_gap_possible": bool(ais_privacy_gap),
        "gnss_jamming_risk": bool(gnss_jamming),
        "wet_snow_or_freeze_thaw_risk": bool(wet_snow),
        "optical_polar_night_or_cloud_gap": bool(optical_gap),
        "correlation_window_capped": bool(correlation_window_capped),
        "bathymetry_security_resolution_cap": bool(overlaps_norway_12nm_deep),
    }
