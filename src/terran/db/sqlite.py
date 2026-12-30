"""SQLite WAL connection helper, verbatim Spec §7.2 DDL, and online .backup snapshots."""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

SCHEMA_SQL: str = """\
CREATE TABLE aois (
    aoi_id             TEXT PRIMARY KEY,              -- UUIDv7
    slug               TEXT NOT NULL UNIQUE,          -- e.g. 'narvik-fjord', 'stavanger-coast'
    name               TEXT NOT NULL,
    region_profile     TEXT NOT NULL CHECK (region_profile IN ('nordic', 'global')),
    bbox_json          TEXT NOT NULL,                 -- [min_lon, min_lat, max_lon, max_lat] CRS84
    geom_wkt           TEXT NOT NULL,                 -- Polygon in OGC:CRS84
    metric_crs         TEXT NOT NULL,                 -- 'EPSG:25833' or 'EPSG:326xx'/'327xx'
    grid_origin_x      REAL NOT NULL,                 -- Snapped to 10m multiple in metric_crs
    grid_origin_y      REAL NOT NULL,
    grid_res_m         REAL NOT NULL DEFAULT 10.0,
    geoid_undulation_m REAL NOT NULL,                 -- EGM2008 geoid height N at AOI centroid (from PROJ)
    h3_r5_cells_json   TEXT NOT NULL,                 -- JSON array of uint64 H3 res5 cover + 1-ring
    active             INTEGER NOT NULL DEFAULT 1,
    created_at         TEXT NOT NULL,                 -- ISO-8601 UTC
    updated_at         TEXT NOT NULL
);

CREATE TABLE collector_state (
    adapter_name       TEXT PRIMARY KEY,              -- 'kystverket_tcp', 'adsb_fi', etc.
    license_tier       TEXT NOT NULL CHECK (license_tier IN ('PERMISSIVE','SHARE_ALIKE_ODBL','NON_COMMERCIAL','SELF_OWNED_RF')),
    status             TEXT NOT NULL CHECK (status IN ('running','degraded','stopped','disabled_by_license')),
    last_heartbeat_at  TEXT NOT NULL,
    last_flush_at      TEXT,
    rows_buffered      INTEGER NOT NULL DEFAULT 0,
    rows_flushed_total INTEGER NOT NULL DEFAULT 0,
    last_error         TEXT
);

CREATE TABLE vessel_registry (
    mmsi               INTEGER PRIMARY KEY,           -- 9-digit MMSI
    imo                INTEGER,
    vessel_name        TEXT,
    ship_type_code     INTEGER,                       -- AIS type code (31-34/52-53=workboat/dredger/tug, 36-37=pleasure)
    ais_class          TEXT CHECK (ais_class IN ('A','B','SAT','UNKNOWN')),
    length_m           REAL,
    draught_m          REAL,
    source_adapter     TEXT NOT NULL,                 -- 'kystverket_msg5', 'barentswatch_static', 'digitraffic'
    updated_at         TEXT NOT NULL
);

CREATE TABLE aircraft_registry (
    icao24             TEXT PRIMARY KEY,              -- Lowercase 6-char hex
    registration       TEXT,
    aircraft_type      TEXT,                          -- ICAO type designator e.g. 'S92', 'AW139'
    category           TEXT,                          -- ADS-B emitter category e.g. 'A7' = rotorcraft
    is_military_hint   INTEGER NOT NULL DEFAULT 0,
    source_adapter     TEXT NOT NULL,                 -- 'adsb_lol', 'adsb_fi', 'opensky_csv'
    updated_at         TEXT NOT NULL
);

CREATE TABLE cube_slices (
    slice_id           TEXT PRIMARY KEY,
    aoi_id             TEXT NOT NULL REFERENCES aois(aoi_id),
    sensor_group       TEXT NOT NULL,                 -- 's2_l2a', 's1_rtc/planetary_computer/asc_rel139', 'alphaearth'
    time_index         INTEGER NOT NULL,              -- Zarr time axis coordinate index (time=1 per shard)
    acquisition_utc    TEXT NOT NULL,
    shard_relpath      TEXT NOT NULL,                 -- Relative path prefix under /data/cubes/<aoi_slug>.zarr/
    local_present      INTEGER NOT NULL DEFAULT 1,
    r2_synced          INTEGER NOT NULL DEFAULT 0,
    last_accessed_at   TEXT NOT NULL,
    UNIQUE (aoi_id, sensor_group, time_index)
);

CREATE TABLE ingestion_jobs (
    job_id             TEXT PRIMARY KEY,
    job_type           TEXT NOT NULL,                 -- 'stac_sync','cube_build','compact_tracks','geology_etl','cv_run','recorrelate','r2_sync','hydrate_shard'
    aoi_id             TEXT REFERENCES aois(aoi_id),
    params_json        TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed','retrying')),
    attempt            INTEGER NOT NULL DEFAULT 0,
    max_attempts       INTEGER NOT NULL DEFAULT 3,
    started_at         TEXT,
    finished_at        TEXT,
    artifact_uri       TEXT,
    error_text         TEXT
);

CREATE TABLE detector_runs (
    run_id                  TEXT PRIMARY KEY,
    aoi_id                  TEXT NOT NULL REFERENCES aois(aoi_id),
    detector_name           TEXT NOT NULL,            -- 's1_rtc_cusum', 's2_omni_cva', 'alphaearth_cosine', 'olmoearth_v13', etc.
    detector_tier           INTEGER NOT NULL CHECK (detector_tier IN (1, 2, 3)),
    model_version           TEXT NOT NULL,
    source_catalog          TEXT NOT NULL,            -- 'planetary_computer', 'earth_search', 'nasa_opera', 'cdse_openeo', 'alphaearth', 'multi'
    orbit_direction         TEXT NOT NULL CHECK (orbit_direction IN ('ASCENDING','DESCENDING','OPTICAL','FUSED')),
    relative_orbit          INTEGER,                  -- Mandatory for SAR ASCENDING/DESCENDING runs
    t0_utc                  TEXT NOT NULL,
    t1_utc                  TEXT NOT NULL,
    status                  TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed')),
    mask_cog_uri            TEXT,
    score_cog_uri           TEXT,
    sar_change_pair_cog_uri TEXT,                     -- Tier 1B 2-band/4-band T0/T1 dB COG for stock TiTiler Cyan-Red RGB
    raw_events_uri          TEXT,                     -- Immutable pre-correlation GeoParquet
    correlated_events_uri   TEXT,                     -- Atomic post-correlation GeoParquet
    metrics_json            TEXT,                     -- e.g. {"event_count": 14, "regional_db_shift": -0.4}
    created_at              TEXT NOT NULL,
    CHECK (orbit_direction NOT IN ('ASCENDING','DESCENDING') OR relative_orbit IS NOT NULL)
);

CREATE TABLE incidents (
    incident_id                TEXT PRIMARY KEY,      -- Deduplicates persistent changes & Asc/Desc/S1+S2 corroborations
    aoi_id                     TEXT NOT NULL REFERENCES aois(aoi_id),
    h3_r8                      INTEGER NOT NULL,      -- Valid H3 cell indices have MSB=0 (safe in SQLite signed int64)
    geom_wkb                   BLOB NOT NULL,         -- Representative union/latest polygon in OGC:CRS84
    first_seen_utc             TEXT NOT NULL,
    last_seen_utc              TEXT NOT NULL,
    status                     TEXT NOT NULL DEFAULT 'open'
                               CHECK (status IN ('open','confirmed_change','false_positive','seasonal_artifact','resolved')),
    corroborating_run_count    INTEGER NOT NULL DEFAULT 1,
    corroborating_sensors_json TEXT NOT NULL,         -- e.g. ["s1_pc_asc_rel139","s1_pc_desc_rel066","s2_l2a"]
    source_license_tiers_json  TEXT NOT NULL,         -- Sorted distinct license_tiers contributing to incident
    updated_at                 TEXT NOT NULL
);

CREATE TABLE review_events (
    event_id                  TEXT PRIMARY KEY,
    run_id                    TEXT NOT NULL REFERENCES detector_runs(run_id),
    incident_id               TEXT NOT NULL REFERENCES incidents(incident_id),
    aoi_id                    TEXT NOT NULL REFERENCES aois(aoi_id),
    detector_name             TEXT NOT NULL,
    t0_utc                    TEXT NOT NULL,
    t1_utc                    TEXT NOT NULL,
    centroid_lon              REAL NOT NULL,
    centroid_lat              REAL NOT NULL,
    event_elev_m              REAL NOT NULL,
    area_m2                   REAL NOT NULL,
    h3_r8                     INTEGER NOT NULL,       -- Valid H3 cell indices have MSB=0 (safe in SQLite signed int64)
    confidence                REAL NOT NULL,
    change_type_pred          TEXT NOT NULL
                              CHECK (change_type_pred IN (
                                  'construction','earthworks','clearing',
                                  'coastal_maritime','landslide_geohazard','other_change'
                              )),
    caveat_flags_json         TEXT NOT NULL,          -- {"ais_privacy_gap_possible":true,"correlation_window_capped":false,...}
    correlation_status        TEXT NOT NULL DEFAULT 'provisional'
                              CHECK (correlation_status IN ('provisional','final')),
    correlated_at             TEXT,
    correlation_summary_json  TEXT,                   -- Cached AIS/ADS-B/geology/fault snapshot for instant drawer load
    overpass_matches_json     TEXT,                   -- Cached Pattern 3 overpass matches populated on final correlation
    source_license_tiers_json TEXT NOT NULL,          -- Distinct license_tiers contributing to correlation/model outputs
    review_status             TEXT NOT NULL DEFAULT 'unreviewed'
                              CHECK (review_status IN ('unreviewed','confirmed_change','false_positive','seasonal_artifact','needs_followup')),
    true_label                TEXT CHECK (true_label IS NULL OR true_label IN (
                                  'construction','earthworks','clearing',
                                  'coastal_maritime','landslide_geohazard','other_change',
                                  'false_positive_cloud','false_positive_snow_thaw',
                                  'false_positive_tide_sea','false_positive_sar_speckle','benign_seasonal'
                              )),
    reviewer_notes            TEXT,
    reviewed_at               TEXT,
    exported_for_training     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE alerts (
    alert_id        TEXT PRIMARY KEY,
    alert_category  TEXT NOT NULL CHECK (alert_category IN ('change_detection','system_health')),
    severity        TEXT NOT NULL CHECK (severity IN ('info','warning','critical')),
    aoi_id          TEXT REFERENCES aois(aoi_id),           -- Nullable for host-wide system_health alerts
    incident_id     TEXT REFERENCES incidents(incident_id), -- Nullable
    event_id        TEXT REFERENCES review_events(event_id),-- Nullable
    summary         TEXT NOT NULL,
    details_json    TEXT,
    acknowledged    INTEGER NOT NULL DEFAULT 0,
    acknowledged_at TEXT,
    created_at      TEXT NOT NULL
);

CREATE INDEX idx_incidents_aoi_h3     ON incidents (aoi_id, h3_r8, last_seen_utc DESC);
CREATE INDEX idx_review_events_queue  ON review_events (aoi_id, review_status, confidence DESC);
CREATE INDEX idx_review_events_recorr ON review_events (correlation_status, t1_utc);
CREATE INDEX idx_detector_runs_aoi    ON detector_runs (aoi_id, source_catalog, orbit_direction, relative_orbit, created_at DESC);
CREATE INDEX idx_cube_slices_lru      ON cube_slices (local_present, r2_synced, last_accessed_at ASC);
CREATE INDEX idx_jobs_status          ON ingestion_jobs (status, job_type);
CREATE INDEX idx_alerts_unacked       ON alerts (acknowledged, severity, created_at DESC);
"""  # noqa: E501

_BACKUP_FILENAME_RE = re.compile(r"^terran-(\d{8})\.db$")


def open_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with mandatory WAL, sync, FK, and busy-timeout PRAGMAs."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(target)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA foreign_keys=ON;")
    con.execute("PRAGMA busy_timeout=5000;")
    return con


def init_sqlite_db(db_path: Path) -> Path:
    """Initialize the Spec §7.2 SQLite operational schema idempotently."""
    target = Path(db_path)
    idempotent_ddl = SCHEMA_SQL.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS ").replace(
        "CREATE INDEX ", "CREATE INDEX IF NOT EXISTS "
    )
    with closing(open_sqlite(target)) as con:
        con.executescript(idempotent_ddl)
    return target


def backup_sqlite_db(
    db_path: Path,
    backup_dir: Path,
    retain_days: int = 7,
    now_utc: datetime | None = None,
) -> Path:
    """Create a WAL-safe online SQLite .backup snapshot and prune snapshots older than retain_days."""
    if retain_days < 0:
        raise ValueError(f"retain_days must be >= 0, got {retain_days}")

    now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    out_dir = Path(backup_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"terran-{now.strftime('%Y%m%d')}.db"

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=out_dir)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with closing(open_sqlite(Path(db_path))) as src, closing(sqlite3.connect(tmp_path)) as dst:
            src.backup(dst)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    cutoff_date: date = now.date() - timedelta(days=retain_days)
    for candidate in out_dir.glob("terran-*.db"):
        match = _BACKUP_FILENAME_RE.match(candidate.name)
        if not match:
            continue
        try:
            snap_date = datetime.strptime(match.group(1), "%Y%m%d").date()
        except ValueError:
            continue
        if snap_date < cutoff_date:
            candidate.unlink(missing_ok=True)

    return target
