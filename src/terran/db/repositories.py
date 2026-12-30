"""Typed Pydantic models, SQLite CRUD repositories, incident rollups, and registry Parquet mirrors."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel
from pyproj import Transformer

from terran.config import ALL_TRUE_LABELS, POSITIVE_CHANGE_LABELS, LicenseTier
from terran.db.sqlite import open_sqlite
from terran.geo_utils import (
    bbox_to_h3_r5_cover,
    bbox_to_wkt,
    compute_geoid_undulation_m,
    new_uuid7,
    select_metric_crs,
    snap_grid_origin,
)

VESSEL_REGISTRY_SCHEMA = pa.schema(
    [
        pa.field("mmsi", pa.int64(), nullable=False),
        pa.field("imo", pa.int64(), nullable=True),
        pa.field("vessel_name", pa.string(), nullable=True),
        pa.field("ship_type_code", pa.int16(), nullable=True),
        pa.field("ais_class", pa.string(), nullable=True),
        pa.field("length_m", pa.float32(), nullable=True),
        pa.field("draught_m", pa.float32(), nullable=True),
        pa.field("source_adapter", pa.string(), nullable=False),
        pa.field("updated_at", pa.string(), nullable=False),
    ]
)

AIRCRAFT_REGISTRY_SCHEMA = pa.schema(
    [
        pa.field("icao24", pa.string(), nullable=False),
        pa.field("registration", pa.string(), nullable=True),
        pa.field("aircraft_type", pa.string(), nullable=True),
        pa.field("category", pa.string(), nullable=True),
        pa.field("is_military_hint", pa.bool_(), nullable=False),
        pa.field("source_adapter", pa.string(), nullable=False),
        pa.field("updated_at", pa.string(), nullable=False),
    ]
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_parquet_atomic(table: pa.Table, path: Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path, compression="zstd", compression_level=3)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


class AoiRecord(BaseModel):
    """Operational AOI row from the `aois` table."""

    aoi_id: str
    slug: str
    name: str
    region_profile: Literal["nordic", "global"]
    bbox_json: str
    geom_wkt: str
    metric_crs: str
    grid_origin_x: float
    grid_origin_y: float
    grid_res_m: float = 10.0
    geoid_undulation_m: float
    h3_r5_cells_json: str
    active: int = 1
    created_at: str
    updated_at: str

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        vals = json.loads(self.bbox_json)
        return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))

    @property
    def h3_r5_cells(self) -> list[int]:
        return [int(c) for c in json.loads(self.h3_r5_cells_json)]


class CollectorStateRecord(BaseModel):
    """Live collector adapter heartbeat & flush status row."""

    adapter_name: str
    license_tier: LicenseTier
    status: Literal["running", "degraded", "stopped", "disabled_by_license"]
    last_heartbeat_at: str
    last_flush_at: str | None = None
    rows_buffered: int = 0
    rows_flushed_total: int = 0
    last_error: str | None = None


class VesselRecord(BaseModel):
    """Static/voyage vessel metadata row in `vessel_registry`."""

    mmsi: int
    imo: int | None = None
    vessel_name: str | None = None
    ship_type_code: int | None = None
    ais_class: Literal["A", "B", "SAT", "UNKNOWN"] | None = None
    length_m: float | None = None
    draught_m: float | None = None
    source_adapter: str
    updated_at: str


class AircraftRecord(BaseModel):
    """Static aircraft metadata row in `aircraft_registry`."""

    icao24: str
    registration: str | None = None
    aircraft_type: str | None = None
    category: str | None = None
    is_military_hint: int = 0
    source_adapter: str
    updated_at: str


class CubeSliceRecord(BaseModel):
    """Tracked Zarr v3 time=1 shard slice row in `cube_slices`."""

    slice_id: str
    aoi_id: str
    sensor_group: str
    time_index: int
    acquisition_utc: str
    shard_relpath: str
    local_present: int = 1
    r2_synced: int = 0
    last_accessed_at: str


class IngestionJobRecord(BaseModel):
    """Background ingestion/correlation/hydration job row in `ingestion_jobs`."""

    job_id: str
    job_type: str
    aoi_id: str | None = None
    params_json: str
    status: Literal["queued", "running", "succeeded", "failed", "retrying"] = "queued"
    attempt: int = 0
    max_attempts: int = 3
    started_at: str | None = None
    finished_at: str | None = None
    artifact_uri: str | None = None
    error_text: str | None = None


class DetectorRunRecord(BaseModel):
    """Detector execution provenance row in `detector_runs`."""

    run_id: str
    aoi_id: str
    detector_name: str
    detector_tier: int
    model_version: str
    source_catalog: str
    orbit_direction: Literal["ASCENDING", "DESCENDING", "OPTICAL", "FUSED"]
    relative_orbit: int | None = None
    t0_utc: str
    t1_utc: str
    status: Literal["queued", "running", "succeeded", "failed"] = "queued"
    mask_cog_uri: str | None = None
    score_cog_uri: str | None = None
    sar_change_pair_cog_uri: str | None = None
    raw_events_uri: str | None = None
    correlated_events_uri: str | None = None
    metrics_json: str | None = None
    created_at: str


class IncidentRecord(BaseModel):
    """Spatiotemporally deduplicated incident row in `incidents`."""

    incident_id: str
    aoi_id: str
    h3_r8: int
    geom_wkb: bytes
    first_seen_utc: str
    last_seen_utc: str
    status: Literal["open", "confirmed_change", "false_positive", "seasonal_artifact", "resolved"] = "open"
    corroborating_run_count: int = 1
    corroborating_sensors_json: str
    source_license_tiers_json: str
    updated_at: str


class ReviewEventRecord(BaseModel):
    """Correlated change event & HITL review verdict row in `review_events`."""

    event_id: str
    run_id: str
    incident_id: str
    aoi_id: str
    detector_name: str
    t0_utc: str
    t1_utc: str
    centroid_lon: float
    centroid_lat: float
    event_elev_m: float
    area_m2: float
    h3_r8: int
    confidence: float
    change_type_pred: str
    caveat_flags_json: str
    correlation_status: Literal["provisional", "final"] = "provisional"
    correlated_at: str | None = None
    correlation_summary_json: str | None = None
    overpass_matches_json: str | None = None
    source_license_tiers_json: str
    review_status: Literal[
        "unreviewed", "confirmed_change", "false_positive", "seasonal_artifact", "needs_followup"
    ] = "unreviewed"
    true_label: str | None = None
    reviewer_notes: str | None = None
    reviewed_at: str | None = None
    exported_for_training: int = 0


class AlertRecord(BaseModel):
    """Operational change-detection or host-wide system-health alert row in `alerts`."""

    alert_id: str
    alert_category: Literal["change_detection", "system_health"]
    severity: Literal["info", "warning", "critical"]
    aoi_id: str | None = None
    incident_id: str | None = None
    event_id: str | None = None
    summary: str
    details_json: str | None = None
    acknowledged: int = 0
    acknowledged_at: str | None = None
    created_at: str


class TerranRepository:
    """Typed SQLite repository covering all 10 Spec §7.2 operational tables."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    # ------------------------------------------------------------------ AOIs

    def create_aoi(
        self,
        slug: str,
        name: str,
        bbox: tuple[float, float, float, float],
        region_profile: Literal["nordic", "global"] = "nordic",
        grid_res_m: float = 10.0,
    ) -> AoiRecord:
        metric_crs = select_metric_crs(bbox, region_profile)
        transformer = Transformer.from_crs("OGC:CRS84", metric_crs, always_xy=True)
        min_x, min_y = transformer.transform(bbox[0], bbox[1])
        origin_x, origin_y = snap_grid_origin(float(min_x), float(min_y), grid_res_m)

        centroid_lon = (bbox[0] + bbox[2]) / 2.0
        centroid_lat = (bbox[1] + bbox[3]) / 2.0
        undulation = compute_geoid_undulation_m(centroid_lon, centroid_lat)
        now = _utc_now_iso()

        rec = AoiRecord(
            aoi_id=new_uuid7(),
            slug=slug,
            name=name,
            region_profile=region_profile,
            bbox_json=json.dumps([float(v) for v in bbox]),
            geom_wkt=bbox_to_wkt(bbox),
            metric_crs=metric_crs,
            grid_origin_x=origin_x,
            grid_origin_y=origin_y,
            grid_res_m=float(grid_res_m),
            geoid_undulation_m=undulation,
            h3_r5_cells_json=json.dumps(bbox_to_h3_r5_cover(bbox, k_ring=1)),
            active=1,
            created_at=now,
            updated_at=now,
        )
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO aois (
                    aoi_id, slug, name, region_profile, bbox_json, geom_wkt,
                    metric_crs, grid_origin_x, grid_origin_y, grid_res_m,
                    geoid_undulation_m, h3_r5_cells_json, active, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.aoi_id,
                    rec.slug,
                    rec.name,
                    rec.region_profile,
                    rec.bbox_json,
                    rec.geom_wkt,
                    rec.metric_crs,
                    rec.grid_origin_x,
                    rec.grid_origin_y,
                    rec.grid_res_m,
                    rec.geoid_undulation_m,
                    rec.h3_r5_cells_json,
                    rec.active,
                    rec.created_at,
                    rec.updated_at,
                ),
            )
        return rec

    def get_aoi(self, aoi_id: str) -> AoiRecord | None:
        with closing(open_sqlite(self.db_path)) as con:
            row = con.execute("SELECT * FROM aois WHERE aoi_id = ?", (aoi_id,)).fetchone()
            return AoiRecord.model_validate(dict(row)) if row is not None else None

    def get_aoi_by_slug(self, slug: str) -> AoiRecord | None:
        with closing(open_sqlite(self.db_path)) as con:
            row = con.execute("SELECT * FROM aois WHERE slug = ?", (slug,)).fetchone()
            return AoiRecord.model_validate(dict(row)) if row is not None else None

    def list_aois(self, active_only: bool = False) -> list[AoiRecord]:
        sql = "SELECT * FROM aois"
        if active_only:
            sql += " WHERE active = 1"
        sql += " ORDER BY created_at ASC, slug ASC"
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(sql).fetchall()
            return [AoiRecord.model_validate(dict(r)) for r in rows]

    def update_aoi(
        self,
        aoi_id: str,
        *,
        name: str | None = None,
        active: bool | None = None,
    ) -> AoiRecord | None:
        updates: list[str] = []
        params: list[Any] = []
        if name is not None:
            updates.append("name = ?")
            params.append(name)
        if active is not None:
            updates.append("active = ?")
            params.append(1 if active else 0)
        if not updates:
            return self.get_aoi(aoi_id)

        updates.append("updated_at = ?")
        params.append(_utc_now_iso())
        params.append(aoi_id)
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(f"UPDATE aois SET {', '.join(updates)} WHERE aoi_id = ?", params)
            row = con.execute("SELECT * FROM aois WHERE aoi_id = ?", (aoi_id,)).fetchone()
            return AoiRecord.model_validate(dict(row)) if row is not None else None

    # ---------------------------------------- Collector state & registries

    def upsert_collector_state(self, rec: CollectorStateRecord) -> None:
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO collector_state (
                    adapter_name, license_tier, status, last_heartbeat_at,
                    last_flush_at, rows_buffered, rows_flushed_total, last_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(adapter_name) DO UPDATE SET
                    license_tier = excluded.license_tier,
                    status = excluded.status,
                    last_heartbeat_at = excluded.last_heartbeat_at,
                    last_flush_at = COALESCE(excluded.last_flush_at, collector_state.last_flush_at),
                    rows_buffered = excluded.rows_buffered,
                    rows_flushed_total = excluded.rows_flushed_total,
                    last_error = excluded.last_error
                """,
                (
                    rec.adapter_name,
                    str(rec.license_tier),
                    rec.status,
                    rec.last_heartbeat_at,
                    rec.last_flush_at,
                    rec.rows_buffered,
                    rec.rows_flushed_total,
                    rec.last_error,
                ),
            )

    def list_collector_states(self) -> list[CollectorStateRecord]:
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute("SELECT * FROM collector_state ORDER BY adapter_name ASC").fetchall()
            return [CollectorStateRecord.model_validate(dict(r)) for r in rows]

    def upsert_vessel(self, rec: VesselRecord) -> None:
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO vessel_registry (
                    mmsi, imo, vessel_name, ship_type_code, ais_class,
                    length_m, draught_m, source_adapter, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mmsi) DO UPDATE SET
                    imo = COALESCE(excluded.imo, vessel_registry.imo),
                    vessel_name = COALESCE(excluded.vessel_name, vessel_registry.vessel_name),
                    ship_type_code = COALESCE(excluded.ship_type_code, vessel_registry.ship_type_code),
                    ais_class = COALESCE(excluded.ais_class, vessel_registry.ais_class),
                    length_m = COALESCE(excluded.length_m, vessel_registry.length_m),
                    draught_m = COALESCE(excluded.draught_m, vessel_registry.draught_m),
                    source_adapter = excluded.source_adapter,
                    updated_at = excluded.updated_at
                """,
                (
                    rec.mmsi,
                    rec.imo,
                    rec.vessel_name,
                    rec.ship_type_code,
                    rec.ais_class,
                    rec.length_m,
                    rec.draught_m,
                    rec.source_adapter,
                    rec.updated_at,
                ),
            )

    def upsert_aircraft(self, rec: AircraftRecord) -> None:
        icao24 = rec.icao24.strip().lower()
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO aircraft_registry (
                    icao24, registration, aircraft_type, category,
                    is_military_hint, source_adapter, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(icao24) DO UPDATE SET
                    registration = COALESCE(excluded.registration, aircraft_registry.registration),
                    aircraft_type = COALESCE(excluded.aircraft_type, aircraft_registry.aircraft_type),
                    category = COALESCE(excluded.category, aircraft_registry.category),
                    is_military_hint = MAX(aircraft_registry.is_military_hint, excluded.is_military_hint),
                    source_adapter = excluded.source_adapter,
                    updated_at = excluded.updated_at
                """,
                (
                    icao24,
                    rec.registration,
                    rec.aircraft_type,
                    rec.category,
                    int(bool(rec.is_military_hint)),
                    rec.source_adapter,
                    rec.updated_at,
                ),
            )

    def export_registry_mirrors(self, metadata_dir: Path) -> tuple[Path, Path]:
        """Atomically export SQLite vessel & aircraft registries to typed Parquet mirrors."""
        out_dir = Path(metadata_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with closing(open_sqlite(self.db_path)) as con:
            vessel_rows = con.execute("SELECT * FROM vessel_registry ORDER BY mmsi ASC").fetchall()
            aircraft_rows = con.execute("SELECT * FROM aircraft_registry ORDER BY icao24 ASC").fetchall()

        vessel_table = pa.table(
            {
                "mmsi": pa.array([r["mmsi"] for r in vessel_rows], type=pa.int64()),
                "imo": pa.array([r["imo"] for r in vessel_rows], type=pa.int64()),
                "vessel_name": pa.array([r["vessel_name"] for r in vessel_rows], type=pa.string()),
                "ship_type_code": pa.array([r["ship_type_code"] for r in vessel_rows], type=pa.int16()),
                "ais_class": pa.array([r["ais_class"] for r in vessel_rows], type=pa.string()),
                "length_m": pa.array([r["length_m"] for r in vessel_rows], type=pa.float32()),
                "draught_m": pa.array([r["draught_m"] for r in vessel_rows], type=pa.float32()),
                "source_adapter": pa.array([r["source_adapter"] for r in vessel_rows], type=pa.string()),
                "updated_at": pa.array([r["updated_at"] for r in vessel_rows], type=pa.string()),
            },
            schema=VESSEL_REGISTRY_SCHEMA,
        )

        aircraft_table = pa.table(
            {
                "icao24": pa.array([r["icao24"] for r in aircraft_rows], type=pa.string()),
                "registration": pa.array([r["registration"] for r in aircraft_rows], type=pa.string()),
                "aircraft_type": pa.array([r["aircraft_type"] for r in aircraft_rows], type=pa.string()),
                "category": pa.array([r["category"] for r in aircraft_rows], type=pa.string()),
                "is_military_hint": pa.array(
                    [bool(r["is_military_hint"]) for r in aircraft_rows], type=pa.bool_()
                ),
                "source_adapter": pa.array([r["source_adapter"] for r in aircraft_rows], type=pa.string()),
                "updated_at": pa.array([r["updated_at"] for r in aircraft_rows], type=pa.string()),
            },
            schema=AIRCRAFT_REGISTRY_SCHEMA,
        )

        vessel_path = _write_parquet_atomic(vessel_table, out_dir / "vessel_registry.parquet")
        aircraft_path = _write_parquet_atomic(aircraft_table, out_dir / "aircraft_registry.parquet")
        return (vessel_path, aircraft_path)

    # -------------------------------------------------------- Cube slices

    def upsert_cube_slice(self, rec: CubeSliceRecord) -> None:
        with closing(open_sqlite(self.db_path)) as con, con:
            existing = con.execute(
                "SELECT slice_id FROM cube_slices WHERE slice_id = ?", (rec.slice_id,)
            ).fetchone()
            if existing is not None:
                con.execute(
                    """
                    UPDATE cube_slices SET
                        aoi_id = ?, sensor_group = ?, time_index = ?,
                        acquisition_utc = ?, shard_relpath = ?,
                        local_present = ?, r2_synced = ?, last_accessed_at = ?
                    WHERE slice_id = ?
                    """,
                    (
                        rec.aoi_id,
                        rec.sensor_group,
                        rec.time_index,
                        rec.acquisition_utc,
                        rec.shard_relpath,
                        rec.local_present,
                        rec.r2_synced,
                        rec.last_accessed_at,
                        rec.slice_id,
                    ),
                )
            else:
                con.execute(
                    """
                    INSERT INTO cube_slices (
                        slice_id, aoi_id, sensor_group, time_index,
                        acquisition_utc, shard_relpath, local_present, r2_synced, last_accessed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(aoi_id, sensor_group, time_index) DO UPDATE SET
                        acquisition_utc = excluded.acquisition_utc,
                        shard_relpath = excluded.shard_relpath,
                        local_present = excluded.local_present,
                        r2_synced = excluded.r2_synced,
                        last_accessed_at = excluded.last_accessed_at
                    """,
                    (
                        rec.slice_id,
                        rec.aoi_id,
                        rec.sensor_group,
                        rec.time_index,
                        rec.acquisition_utc,
                        rec.shard_relpath,
                        rec.local_present,
                        rec.r2_synced,
                        rec.last_accessed_at,
                    ),
                )

    def list_cube_slices(
        self,
        aoi_id: str | None = None,
        sensor_group: str | None = None,
    ) -> list[CubeSliceRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if aoi_id is not None:
            clauses.append("aoi_id = ?")
            params.append(aoi_id)
        if sensor_group is not None:
            clauses.append("sensor_group = ?")
            params.append(sensor_group)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM cube_slices{where} ORDER BY aoi_id ASC, sensor_group ASC, time_index ASC"
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(sql, params).fetchall()
            return [CubeSliceRecord.model_validate(dict(r)) for r in rows]

    def get_evictable_slices(self, older_than_utc: str, limit: int = 50) -> list[CubeSliceRecord]:
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(
                """
                SELECT * FROM cube_slices
                WHERE local_present = 1 AND r2_synced = 1 AND last_accessed_at < ?
                ORDER BY last_accessed_at ASC
                LIMIT ?
                """,
                (older_than_utc, limit),
            ).fetchall()
            return [CubeSliceRecord.model_validate(dict(r)) for r in rows]

    def mark_slice_evicted(self, slice_id: str) -> None:
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute("UPDATE cube_slices SET local_present = 0 WHERE slice_id = ?", (slice_id,))

    def mark_slice_hydrated(self, slice_id: str, accessed_at: str) -> None:
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                "UPDATE cube_slices SET local_present = 1, last_accessed_at = ? WHERE slice_id = ?",
                (accessed_at, slice_id),
            )

    def mark_slice_r2_synced(self, slice_id: str) -> None:
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute("UPDATE cube_slices SET r2_synced = 1 WHERE slice_id = ?", (slice_id,))

    # ----------------------------------------------------- Ingestion jobs

    def create_job(
        self,
        job_type: str,
        params: dict[str, Any],
        aoi_id: str | None = None,
        max_attempts: int = 3,
    ) -> IngestionJobRecord:
        rec = IngestionJobRecord(
            job_id=new_uuid7(),
            job_type=job_type,
            aoi_id=aoi_id,
            params_json=json.dumps(params, sort_keys=True),
            status="queued",
            attempt=0,
            max_attempts=max_attempts,
        )
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO ingestion_jobs (
                    job_id, job_type, aoi_id, params_json, status,
                    attempt, max_attempts, started_at, finished_at, artifact_uri, error_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.job_id,
                    rec.job_type,
                    rec.aoi_id,
                    rec.params_json,
                    rec.status,
                    rec.attempt,
                    rec.max_attempts,
                    rec.started_at,
                    rec.finished_at,
                    rec.artifact_uri,
                    rec.error_text,
                ),
            )
        return rec

    def update_job_status(
        self,
        job_id: str,
        status: str,
        *,
        attempt: int | None = None,
        artifact_uri: str | None = None,
        error_text: str | None = None,
    ) -> None:
        now = _utc_now_iso()
        updates = ["status = ?"]
        params: list[Any] = [status]
        if status == "running":
            updates.append("started_at = COALESCE(started_at, ?)")
            params.append(now)
        elif status in ("succeeded", "failed"):
            updates.append("finished_at = ?")
            params.append(now)
        if attempt is not None:
            updates.append("attempt = ?")
            params.append(attempt)
        if artifact_uri is not None:
            updates.append("artifact_uri = ?")
            params.append(artifact_uri)
        if error_text is not None:
            updates.append("error_text = ?")
            params.append(error_text)
        params.append(job_id)
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(f"UPDATE ingestion_jobs SET {', '.join(updates)} WHERE job_id = ?", params)

    def list_jobs(self, status: str | None = None) -> list[IngestionJobRecord]:
        sql = "SELECT * FROM ingestion_jobs"
        params: list[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY job_id DESC"
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(sql, params).fetchall()
            return [IngestionJobRecord.model_validate(dict(r)) for r in rows]

    # ------------------------------------------------------ Detector runs

    def create_detector_run(self, rec: DetectorRunRecord) -> None:
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO detector_runs (
                    run_id, aoi_id, detector_name, detector_tier, model_version,
                    source_catalog, orbit_direction, relative_orbit, t0_utc, t1_utc,
                    status, mask_cog_uri, score_cog_uri, sar_change_pair_cog_uri,
                    raw_events_uri, correlated_events_uri, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.run_id,
                    rec.aoi_id,
                    rec.detector_name,
                    rec.detector_tier,
                    rec.model_version,
                    rec.source_catalog,
                    rec.orbit_direction,
                    rec.relative_orbit,
                    rec.t0_utc,
                    rec.t1_utc,
                    rec.status,
                    rec.mask_cog_uri,
                    rec.score_cog_uri,
                    rec.sar_change_pair_cog_uri,
                    rec.raw_events_uri,
                    rec.correlated_events_uri,
                    rec.metrics_json,
                    rec.created_at,
                ),
            )

    def update_detector_run(
        self,
        run_id: str,
        status: str,
        *,
        mask_cog_uri: str | None = None,
        score_cog_uri: str | None = None,
        sar_change_pair_cog_uri: str | None = None,
        raw_events_uri: str | None = None,
        correlated_events_uri: str | None = None,
        metrics_json: str | None = None,
    ) -> None:
        updates = ["status = ?"]
        params: list[Any] = [status]
        optional_fields = (
            ("mask_cog_uri", mask_cog_uri),
            ("score_cog_uri", score_cog_uri),
            ("sar_change_pair_cog_uri", sar_change_pair_cog_uri),
            ("raw_events_uri", raw_events_uri),
            ("correlated_events_uri", correlated_events_uri),
            ("metrics_json", metrics_json),
        )
        for col, val in optional_fields:
            if val is not None:
                updates.append(f"{col} = ?")
                params.append(val)
        params.append(run_id)
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(f"UPDATE detector_runs SET {', '.join(updates)} WHERE run_id = ?", params)

    def get_detector_run(self, run_id: str) -> DetectorRunRecord | None:
        with closing(open_sqlite(self.db_path)) as con:
            row = con.execute("SELECT * FROM detector_runs WHERE run_id = ?", (run_id,)).fetchone()
            return DetectorRunRecord.model_validate(dict(row)) if row is not None else None

    def list_detector_runs(self, aoi_id: str | None = None) -> list[DetectorRunRecord]:
        sql = "SELECT * FROM detector_runs"
        params: list[Any] = []
        if aoi_id is not None:
            sql += " WHERE aoi_id = ?"
            params.append(aoi_id)
        sql += " ORDER BY created_at DESC"
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(sql, params).fetchall()
            return [DetectorRunRecord.model_validate(dict(r)) for r in rows]

    # ---------------------------------------------------------- Incidents

    def create_incident(self, rec: IncidentRecord) -> None:
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO incidents (
                    incident_id, aoi_id, h3_r8, geom_wkb, first_seen_utc, last_seen_utc,
                    status, corroborating_run_count, corroborating_sensors_json,
                    source_license_tiers_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.incident_id,
                    rec.aoi_id,
                    rec.h3_r8,
                    rec.geom_wkb,
                    rec.first_seen_utc,
                    rec.last_seen_utc,
                    rec.status,
                    rec.corroborating_run_count,
                    rec.corroborating_sensors_json,
                    rec.source_license_tiers_json,
                    rec.updated_at,
                ),
            )

    def update_incident(
        self,
        incident_id: str,
        *,
        last_seen_utc: str | None = None,
        status: str | None = None,
        corroborating_run_count: int | None = None,
        corroborating_sensors_json: str | None = None,
        source_license_tiers_json: str | None = None,
        geom_wkb: bytes | None = None,
    ) -> None:
        updates: list[str] = []
        params: list[Any] = []
        optional_fields = (
            ("last_seen_utc", last_seen_utc),
            ("status", status),
            ("corroborating_run_count", corroborating_run_count),
            ("corroborating_sensors_json", corroborating_sensors_json),
            ("source_license_tiers_json", source_license_tiers_json),
            ("geom_wkb", geom_wkb),
        )
        for col, val in optional_fields:
            if val is not None:
                updates.append(f"{col} = ?")
                params.append(val)
        if not updates:
            return
        updates.append("updated_at = ?")
        params.append(_utc_now_iso())
        params.append(incident_id)
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(f"UPDATE incidents SET {', '.join(updates)} WHERE incident_id = ?", params)

    def find_open_incidents_in_cells(
        self,
        aoi_id: str,
        h3_r8_cells: list[int],
        since_utc: str,
    ) -> list[IncidentRecord]:
        if not h3_r8_cells:
            return []
        placeholders = ",".join("?" for _ in h3_r8_cells)
        sql = (
            f"SELECT * FROM incidents "
            f"WHERE aoi_id = ? AND status = 'open' AND h3_r8 IN ({placeholders}) AND last_seen_utc >= ? "
            f"ORDER BY last_seen_utc DESC"
        )
        params: list[Any] = [aoi_id, *h3_r8_cells, since_utc]
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(sql, params).fetchall()
            return [IncidentRecord.model_validate(dict(r)) for r in rows]

    def list_incidents(
        self,
        aoi_id: str | None = None,
        status: str | None = None,
    ) -> list[IncidentRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if aoi_id is not None:
            clauses.append("aoi_id = ?")
            params.append(aoi_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM incidents{where} ORDER BY last_seen_utc DESC"
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(sql, params).fetchall()
            return [IncidentRecord.model_validate(dict(r)) for r in rows]

    # ------------------------------------------------------ Review events

    def upsert_review_event(self, rec: ReviewEventRecord) -> None:
        if rec.change_type_pred not in POSITIVE_CHANGE_LABELS:
            raise ValueError(f"Invalid change_type_pred: {rec.change_type_pred!r}")
        if rec.true_label is not None and rec.true_label not in ALL_TRUE_LABELS:
            raise ValueError(f"Invalid true_label: {rec.true_label!r}")

        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO review_events (
                    event_id, run_id, incident_id, aoi_id, detector_name,
                    t0_utc, t1_utc, centroid_lon, centroid_lat, event_elev_m,
                    area_m2, h3_r8, confidence, change_type_pred, caveat_flags_json,
                    correlation_status, correlated_at, correlation_summary_json,
                    overpass_matches_json, source_license_tiers_json, review_status,
                    true_label, reviewer_notes, reviewed_at, exported_for_training
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    incident_id = excluded.incident_id,
                    aoi_id = excluded.aoi_id,
                    detector_name = excluded.detector_name,
                    t0_utc = excluded.t0_utc,
                    t1_utc = excluded.t1_utc,
                    centroid_lon = excluded.centroid_lon,
                    centroid_lat = excluded.centroid_lat,
                    event_elev_m = excluded.event_elev_m,
                    area_m2 = excluded.area_m2,
                    h3_r8 = excluded.h3_r8,
                    confidence = excluded.confidence,
                    change_type_pred = excluded.change_type_pred,
                    caveat_flags_json = excluded.caveat_flags_json,
                    correlation_status = excluded.correlation_status,
                    correlated_at = excluded.correlated_at,
                    correlation_summary_json = excluded.correlation_summary_json,
                    overpass_matches_json = excluded.overpass_matches_json,
                    source_license_tiers_json = excluded.source_license_tiers_json,
                    review_status = excluded.review_status,
                    true_label = excluded.true_label,
                    reviewer_notes = excluded.reviewer_notes,
                    reviewed_at = excluded.reviewed_at,
                    exported_for_training = excluded.exported_for_training
                """,
                (
                    rec.event_id,
                    rec.run_id,
                    rec.incident_id,
                    rec.aoi_id,
                    rec.detector_name,
                    rec.t0_utc,
                    rec.t1_utc,
                    rec.centroid_lon,
                    rec.centroid_lat,
                    rec.event_elev_m,
                    rec.area_m2,
                    rec.h3_r8,
                    rec.confidence,
                    rec.change_type_pred,
                    rec.caveat_flags_json,
                    rec.correlation_status,
                    rec.correlated_at,
                    rec.correlation_summary_json,
                    rec.overpass_matches_json,
                    rec.source_license_tiers_json,
                    rec.review_status,
                    rec.true_label,
                    rec.reviewer_notes,
                    rec.reviewed_at,
                    rec.exported_for_training,
                ),
            )

    def get_review_event(self, event_id: str) -> ReviewEventRecord | None:
        with closing(open_sqlite(self.db_path)) as con:
            row = con.execute("SELECT * FROM review_events WHERE event_id = ?", (event_id,)).fetchone()
            return ReviewEventRecord.model_validate(dict(row)) if row is not None else None

    def list_review_events(
        self,
        *,
        aoi_id: str | None = None,
        review_status: str | None = None,
        correlation_status: str | None = None,
        detector_name: str | None = None,
        min_confidence: float | None = None,
        t0_utc: str | None = None,
        t1_utc: str | None = None,
    ) -> list[ReviewEventRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if aoi_id is not None:
            clauses.append("aoi_id = ?")
            params.append(aoi_id)
        if review_status is not None:
            clauses.append("review_status = ?")
            params.append(review_status)
        if correlation_status is not None:
            clauses.append("correlation_status = ?")
            params.append(correlation_status)
        if detector_name is not None:
            clauses.append("detector_name = ?")
            params.append(detector_name)
        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(min_confidence)
        if t0_utc is not None:
            clauses.append("t0_utc >= ?")
            params.append(t0_utc)
        if t1_utc is not None:
            clauses.append("t1_utc <= ?")
            params.append(t1_utc)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM review_events{where} ORDER BY confidence DESC, t1_utc DESC"
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(sql, params).fetchall()
            return [ReviewEventRecord.model_validate(dict(r)) for r in rows]

    def find_provisional_events_ready_for_final(self, cutoff_t1_utc: str) -> list[ReviewEventRecord]:
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(
                """
                SELECT * FROM review_events
                WHERE correlation_status = 'provisional' AND t1_utc <= ?
                ORDER BY t1_utc ASC
                """,
                (cutoff_t1_utc,),
            ).fetchall()
            return [ReviewEventRecord.model_validate(dict(r)) for r in rows]

    def record_review_verdict(
        self,
        event_id: str,
        review_status: str,
        true_label: str | None,
        reviewer_notes: str | None,
    ) -> ReviewEventRecord:
        if true_label is not None and true_label not in ALL_TRUE_LABELS:
            raise ValueError(f"Invalid true_label: {true_label!r}")

        now = _utc_now_iso()
        with closing(open_sqlite(self.db_path)) as con, con:
            existing = con.execute(
                "SELECT incident_id FROM review_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if existing is None:
                raise KeyError(f"Review event not found: {event_id}")
            incident_id: str = existing["incident_id"]

            con.execute(
                """
                UPDATE review_events
                SET review_status = ?, true_label = ?, reviewer_notes = ?, reviewed_at = ?
                WHERE event_id = ?
                """,
                (review_status, true_label, reviewer_notes, now, event_id),
            )

            sibling_statuses = {
                row["review_status"]
                for row in con.execute(
                    "SELECT review_status FROM review_events WHERE incident_id = ?",
                    (incident_id,),
                ).fetchall()
            }
            if "confirmed_change" in sibling_statuses:
                rolled_status = "confirmed_change"
            elif sibling_statuses and sibling_statuses.issubset({"false_positive", "seasonal_artifact"}):
                rolled_status = (
                    "seasonal_artifact" if sibling_statuses == {"seasonal_artifact"} else "false_positive"
                )
            else:
                rolled_status = "open"

            con.execute(
                "UPDATE incidents SET status = ?, updated_at = ? WHERE incident_id = ?",
                (rolled_status, now, incident_id),
            )
            updated = con.execute("SELECT * FROM review_events WHERE event_id = ?", (event_id,)).fetchone()
            return ReviewEventRecord.model_validate(dict(updated))

    # ------------------------------------------------------------- Alerts

    def create_alert(
        self,
        alert_category: Literal["change_detection", "system_health"],
        severity: Literal["info", "warning", "critical"],
        summary: str,
        *,
        aoi_id: str | None = None,
        incident_id: str | None = None,
        event_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AlertRecord:
        rec = AlertRecord(
            alert_id=new_uuid7(),
            alert_category=alert_category,
            severity=severity,
            aoi_id=aoi_id,
            incident_id=incident_id,
            event_id=event_id,
            summary=summary,
            details_json=json.dumps(details, sort_keys=True) if details is not None else None,
            acknowledged=0,
            acknowledged_at=None,
            created_at=_utc_now_iso(),
        )
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                INSERT INTO alerts (
                    alert_id, alert_category, severity, aoi_id, incident_id, event_id,
                    summary, details_json, acknowledged, acknowledged_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.alert_id,
                    rec.alert_category,
                    rec.severity,
                    rec.aoi_id,
                    rec.incident_id,
                    rec.event_id,
                    rec.summary,
                    rec.details_json,
                    rec.acknowledged,
                    rec.acknowledged_at,
                    rec.created_at,
                ),
            )
        return rec

    def list_alerts(
        self,
        unacked_only: bool = True,
        category: str | None = None,
    ) -> list[AlertRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if unacked_only:
            clauses.append("acknowledged = 0")
        if category is not None:
            clauses.append("alert_category = ?")
            params.append(category)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM alerts{where} ORDER BY created_at DESC"
        with closing(open_sqlite(self.db_path)) as con:
            rows = con.execute(sql, params).fetchall()
            return [AlertRecord.model_validate(dict(r)) for r in rows]

    def acknowledge_alert(self, alert_id: str) -> AlertRecord | None:
        now = _utc_now_iso()
        with closing(open_sqlite(self.db_path)) as con, con:
            con.execute(
                """
                UPDATE alerts
                SET acknowledged = 1, acknowledged_at = COALESCE(acknowledged_at, ?)
                WHERE alert_id = ?
                """,
                (now, alert_id),
            )
            row = con.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return AlertRecord.model_validate(dict(row)) if row is not None else None
