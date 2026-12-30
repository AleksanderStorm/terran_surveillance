"""DuckDB 2.0 Spatial client and unified `read_tracks()` helper (Spec §7.3 & §8.2)."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from terran.config import LicenseProfile, Settings, allowed_license_tiers
from terran.geo_utils import h3_uint64_to_hex

logger = logging.getLogger(__name__)

__all__ = [
    "ADSB_TRACK_SCHEMA",
    "AIS_TRACK_SCHEMA",
    "open_duckdb",
    "read_tracks",
    "register_tracks_view",
]

_BBOX_STRUCT_TYPE = pa.struct(
    [
        ("xmin", pa.float32()),
        ("ymin", pa.float32()),
        ("xmax", pa.float32()),
        ("ymax", pa.float32()),
    ]
)

_BBOX_SQL_TYPE = "STRUCT(xmin FLOAT, ymin FLOAT, xmax FLOAT, ymax FLOAT)"

AIS_TRACK_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("ts_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("mmsi", pa.int64(), nullable=False),
        pa.field("imo", pa.int64(), nullable=True),
        pa.field("vessel_name", pa.string(), nullable=True),
        pa.field("ship_type_code", pa.int16(), nullable=True),
        pa.field("ais_class", pa.string(), nullable=False),
        pa.field("lon", pa.float64(), nullable=False),
        pa.field("lat", pa.float64(), nullable=False),
        pa.field("sog_mps", pa.float32(), nullable=True),
        pa.field("cog_deg", pa.float32(), nullable=True),
        pa.field("heading_deg", pa.float32(), nullable=True),
        pa.field("rot_deg_min", pa.float32(), nullable=True),
        pa.field("nav_status", pa.int16(), nullable=True),
        pa.field("length_m", pa.float32(), nullable=True),
        pa.field("draught_m", pa.float32(), nullable=True),
        pa.field("source_adapter", pa.string(), nullable=False),
        pa.field("license_tier", pa.string(), nullable=False),
        pa.field("privacy_filtered_source", pa.bool_(), nullable=False),
        pa.field("gnss_anomaly_flag", pa.bool_(), nullable=False),
        pa.field("h3_r5", pa.uint64(), nullable=False),
        pa.field("h3_r8", pa.uint64(), nullable=False),
        pa.field("bbox", _BBOX_STRUCT_TYPE, nullable=False),
        pa.field("geometry", pa.binary(), nullable=False),
    ]
)

ADSB_TRACK_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("ts_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("icao24", pa.string(), nullable=False),
        pa.field("callsign", pa.string(), nullable=True),
        pa.field("registration", pa.string(), nullable=True),
        pa.field("aircraft_type", pa.string(), nullable=True),
        pa.field("category", pa.string(), nullable=True),
        pa.field("lon", pa.float64(), nullable=False),
        pa.field("lat", pa.float64(), nullable=False),
        pa.field("on_ground", pa.bool_(), nullable=False),
        pa.field("alt_baro_m", pa.float32(), nullable=True),
        pa.field("alt_geom_m", pa.float32(), nullable=True),
        pa.field("gs_mps", pa.float32(), nullable=True),
        pa.field("track_deg", pa.float32(), nullable=True),
        pa.field("baro_rate_mps", pa.float32(), nullable=True),
        pa.field("squawk", pa.string(), nullable=True),
        pa.field("nic", pa.int16(), nullable=True),
        pa.field("nac_p", pa.int16(), nullable=True),
        pa.field("sil", pa.int16(), nullable=True),
        pa.field("is_mlat", pa.bool_(), nullable=False),
        pa.field("is_military_hint", pa.bool_(), nullable=False),
        pa.field("source_adapter", pa.string(), nullable=False),
        pa.field("license_tier", pa.string(), nullable=False),
        pa.field("gnss_anomaly_flag", pa.bool_(), nullable=False),
        pa.field("h3_r5", pa.uint64(), nullable=False),
        pa.field("h3_r8", pa.uint64(), nullable=False),
        pa.field("bbox", _BBOX_STRUCT_TYPE, nullable=False),
        pa.field("geometry", pa.binary(), nullable=False),
    ]
)

_AIS_COLUMN_SPECS: tuple[tuple[str, str], ...] = (
    ("ts_utc", "TIMESTAMPTZ"),
    ("mmsi", "BIGINT"),
    ("imo", "BIGINT"),
    ("vessel_name", "VARCHAR"),
    ("ship_type_code", "SMALLINT"),
    ("ais_class", "VARCHAR"),
    ("lon", "DOUBLE"),
    ("lat", "DOUBLE"),
    ("sog_mps", "FLOAT"),
    ("cog_deg", "FLOAT"),
    ("heading_deg", "FLOAT"),
    ("rot_deg_min", "FLOAT"),
    ("nav_status", "SMALLINT"),
    ("length_m", "FLOAT"),
    ("draught_m", "FLOAT"),
    ("source_adapter", "VARCHAR"),
    ("license_tier", "VARCHAR"),
    ("privacy_filtered_source", "BOOLEAN"),
    ("gnss_anomaly_flag", "BOOLEAN"),
    ("h3_r5", "UBIGINT"),
    ("h3_r8", "UBIGINT"),
    ("bbox", _BBOX_SQL_TYPE),
    ("geometry", "BLOB"),
)

_ADSB_COLUMN_SPECS: tuple[tuple[str, str], ...] = (
    ("ts_utc", "TIMESTAMPTZ"),
    ("icao24", "VARCHAR"),
    ("callsign", "VARCHAR"),
    ("registration", "VARCHAR"),
    ("aircraft_type", "VARCHAR"),
    ("category", "VARCHAR"),
    ("lon", "DOUBLE"),
    ("lat", "DOUBLE"),
    ("on_ground", "BOOLEAN"),
    ("alt_baro_m", "FLOAT"),
    ("alt_geom_m", "FLOAT"),
    ("gs_mps", "FLOAT"),
    ("track_deg", "FLOAT"),
    ("baro_rate_mps", "FLOAT"),
    ("squawk", "VARCHAR"),
    ("nic", "SMALLINT"),
    ("nac_p", "SMALLINT"),
    ("sil", "SMALLINT"),
    ("is_mlat", "BOOLEAN"),
    ("is_military_hint", "BOOLEAN"),
    ("source_adapter", "VARCHAR"),
    ("license_tier", "VARCHAR"),
    ("gnss_anomaly_flag", "BOOLEAN"),
    ("h3_r5", "UBIGINT"),
    ("h3_r8", "UBIGINT"),
    ("bbox", _BBOX_SQL_TYPE),
    ("geometry", "BLOB"),
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _validate_identifier(name: str) -> str:
    if not _IDENTIFIER_RE.fullmatch(name):
        raise ValueError(f"Invalid SQL view identifier: {name!r}")
    return name


def _normalize_utc_timestamp(ts: str | datetime) -> str:
    if isinstance(ts, datetime):
        dt = ts
    elif isinstance(ts, str):
        raw = ts.strip()
        if raw.endswith("Z") or raw.endswith("z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    else:
        raise TypeError(f"Expected ISO-8601 timestamp string or datetime, got {type(ts).__name__}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    else:
        dt = dt.astimezone(UTC)
    return dt.isoformat()


def _load_extension(con: duckdb.DuckDBPyConnection, name: str, *, community: bool = False) -> None:
    """Load a DuckDB extension, attempting offline LOAD before INSTALL."""
    safe_name = _validate_identifier(name)
    try:
        con.execute(f"LOAD {safe_name};")
        return
    except duckdb.Error:
        logger.debug("DuckDB extension %r not yet cached locally; attempting INSTALL.", safe_name)

    install_stmt = f"INSTALL {safe_name} FROM community;" if community else f"INSTALL {safe_name};"
    con.execute(install_stmt)
    con.execute(f"LOAD {safe_name};")


def open_duckdb(settings: Settings, *, load_h3: bool = True) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB 2.0 Spatial connection configured from Settings."""
    threads = int(settings.duckdb_threads)
    if threads < 1:
        raise ValueError(f"duckdb_threads must be >= 1, got {threads}")

    con = duckdb.connect(":memory:")
    try:
        con.execute(f"SET memory_limit = {_sql_quote(settings.duckdb_memory_limit)};")
        con.execute(f"SET threads = {threads};")
        con.execute("SET TimeZone = 'UTC';")
        _load_extension(con, "spatial", community=False)
        con.execute("SET geometry_always_xy = true;")
        if load_h3:
            _load_extension(con, "h3", community=True)
    except Exception:
        con.close()
        raise
    return con


def _discover_parquet_files(directory: Path, *, recursive: bool) -> list[Path]:
    if not directory.is_dir():
        return []
    iterator = directory.rglob("*.parquet") if recursive else directory.glob("*.parquet")
    return sorted(p for p in iterator if p.is_file())


def _sql_path_list(paths: list[Path]) -> str:
    return "[" + ", ".join(_sql_quote(p.as_posix()) for p in paths) + "]"


def _create_empty_tracks_view(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    col_specs: tuple[tuple[str, str], ...],
) -> None:
    select_cols = ",\n    ".join(f"CAST(NULL AS {sql_type}) AS {col}" for col, sql_type in col_specs)
    con.execute(f"CREATE OR REPLACE TEMP VIEW {view_name} AS\nSELECT\n    {select_cols}\nWHERE FALSE;")


def _build_branch_sql(
    con: duckdb.DuckDBPyConnection,
    files: list[Path],
    col_specs: tuple[tuple[str, str], ...],
    *,
    is_compacted: bool,
    start_iso: str,
    end_iso: str,
    allowed_tiers: list[str],
    h3_r5_cells: list[int] | None,
) -> str:
    files_sql = _sql_path_list(files)
    if is_compacted:
        read_expr = f"read_parquet({files_sql}, hive_partitioning := true, union_by_name := true)"
    else:
        read_expr = f"read_parquet({files_sql}, union_by_name := true)"

    desc_rows = con.execute(f"DESCRIBE SELECT * FROM {read_expr}").fetchall()
    available_cols = {str(row[0]) for row in desc_rows}

    projections: list[str] = []
    for col, sql_type in col_specs:
        if col == "bbox" and col not in available_cols:
            if "lon" in available_cols and "lat" in available_cols:
                projections.append(
                    "{'xmin': CAST(lon AS FLOAT), 'ymin': CAST(lat AS FLOAT), "
                    "'xmax': CAST(lon AS FLOAT), 'ymax': CAST(lat AS FLOAT)} AS bbox"
                )
            else:
                projections.append(f"CAST(NULL AS {sql_type}) AS bbox")
        elif col in available_cols:
            projections.append(f"CAST({col} AS {sql_type}) AS {col}")
        else:
            projections.append(f"CAST(NULL AS {sql_type}) AS {col}")

    allowed_sql = ", ".join(_sql_quote(tier) for tier in allowed_tiers)
    predicates: list[str] = [
        f"CAST(ts_utc AS TIMESTAMPTZ) BETWEEN TIMESTAMPTZ {_sql_quote(start_iso)} AND TIMESTAMPTZ {_sql_quote(end_iso)}"
    ]

    if is_compacted:
        if "license" in available_cols:
            predicates.append(f"CAST(license AS VARCHAR) IN ({allowed_sql})")
        if "license_tier" in available_cols:
            predicates.append(f"CAST(license_tier AS VARCHAR) IN ({allowed_sql})")
    else:
        predicates.append(f"CAST(license_tier AS VARCHAR) IN ({allowed_sql})")

    if h3_r5_cells is not None:
        h3_uint_sql = ", ".join(f"CAST({cell} AS UBIGINT)" for cell in h3_r5_cells)
        predicates.append(f"CAST(h3_r5 AS UBIGINT) IN ({h3_uint_sql})")
        if is_compacted and "h3_r5_hex" in available_cols:
            h3_hex_sql = ", ".join(_sql_quote(h3_uint64_to_hex(cell)) for cell in h3_r5_cells)
            predicates.append(f"LOWER(CAST(h3_r5_hex AS VARCHAR)) IN ({h3_hex_sql})")

    select_clause = ",\n        ".join(projections)
    where_clause = "\n      AND ".join(predicates)
    return f"    SELECT\n        {select_clause}\n    FROM {read_expr}\n    WHERE {where_clause}"


def _build_final_select(
    domain: Literal["ais", "adsb"],
    col_specs: tuple[tuple[str, str], ...],
    registry_path: Path,
) -> tuple[str, str]:
    """Return (optional_registry_cte, final_select_sql) for the given domain."""
    key_col = "mmsi" if domain == "ais" else "icao24"
    reg_cols: set[str] = set()
    use_registry = False

    if registry_path.is_file():
        reg_cols = set(pq.read_schema(registry_path).names)
        use_registry = key_col in reg_cols

    if not use_registry:
        select_cols = ",\n    ".join(f"d.{col} AS {col}" for col, _ in col_specs)
        return ("", f"SELECT\n    {select_cols}\nFROM deduped d")

    reg_path_sql = _sql_quote(registry_path.as_posix())
    order_clause = "updated_at DESC NULLS LAST" if "updated_at" in reg_cols else "1"
    if domain == "ais":
        reg_cte = (
            f",\nregistry AS (\n"
            f"    SELECT *\n"
            f"    FROM read_parquet({reg_path_sql})\n"
            f"    QUALIFY row_number() OVER (PARTITION BY CAST(mmsi AS BIGINT) ORDER BY {order_clause}) = 1\n"
            f")"
        )
        join_clause = "LEFT JOIN registry r\n  ON CAST(r.mmsi AS BIGINT) = d.mmsi"
    else:
        reg_cte = (
            f",\nregistry AS (\n"
            f"    SELECT *\n"
            f"    FROM read_parquet({reg_path_sql})\n"
            f"    QUALIFY row_number() OVER (PARTITION BY lower(CAST(icao24 AS VARCHAR)) ORDER BY {order_clause}) = 1\n"
            f")"
        )
        join_clause = "LEFT JOIN registry r\n  ON lower(CAST(r.icao24 AS VARCHAR)) = lower(d.icao24)"

    final_exprs: list[str] = []
    for col, sql_type in col_specs:
        if domain == "ais" and col in reg_cols:
            if col == "imo":
                final_exprs.append("CAST(COALESCE(d.imo, CAST(r.imo AS BIGINT)) AS BIGINT) AS imo")
            elif col == "vessel_name":
                final_exprs.append(
                    "CAST(COALESCE(d.vessel_name, CAST(r.vessel_name AS VARCHAR)) AS VARCHAR) AS vessel_name"
                )
            elif col == "ship_type_code":
                final_exprs.append(
                    "CAST(COALESCE(d.ship_type_code, CAST(r.ship_type_code AS SMALLINT)) AS SMALLINT) AS ship_type_code"
                )
            elif col == "ais_class":
                final_exprs.append(
                    "CAST(COALESCE(NULLIF(d.ais_class, 'UNKNOWN'), CAST(r.ais_class AS VARCHAR), 'UNKNOWN') "
                    "AS VARCHAR) AS ais_class"
                )
            elif col == "length_m":
                final_exprs.append("CAST(COALESCE(d.length_m, CAST(r.length_m AS FLOAT)) AS FLOAT) AS length_m")
            elif col == "draught_m":
                final_exprs.append("CAST(COALESCE(d.draught_m, CAST(r.draught_m AS FLOAT)) AS FLOAT) AS draught_m")
            else:
                final_exprs.append(f"CAST(d.{col} AS {sql_type}) AS {col}")
        elif domain == "adsb" and col in reg_cols:
            if col == "registration":
                final_exprs.append(
                    "CAST(COALESCE(d.registration, CAST(r.registration AS VARCHAR)) AS VARCHAR) AS registration"
                )
            elif col == "aircraft_type":
                final_exprs.append(
                    "CAST(COALESCE(d.aircraft_type, CAST(r.aircraft_type AS VARCHAR)) AS VARCHAR) AS aircraft_type"
                )
            elif col == "category":
                final_exprs.append("CAST(COALESCE(d.category, CAST(r.category AS VARCHAR)) AS VARCHAR) AS category")
            elif col == "is_military_hint":
                final_exprs.append(
                    "CAST(COALESCE(d.is_military_hint, FALSE) OR COALESCE(CAST(r.is_military_hint AS BOOLEAN), FALSE) "
                    "AS BOOLEAN) AS is_military_hint"
                )
            else:
                final_exprs.append(f"CAST(d.{col} AS {sql_type}) AS {col}")
        else:
            final_exprs.append(f"CAST(d.{col} AS {sql_type}) AS {col}")

    select_cols = ",\n    ".join(final_exprs)
    return (reg_cte, f"SELECT\n    {select_cols}\nFROM deduped d\n{join_clause}")


def register_tracks_view(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    domain: Literal["ais", "adsb"],
    *,
    view_name: str | None = None,
    start_utc: str,
    end_utc: str,
    h3_r5_cells: list[int] | None = None,
    license_profile: LicenseProfile | None = None,
) -> str:
    """Register a DuckDB TEMP VIEW unifying compacted + staging tracks with dedup, license filter, and registry join.

    Safely handles empty compacted and/or staging directories by omitting empty branches
    and registering a typed empty TEMP VIEW when neither branch contains Parquet files.
    """
    if domain not in ("ais", "adsb"):
        raise ValueError(f"Unsupported track domain: {domain!r} (expected 'ais' or 'adsb')")

    resolved_view = _validate_identifier(view_name if view_name is not None else f"{domain}_tracks")
    col_specs = _AIS_COLUMN_SPECS if domain == "ais" else _ADSB_COLUMN_SPECS
    start_iso = _normalize_utc_timestamp(start_utc)
    end_iso = _normalize_utc_timestamp(end_utc)

    effective_profile = LicenseProfile(license_profile) if license_profile is not None else settings.license_profile
    allowed_tiers = sorted(tier.value for tier in allowed_license_tiers(effective_profile))

    normalized_h3: list[int] | None = None
    if h3_r5_cells is not None:
        normalized_h3 = sorted({int(c) for c in h3_r5_cells})
        for cell in normalized_h3:
            if cell <= 0:
                raise ValueError(f"Invalid H3 uint64 cell in h3_r5_cells: {cell}")
        if not normalized_h3:
            _create_empty_tracks_view(con, resolved_view, col_specs)
            return resolved_view

    compacted_files = _discover_parquet_files(settings.tracks_compacted_dir / domain, recursive=True)
    staging_files = _discover_parquet_files(settings.tracks_staging_dir / domain, recursive=False)

    if not compacted_files and not staging_files:
        _create_empty_tracks_view(con, resolved_view, col_specs)
        return resolved_view

    branches: list[str] = []
    if compacted_files:
        branches.append(
            _build_branch_sql(
                con,
                compacted_files,
                col_specs,
                is_compacted=True,
                start_iso=start_iso,
                end_iso=end_iso,
                allowed_tiers=allowed_tiers,
                h3_r5_cells=normalized_h3,
            )
        )
    if staging_files:
        branches.append(
            _build_branch_sql(
                con,
                staging_files,
                col_specs,
                is_compacted=False,
                start_iso=start_iso,
                end_iso=end_iso,
                allowed_tiers=allowed_tiers,
                h3_r5_cells=normalized_h3,
            )
        )

    raw_union_sql = "\n    UNION ALL\n".join(branches)

    if domain == "ais":
        entity_col = "mmsi"
        prio_case = (
            "CASE source_adapter\n"
            "            WHEN 'rtl_sdr' THEN 1\n"
            "            WHEN 'kystverket_tcp' THEN 2\n"
            "            WHEN 'barentswatch' THEN 2\n"
            "            WHEN 'digitraffic' THEN 3\n"
            "            ELSE 4\n"
            "        END"
        )
        registry_path = settings.metadata_dir / "vessel_registry.parquet"
    else:
        entity_col = "icao24"
        prio_case = (
            "CASE source_adapter\n"
            "            WHEN 'rtl_sdr' THEN 1\n"
            "            WHEN 'adsb_lol' THEN 2\n"
            "            WHEN 'adsb_fi' THEN 3\n"
            "            ELSE 4\n"
            "        END"
        )
        registry_path = settings.metadata_dir / "aircraft_registry.parquet"

    reg_cte, final_select = _build_final_select(domain, col_specs, registry_path)

    view_sql = (
        f"CREATE OR REPLACE TEMP VIEW {resolved_view} AS\n"
        f"WITH raw_union AS (\n"
        f"{raw_union_sql}\n"
        f"),\n"
        f"deduped AS (\n"
        f"    SELECT *,\n"
        f"        {prio_case} AS _src_prio\n"
        f"    FROM raw_union\n"
        f"    QUALIFY row_number() OVER (\n"
        f"        PARTITION BY {entity_col}, time_bucket(INTERVAL '5 SECONDS', ts_utc)\n"
        f"        ORDER BY _src_prio ASC, ts_utc DESC, source_adapter ASC, license_tier ASC\n"
        f"    ) = 1\n"
        f"){reg_cte}\n"
        f"{final_select};"
    )
    con.execute(view_sql)
    return resolved_view


def read_tracks(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    domain: Literal["ais", "adsb"],
    *,
    start_utc: str,
    end_utc: str,
    h3_r5_cells: list[int] | None = None,
    license_profile: LicenseProfile | None = None,
) -> pa.Table:
    """Query unified deduplicated, license-filtered, registry-enriched tracks as a typed PyArrow Table."""
    if domain not in ("ais", "adsb"):
        raise ValueError(f"Unsupported track domain: {domain!r} (expected 'ais' or 'adsb')")

    target_schema = AIS_TRACK_SCHEMA if domain == "ais" else ADSB_TRACK_SCHEMA
    transient_view = f"_terran_read_tracks_{domain}_{uuid.uuid4().hex[:12]}"
    register_tracks_view(
        con,
        settings,
        domain,
        view_name=transient_view,
        start_utc=start_utc,
        end_utc=end_utc,
        h3_r5_cells=h3_r5_cells,
        license_profile=license_profile,
    )
    try:
        table = con.sql(f"SELECT * FROM {transient_view}").to_arrow_table()
    finally:
        con.execute(f"DROP VIEW IF EXISTS {transient_view};")

    if table.num_rows == 0:
        return target_schema.empty_table()
    try:
        return table.cast(target_schema)
    except pa.ArrowInvalid:
        nullable_schema = pa.schema([pa.field(f.name, f.type, nullable=True) for f in target_schema])
        return table.cast(nullable_schema)
