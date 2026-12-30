"""Traffic staging buffer with bounded JSONL spill and DuckDB Hilbert compaction (Spec §5.3 & §11.1)."""

from __future__ import annotations

import base64
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from shapely import wkb

from terran.config import Settings
from terran.db.duckdb_client import ADSB_TRACK_SCHEMA, AIS_TRACK_SCHEMA, open_duckdb
from terran.geo_utils import h3_uint64_to_hex, write_geoparquet_1_1

logger = logging.getLogger(__name__)

__all__ = [
    "StagingBuffer",
    "compact_staging_tracks",
]

_ADAPTER_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_path_list(paths: list[Path]) -> str:
    return "[" + ", ".join(_sql_quote(p.as_posix()) for p in paths) + "]"


def _schema_for_domain(domain: Literal["ais", "adsb"]) -> pa.Schema:
    if domain == "ais":
        return AIS_TRACK_SCHEMA
    if domain == "adsb":
        return ADSB_TRACK_SCHEMA
    raise ValueError(f"Unsupported traffic domain: {domain!r} (expected 'ais' or 'adsb')")


def _ensure_row_bbox(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("bbox") is not None:
        return row
    out = dict(row)
    lon = out.get("lon")
    lat = out.get("lat")
    if lon is not None and lat is not None:
        fx = float(np.float32(lon))
        fy = float(np.float32(lat))
        out["bbox"] = {"xmin": fx, "ymin": fy, "xmax": fx, "ymax": fy}
    elif out.get("geometry") is not None:
        xmin, ymin, xmax, ymax = wkb.loads(bytes(out["geometry"])).bounds
        out["bbox"] = {
            "xmin": float(np.float32(xmin)),
            "ymin": float(np.float32(ymin)),
            "xmax": float(np.float32(xmax)),
            "ymax": float(np.float32(ymax)),
        }
    return out


def _serialize_spill_row(row: dict[str, Any]) -> bytes:
    payload: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, datetime):
            dt = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
            payload[key] = dt.isoformat()
        elif isinstance(value, (bytes, bytearray, memoryview)):
            payload[key] = base64.b64encode(bytes(value)).decode("ascii")
        else:
            payload[key] = value
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def _deserialize_spill_row(line: str) -> dict[str, Any] | None:
    stripped = line.strip()
    if not stripped:
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    ts_raw = payload.get("ts_utc")
    if isinstance(ts_raw, str):
        raw = ts_raw[:-1] + "+00:00" if ts_raw.endswith(("Z", "z")) else ts_raw
        dt = datetime.fromisoformat(raw)
        payload["ts_utc"] = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    geom_raw = payload.get("geometry")
    if isinstance(geom_raw, str):
        payload["geometry"] = base64.b64decode(geom_raw.encode("ascii"))
    return _ensure_row_bbox(payload)


class StagingBuffer:
    """In-memory traffic staging buffer flushing hourly GeoParquet 1.1 with bounded JSONL spill fallback."""

    def __init__(
        self,
        settings: Settings,
        domain: Literal["ais", "adsb"],
        adapter_name: str,
        max_spill_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self._schema = _schema_for_domain(domain)
        if max_spill_bytes <= 0:
            raise ValueError(f"max_spill_bytes must be > 0, got {max_spill_bytes}")
        safe_adapter = _ADAPTER_SANITIZE_RE.sub("_", adapter_name.strip()).strip("_")
        if not safe_adapter:
            raise ValueError(f"Invalid adapter_name: {adapter_name!r}")

        self.settings = settings
        self.domain: Literal["ais", "adsb"] = domain
        self.adapter_name = safe_adapter
        self.max_spill_bytes = int(max_spill_bytes)
        self._rows: list[dict[str, Any]] = []

    @property
    def buffered_count(self) -> int:
        return len(self._rows)

    @property
    def staging_dir(self) -> Path:
        return self.settings.tracks_staging_dir / self.domain

    @property
    def spill_path(self) -> Path:
        return self.staging_dir / f"{self.adapter_name}.spill.jsonl"

    def append(self, row: dict[str, Any]) -> None:
        self._rows.append(_ensure_row_bbox(row))

    def _load_spilled_rows(self) -> list[dict[str, Any]]:
        if not self.spill_path.is_file():
            return []
        recovered: list[dict[str, Any]] = []
        for line in self.spill_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            row = _deserialize_spill_row(line)
            if row is not None:
                recovered.append(row)
        return recovered

    def _spill_rows_bounded(self, rows: list[dict[str, Any]]) -> Path | None:
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        current_size = self.spill_path.stat().st_size if self.spill_path.is_file() else 0
        written_any = False
        dropped_overflow = 0
        with self.spill_path.open("ab") as fh:
            for row in rows:
                encoded = _serialize_spill_row(row)
                if current_size + len(encoded) > self.max_spill_bytes:
                    dropped_overflow += 1
                    continue
                fh.write(encoded)
                current_size += len(encoded)
                written_any = True
        if dropped_overflow:
            logger.warning(
                "Staging spill cap (%d bytes) reached for %s/%s; dropped %d overflow rows.",
                self.max_spill_bytes,
                self.domain,
                self.adapter_name,
                dropped_overflow,
            )
        if written_any or self.spill_path.is_file():
            return self.spill_path
        return None

    def flush(self, now_utc: datetime | None = None) -> Path | None:
        """Atomically flush buffered (and any previously spilled) rows to YYYYMMDD_HH_<adapter>.parquet."""
        spilled_rows = self._load_spilled_rows()
        if not self._rows and not spilled_rows:
            return None

        ts = (
            datetime.now(UTC)
            if now_utc is None
            else (now_utc.replace(tzinfo=UTC) if now_utc.tzinfo is None else now_utc.astimezone(UTC))
        )
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.staging_dir / f"{ts.strftime('%Y%m%d_%H')}_{self.adapter_name}.parquet"

        all_rows = spilled_rows + self._rows
        new_table = pa.Table.from_pylist(all_rows, schema=self._schema)

        try:
            if target_path.is_file():
                existing = pq.read_table(target_path).select(self._schema.names).cast(self._schema)
                combined = pa.concat_tables([existing, new_table])
            else:
                combined = new_table
            written_path = write_geoparquet_1_1(combined, target_path)
        except OSError as exc:
            logger.warning(
                "Transient OSError flushing %s/%s to %s (%s); spilling to bounded JSONL.",
                self.domain,
                self.adapter_name,
                target_path,
                exc,
            )
            pending = list(self._rows)
            self._rows.clear()
            try:
                return self._spill_rows_bounded(pending)
            except OSError as spill_exc:
                logger.error("Failed writing JSONL spill fallback %s: %s", self.spill_path, spill_exc)
                return None

        self._rows.clear()
        if self.spill_path.is_file():
            self.spill_path.unlink(missing_ok=True)
        return written_path


def compact_staging_tracks(
    settings: Settings,
    domain: Literal["ais", "adsb"],
    *,
    unlink_staging: bool = True,
) -> dict[str, int]:
    """Compact staging Parquet files into Hilbert-sorted Hive-partitioned GeoParquet 1.1 partitions.

    Groups by `(license_tier, year, month, day, h3_r5_hex)`, sorts each partition via DuckDB 2.0
    `ST_Hilbert(ST_GeomFromWKB(CAST(geometry AS BLOB)), ST_Extent(ST_Extent_Agg(...)))`,
    writes atomically via `write_geoparquet_1_1`, and verifies written row counts before
    unlinking staging files.
    """
    schema = _schema_for_domain(domain)
    staging_dir = settings.tracks_staging_dir / domain
    staging_files = sorted(p for p in staging_dir.glob("*.parquet") if p.is_file()) if staging_dir.is_dir() else []

    if not staging_files:
        return {
            "staging_files": 0,
            "partitions_written": 0,
            "rows_read": 0,
            "rows_written": 0,
            "staging_unlinked": 0,
        }

    staging_files_sql = _sql_path_list(staging_files)
    select_schema_cols = ", ".join(
        "CAST(geometry AS BLOB) AS geometry" if f.name == "geometry" else f.name for f in schema
    )
    final_schema_cols = ", ".join(f"part_rows.{f.name}" for f in schema)

    partitions_written = 0
    rows_written = 0
    verified_staging_rows = 0

    con = open_duckdb(settings, load_h3=False)
    try:
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW _staging_src AS\n"
            f"SELECT {select_schema_cols},\n"
            f"       CAST(EXTRACT(YEAR FROM CAST(ts_utc AS TIMESTAMPTZ)) AS INTEGER) AS _part_year,\n"
            f"       CAST(EXTRACT(MONTH FROM CAST(ts_utc AS TIMESTAMPTZ)) AS INTEGER) AS _part_month,\n"
            f"       CAST(EXTRACT(DAY FROM CAST(ts_utc AS TIMESTAMPTZ)) AS INTEGER) AS _part_day\n"
            f"FROM read_parquet({staging_files_sql}, union_by_name := true);"
        )

        rows_read = int(con.execute("SELECT COUNT(*) FROM _staging_src").fetchone()[0])
        if rows_read == 0:
            staging_unlinked = 0
            if unlink_staging:
                for path in staging_files:
                    path.unlink(missing_ok=True)
                    staging_unlinked += 1
            return {
                "staging_files": len(staging_files),
                "partitions_written": 0,
                "rows_read": 0,
                "rows_written": 0,
                "staging_unlinked": staging_unlinked,
            }

        partitions = con.execute(
            """
            SELECT CAST(license_tier AS VARCHAR) AS license_tier,
                   _part_year,
                   _part_month,
                   _part_day,
                   CAST(h3_r5 AS UBIGINT) AS h3_r5,
                   COUNT(*) AS staging_cnt
            FROM _staging_src
            GROUP BY 1, 2, 3, 4, 5
            ORDER BY 1, 2, 3, 4, 5
            """
        ).fetchall()

        for license_tier, year, month, day, h3_r5, staging_cnt in partitions:
            h3_r5_int = int(h3_r5)
            h3_hex = h3_uint64_to_hex(h3_r5_int)
            part_dir = (
                settings.tracks_compacted_dir
                / domain
                / f"license={license_tier}"
                / f"year={int(year):04d}"
                / f"month={int(month):02d}"
                / f"day={int(day):02d}"
                / f"h3_r5_hex={h3_hex}"
            )
            target_path = part_dir / "part-000.parquet"
            existing_parts = sorted(p for p in part_dir.glob("*.parquet") if p.is_file()) if part_dir.is_dir() else []
            existing_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in existing_parts)

            staging_part_sql = (
                f"SELECT {select_schema_cols}\n"
                f"FROM _staging_src\n"
                f"WHERE CAST(license_tier AS VARCHAR) = {_sql_quote(str(license_tier))}\n"
                f"  AND _part_year = {int(year)}\n"
                f"  AND _part_month = {int(month)}\n"
                f"  AND _part_day = {int(day)}\n"
                f"  AND CAST(h3_r5 AS UBIGINT) = CAST({h3_r5_int} AS UBIGINT)"
            )

            if existing_parts:
                existing_sql = (
                    f"SELECT {select_schema_cols}\n"
                    f"FROM read_parquet({_sql_path_list(existing_parts)}, union_by_name := true)"
                )
                combined_sql = f"{existing_sql}\nUNION ALL\n{staging_part_sql}"
            else:
                combined_sql = staging_part_sql

            hilbert_sql = (
                f"WITH combined AS (\n{combined_sql}\n),\n"
                f"part_rows AS (\n"
                f"    SELECT *, ST_GeomFromWKB(CAST(geometry AS BLOB)) AS _geom\n"
                f"    FROM combined\n"
                f"),\n"
                f"bounds AS (\n"
                f"    SELECT ST_Extent(ST_Extent_Agg(_geom)) AS _box\n"
                f"    FROM part_rows\n"
                f")\n"
                f"SELECT {final_schema_cols}\n"
                f"FROM part_rows, bounds\n"
                f"ORDER BY ST_Hilbert(part_rows._geom, bounds._box) ASC, part_rows.ts_utc ASC"
            )

            part_table = con.sql(hilbert_sql).to_arrow_table().cast(schema)
            expected_rows = existing_rows + int(staging_cnt)
            if part_table.num_rows != expected_rows:
                raise RuntimeError(
                    f"Compaction row-count mismatch before write for {target_path}: "
                    f"expected {expected_rows}, got {part_table.num_rows}"
                )

            write_geoparquet_1_1(part_table, target_path)

            actual_written = pq.ParquetFile(target_path).metadata.num_rows
            if actual_written != expected_rows:
                raise RuntimeError(
                    f"Compaction post-write verification failed for {target_path}: "
                    f"expected {expected_rows}, read back {actual_written}"
                )

            # Remove any secondary pre-existing part files merged into part-000.parquet
            for old_part in existing_parts:
                if old_part != target_path:
                    old_part.unlink(missing_ok=True)

            partitions_written += 1
            rows_written += actual_written
            verified_staging_rows += int(staging_cnt)

        if verified_staging_rows != rows_read:
            raise RuntimeError(
                f"Compaction total staging row-count mismatch for {domain}: "
                f"read {rows_read}, verified {verified_staging_rows}"
            )
    finally:
        con.close()

    staging_unlinked = 0
    if unlink_staging:
        for path in staging_files:
            path.unlink(missing_ok=True)
            staging_unlinked += 1

    return {
        "staging_files": len(staging_files),
        "partitions_written": partitions_written,
        "rows_read": rows_read,
        "rows_written": rows_written,
        "staging_unlinked": staging_unlinked,
    }
