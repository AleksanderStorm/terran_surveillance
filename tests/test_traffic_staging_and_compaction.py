"""Unit tests for Task 5b: StagingBuffer, bounded JSONL spill, and Hilbert compaction."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest

from terran.config import LicenseTier, Settings
from terran.db.duckdb_client import ADSB_TRACK_SCHEMA, AIS_TRACK_SCHEMA, open_duckdb, read_tracks
from terran.geo_utils import compute_h3_cells_uint64, h3_uint64_to_hex
from terran.traffic.normalize import normalize_adsb_record, normalize_ais_record
from terran.traffic.staging import StagingBuffer, compact_staging_tracks


def test_staging_flush_spill_and_hilbert_compaction_roundtrip(tmp_settings: Settings) -> None:
    """Append 10 AIS rows -> StagingBuffer.flush -> compact_staging_tracks -> read_tracks returns all 10 rows."""
    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    buf = StagingBuffer(tmp_settings, "ais", "kystverket_tcp")
    assert buf.buffered_count == 0
    assert buf.flush(now_utc=t0) is None

    # 10 rows spread spatially within Narvik Fjord (all in same/adjacent H3 r5 cells) & distinct 5s buckets
    for i in range(10):
        raw = {
            "ts_utc": t0 + timedelta(seconds=i * 10),
            "mmsi": 257100000 + i,
            "lat": 68.43 + (i % 5) * 0.004,
            "lon": 17.40 + (i // 5) * 0.02,
            "ais_class": "A",
            "sog_kn": 8.0 + i * 0.5,
            "cog_deg": 45.0,
        }
        rec = normalize_ais_record(
            raw,
            source_adapter="kystverket_tcp",
            license_tier=LicenseTier.PERMISSIVE,
            privacy_filtered_source=True,
        )
        assert rec is not None
        buf.append(rec)

    assert buf.buffered_count == 10
    staged_path = buf.flush(now_utc=t0)
    assert staged_path is not None
    assert staged_path.name == "20261210_12_kystverket_tcp.parquet"
    assert staged_path.exists()
    assert buf.buffered_count == 0

    # Verify staging file is valid GeoParquet 1.1 with bbox & Zstd
    schema = pq.read_schema(staged_path)
    geo = json.loads(schema.metadata[b"geo"].decode())
    assert geo["version"] == "1.1.0"
    assert pq.ParquetFile(staged_path).metadata.row_group(0).column(0).compression.upper() == "ZSTD"

    # Compact staging -> Hilbert-sorted GeoParquet under license=<tier>/year=YYYY/month=MM/day=DD/h3_r5_hex=<15hex>/
    stats = compact_staging_tracks(tmp_settings, "ais", unlink_staging=True)
    assert stats["staging_files"] == 1
    assert stats["rows_read"] == 10
    assert stats["rows_written"] == 10
    assert stats["staging_unlinked"] == 1
    assert stats["partitions_written"] >= 1
    assert not staged_path.exists()

    r5, _ = compute_h3_cells_uint64(17.40, 68.43)
    expected_part = (
        tmp_settings.tracks_compacted_dir
        / "ais"
        / "license=PERMISSIVE"
        / "year=2026"
        / "month=12"
        / "day=10"
        / f"h3_r5_hex={h3_uint64_to_hex(r5)}"
        / "part-000.parquet"
    )
    assert expected_part.exists()
    compacted_geo = json.loads(pq.read_schema(expected_part).metadata[b"geo"].decode())
    assert compacted_geo["version"] == "1.1.0"

    # Round-trip through unified read_tracks() (compacted-only after staging unlink)
    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        # Verify physical row order in compacted partition is monotonically sorted by ST_Hilbert
        hilbert_keys = [
            row[0]
            for row in con.execute(
                f"""
                WITH pts AS (
                    SELECT ST_GeomFromWKB(CAST(geometry AS BLOB)) AS g
                    FROM read_parquet('{expected_part.as_posix()}')
                ),
                ext AS (SELECT ST_Extent(ST_Extent_Agg(g)) AS b FROM pts)
                SELECT ST_Hilbert(pts.g, ext.b) FROM pts, ext
                """
            ).fetchall()
        ]
        assert hilbert_keys == sorted(hilbert_keys)

        out = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T11:00:00Z",
            end_utc="2026-12-10T13:00:00Z",
        )
        assert out.num_rows == 10
        assert out.schema.equals(AIS_TRACK_SCHEMA)
        assert {r["mmsi"] for r in out.to_pylist()} == {257100000 + i for i in range(10)}
    finally:
        con.close()


def test_staging_buffer_bounded_jsonl_spill_and_recovery(tmp_settings: Settings) -> None:
    """Transient OSError on Parquet write spills to <= max_spill_bytes JSONL and recovers on next flush."""
    t0 = datetime(2026, 12, 10, 13, 0, 0, tzinfo=UTC)
    max_spill = 1200  # Small cap to verify strict byte bounding
    buf = StagingBuffer(tmp_settings, "adsb", "adsb_lol", max_spill_bytes=max_spill)

    for i in range(10):
        rec = normalize_adsb_record(
            {
                "ts_utc": t0 + timedelta(seconds=i * 10),
                "hex": f"47800{i}",
                "lat": 68.44,
                "lon": 17.43,
                "alt_baro": 1500,
                "gs": 120.0,
            },
            source_adapter="adsb_lol",
            license_tier=LicenseTier.SHARE_ALIKE_ODBL,
        )
        assert rec is not None
        buf.append(rec)

    with patch("terran.traffic.staging.write_geoparquet_1_1", side_effect=OSError("ENOSPC simulated")):
        spill_path = buf.flush(now_utc=t0)

    assert spill_path is not None
    assert spill_path.suffix == ".jsonl"
    assert spill_path.exists()
    assert 0 < spill_path.stat().st_size <= max_spill
    assert buf.buffered_count == 0
    spilled_lines = [line for line in spill_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert 1 <= len(spilled_lines) < 10

    # Recovery flush (even with 0 new rows buffered) replays spilled rows into Parquet and removes spill file
    recovered_pq = buf.flush(now_utc=t0)
    assert recovered_pq is not None
    assert recovered_pq.name == "20261210_13_adsb_lol.parquet"
    assert not spill_path.exists()
    assert pq.read_table(recovered_pq).num_rows == len(spilled_lines)

    # Compact ADS-B and verify round-trip through read_tracks()
    stats = compact_staging_tracks(tmp_settings, "adsb", unlink_staging=True)
    assert stats["rows_written"] == len(spilled_lines)

    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        out = read_tracks(
            con,
            tmp_settings,
            "adsb",
            start_utc="2026-12-10T12:00:00Z",
            end_utc="2026-12-10T14:00:00Z",
        )
        assert out.num_rows == len(spilled_lines)
        assert out.schema.equals(ADSB_TRACK_SCHEMA)
    finally:
        con.close()


def test_staging_same_hour_merge_incremental_compaction_and_empty_noop(tmp_settings: Settings) -> None:
    """Verify same-hour staging flushes append without data loss, incremental compaction merges, and empty is a noop."""
    # Empty compaction is a clean no-op
    noop = compact_staging_tracks(tmp_settings, "ais")
    assert noop["rows_written"] == 0 and noop["staging_files"] == 0

    t0 = datetime(2026, 12, 10, 14, 0, 0, tzinfo=UTC)
    buf = StagingBuffer(tmp_settings, "ais", "barentswatch")

    def _ais(mmsi: int, offset_s: int) -> dict:
        rec = normalize_ais_record(
            {"ts_utc": t0 + timedelta(seconds=offset_s), "mmsi": mmsi, "lat": 68.44, "lon": 17.43, "ais_class": "A"},
            source_adapter="barentswatch",
            license_tier=LicenseTier.PERMISSIVE,
            privacy_filtered_source=True,
        )
        assert rec is not None
        return rec

    # Two flushes in the same hour -> same file merges both rows
    buf.append(_ais(257200001, 0))
    p1 = buf.flush(now_utc=t0)
    buf.append(_ais(257200002, 10))
    p2 = buf.flush(now_utc=t0 + timedelta(minutes=15))
    assert p1 == p2 and p1 is not None
    assert pq.read_table(p1).num_rows == 2

    # Compact batch 1 (2 rows), then stage batch 2 (1 row in same partition) and compact again -> 3 total rows
    s1 = compact_staging_tracks(tmp_settings, "ais", unlink_staging=True)
    assert s1["rows_written"] == 2

    buf.append(_ais(257200003, 20))
    buf.flush(now_utc=t0 + timedelta(minutes=30))
    s2 = compact_staging_tracks(tmp_settings, "ais", unlink_staging=True)
    assert s2["rows_read"] == 1 and s2["rows_written"] == 3

    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        out = read_tracks(
            con,
            tmp_settings,
            "ais",
            start_utc="2026-12-10T13:00:00Z",
            end_utc="2026-12-10T15:00:00Z",
        )
        assert {r["mmsi"] for r in out.to_pylist()} == {257200001, 257200002, 257200003}
    finally:
        con.close()

    # If write fails mid-compaction, staging file MUST NOT be unlinked
    buf.append(_ais(257200004, 30))
    staged_fail = buf.flush(now_utc=t0 + timedelta(minutes=45))
    assert staged_fail is not None and staged_fail.exists()
    with (
        patch("terran.traffic.staging.write_geoparquet_1_1", side_effect=OSError("write failed")),
        pytest.raises(OSError, match="write failed"),
    ):
        compact_staging_tracks(tmp_settings, "ais", unlink_staging=True)
    assert staged_fail.exists()
