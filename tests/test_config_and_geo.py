"""Unit tests for Task 1: config, license policy, attributions, and dual-CRS geo utilities."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely import wkb, wkt
from shapely.geometry import Point

from terran.config import (
    ALL_TRUE_LABELS,
    NEGATIVE_ARTIFACT_LABELS,
    POSITIVE_CHANGE_LABELS,
    LicenseProfile,
    LicenseTier,
    Settings,
    allowed_license_tiers,
    is_tier_allowed,
    load_attributions,
)
from terran.geo_utils import (
    bbox_to_h3_r5_cover,
    bbox_to_wkt,
    compute_alt_msl_m,
    compute_geoid_undulation_m,
    compute_h3_cells_uint64,
    h3_uint64_to_hex,
    new_uuid7,
    select_metric_crs,
    snap_grid_origin,
    write_geoparquet_1_1,
)


def test_license_policy_and_attributions() -> None:
    assert allowed_license_tiers(LicenseProfile.personal_research) == frozenset(LicenseTier)
    assert allowed_license_tiers(LicenseProfile.odbl_compatible) == frozenset(
        {LicenseTier.PERMISSIVE, LicenseTier.SHARE_ALIKE_ODBL, LicenseTier.SELF_OWNED_RF}
    )
    assert allowed_license_tiers(LicenseProfile.commercial_permissive_only) == frozenset(
        {LicenseTier.PERMISSIVE, LicenseTier.SELF_OWNED_RF}
    )
    assert not is_tier_allowed(LicenseTier.NON_COMMERCIAL, LicenseProfile.odbl_compatible)
    assert not is_tier_allowed(
        LicenseTier.SHARE_ALIKE_ODBL, LicenseProfile.commercial_permissive_only
    )
    assert is_tier_allowed(LicenseTier.PERMISSIVE, LicenseProfile.commercial_permissive_only)
    assert is_tier_allowed(LicenseTier.SELF_OWNED_RF, LicenseProfile.commercial_permissive_only)

    assert len(POSITIVE_CHANGE_LABELS) == 6 and len(NEGATIVE_ARTIFACT_LABELS) == 5
    assert POSITIVE_CHANGE_LABELS == (
        "construction",
        "earthworks",
        "clearing",
        "coastal_maritime",
        "landslide_geohazard",
        "other_change",
    )
    assert NEGATIVE_ARTIFACT_LABELS == (
        "false_positive_cloud",
        "false_positive_snow_thaw",
        "false_positive_tide_sea",
        "false_positive_sar_speckle",
        "benign_seasonal",
    )
    assert ALL_TRUE_LABELS == POSITIVE_CHANGE_LABELS + NEGATIVE_ARTIFACT_LABELS

    reg = load_attributions(Path("config/attributions.yaml"))
    for k in (
        "esa_copernicus",
        "kystverket_tcp",
        "barentswatch",
        "ngu_berggrunn",
        "emodnet_geology",
        "kartverket_bathymetry",
        "mapterhorn",
        "digitraffic",
        "alphaearth",
        "satlas_pretrain",
        "adsb_lol",
        "adsb_fi",
        "macrostrat",
    ):
        assert k in reg and reg[k].attribution_text
        assert reg[k].license_name and reg[k].url

    assert reg["satlas_pretrain"].license_tier == LicenseTier.PERMISSIVE
    assert reg["adsb_lol"].license_tier == LicenseTier.SHARE_ALIKE_ODBL
    assert reg["adsb_fi"].license_tier == LicenseTier.NON_COMMERCIAL
    # Default path lookup matches explicit path
    assert set(load_attributions().keys()) == set(reg.keys())


def test_settings_paths_env_and_dirs(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert tmp_settings.sqlite_path == tmp_settings.data_dir / "sqlite" / "terran.db"
    assert tmp_settings.metadata_dir == tmp_settings.data_dir / "metadata"
    assert tmp_settings.backups_dir == tmp_settings.data_dir / "backups"
    assert tmp_settings.tracks_staging_dir == tmp_settings.data_dir / "tracks" / "staging"
    assert tmp_settings.tracks_compacted_dir == tmp_settings.data_dir / "tracks" / "compacted"
    assert tmp_settings.geology_raw_dir == tmp_settings.data_dir / "geology" / "raw"
    assert tmp_settings.geology_parquet_dir == tmp_settings.data_dir / "geology" / "parquet"
    assert tmp_settings.tiles_dir == tmp_settings.data_dir / "tiles"
    assert tmp_settings.stac_items_path == tmp_settings.data_dir / "stac" / "stac_items.parquet"
    assert tmp_settings.cubes_dir == tmp_settings.data_dir / "cubes"
    assert tmp_settings.rasters_dir == tmp_settings.data_dir / "rasters"
    assert tmp_settings.detections_dir == tmp_settings.data_dir / "detections"
    assert tmp_settings.manifests_dir == tmp_settings.data_dir / "detections" / "manifests"

    for d in (
        tmp_settings.sqlite_path.parent,
        tmp_settings.metadata_dir,
        tmp_settings.backups_dir,
        tmp_settings.tracks_staging_dir,
        tmp_settings.tracks_compacted_dir,
        tmp_settings.geology_raw_dir,
        tmp_settings.geology_parquet_dir,
        tmp_settings.tiles_dir,
        tmp_settings.stac_items_path.parent,
        tmp_settings.cubes_dir,
        tmp_settings.rasters_dir,
        tmp_settings.detections_dir,
        tmp_settings.manifests_dir,
    ):
        assert d.is_dir()

    monkeypatch.setenv("TERRAN_DATA_DIR", str(tmp_path / "env_data"))
    monkeypatch.setenv("TERRAN_LICENSE_PROFILE", "commercial_permissive_only")
    monkeypatch.setenv("KARTVERKET_DECLASSIFIED_CERT_ID", "KV-TEST-01")
    env_settings = Settings(_env_file=None)
    assert env_settings.data_dir == tmp_path / "env_data"
    assert env_settings.license_profile == LicenseProfile.commercial_permissive_only
    assert env_settings.kartverket_declassified_cert_id == "KV-TEST-01"
    assert env_settings.duckdb_memory_limit == "6GB"
    assert env_settings.duckdb_threads == 4
    assert env_settings.strip_private_class_b is True

    monkeypatch.delenv("KARTVERKET_DECLASSIFIED_CERT_ID")
    monkeypatch.setenv("TERRAN_KARTVERKET_DECLASSIFIED_CERT_ID", "  ")
    blank_settings = Settings(_env_file=None)
    assert blank_settings.kartverket_declassified_cert_id is None
    updated = tmp_settings.model_copy(update={"kartverket_declassified_cert_id": "KV-CERT-2026-01"})
    assert updated.kartverket_declassified_cert_id == "KV-CERT-2026-01"


def test_crs_grid_geoid_h3_and_geoparquet_1_1(
    tmp_path: Path, narvik_bbox: tuple[float, float, float, float]
) -> None:
    assert select_metric_crs((17.2, 68.35, 17.65, 68.55), "nordic") == "EPSG:25833"
    assert select_metric_crs((-122.5, 37.7, -122.3, 37.8), "global") == "EPSG:32610"
    assert select_metric_crs((151.1, -33.9, 151.3, -33.8), "global") == "EPSG:32756"
    assert snap_grid_origin(591234.7, 7584129.9, 10.0) == (591230.0, 7584120.0)
    assert snap_grid_origin(-1.2, -10.1, 10.0) == (-10.0, -20.0)
    with pytest.raises(ValueError):
        snap_grid_origin(0.0, 0.0, 0.0)

    undul = compute_geoid_undulation_m(17.43, 68.44)
    assert 25.0 <= undul <= 48.0
    assert -60.0 <= compute_geoid_undulation_m(-122.4, 37.75) <= 0.0
    assert compute_alt_msl_m(1035.0, 1000.0, 35.0) == pytest.approx(1000.0)
    assert compute_alt_msl_m(None, 500.0, 35.0) == 500.0
    assert compute_alt_msl_m(None, None, 35.0) == 0.0

    r5, r8 = compute_h3_cells_uint64(17.43, 68.44)
    assert r5 > 0 and r8 > 0 and len(h3_uint64_to_hex(r5)) == 15
    assert h3_uint64_to_hex(r5) == h3_uint64_to_hex(r5).lower()
    cover = bbox_to_h3_r5_cover(narvik_bbox, k_ring=1)
    assert r5 in cover and len(cover) == len(set(cover))

    u1 = new_uuid7()
    u2 = new_uuid7()
    assert len(u1) == 36 and uuid.UUID(u1).version == 7
    assert u1 != u2 and u1 < u2

    poly = wkt.loads(bbox_to_wkt(narvik_bbox))
    assert poly.bounds == pytest.approx(narvik_bbox)

    out = write_geoparquet_1_1(
        pa.table({"id": ["p1"], "geometry": pa.array([wkb.dumps(Point(17.43, 68.44))], pa.binary())}),
        tmp_path / "pts.parquet",
    )
    assert out == tmp_path / "pts.parquet"
    schema = pq.read_schema(out)
    geo = json.loads(schema.metadata[b"geo"].decode())
    assert geo["version"] == "1.1.0"
    assert geo["primary_column"] == "geometry"
    assert geo["columns"]["geometry"]["encoding"] == "WKB"
    assert geo["columns"]["geometry"]["covering"]["bbox"]["xmin"] == ["bbox", "xmin"]
    assert pq.read_table(out).schema.field("bbox").type == pa.struct(
        [("xmin", pa.float32()), ("ymin", pa.float32()), ("xmax", pa.float32()), ("ymax", pa.float32())]
    )
    # Verify Zstd compression and no stray .tmp files
    pf = pq.ParquetFile(out)
    assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_geoparquet_1_1_empty_table_and_null_geom(tmp_path: Path) -> None:
    empty_tbl = pa.table(
        {
            "id": pa.array([], type=pa.string()),
            "geometry": pa.array([], type=pa.binary()),
        }
    )
    out = write_geoparquet_1_1(empty_tbl, tmp_path / "empty.parquet")
    tbl = pq.read_table(out)
    assert tbl.num_rows == 0
    assert tbl.schema.field("bbox").type == pa.struct(
        [("xmin", pa.float32()), ("ymin", pa.float32()), ("xmax", pa.float32()), ("ymax", pa.float32())]
    )
    geo = json.loads(tbl.schema.metadata[b"geo"].decode())
    assert geo["version"] == "1.1.0"
    assert geo["columns"]["geometry"]["geometry_types"] == []

    mixed_tbl = pa.table(
        {
            "id": ["a", "b"],
            "geometry": pa.array([wkb.dumps(Point(17.43, 68.44)), None], type=pa.binary()),
        }
    )
    out_mixed = write_geoparquet_1_1(mixed_tbl, tmp_path / "mixed.parquet")
    read_mixed = pq.read_table(out_mixed)
    assert read_mixed.num_rows == 2
    assert read_mixed["bbox"].to_pylist()[1] is None
