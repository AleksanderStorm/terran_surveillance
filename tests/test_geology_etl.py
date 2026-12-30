"""Unit tests for Task 4: geology harmonization, ST_Subdivide(256) ETL, bathymetry guard, and PMTiles builder."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import pyogrio.raw
import pytest
from pyproj import Transformer
from shapely import transform as shp_transform
from shapely import wkb
from shapely.geometry import LineString, Polygon, mapping

from terran.config import LicenseTier, Settings
from terran.db.duckdb_client import open_duckdb
from terran.geology.etl import (
    BathymetrySecurityError,
    GeologySourceSpec,
    build_geology_pmtiles,
    run_geology_etl,
    subdivide_polygon,
    validate_bathymetry_ingest,
)
from terran.geology.harmonize import NGU_LITHOLOGY_PALETTE, harmonize_lithology


def _write_geojson(path: Path, features: list[dict]) -> Path:
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}),
        encoding="utf-8",
    )
    return path


def _make_dense_polygon(cx: float, cy: float, rx: float, ry: float, n_vertices: int = 600) -> Polygon:
    coords = [
        (
            cx + rx * math.cos(2.0 * math.pi * i / n_vertices),
            cy + ry * math.sin(2.0 * math.pi * i / n_vertices),
        )
        for i in range(n_vertices)
    ]
    return Polygon(coords)


def test_norway_security_act_bathymetry_guard(tmp_settings: Settings) -> None:
    validate_bathymetry_ingest(50.0, True, 120.0, tmp_settings)  # 50 m open nationwide -> OK
    validate_bathymetry_ingest(5.0, False, 200.0, tmp_settings)  # >12 nm offshore -> OK
    validate_bathymetry_ingest(10.0, True, 25.0, tmp_settings)  # <=30 m shallow -> OK
    validate_bathymetry_ingest(10.0, True, 30.0, tmp_settings)  # exact 30 m boundary -> OK
    with pytest.raises(BathymetrySecurityError):
        validate_bathymetry_ingest(25.0, True, 80.0, tmp_settings)  # <50 m inside 12 nm >30 m -> BLOCKED
    certified = tmp_settings.model_copy(update={"kartverket_declassified_cert_id": "KV-CERT-2026-01"})
    validate_bathymetry_ingest(25.0, True, 80.0, certified)


def test_harmonize_lithology_palette_and_hash_fallback() -> None:
    assert harmonize_lithology("granitt", "bedrock") == ("Granite", "#E88B8B")
    assert harmonize_lithology("gneis", "bedrock") == ("Gneiss", "#D9A7C7")
    for key in (
        "granitt",
        "gneis",
        "gabbro",
        "glimmerskifer",
        "kalkstein",
        "sandstein",
        "morene",
        "marin_leire",
        "bart_fjell",
        "sand",
        "mud",
        "gravel",
        "quick_clay",
        "rockslide",
    ):
        assert key in NGU_LITHOLOGY_PALETTE
        label, color = harmonize_lithology(key, "bedrock")
        assert label and color.startswith("#") and len(color) == 7

    fb1 = harmonize_lithology("exotic_serpentinite_99", "bedrock")
    fb2 = harmonize_lithology("exotic_serpentinite_99", "bedrock")
    assert fb1 == fb2 and fb1[1].startswith("#") and len(fb1[1]) == 7


def test_subdivide_polygon_preserves_area_and_caps_vertices() -> None:
    dense = _make_dense_polygon(595000.0, 7590000.0, 4000.0, 2500.0, n_vertices=600)
    parts = subdivide_polygon(dense, max_vertices=256)
    assert len(parts) >= 3
    assert all(isinstance(p, Polygon) and len(p.exterior.coords) <= 256 for p in parts)
    assert sum(p.area for p in parts) == pytest.approx(dense.area, rel=1e-6)

    small = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert len(subdivide_polygon(small, max_vertices=256)) == 1


def test_geology_etl_subdivides_256_clips_losmasser_bakes_colors_and_builds_pmtiles(
    tmp_settings: Settings, tmp_path: Path
) -> None:
    assert harmonize_lithology("granitt", "bedrock") == ("Granite", "#E88B8B")

    # Narvik area in EPSG:25833 (~E=595000..605000, N=7585000..7595000)
    bedrock_poly = _make_dense_polygon(600000.0, 7590000.0, 4000.0, 3000.0, n_vertices=600)
    losmasser_poly = Polygon(
        [
            (596000.0, 7586000.0),
            (604000.0, 7586000.0),
            (604000.0, 7594000.0),
            (596000.0, 7594000.0),
        ]
    )
    coastline_mask = Polygon(
        [
            (596000.0, 7586000.0),
            (600000.0, 7586000.0),
            (600000.0, 7594000.0),
            (596000.0, 7594000.0),
        ]
    )
    fault_line = LineString([(597000.0, 7588000.0), (602000.0, 7592000.0)])

    bedrock_path = _write_geojson(
        tmp_path / "bedrock.geojson",
        [
            {
                "type": "Feature",
                "id": "NGU-1",
                "properties": {"hovedbergart": "granitt", "age_name": "Precambrian"},
                "geometry": mapping(bedrock_poly),
            }
        ],
    )
    losmasser_path = _write_geojson(
        tmp_path / "losmasser.geojson",
        [
            {
                "type": "Feature",
                "id": "LOS-1",
                "properties": {"hovedbergart": "morene"},
                "geometry": mapping(losmasser_poly),
            }
        ],
    )
    coastline_path = _write_geojson(
        tmp_path / "coastline.geojson",
        [{"type": "Feature", "properties": {}, "geometry": mapping(coastline_mask)}],
    )
    fault_path = _write_geojson(
        tmp_path / "faults.geojson",
        [
            {
                "type": "Feature",
                "id": "FLT-1",
                "properties": {"line_type": "fault", "label_en": "Ofoten Fault"},
                "geometry": mapping(fault_line),
            }
        ],
    )

    bedrock_spec = GeologySourceSpec(
        path=bedrock_path,
        domain="bedrock",
        source_dataset="ngu_berggrunn",
        source_crs="EPSG:25833",
        license_tier=LicenseTier.PERMISSIVE,
        lith_field="hovedbergart",
        age_field="age_name",
    )
    losmasser_spec = GeologySourceSpec(
        path=losmasser_path,
        domain="quaternary",
        source_dataset="ngu_losmasser",
        source_crs="EPSG:25833",
        license_tier=LicenseTier.PERMISSIVE,
        lith_field="hovedbergart",
        clip_coastline_path=coastline_path,
    )
    fault_spec = GeologySourceSpec(
        path=fault_path,
        domain="line",
        source_dataset="ngu_berggrunn",
        source_crs="EPSG:25833",
        license_tier=LicenseTier.PERMISSIVE,
        line_type_field="line_type",
    )

    units_pq, lines_pq = run_geology_etl(
        [bedrock_spec, losmasser_spec, fault_spec],
        tmp_settings,
        max_vertices=256,
    )
    units, lines = pq.read_table(units_pq), pq.read_table(lines_pq)

    bedrock_rows = [r for r in units.to_pylist() if r["domain"] == "bedrock"]
    assert len(bedrock_rows) >= 3
    assert all(
        r["parent_feature_id"] == "NGU-1"
        and r["lith_en"] == "Granite"
        and r["color_hex"] == "#E88B8B"
        and r["age_en"] == "Precambrian"
        and "NGU" in r["source_attribution"]
        for r in bedrock_rows
    )
    assert all(len(wkb.loads(r["geometry"]).exterior.coords) <= 256 for r in bedrock_rows)
    # Verify coordinates are transformed into OGC:CRS84 (Norway lon ~17, lat ~68)
    b0 = wkb.loads(bedrock_rows[0]["geometry"]).bounds
    assert 15.0 <= b0[0] <= 20.0 and 66.0 <= b0[1] <= 70.0

    # Clipped Losmasser area strictly smaller than unclipped transformed input
    to_crs84 = Transformer.from_crs("EPSG:25833", "OGC:CRS84", always_xy=True)
    unclipped_area = shp_transform(
        losmasser_poly,
        lambda coords: np.column_stack(to_crs84.transform(coords[:, 0], coords[:, 1])),
    ).area
    quat_rows = [r for r in units.to_pylist() if r["domain"] == "quaternary"]
    clipped_area = sum(wkb.loads(r["geometry"]).area for r in quat_rows)
    assert 0.0 < clipped_area < unclipped_area * 0.75

    # 1 fault line emitted in OGC:CRS84
    assert lines.num_rows == 1
    line_row = lines.to_pylist()[0]
    assert line_row["line_type"] == "fault" and line_row["label_en"] == "Ofoten Fault"

    # DuckDB 2.0 Spatial can query the emitted GeoParquet 1.1 files cleanly
    con = open_duckdb(tmp_settings, load_h3=False)
    try:
        cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{units_pq}')").fetchone()[0]
        assert cnt == units.num_rows
    finally:
        con.close()

    def _fake_tippecanoe(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"PMTiles\x03fake")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        patch("shutil.which", return_value=None),
        patch("subprocess.run", side_effect=_fake_tippecanoe) as mock_run,
    ):
        pm = build_geology_pmtiles(
            units_pq,
            lines_pq,
            tmp_settings.tiles_dir / "nordic_bedrock.pmtiles",
            tmp_settings,
            domains=("bedrock",),
        )
        cmd = mock_run.call_args.args[0]
        assert pm.exists() and pm.read_bytes() == b"PMTiles\x03fake"
        assert cmd[:3] == ["docker", "run", "--rm"]
        assert "-pn" in cmd and "--coalesce" not in cmd
        assert "color_hex" in cmd and "lith_en" in cmd and "source_attribution" in cmd
        assert list(tmp_settings.tiles_dir.glob("*.tmp*")) == []

    with (
        patch("shutil.which", return_value="/usr/local/bin/tippecanoe"),
        patch("subprocess.run", side_effect=_fake_tippecanoe) as mock_local,
    ):
        pm_local = build_geology_pmtiles(
            units_pq,
            None,
            tmp_settings.tiles_dir / "nordic_quaternary.pmtiles",
            tmp_settings,
            domains=("quaternary",),
        )
        assert pm_local.exists() and mock_local.call_args.args[0][0] == "/usr/local/bin/tippecanoe"


def test_geology_etl_reads_gpkg_via_pyogrio(tmp_settings: Settings, tmp_path: Path) -> None:
    gpkg_path = tmp_path / "seabed.gpkg"
    poly = Polygon(
        [
            (598000.0, 7588000.0),
            (601000.0, 7588000.0),
            (601000.0, 7591000.0),
            (598000.0, 7591000.0),
        ]
    )
    pyogrio.raw.write(
        gpkg_path,
        geometry=np.array([wkb.dumps(poly)], dtype=object),
        field_data=[np.array(["sand"], dtype=object), np.array(["GPKG-7"], dtype=object)],
        fields=["substrate", "feature_id"],
        layer="seabed",
        driver="GPKG",
        geometry_type="Polygon",
        crs="EPSG:25833",
    )
    spec = GeologySourceSpec(
        path=gpkg_path,
        layer="seabed",
        domain="seabed_substrate",
        source_dataset="emodnet_geology",
        source_crs="EPSG:25833",
        lith_field="substrate",
    )
    units_pq, lines_pq = run_geology_etl([spec], tmp_settings)
    rows = pq.read_table(units_pq).to_pylist()
    assert len(rows) == 1
    assert rows[0]["parent_feature_id"] == "GPKG-7"
    assert rows[0]["lith_en"] == "Sand"
    assert rows[0]["color_hex"] == "#E8D59E"
    assert pq.read_table(lines_pq).num_rows == 0
