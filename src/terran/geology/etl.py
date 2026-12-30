"""Static geology ETL: Norway Security Act bathymetry guard, ST_Subdivide(256), GeoParquet 1.1 & PMTiles."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyogrio.raw
from pydantic import BaseModel
from pyproj import CRS, Transformer
from shapely import make_valid, transform, unary_union, wkb
from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPolygon, Polygon, box, shape
from shapely.geometry.base import BaseGeometry

from terran.config import LicenseTier, Settings, load_attributions
from terran.db.duckdb_client import open_duckdb
from terran.geo_utils import write_geoparquet_1_1
from terran.geology.harmonize import GeologyDomain, harmonize_lithology

_VALID_LINE_TYPES: frozenset[str] = frozenset({"fault", "shear_zone", "fold", "contact"})

_UNITS_SCHEMA = pa.schema(
    [
        pa.field("sub_id", pa.string(), nullable=False),
        pa.field("parent_feature_id", pa.string(), nullable=False),
        pa.field("domain", pa.string(), nullable=False),
        pa.field("source_dataset", pa.string(), nullable=False),
        pa.field("source_attribution", pa.string(), nullable=False),
        pa.field("license_tier", pa.string(), nullable=False),
        pa.field("lith_code_orig", pa.string(), nullable=False),
        pa.field("lith_en", pa.string(), nullable=False),
        pa.field("age_en", pa.string(), nullable=True),
        pa.field("geohazard_class", pa.string(), nullable=True),
        pa.field("color_hex", pa.string(), nullable=False),
        pa.field("geometry", pa.binary(), nullable=False),
    ]
)

_LINES_SCHEMA = pa.schema(
    [
        pa.field("line_id", pa.string(), nullable=False),
        pa.field("line_type", pa.string(), nullable=False),
        pa.field("source_dataset", pa.string(), nullable=False),
        pa.field("source_attribution", pa.string(), nullable=False),
        pa.field("license_tier", pa.string(), nullable=False),
        pa.field("label_en", pa.string(), nullable=True),
        pa.field("geometry", pa.binary(), nullable=False),
    ]
)


class BathymetrySecurityError(ValueError):
    """Raised when attempting to ingest restricted Norwegian bathymetry without declassification."""


def validate_bathymetry_ingest(
    resolution_m: float,
    inside_norway_12nm: bool,
    max_depth_m: float,
    settings: Settings,
) -> None:
    """Enforce Norway Security Act guardrail (Spec §11.5 #1).

    Hard-blocks <50 m bathymetry inside Norwegian 12 nm territorial waters deeper than 30 m
    unless `settings.kartverket_declassified_cert_id` is explicitly populated.
    """
    if resolution_m <= 0.0:
        raise ValueError(f"resolution_m must be > 0, got {resolution_m}")
    if resolution_m < 50.0 and inside_norway_12nm and max_depth_m > 30.0:
        cert = (settings.kartverket_declassified_cert_id or "").strip()
        if not cert:
            raise BathymetrySecurityError(
                f"Blocked by Norway Security Act: {resolution_m} m (<50 m) bathymetry inside "
                f"Norwegian 12 nm territorial waters at {max_depth_m} m depth (>30 m) requires "
                "KARTVERKET_DECLASSIFIED_CERT_ID."
            )


class GeologySourceSpec(BaseModel):
    """Input vector source specification for static geology ETL."""

    path: Path
    layer: str | None = None
    domain: Literal["bedrock", "quaternary", "seabed_substrate", "geohazard", "bathymetry_zone", "line"]
    source_dataset: str
    source_crs: str = "EPSG:25833"
    license_tier: LicenseTier = LicenseTier.PERMISSIVE
    lith_field: str = "hovedbergart"
    age_field: str | None = None
    geohazard_field: str | None = None
    line_type_field: str | None = None
    clip_coastline_path: Path | None = None


def _extract_polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0.0 else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(_extract_polygons(sub))
        return out
    return []


def _extract_linestrings(geom: BaseGeometry) -> list[LineString]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 0.0 else []
    if isinstance(geom, (MultiLineString, GeometryCollection)):
        out: list[LineString] = []
        for sub in geom.geoms:
            out.extend(_extract_linestrings(sub))
        return out
    return []


def _polygon_vertex_count(poly: Polygon) -> int:
    return len(poly.exterior.coords) + sum(len(ring.coords) for ring in poly.interiors)


def _split_polygon_once(poly: Polygon, axis: Literal["x", "y"], use_median: bool = False) -> list[Polygon]:
    minx, miny, maxx, maxy = poly.bounds
    if axis == "x":
        if maxx <= minx:
            return [poly]
        if use_median:
            xs = sorted(x for x, _ in poly.exterior.coords if minx < x < maxx)
            split = xs[len(xs) // 2] if xs else (minx + maxx) / 2.0
        else:
            split = (minx + maxx) / 2.0
        left = box(minx, miny, split, maxy)
        right = box(split, miny, maxx, maxy)
    else:
        if maxy <= miny:
            return [poly]
        if use_median:
            ys = sorted(y for _, y in poly.exterior.coords if miny < y < maxy)
            split = ys[len(ys) // 2] if ys else (miny + maxy) / 2.0
        else:
            split = (miny + maxy) / 2.0
        left = box(minx, miny, maxx, split)
        right = box(minx, split, maxx, maxy)

    parts: list[Polygon] = []
    for half in (left, right):
        clipped = poly.intersection(half)
        if not clipped.is_valid:
            clipped = make_valid(clipped)
        parts.extend(_extract_polygons(clipped))
    return parts


def _subdivide_single_polygon(poly: Polygon, max_vertices: int, depth: int = 0) -> list[Polygon]:
    n_verts = _polygon_vertex_count(poly)
    if n_verts <= max_vertices or depth >= 64:
        return [poly]

    minx, miny, maxx, maxy = poly.bounds
    primary: Literal["x", "y"] = "x" if (maxx - minx) >= (maxy - miny) else "y"
    secondary: Literal["x", "y"] = "y" if primary == "x" else "x"

    candidates = [
        (primary, False),
        (primary, True),
        (secondary, False),
        (secondary, True),
    ]
    chosen_parts: list[Polygon] | None = None
    for axis, use_median in candidates:
        parts = _split_polygon_once(poly, axis, use_median=use_median)
        if len(parts) >= 2 and max(_polygon_vertex_count(p) for p in parts) < n_verts:
            chosen_parts = parts
            break

    if chosen_parts is None:
        return [poly]

    out: list[Polygon] = []
    for part in chosen_parts:
        out.extend(_subdivide_single_polygon(part, max_vertices, depth + 1))
    return out


def subdivide_polygon(geom: BaseGeometry, max_vertices: int = 256) -> list[Polygon]:
    """Recursively bisect polygons exceeding max_vertices along longer bbox axes while preserving area."""
    if max_vertices < 8:
        raise ValueError(f"max_vertices must be >= 8, got {max_vertices}")
    if geom.is_empty:
        return []
    valid = geom if geom.is_valid else make_valid(geom)
    result: list[Polygon] = []
    for poly in _extract_polygons(valid):
        result.extend(_subdivide_single_polygon(poly, max_vertices))
    return result


def _is_crs84(crs_str: str) -> bool:
    parsed = CRS.from_user_input(crs_str)
    return parsed.is_geographic and parsed.to_epsg() in (4326, None) and "84" in parsed.name.upper()


def _to_crs84_transformer(src_crs: str) -> Transformer | None:
    if src_crs.upper() in ("OGC:CRS84", "EPSG:4326", "CRS84") or _is_crs84(src_crs):
        return None
    return Transformer.from_crs(src_crs, "OGC:CRS84", always_xy=True)


def _reproject_geom(geom: BaseGeometry, transformer: Transformer) -> BaseGeometry:
    def _fn(coords: np.ndarray) -> np.ndarray:
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack((xs, ys))

    return transform(geom, _fn)


def _read_vector_features(
    path: Path,
    layer: str | None = None,
) -> tuple[list[tuple[str | None, dict[str, Any], BaseGeometry]], str | None]:
    """Read features as (feature_id, properties, shapely_geometry) + optional embedded CRS."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix in (".geojson", ".json"):
        payload = json.loads(target.read_text(encoding="utf-8"))
        features_raw = payload.get("features", []) if isinstance(payload, dict) else []
        out: list[tuple[str | None, dict[str, Any], BaseGeometry]] = []
        for feat in features_raw:
            geom_raw = feat.get("geometry")
            if not geom_raw:
                continue
            fid = feat.get("id")
            props = dict(feat.get("properties") or {})
            out.append((str(fid) if fid is not None else None, props, shape(geom_raw)))
        return out, None

    meta, fids, geoms, field_data = pyogrio.raw.read(
        target,
        layer=layer,
        read_geometry=True,
        force_2d=True,
        return_fids=True,
    )
    field_names = [str(name) for name in meta["fields"]]
    out = []
    for idx in range(len(geoms)):
        raw_wkb = geoms[idx]
        if raw_wkb is None:
            continue
        props = {
            field_names[f_idx]: (
                field_data[f_idx][idx].item()
                if hasattr(field_data[f_idx][idx], "item")
                else field_data[f_idx][idx]
            )
            for f_idx in range(len(field_names))
        }
        fid_val = str(fids[idx]) if fids is not None else None
        out.append((fid_val, props, wkb.loads(bytes(raw_wkb))))
    embedded_crs = str(meta["crs"]) if meta.get("crs") else None
    return out, embedded_crs


def _load_coastline_crs84(coastline_path: Path, fallback_crs: str) -> BaseGeometry | None:
    feats, embedded_crs = _read_vector_features(coastline_path)
    if not feats:
        return None
    polys: list[Polygon] = []
    for _, _, g in feats:
        valid = g if g.is_valid else make_valid(g)
        polys.extend(_extract_polygons(valid))
    if not polys:
        return None
    merged = unary_union(polys)

    effective_crs = embedded_crs
    if effective_crs is None:
        minx, miny, maxx, maxy = merged.bounds
        looks_like_lonlat = -180.0 <= minx <= maxx <= 180.0 and -90.0 <= miny <= maxy <= 90.0
        effective_crs = "OGC:CRS84" if looks_like_lonlat else fallback_crs

    transformer = _to_crs84_transformer(effective_crs)
    if transformer is not None:
        merged = _reproject_geom(merged, transformer)
    return merged if merged.is_valid else make_valid(merged)


def _resolve_feature_id(fid: str | None, props: dict[str, Any], prefix: str, idx: int) -> str:
    for key in ("parent_feature_id", "feature_id", "id", "objid", "fid"):
        val = props.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    if fid is not None and fid.strip():
        return fid.strip()
    return f"{prefix}-{idx + 1}"


def _resolve_attribution(source_dataset: str, attributions: dict[str, Any]) -> str:
    entry = attributions.get(source_dataset)
    if entry is not None:
        return str(entry.attribution_text)
    return source_dataset


def _normalize_line_type(raw: object) -> str:
    if raw is None:
        return "fault"
    cleaned = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    if cleaned in _VALID_LINE_TYPES:
        return cleaned
    if "shear" in cleaned:
        return "shear_zone"
    if "fold" in cleaned:
        return "fold"
    if "contact" in cleaned:
        return "contact"
    return "fault"


def run_geology_etl(
    sources: list[GeologySourceSpec],
    settings: Settings,
    *,
    max_vertices: int = 256,
) -> tuple[Path, Path]:
    """Harmonize, clip, transform to OGC:CRS84, ST_Subdivide(256), and write canonical 2-file geology GeoParquet."""
    settings.geology_parquet_dir.mkdir(parents=True, exist_ok=True)
    try:
        attributions = load_attributions()
    except FileNotFoundError:
        attributions = {}

    unit_rows: dict[str, list[Any]] = {name: [] for name in _UNITS_SCHEMA.names}
    line_rows: dict[str, list[Any]] = {name: [] for name in _LINES_SCHEMA.names}
    coastline_cache: dict[tuple[Path, str], BaseGeometry | None] = {}

    for spec in sources:
        features, embedded_crs = _read_vector_features(spec.path, layer=spec.layer)
        effective_crs = embedded_crs or spec.source_crs
        transformer = _to_crs84_transformer(effective_crs)
        attribution = _resolve_attribution(spec.source_dataset, attributions)

        coastline_mask: BaseGeometry | None = None
        if spec.clip_coastline_path is not None:
            cache_key = (spec.clip_coastline_path.resolve(), effective_crs)
            if cache_key not in coastline_cache:
                coastline_cache[cache_key] = _load_coastline_crs84(spec.clip_coastline_path, effective_crs)
            coastline_mask = coastline_cache[cache_key]

        for idx, (fid, props, raw_geom) in enumerate(features):
            if raw_geom.is_empty:
                continue
            geom = raw_geom if raw_geom.is_valid else make_valid(raw_geom)
            if transformer is not None:
                geom = _reproject_geom(geom, transformer)
                if not geom.is_valid:
                    geom = make_valid(geom)

            if spec.domain == "line":
                line_type_val = props.get(spec.line_type_field) if spec.line_type_field else props.get("line_type")
                line_type = _normalize_line_type(line_type_val)
                label_raw = props.get("label_en") or props.get("label") or props.get("name")
                label_en = str(label_raw).strip() if label_raw is not None and str(label_raw).strip() else None
                base_id = _resolve_feature_id(fid, props, spec.source_dataset, idx)

                for part_idx, line in enumerate(_extract_linestrings(geom)):
                    line_id = base_id if part_idx == 0 else f"{base_id}#{part_idx}"
                    line_rows["line_id"].append(line_id)
                    line_rows["line_type"].append(line_type)
                    line_rows["source_dataset"].append(spec.source_dataset)
                    line_rows["source_attribution"].append(attribution)
                    line_rows["license_tier"].append(str(spec.license_tier))
                    line_rows["label_en"].append(label_en)
                    line_rows["geometry"].append(wkb.dumps(line))
                continue

            if coastline_mask is not None:
                geom = geom.intersection(coastline_mask)
                if geom.is_empty:
                    continue
                if not geom.is_valid:
                    geom = make_valid(geom)

            parent_id = _resolve_feature_id(fid, props, spec.source_dataset, idx)
            lith_orig_raw = props.get(spec.lith_field)
            lith_orig = str(lith_orig_raw).strip() if lith_orig_raw is not None else ""
            domain_typed: GeologyDomain = spec.domain
            lith_en, color_hex = harmonize_lithology(lith_orig, domain_typed)

            age_raw = props.get(spec.age_field) if spec.age_field else None
            age_en = str(age_raw).strip() if age_raw is not None and str(age_raw).strip() else None

            geohaz_raw = props.get(spec.geohazard_field) if spec.geohazard_field else None
            geohazard_class = (
                str(geohaz_raw).strip()
                if geohaz_raw is not None and str(geohaz_raw).strip()
                else (lith_en if spec.domain == "geohazard" else None)
            )

            parts = subdivide_polygon(geom, max_vertices=max_vertices)
            for part_idx, poly in enumerate(parts):
                unit_rows["sub_id"].append(f"{spec.source_dataset}:{parent_id}#{part_idx}")
                unit_rows["parent_feature_id"].append(parent_id)
                unit_rows["domain"].append(spec.domain)
                unit_rows["source_dataset"].append(spec.source_dataset)
                unit_rows["source_attribution"].append(attribution)
                unit_rows["license_tier"].append(str(spec.license_tier))
                unit_rows["lith_code_orig"].append(lith_orig)
                unit_rows["lith_en"].append(lith_en)
                unit_rows["age_en"].append(age_en)
                unit_rows["geohazard_class"].append(geohazard_class)
                unit_rows["color_hex"].append(color_hex)
                unit_rows["geometry"].append(wkb.dumps(poly))

    units_table = pa.table(
        {field.name: pa.array(unit_rows[field.name], type=field.type) for field in _UNITS_SCHEMA},
        schema=_UNITS_SCHEMA,
    )
    lines_table = pa.table(
        {field.name: pa.array(line_rows[field.name], type=field.type) for field in _LINES_SCHEMA},
        schema=_LINES_SCHEMA,
    )

    units_path = write_geoparquet_1_1(units_table, settings.geology_parquet_dir / "geology_units.parquet")
    lines_path = write_geoparquet_1_1(lines_table, settings.geology_parquet_dir / "geology_lines.parquet")
    return (units_path, lines_path)


def build_geology_pmtiles(
    units_parquet: Path,
    lines_parquet: Path | None,
    output_pmtiles: Path,
    settings: Settings,
    *,
    layer_name: str = "geology",
    domains: tuple[str, ...] | None = None,
) -> Path:
    """Compile geology GeoParquet into PMTiles v3 via tippecanoe (`-pn`, no `--coalesce`) atomically."""
    out_path = Path(output_pmtiles).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_path.parent
    token = uuid.uuid4().hex[:10]
    tmp_geojson = work_dir / f".{out_path.name}.{token}.tmp.geojson"
    tmp_pmtiles = work_dir / f".{out_path.name}.{token}.tmp.pmtiles"

    features: list[dict[str, Any]] = []
    with closing(open_duckdb(settings, load_h3=False)) as con:
        units_sql = (
            "SELECT domain, lith_en, age_en, color_hex, source_attribution, ST_AsGeoJSON(geometry) "
            "FROM read_parquet(?)"
        )
        params: list[Any] = [str(Path(units_parquet))]
        if domains:
            placeholders = ",".join("?" for _ in domains)
            units_sql += f" WHERE domain IN ({placeholders})"
            params.extend(domains)
        for domain, lith_en, age_en, color_hex, source_attribution, geom_json in con.execute(
            units_sql, params
        ).fetchall():
            if not geom_json:
                continue
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "domain": domain,
                        "lith_en": lith_en,
                        "age_en": age_en,
                        "color_hex": color_hex,
                        "source_attribution": source_attribution,
                    },
                    "geometry": json.loads(geom_json),
                }
            )

        if lines_parquet is not None and Path(lines_parquet).exists():
            lines_sql = (
                "SELECT line_type, label_en, source_attribution, ST_AsGeoJSON(geometry) "
                "FROM read_parquet(?)"
            )
            for line_type, label_en, source_attribution, geom_json in con.execute(
                lines_sql, [str(Path(lines_parquet))]
            ).fetchall():
                if not geom_json:
                    continue
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "domain": "line",
                            "line_type": line_type,
                            "lith_en": label_en or line_type,
                            "age_en": None,
                            "color_hex": "#333333",
                            "source_attribution": source_attribution,
                        },
                        "geometry": json.loads(geom_json),
                    }
                )

    tippecanoe_args = [
        "-o",
        str(tmp_pmtiles),
        "-l",
        layer_name,
        "-zg",
        "-pn",
        "--drop-densest-as-needed",
        "--extend-zooms-if-still-dropping",
        "-y",
        "lith_en",
        "-y",
        "age_en",
        "-y",
        "color_hex",
        "-y",
        "source_attribution",
        str(tmp_geojson),
    ]
    local_bin = shutil.which(settings.tippecanoe_bin)
    if local_bin is not None:
        cmd = [local_bin, *tippecanoe_args]
    else:
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{work_dir}:{work_dir}",
            settings.tippecanoe_docker_image,
            *tippecanoe_args,
        ]

    try:
        tmp_geojson.write_text(
            json.dumps({"type": "FeatureCollection", "features": features}),
            encoding="utf-8",
        )
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp_pmtiles, out_path)
    except Exception:
        tmp_pmtiles.unlink(missing_ok=True)
        raise
    finally:
        tmp_geojson.unlink(missing_ok=True)

    return out_path
