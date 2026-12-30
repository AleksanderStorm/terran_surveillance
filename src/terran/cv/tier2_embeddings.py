"""Tier 2 AlphaEarth cosine detector, deterministic spatial split, SampleManifest export, and sklearn probe."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import h3
import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from pyproj import Transformer
from scipy.ndimage import binary_opening
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from terran.config import Settings, allowed_license_tiers
from terran.cv.contracts import (
    DetectorContext,
    DetectorResult,
    DetectorSpec,
    cube_grid_transform_and_elev,
    open_cube_root,
    vectorize_change_mask,
    write_cog,
)
from terran.db.repositories import AoiRecord, TerranRepository
from terran.geo_utils import h3_uint64_to_hex, write_geoparquet_1_1

_ALPHAEARTH_NODATA = -128

_GEO_KEYS: frozenset[str] = frozenset(
    {
        "dominant_bedrock_en",
        "dominant_quaternary_en",
        "dominant_seabed_en",
        "overlapping_geohazards",
        "nearest_fault_m",
        "nearby_line_types_250m",
    }
)
_TRAFFIC_KEYS: frozenset[str] = frozenset(
    {
        "unique_vessels",
        "nearest_vessel_m",
        "workboat_or_dredger_present",
        "loitering_vessels",
        "unique_low_alt_aircraft",
        "helicopter_present",
        "landed_aircraft_present",
        "low_nic_jamming_pings",
        "any_privacy_filtered_source",
        "any_gnss_anomaly",
    }
)

SAMPLE_MANIFEST_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("aoi_id", pa.string(), nullable=False),
        pa.field("incident_id", pa.string(), nullable=False),
        pa.field("t0_utc", pa.string(), nullable=False),
        pa.field("t1_utc", pa.string(), nullable=False),
        pa.field("source_catalog", pa.string(), nullable=False),
        pa.field("orbit_direction", pa.string(), nullable=False),
        pa.field("relative_orbit", pa.int32(), nullable=True),
        pa.field("zarr_uri", pa.string(), nullable=False),
        pa.field("stac_refs_json", pa.string(), nullable=False),
        pa.field("tile_bounds_metric", pa.string(), nullable=False),
        pa.field("h3_r6", pa.uint64(), nullable=False),
        pa.field("h3_r8", pa.uint64(), nullable=False),
        pa.field("geology_context_json", pa.string(), nullable=False),
        pa.field("traffic_context_json", pa.string(), nullable=False),
        pa.field("tier1_features_json", pa.string(), nullable=False),
        pa.field("review_status", pa.string(), nullable=False),
        pa.field("true_label", pa.string(), nullable=True),
        pa.field("source_license_tiers_json", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
    ]
)


def compute_spatial_split(h3_r6: int) -> Literal["train", "val", "test"]:
    """Assign deterministic spatial-block split via xxhash64(str(h3_r6)) % 10 (70/20/10)."""
    bucket = xxhash.xxh64_intdigest(str(int(h3_r6)).encode("utf-8")) % 10
    if bucket <= 6:
        return "train"
    if bucket <= 8:
        return "val"
    return "test"


class AlphaEarthCosineDetector:
    """Tier 2 zero-inference 10 m 64-D AlphaEarth annual embedding cosine-distance detector."""

    spec: DetectorSpec = DetectorSpec(
        name="alphaearth_cosine",
        tier=2,
        version="1.0.0",
        required_modalities=("alphaearth",),
        orbit_policy="multimodal_fused",
        requires_gpu=False,
        license_tier="PERMISSIVE",
    )

    def run(self, ctx: DetectorContext) -> DetectorResult:
        t_start = time.perf_counter()
        root = open_cube_root(ctx.zarr_uri)
        if "alphaearth" not in root:
            raise ValueError(f"Missing /alphaearth array in cube {ctx.zarr_uri}")

        ae_arr = root["alphaearth"]
        n_years, dims, height, width = ae_arr.shape
        if n_years < 2 or dims != 64:
            raise ValueError(
                f"alphaearth_cosine requires >=2 annual 64-D slices, got shape {ae_arr.shape}"
            )
        years = [int(y) for y in ae_arr.attrs.get("years", list(range(n_years)))]

        req_y0 = int(ctx.t0_utc[:4]) if len(ctx.t0_utc) >= 4 and ctx.t0_utc[:4].isdigit() else None
        req_y1 = int(ctx.t1_utc[:4]) if len(ctx.t1_utc) >= 4 and ctx.t1_utc[:4].isdigit() else None
        if req_y0 in years and req_y1 in years and req_y0 != req_y1:
            idx0 = years.index(req_y0)
            idx1 = years.index(req_y1)
        else:
            idx0, idx1 = n_years - 2, n_years - 1

        y0, y1 = years[idx0], years[idx1]
        t0_effective = f"{y0:04d}-01-01T00:00:00Z"
        t1_effective = f"{y1:04d}-01-01T00:00:00Z"

        e0_raw = np.asarray(ae_arr[idx0], dtype=np.int8)
        e1_raw = np.asarray(ae_arr[idx1], dtype=np.int8)

        e0 = e0_raw.astype(np.float32)
        e1 = e1_raw.astype(np.float32)
        norm0 = np.linalg.norm(e0, axis=0)
        norm1 = np.linalg.norm(e1, axis=0)

        valid = (
            np.all(e0_raw != _ALPHAEARTH_NODATA, axis=0)
            & np.all(e1_raw != _ALPHAEARTH_NODATA, axis=0)
            & (norm0 > 0.0)
            & (norm1 > 0.0)
        )

        safe_n0 = np.where(valid, norm0, 1.0)
        safe_n1 = np.where(valid, norm1, 1.0)
        dot = np.sum((e0 / safe_n0[np.newaxis, :, :]) * (e1 / safe_n1[np.newaxis, :, :]), axis=0)
        cos_dist = np.clip(1.0 - dot, 0.0, 2.0).astype(np.float32)

        cos_thresh = float(ctx.params.get("cosine_threshold", 0.35))
        min_area_m2 = float(ctx.params.get("min_area_m2", 300.0))

        score_f32 = np.full((height, width), np.nan, dtype=np.float32)
        mask_u8 = np.full((height, width), 255, dtype=np.uint8)
        if np.any(valid):
            score_f32[valid] = np.clip(cos_dist[valid], 0.0, 1.0)
            cand = (cos_dist > cos_thresh) & valid
            opened = binary_opening(cand, structure=np.ones((3, 3), dtype=bool)) & valid
            mask_u8[valid] = 0
            mask_u8[opened] = 1

        transform, static_elev = cube_grid_transform_and_elev(root, height, width)
        output_dir = Path(ctx.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        score_path = output_dir / "change_score.tif"
        mask_path = output_dir / "change_mask.tif"
        raw_events_path = output_dir / "raw_events.parquet"

        write_cog(score_f32, score_path, transform, ctx.metric_crs, nodata=np.nan)
        write_cog(mask_u8, mask_path, transform, ctx.metric_crs, nodata=255)

        raw_tbl = vectorize_change_mask(
            mask_u8,
            score_f32,
            transform,
            ctx.metric_crs,
            run_id=ctx.run_id,
            aoi_id=ctx.aoi_id,
            detector_name=self.spec.name,
            t0_utc=t0_effective,
            t1_utc=t1_effective,
            orbit_direction=ctx.orbit_direction,
            static_elev=static_elev,
            min_area_m2=min_area_m2,
        )
        write_geoparquet_1_1(raw_tbl, raw_events_path)

        mean_cos = float(np.mean(cos_dist[valid])) if np.any(valid) else 0.0
        return DetectorResult(
            score_cog_path=score_path,
            mask_cog_path=mask_path,
            raw_events_parquet_path=raw_events_path,
            sar_change_pair_cog_path=None,
            embeddings_parquet_path=None,
            metrics={
                "year_t0": y0,
                "year_t1": y1,
                "mean_cosine_distance": round(mean_cos, 6),
                "event_count": int(raw_tbl.num_rows),
                "runtime_s": round(time.perf_counter() - t_start, 4),
            },
        )


def export_sample_manifest(
    aoi: AoiRecord,
    repo: TerranRepository,
    settings: Settings,
) -> Path:
    """Export reviewed, license-compliant HITL events to /data/detections/manifests/<aoi_slug>_samples.parquet."""
    allowed_tiers = {str(t) for t in allowed_license_tiers(settings.license_profile)}
    runs_by_id = {r.run_id: r for r in repo.list_detector_runs(aoi_id=aoi.aoi_id)}
    events = repo.list_review_events(aoi_id=aoi.aoi_id)

    transformer = Transformer.from_crs("OGC:CRS84", aoi.metric_crs, always_xy=True)
    half_tile_m = 128.0 * float(aoi.grid_res_m)
    zarr_uri = str(settings.cubes_dir / f"{aoi.slug}.zarr")

    rows: dict[str, list[Any]] = {field.name: [] for field in SAMPLE_MANIFEST_SCHEMA}

    for ev in events:
        if ev.review_status == "unreviewed":
            continue
        ev_tiers = set(json.loads(ev.source_license_tiers_json))
        if ev_tiers and not ev_tiers.issubset(allowed_tiers):
            continue

        run = runs_by_id.get(ev.run_id)
        source_catalog = run.source_catalog if run is not None else "unknown"
        orbit_direction = run.orbit_direction if run is not None else "FUSED"
        relative_orbit = run.relative_orbit if run is not None else None

        cx, cy = transformer.transform(ev.centroid_lon, ev.centroid_lat)
        tile_bounds = [
            round(float(cx - half_tile_m), 2),
            round(float(cy - half_tile_m), 2),
            round(float(cx + half_tile_m), 2),
            round(float(cy + half_tile_m), 2),
        ]

        h3_r6 = h3.str_to_int(h3.cell_to_parent(h3_uint64_to_hex(ev.h3_r8), 6))
        split = compute_spatial_split(h3_r6)

        corr_summary = json.loads(ev.correlation_summary_json) if ev.correlation_summary_json else {}
        caveats = json.loads(ev.caveat_flags_json) if ev.caveat_flags_json else {}

        geo_ctx = {k: v for k, v in corr_summary.items() if k in _GEO_KEYS}
        traffic_ctx = {k: v for k, v in corr_summary.items() if k in _TRAFFIC_KEYS}

        tier1_feats: dict[str, float] = {
            "confidence": float(ev.confidence),
            "area_m2": float(ev.area_m2),
            "event_elev_m": float(ev.event_elev_m),
            "centroid_lon": float(ev.centroid_lon),
            "centroid_lat": float(ev.centroid_lat),
        }
        for k, v in corr_summary.items():
            if isinstance(v, bool):
                tier1_feats[f"corr_{k}"] = 1.0 if v else 0.0
            elif isinstance(v, (int, float)) and np.isfinite(v):
                tier1_feats[f"corr_{k}"] = float(v)
        for k, v in caveats.items():
            if isinstance(v, bool):
                tier1_feats[f"caveat_{k}"] = 1.0 if v else 0.0

        rows["sample_id"].append(ev.event_id)
        rows["aoi_id"].append(aoi.aoi_id)
        rows["incident_id"].append(ev.incident_id)
        rows["t0_utc"].append(ev.t0_utc)
        rows["t1_utc"].append(ev.t1_utc)
        rows["source_catalog"].append(source_catalog)
        rows["orbit_direction"].append(orbit_direction)
        rows["relative_orbit"].append(relative_orbit)
        rows["zarr_uri"].append(zarr_uri)
        rows["stac_refs_json"].append("[]")
        rows["tile_bounds_metric"].append(json.dumps(tile_bounds))
        rows["h3_r6"].append(h3_r6)
        rows["h3_r8"].append(ev.h3_r8)
        rows["geology_context_json"].append(json.dumps(geo_ctx, sort_keys=True))
        rows["traffic_context_json"].append(json.dumps(traffic_ctx, sort_keys=True))
        rows["tier1_features_json"].append(json.dumps(tier1_feats, sort_keys=True))
        rows["review_status"].append(ev.review_status)
        rows["true_label"].append(ev.true_label)
        rows["source_license_tiers_json"].append(ev.source_license_tiers_json)
        rows["split"].append(split)

    arrays = [pa.array(rows[f.name], type=f.type) for f in SAMPLE_MANIFEST_SCHEMA]
    table = pa.Table.from_arrays(arrays, schema=SAMPLE_MANIFEST_SCHEMA)

    out_path = settings.manifests_dir / f"{aoi.slug}_samples.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path, compression="zstd", compression_level=3)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return out_path


def train_tier2_probe(
    manifest_path: Path,
    model_out_path: Path,
    min_labels: int = 25,
) -> dict[str, Any]:
    """Train a binary sklearn LogisticRegression probe from a SampleManifest Parquet file."""
    table = pq.read_table(Path(manifest_path))
    records = table.to_pylist()

    feature_dicts: list[dict[str, float]] = []
    labels: list[int] = []

    for row in records:
        status = row.get("review_status")
        if status == "confirmed_change":
            y = 1
        elif status in ("false_positive", "seasonal_artifact"):
            y = 0
        else:
            continue

        raw_feats = json.loads(row.get("tier1_features_json") or "{}")
        numeric: dict[str, float] = {}
        for k, v in raw_feats.items():
            if isinstance(v, bool):
                numeric[str(k)] = 1.0 if v else 0.0
            elif isinstance(v, (int, float)) and np.isfinite(v):
                numeric[str(k)] = float(v)
        feature_dicts.append(numeric)
        labels.append(y)

    if len(labels) < min_labels:
        raise ValueError(
            f"Insufficient labeled samples ({len(labels)}) to train Tier 2 probe; min_labels={min_labels}"
        )
    if len(set(labels)) < 2:
        raise ValueError("Training Tier 2 probe requires at least one positive and one negative label")

    feature_names = sorted({k for d in feature_dicts for k in d})
    if not feature_names:
        raise ValueError("SampleManifest contains no numeric tier1_features_json values")

    x_mat = np.array(
        [[d.get(name, 0.0) for name in feature_names] for d in feature_dicts],
        dtype=np.float64,
    )
    y_vec = np.array(labels, dtype=np.int64)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    clf.fit(x_mat, y_vec)
    train_acc = float(accuracy_score(y_vec, clf.predict(x_mat)))

    target = Path(model_out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        joblib.dump(
            {
                "model": clf,
                "feature_names": feature_names,
                "version": "1.0.0",
            },
            tmp_path,
        )
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    n_pos = int(np.sum(y_vec == 1))
    return {
        "n_samples": int(len(y_vec)),
        "n_positive": n_pos,
        "n_negative": int(len(y_vec) - n_pos),
        "train_accuracy": train_acc,
        "feature_names": feature_names,
        "model_path": str(target),
    }
