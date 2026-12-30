"""CV detector registry and SQLite-tracked detector runner."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from terran.cv.contracts import ChangeDetector, DetectorContext, DetectorResult
from terran.cv.tier1_optical import S2OmniCvaDetector
from terran.cv.tier1_sar import S1RtcCusumDetector
from terran.cv.tier2_embeddings import AlphaEarthCosineDetector
from terran.db.repositories import AoiRecord, DetectorRunRecord, TerranRepository

DETECTOR_REGISTRY: dict[str, ChangeDetector] = {
    "s2_omni_cva": S2OmniCvaDetector(),
    "s1_rtc_cusum": S1RtcCusumDetector(),
    "alphaearth_cosine": AlphaEarthCosineDetector(),
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_detector(
    detector_name: str,
    aoi: AoiRecord,
    ctx: DetectorContext,
    repo: TerranRepository,
) -> tuple[DetectorRunRecord, DetectorResult]:
    """Execute a registered ChangeDetector and persist lifecycle status and artifact URIs in SQLite."""
    if detector_name not in DETECTOR_REGISTRY:
        raise KeyError(
            f"Unknown detector {detector_name!r}; registered: {sorted(DETECTOR_REGISTRY)}"
        )

    detector = DETECTOR_REGISTRY[detector_name]
    spec = detector.spec

    if spec.orbit_policy == "separate_orbit_and_catalog":
        if ctx.orbit_direction not in ("ASCENDING", "DESCENDING") or ctx.relative_orbit is None:
            raise ValueError(
                f"Detector {detector_name!r} requires ASCENDING/DESCENDING orbit_direction and "
                f"non-null relative_orbit (got orbit_direction={ctx.orbit_direction!r}, "
                f"relative_orbit={ctx.relative_orbit!r})"
            )

    existing = repo.get_detector_run(ctx.run_id)
    if existing is None:
        repo.create_detector_run(
            DetectorRunRecord(
                run_id=ctx.run_id,
                aoi_id=aoi.aoi_id,
                detector_name=spec.name,
                detector_tier=spec.tier,
                model_version=spec.version,
                source_catalog=ctx.source_catalog,
                orbit_direction=ctx.orbit_direction,
                relative_orbit=ctx.relative_orbit,
                t0_utc=ctx.t0_utc,
                t1_utc=ctx.t1_utc,
                status="running",
                created_at=_utc_now_iso(),
            )
        )
    else:
        repo.update_detector_run(ctx.run_id, "running")

    try:
        result = detector.run(ctx)
    except Exception as exc:
        repo.update_detector_run(
            ctx.run_id,
            "failed",
            metrics_json=json.dumps({"error": str(exc)}, sort_keys=True),
        )
        raise

    repo.update_detector_run(
        ctx.run_id,
        "succeeded",
        mask_cog_uri=str(result.mask_cog_path),
        score_cog_uri=str(result.score_cog_path),
        sar_change_pair_cog_uri=(
            str(result.sar_change_pair_cog_path) if result.sar_change_pair_cog_path is not None else None
        ),
        raw_events_uri=str(result.raw_events_parquet_path),
        metrics_json=json.dumps(result.metrics, sort_keys=True),
    )

    updated = repo.get_detector_run(ctx.run_id)
    assert updated is not None
    return updated, result
