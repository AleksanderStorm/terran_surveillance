"""APScheduler orchestration (Spec §11.1), NVMe disk watchdog, R2 shard hydration, and webhook alerts."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from pydantic import BaseModel, Field

from terran.config import Settings
from terran.correlation.lifecycle import correlate_detector_run, run_deferred_recorrelation
from terran.cv.contracts import DetectorContext
from terran.cv.runner import run_detector
from terran.db.repositories import AlertRecord, CubeSliceRecord, TerranRepository
from terran.db.sqlite import backup_sqlite_db
from terran.eo.stac import discover_stac_items, upsert_stac_geoparquet
from terran.geo_utils import new_uuid7
from terran.traffic.staging import compact_staging_tracks

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class DiskWatchdogResult(BaseModel):
    """Outcome summary returned by run_disk_watchdog()."""

    usage_ratio: float
    warned: bool = False
    evicted_slice_ids: list[str] = Field(default_factory=list)
    alert_id: str | None = None


def dispatch_alert_webhook(alert: AlertRecord, webhook_url: str | None) -> bool:
    """POST warning/critical alert JSON payload to TERRAN_ALERT_WEBHOOK_URL when configured."""
    if not webhook_url or not webhook_url.strip():
        return False
    if alert.severity not in ("warning", "critical"):
        return False

    payload = {
        "alert_id": alert.alert_id,
        "alert_category": alert.alert_category,
        "severity": alert.severity,
        "aoi_id": alert.aoi_id,
        "incident_id": alert.incident_id,
        "event_id": alert.event_id,
        "summary": alert.summary,
        "details": json.loads(alert.details_json) if alert.details_json else None,
        "created_at": alert.created_at,
    }
    try:
        resp = httpx.post(webhook_url.strip(), json=payload, timeout=5.0)
        return resp.is_success
    except httpx.HTTPError as exc:
        logger.warning("Alert webhook POST failed for %s: %s", alert.alert_id, exc)
        return False


def run_disk_watchdog(
    settings: Settings,
    repo: TerranRepository,
    *,
    usage_ratio_override: float | None = None,
    now_utc: datetime | None = None,
) -> DiskWatchdogResult:
    """Check /data disk usage; warn at >=75% and evict >90d R2-synced Zarr shards (DB before unlink) at >=85%."""
    if usage_ratio_override is not None:
        usage_ratio = float(usage_ratio_override)
    else:
        target = settings.data_dir if settings.data_dir.exists() else settings.data_dir.parent
        du = shutil.disk_usage(target)
        usage_ratio = float(du.used / du.total) if du.total > 0 else 0.0

    now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    warned = False
    alert_id: str | None = None
    evicted_ids: list[str] = []

    if usage_ratio >= 0.75:
        warned = True
        severity = "critical" if usage_ratio >= 0.85 else "warning"
        alert = repo.create_alert(
            "system_health",
            severity,
            f"Data volume disk usage at {usage_ratio * 100.0:.1f}%",
            details={"usage_ratio": round(usage_ratio, 4), "data_dir": str(settings.data_dir)},
        )
        alert_id = alert.alert_id
        dispatch_alert_webhook(alert, settings.alert_webhook_url)

    if usage_ratio >= 0.85:
        cutoff_iso = (now - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
        candidates = repo.get_evictable_slices(cutoff_iso, limit=50)
        aoi_slug_cache: dict[str, str] = {}

        for sl in candidates:
            if sl.acquisition_utc >= cutoff_iso:
                continue
            slug = aoi_slug_cache.get(sl.aoi_id)
            if slug is None:
                aoi = repo.get_aoi(sl.aoi_id)
                if aoi is None:
                    continue
                slug = aoi.slug
                aoi_slug_cache[sl.aoi_id] = slug

            # CRITICAL (Spec §11.2): commit local_present=0 in SQLite BEFORE unlinking shard files!
            repo.mark_slice_evicted(sl.slice_id)

            shard_path = settings.cubes_dir / f"{slug}.zarr" / sl.shard_relpath
            if shard_path.is_dir():
                shutil.rmtree(shard_path, ignore_errors=True)
            elif shard_path.exists():
                shard_path.unlink(missing_ok=True)
            evicted_ids.append(sl.slice_id)

    return DiskWatchdogResult(
        usage_ratio=usage_ratio,
        warned=warned,
        evicted_slice_ids=evicted_ids,
        alert_id=alert_id,
    )


def _download_from_r2(remote_key: str, local_target: Path, settings: Settings) -> bool:
    if not (
        settings.r2_endpoint_url
        and settings.r2_bucket
        and settings.r2_access_key_id
        and settings.r2_secret_access_key
    ):
        return False
    import obstore as obs
    from obstore.store import S3Store

    store = S3Store(
        bucket=settings.r2_bucket,
        endpoint=settings.r2_endpoint_url,
        access_key_id=settings.r2_access_key_id,
        secret_access_key=settings.r2_secret_access_key,
        region="auto",
    )
    resp = obs.get(store, remote_key)
    data = bytes(resp.bytes())
    local_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{local_target.name}.", suffix=".tmp", dir=local_target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, local_target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


def hydrate_evicted_slice(
    slice_rec: CubeSliceRecord,
    settings: Settings,
    repo: TerranRepository,
    *,
    downloader: Callable[[str, Path], None] | None = None,
) -> bool:
    """Hydrate a single evicted R2-synced time=1 Zarr shard back to local NVMe and mark local_present=1."""
    if slice_rec.local_present == 1:
        return True
    if slice_rec.r2_synced != 1:
        return False

    aoi = repo.get_aoi(slice_rec.aoi_id)
    if aoi is None:
        return False

    local_target = settings.cubes_dir / f"{aoi.slug}.zarr" / slice_rec.shard_relpath
    remote_key = f"cubes/{aoi.slug}.zarr/{slice_rec.shard_relpath}"

    try:
        if downloader is not None:
            local_target.parent.mkdir(parents=True, exist_ok=True)
            downloader(remote_key, local_target)
        else:
            ok = _download_from_r2(remote_key, local_target, settings)
            if not ok:
                return False
    except Exception as exc:
        logger.warning("Failed to hydrate shard %s: %s", slice_rec.slice_id, exc)
        return False

    if not local_target.exists():
        return False

    repo.mark_slice_hydrated(slice_rec.slice_id, _utc_now_iso())
    return True


def build_scheduler(settings: Settings, repo: TerranRepository) -> AsyncIOScheduler:
    """Build APScheduler instance with all Spec §11.1 jobs guarded by compute_lock and io_lock."""
    scheduler = AsyncIOScheduler(timezone=UTC)
    compute_lock = asyncio.Lock()
    io_lock = asyncio.Lock()
    scheduler.compute_lock = compute_lock  # type: ignore[attr-defined]
    scheduler.io_lock = io_lock  # type: ignore[attr-defined]

    async def _job_registry_mirrors() -> None:
        async with io_lock:
            await asyncio.to_thread(repo.export_registry_mirrors, settings.metadata_dir)

    async def _job_stac_sync() -> None:
        async with io_lock:
            now = datetime.now(UTC)
            start_iso = (now - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
            end_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            for aoi in repo.list_aois(active_only=True):
                try:
                    items = await asyncio.to_thread(
                        discover_stac_items,
                        aoi,
                        start_iso,
                        end_iso,
                        collections=("sentinel-2-c1-l2a",),
                        catalog="earth_search",
                    )
                    if items:
                        await asyncio.to_thread(
                            upsert_stac_geoparquet,
                            items,
                            "earth_search",
                            aoi,
                            settings.stac_items_path,
                        )
                except Exception as exc:
                    logger.warning("Scheduled STAC sync failed for AOI %s: %s", aoi.slug, exc)

    async def _job_daily_cv_and_provisional() -> None:
        async with compute_lock:
            now = datetime.now(UTC)
            t1_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            t0_iso = (now - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
            for aoi in repo.list_aois(active_only=True):
                cube_path = settings.cubes_dir / f"{aoi.slug}.zarr"
                if not cube_path.exists():
                    continue
                run_id = new_uuid7()
                ctx = DetectorContext(
                    run_id=run_id,
                    aoi_id=aoi.aoi_id,
                    aoi_slug=aoi.slug,
                    metric_crs=aoi.metric_crs,
                    zarr_uri=str(cube_path),
                    source_catalog="earth_search",
                    orbit_direction="OPTICAL",
                    relative_orbit=None,
                    t0_utc=t0_iso,
                    t1_utc=t1_iso,
                    output_dir=settings.detections_dir / aoi.slug / run_id,
                    params={},
                )
                try:
                    run_rec, _ = await asyncio.to_thread(run_detector, "s2_omni_cva", aoi, ctx, repo)
                    if run_rec.status == "succeeded":
                        await asyncio.to_thread(
                            correlate_detector_run, run_rec.run_id, settings, repo, mode="provisional"
                        )
                except Exception as exc:
                    logger.warning("Scheduled CV run failed for AOI %s: %s", aoi.slug, exc)

    async def _job_deferred_recorrelation() -> None:
        async with compute_lock:
            await asyncio.to_thread(run_deferred_recorrelation, settings, repo)

    async def _job_nightly_compaction() -> None:
        async with compute_lock:
            await asyncio.to_thread(compact_staging_tracks, settings, "ais")
            await asyncio.to_thread(compact_staging_tracks, settings, "adsb")

    async def _job_nightly_backup() -> None:
        async with io_lock:
            await asyncio.to_thread(backup_sqlite_db, settings.sqlite_path, settings.backups_dir)
            await asyncio.to_thread(run_disk_watchdog, settings, repo)

    async def _job_disk_watchdog() -> None:
        async with io_lock:
            await asyncio.to_thread(run_disk_watchdog, settings, repo)

    scheduler.add_job(
        _job_registry_mirrors,
        CronTrigger(minute=10, timezone=UTC),
        id="registry_mirror_refresh",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _job_stac_sync,
        CronTrigger(hour="*/6", minute=0, timezone=UTC),
        id="stac_sync_and_cube_update",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _job_daily_cv_and_provisional,
        CronTrigger(hour=3, minute=30, timezone=UTC),
        id="daily_cv_and_provisional_correlation",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _job_deferred_recorrelation,
        CronTrigger(minute=40, timezone=UTC),
        id="deferred_final_recorrelation",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _job_nightly_compaction,
        CronTrigger(hour=2, minute=0, timezone=UTC),
        id="nightly_parquet_compaction",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _job_nightly_backup,
        CronTrigger(hour=2, minute=45, timezone=UTC),
        id="nightly_backup_and_r2_sync",
        replace_existing=True,
        max_instances=1,
    )
    scheduler.add_job(
        _job_disk_watchdog,
        CronTrigger(minute=5, timezone=UTC),
        id="hourly_disk_watchdog",
        replace_existing=True,
        max_instances=1,
    )
    return scheduler
