"""FastAPI backend implementing all 8 Spec §10.3 endpoints, GeoArrow IPC tracks, and shard hydration."""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import BackgroundTasks, FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from shapely import wkb
from shapely.geometry import mapping

from terran.api.arrow_tracks import build_tracks_arrow_ipc
from terran.api.scheduler import build_scheduler, hydrate_evicted_slice, run_disk_watchdog
from terran.config import LicenseProfile, Settings
from terran.correlation.engine import interpolate_overpass_pattern3
from terran.correlation.lifecycle import recorrelate_for_license_profile, run_deferred_recorrelation
from terran.cv.tier2_embeddings import export_sample_manifest
from terran.db.duckdb_client import open_duckdb, read_tracks
from terran.db.repositories import (
    AoiRecord,
    CubeSliceRecord,
    DetectorRunRecord,
    TerranRepository,
)
from terran.db.sqlite import backup_sqlite_db, init_sqlite_db
from terran.traffic.staging import compact_staging_tracks


class CreateAoiRequest(BaseModel):
    slug: str
    name: str
    bbox: tuple[float, float, float, float]
    region_profile: Literal["nordic", "global"] = "nordic"
    grid_res_m: float = 10.0


class UpdateAoiRequest(BaseModel):
    name: str | None = None
    active: bool | None = None


class ReviewVerdictRequest(BaseModel):
    review_status: Literal[
        "unreviewed", "confirmed_change", "false_positive", "seasonal_artifact", "needs_followup"
    ]
    true_label: str | None = None
    reviewer_notes: str | None = None


class TriggerJobRequest(BaseModel):
    job_type: str
    aoi_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    execute_sync: bool = False


def _parse_iso_utc(val: str) -> datetime:
    text = val.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def _to_container_data_path(raw_uri: str, settings: Settings) -> str:
    """Translate local settings.data_dir paths to container-relative /data/... paths for TiTiler."""
    path = Path(raw_uri)
    try:
        rel = path.resolve().relative_to(settings.data_dir.resolve())
        return f"/data/{rel.as_posix()}"
    except ValueError:
        return raw_uri


def _slice_matches_run(sl: CubeSliceRecord, run: DetectorRunRecord) -> bool:
    group = sl.sensor_group.lower()
    if run.orbit_direction in ("ASCENDING", "DESCENDING") and run.relative_orbit is not None:
        short_dir = "asc" if run.orbit_direction == "ASCENDING" else "desc"
        expected = f"s1_rtc/{run.source_catalog}/{short_dir}_rel{run.relative_orbit:03d}".lower()
        return group == expected
    if run.orbit_direction == "OPTICAL":
        return group.startswith("s2_l2a")
    if run.detector_name == "alphaearth_cosine":
        return group.startswith("alphaearth")
    return True


def _build_preview_chips(
    run: DetectorRunRecord,
    aoi: AoiRecord,
    settings: Settings,
) -> dict[str, str]:
    chips: dict[str, str] = {}
    if run.sar_change_pair_cog_uri:
        cog_url = quote(_to_container_data_path(run.sar_change_pair_cog_uri, settings), safe="/:")
        chips["sar_change_rgb"] = f"/cog/preview.png?url={cog_url}&algorithm=sar_change_rgb&pol=vv"
    else:
        fallback_sar = settings.detections_dir / aoi.slug / run.run_id / "sar_change_pair.tif"
        if fallback_sar.exists():
            cog_url = quote(_to_container_data_path(str(fallback_sar), settings), safe="/:")
            chips["sar_change_rgb"] = f"/cog/preview.png?url={cog_url}&algorithm=sar_change_rgb&pol=vv"

    if run.score_cog_uri:
        score_url = quote(_to_container_data_path(run.score_cog_uri, settings), safe="/:")
        chips["change_score"] = f"/cog/preview.png?url={score_url}&colormap_name=inferno&rescale=0,1"

    if run.mask_cog_uri:
        mask_url = quote(_to_container_data_path(run.mask_cog_uri, settings), safe="/:")
        chips["change_mask"] = f"/cog/preview.png?url={mask_url}"

    return chips


def _aoi_to_dict(aoi: AoiRecord) -> dict[str, Any]:
    data = aoi.model_dump()
    data["bbox"] = list(aoi.bbox)
    data["h3_r5_cells"] = aoi.h3_r5_cells
    return data


def create_app(
    settings: Settings | None = None,
    *,
    start_scheduler: bool = False,
) -> FastAPI:
    """Create the Terran Surveillance FastAPI application exposing all Spec §10.3 endpoints."""
    cfg = settings if settings is not None else Settings()
    if settings is not None:
        cfg.ensure_data_dirs()
        init_sqlite_db(cfg.sqlite_path)
    repo = TerranRepository(cfg.sqlite_path)
    scheduler = build_scheduler(cfg, repo)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        init_sqlite_db(cfg.sqlite_path)
        if start_scheduler:
            scheduler.start()
        try:
            yield
        finally:
            if start_scheduler and scheduler.running:
                scheduler.shutdown(wait=False)

    app = FastAPI(title="Terran Surveillance API", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.repo = repo
    app.state.scheduler = scheduler

    # ------------------------------------------------------------- AOIs

    @app.get("/api/v1/aois")
    def list_aois(active_only: bool = False) -> list[dict[str, Any]]:
        return [_aoi_to_dict(a) for a in repo.list_aois(active_only=active_only)]

    @app.post("/api/v1/aois", status_code=201)
    def create_aoi(body: CreateAoiRequest) -> dict[str, Any]:
        try:
            rec = repo.create_aoi(
                body.slug,
                body.name,
                body.bbox,
                region_profile=body.region_profile,
                grid_res_m=body.grid_res_m,
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail=f"AOI slug already exists: {body.slug}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _aoi_to_dict(rec)

    @app.patch("/api/v1/aois/{aoi_id}")
    def patch_aoi(aoi_id: str, body: UpdateAoiRequest) -> dict[str, Any]:
        updated = repo.update_aoi(aoi_id, name=body.name, active=body.active)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"AOI not found: {aoi_id}")
        return _aoi_to_dict(updated)

    # ------------------------------------------------ Incidents & Events

    @app.get("/api/v1/incidents")
    def list_incidents(
        aoi_id: str | None = None,
        status: str | None = None,
        format: Literal["json", "geojson"] = "json",
    ) -> Any:
        rows = repo.list_incidents(aoi_id=aoi_id, status=status)
        if format == "geojson":
            features = []
            for inc in rows:
                props = inc.model_dump(exclude={"geom_wkb"})
                props["corroborating_sensors"] = json.loads(inc.corroborating_sensors_json)
                props["source_license_tiers"] = json.loads(inc.source_license_tiers_json)
                features.append(
                    {
                        "type": "Feature",
                        "id": inc.incident_id,
                        "properties": props,
                        "geometry": mapping(wkb.loads(inc.geom_wkb)),
                    }
                )
            return {"type": "FeatureCollection", "features": features}
        return [
            {
                **inc.model_dump(exclude={"geom_wkb"}),
                "corroborating_sensors": json.loads(inc.corroborating_sensors_json),
                "source_license_tiers": json.loads(inc.source_license_tiers_json),
            }
            for inc in rows
        ]

    @app.get("/api/v1/events")
    def list_events(
        aoi_id: str | None = None,
        review_status: str | None = None,
        correlation_status: str | None = None,
        detector_name: str | None = None,
        min_confidence: float | None = None,
        t0: str | None = None,
        t1: str | None = None,
        format: Literal["json", "geojson"] = "json",
    ) -> Any:
        rows = repo.list_review_events(
            aoi_id=aoi_id,
            review_status=review_status,
            correlation_status=correlation_status,
            detector_name=detector_name,
            min_confidence=min_confidence,
            t0_utc=t0,
            t1_utc=t1,
        )
        if format == "geojson":
            return {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": ev.event_id,
                        "properties": ev.model_dump(),
                        "geometry": {
                            "type": "Point",
                            "coordinates": [ev.centroid_lon, ev.centroid_lat],
                        },
                    }
                    for ev in rows
                ],
            }
        return [ev.model_dump() for ev in rows]

    @app.get("/api/v1/events/{event_id}/context")
    def get_event_context(event_id: str, background_tasks: BackgroundTasks) -> Any:
        ev = repo.get_review_event(event_id)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event not found: {event_id}")
        run = repo.get_detector_run(ev.run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Detector run not found: {ev.run_id}")
        aoi = repo.get_aoi(ev.aoi_id)
        if aoi is None:
            raise HTTPException(status_code=404, detail=f"AOI not found: {ev.aoi_id}")

        # Review Focus #5: evicted R2-synced shard must return HTTP 202 hydrating (never silent nodata/500).
        evicted_slices = [
            sl
            for sl in repo.list_cube_slices(aoi_id=ev.aoi_id)
            if sl.local_present == 0
            and sl.r2_synced == 1
            and (_slice_matches_run(sl, run) or (ev.t0_utc <= sl.acquisition_utc <= ev.t1_utc))
        ]
        if evicted_slices:
            repo.create_job(
                "hydrate_shard",
                {"event_id": event_id, "slice_ids": [s.slice_id for s in evicted_slices]},
                aoi_id=ev.aoi_id,
            )
            for sl in evicted_slices:
                background_tasks.add_task(hydrate_evicted_slice, sl, cfg, repo)
            return JSONResponse(
                status_code=202,
                content={
                    "status": "hydrating",
                    "retry_after_s": 5,
                    "slice_ids": [s.slice_id for s in evicted_slices],
                },
            )

        if ev.overpass_matches_json is not None:
            overpass_matches = json.loads(ev.overpass_matches_json)
        else:
            with closing(open_duckdb(cfg, load_h3=True)) as con:
                overpass_matches = interpolate_overpass_pattern3(
                    con,
                    aoi,
                    cfg,
                    t_sat_utc=ev.t1_utc,
                    event_lon=ev.centroid_lon,
                    event_lat=ev.centroid_lat,
                    license_profile=cfg.license_profile,
                )

        return {
            "event": ev.model_dump(),
            "run": run.model_dump(),
            "aoi": _aoi_to_dict(aoi),
            "correlation_summary": (
                json.loads(ev.correlation_summary_json) if ev.correlation_summary_json else {}
            ),
            "caveat_flags": json.loads(ev.caveat_flags_json),
            "overpass_matches": overpass_matches,
            "source_license_tiers": json.loads(ev.source_license_tiers_json),
            "preview_chips": _build_preview_chips(run, aoi, cfg),
        }

    @app.patch("/api/v1/events/{event_id}/review")
    def patch_event_review(event_id: str, body: ReviewVerdictRequest) -> dict[str, Any]:
        try:
            updated = repo.record_review_verdict(
                event_id,
                body.review_status,
                body.true_label,
                body.reviewer_notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return updated.model_dump()

    # ---------------------------------------------- GeoArrow IPC tracks

    @app.get("/api/v1/tracks/arrow")
    def get_tracks_arrow(
        aoi_id: str,
        domain: Literal["ais", "adsb"],
        t0: str,
        t1: str,
        mode: Literal["points", "trips"] = "points",
        license_profile: LicenseProfile | None = None,
    ) -> Response:
        aoi = repo.get_aoi(aoi_id)
        if aoi is None:
            raise HTTPException(status_code=404, detail=f"AOI not found: {aoi_id}")

        try:
            window_start_s = _parse_iso_utc(t0).timestamp()
            _parse_iso_utc(t1)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid ISO-8601 timestamp: {exc}") from exc

        effective_profile = license_profile or cfg.license_profile
        with closing(open_duckdb(cfg, load_h3=False)) as con:
            tbl = read_tracks(
                con,
                cfg,
                domain,
                start_utc=t0,
                end_utc=t1,
                h3_r5_cells=aoi.h3_r5_cells,
                license_profile=effective_profile,
            )

        payload = build_tracks_arrow_ipc(
            tbl,
            domain,
            mode,
            window_start_s=window_start_s,
            geoid_undulation_m=aoi.geoid_undulation_m,
        )
        return Response(content=payload, media_type="application/vnd.apache.arrow.stream")

    # ----------------------------------------------------- Live traffic WS

    @app.websocket("/api/v1/live/traffic")
    async def ws_live_traffic(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            try:
                import aiohttp

                timeout = aiohttp.ClientTimeout(total=2.0)
                async with (
                    aiohttp.ClientSession(timeout=timeout) as session,
                    session.ws_connect(cfg.collector_ws_url) as upstream,
                ):
                    await websocket.send_json(
                        {"status": "connected", "collector_ws_url": cfg.collector_ws_url}
                    )
                    async for msg in upstream:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await websocket.send_text(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await websocket.send_bytes(msg.data)
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
            except Exception:
                await websocket.send_json(
                    {
                        "status": "collector_unavailable",
                        "collector_ws_url": cfg.collector_ws_url,
                        "frames": [],
                    }
                )
        except WebSocketDisconnect:
            return

    # ----------------------------------------------------------- Alerts

    @app.get("/api/v1/alerts")
    def list_alerts(
        unacked_only: bool = True,
        category: str | None = None,
        severity: str | None = None,
    ) -> list[dict[str, Any]]:
        alerts = repo.list_alerts(unacked_only=unacked_only, category=category)
        if severity is not None:
            alerts = [a for a in alerts if a.severity == severity]
        return [a.model_dump() for a in alerts]

    @app.post("/api/v1/alerts/{alert_id}/ack")
    def ack_alert(alert_id: str) -> dict[str, Any]:
        acked = repo.acknowledge_alert(alert_id)
        if acked is None:
            raise HTTPException(status_code=404, detail=f"Alert not found: {alert_id}")
        return acked.model_dump()

    # -------------------------------------------------- Jobs & Health

    @app.post("/api/v1/jobs/trigger")
    def trigger_job(body: TriggerJobRequest) -> Any:
        job = repo.create_job(body.job_type, body.params, aoi_id=body.aoi_id)
        if not body.execute_sync:
            return JSONResponse(status_code=202, content=job.model_dump())

        repo.update_job_status(job.job_id, "running", attempt=1)
        try:
            artifact_uri: str | None = None
            if body.job_type == "registry_mirrors":
                v_path, _ = repo.export_registry_mirrors(cfg.metadata_dir)
                artifact_uri = str(v_path.parent)
            elif body.job_type == "compact_tracks":
                domain = body.params.get("domain")
                if domain in ("ais", "adsb"):
                    compact_staging_tracks(cfg, domain)
                else:
                    compact_staging_tracks(cfg, "ais")
                    compact_staging_tracks(cfg, "adsb")
                artifact_uri = str(cfg.tracks_compacted_dir)
            elif body.job_type == "recorrelate":
                if "license_profile" in body.params:
                    target_prof = LicenseProfile(body.params["license_profile"])
                    recorrelate_for_license_profile(
                        cfg, repo, target_prof, aoi_slug=body.params.get("aoi_slug")
                    )
                else:
                    run_deferred_recorrelation(cfg, repo)
            elif body.job_type == "backup":
                snap = backup_sqlite_db(cfg.sqlite_path, cfg.backups_dir)
                artifact_uri = str(snap)
            elif body.job_type == "disk_watchdog":
                run_disk_watchdog(cfg, repo)
            elif body.job_type == "manifest_export":
                if not body.aoi_id:
                    raise ValueError("manifest_export requires aoi_id")
                aoi = repo.get_aoi(body.aoi_id)
                if aoi is None:
                    raise KeyError(f"AOI not found: {body.aoi_id}")
                manifest = export_sample_manifest(aoi, repo, cfg)
                artifact_uri = str(manifest)
            else:
                raise ValueError(f"Unsupported synchronous job_type: {body.job_type!r}")
            repo.update_job_status(job.job_id, "succeeded", artifact_uri=artifact_uri)
        except Exception as exc:
            repo.update_job_status(job.job_id, "failed", error_text=str(exc))
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        updated = next(j for j in repo.list_jobs() if j.job_id == job.job_id)
        return updated.model_dump()

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        target = cfg.data_dir if cfg.data_dir.exists() else cfg.data_dir.parent
        du = shutil.disk_usage(target)
        usage_ratio = float(du.used / du.total) if du.total > 0 else 0.0
        return {
            "status": "ok",
            "license_profile": str(cfg.license_profile),
            "disk_usage_ratio": round(usage_ratio, 4),
            "disk_free_gb": round(du.free / (1024**3), 2),
            "active_aois_count": len(repo.list_aois(active_only=True)),
            "unacked_alerts_count": len(repo.list_alerts(unacked_only=True)),
            "collectors": [c.model_dump() for c in repo.list_collector_states()],
        }

    return app


def __getattr__(name: str) -> Any:
    """Support both `uvicorn terran.api.app:create_app --factory` and `uvicorn terran.api.app:app`."""
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
