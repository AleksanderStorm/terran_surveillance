"""Terran Surveillance CLI (`terran`) delegating directly to Tasks 2-11 modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
import uvicorn

from terran.api.app import create_app
from terran.config import LicenseProfile, LicenseTier, Settings
from terran.correlation.lifecycle import correlate_detector_run, recorrelate_for_license_profile
from terran.cv.contracts import DetectorContext
from terran.cv.runner import run_detector
from terran.cv.tier2_embeddings import export_sample_manifest, train_tier2_probe
from terran.db.repositories import AoiRecord, TerranRepository
from terran.db.sqlite import backup_sqlite_db, init_sqlite_db
from terran.eo.cube import ArdCubeBuilder
from terran.eo.stac import discover_stac_items, upsert_stac_geoparquet
from terran.geo_utils import new_uuid7
from terran.geology.etl import GeologySourceSpec, build_geology_pmtiles, run_geology_etl
from terran.traffic.adapters.backfills import ingest_dma_csv_zip, ingest_hais_parquet
from terran.traffic.staging import compact_staging_tracks

app = typer.Typer(
    name="terran",
    help="Terran Surveillance geospatial lakehouse CLI.",
    no_args_is_help=True,
)
aoi_app = typer.Typer(help="Manage monitored Areas of Interest (AOIs).", no_args_is_help=True)
geology_app = typer.Typer(help="Static geology harmonization, ETL, and PMTiles.", no_args_is_help=True)
stac_app = typer.Typer(help="Satellite EO STAC discovery and catalog sync.", no_args_is_help=True)
cube_app = typer.Typer(help="Aligned Zarr v3 ARD cube management.", no_args_is_help=True)
backfill_app = typer.Typer(help="Historical AIS/ADS-B archive ingestion.", no_args_is_help=True)
tracks_app = typer.Typer(help="Traffic staging compaction and maintenance.", no_args_is_help=True)
cv_app = typer.Typer(help="Run Tier 1/2/3 pluggable change detectors.", no_args_is_help=True)
manifest_app = typer.Typer(help="Export HITL SampleManifest Parquet datasets.", no_args_is_help=True)
probe_app = typer.Typer(help="Train lightweight Tier 2 HITL classifiers.", no_args_is_help=True)

app.add_typer(aoi_app, name="aoi")
app.add_typer(geology_app, name="geology")
app.add_typer(stac_app, name="stac")
app.add_typer(cube_app, name="cube")
app.add_typer(backfill_app, name="backfill")
app.add_typer(tracks_app, name="tracks")
app.add_typer(cv_app, name="cv")
app.add_typer(manifest_app, name="manifest")
app.add_typer(probe_app, name="probe")


def _load_settings() -> Settings:
    return Settings()


def _parse_bbox(raw: str) -> tuple[float, float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter("bbox must be 'min_lon,min_lat,max_lon,max_lat'")
    vals = tuple(float(p) for p in parts)
    return (vals[0], vals[1], vals[2], vals[3])


def _require_aoi(repo: TerranRepository, slug: str) -> AoiRecord:
    aoi = repo.get_aoi_by_slug(slug)
    if aoi is None:
        typer.echo(f"Error: AOI slug not found: {slug}", err=True)
        raise typer.Exit(code=1)
    return aoi


@app.command("init")
def cmd_init() -> None:
    """Create canonical /data directories, initialize SQLite WAL schema, and export empty registry mirrors."""
    settings = _load_settings()
    settings.ensure_data_dirs()
    db_path = init_sqlite_db(settings.sqlite_path)
    repo = TerranRepository(db_path)
    repo.export_registry_mirrors(settings.metadata_dir)
    typer.echo(f"Initialized Terran workspace at {settings.data_dir} (SQLite: {db_path})")


@aoi_app.command("add")
def cmd_aoi_add(
    slug: Annotated[str, typer.Argument(help="Unique AOI slug (e.g. narvik-fjord)")],
    bbox: Annotated[str, typer.Option("--bbox", help="min_lon,min_lat,max_lon,max_lat in OGC:CRS84")],
    name: Annotated[str | None, typer.Option("--name", help="Human-readable AOI name")] = None,
    region: Annotated[Literal["nordic", "global"], typer.Option("--region", help="nordic or global")] = "nordic",
    grid_res: Annotated[float, typer.Option("--grid-res", help="Metric grid resolution in meters")] = 10.0,
) -> None:
    """Register a new AOI with auto-selected metric CRS, snapped origin, EGM2008 undulation, and H3 cover."""
    settings = _load_settings()
    settings.ensure_data_dirs()
    init_sqlite_db(settings.sqlite_path)
    repo = TerranRepository(settings.sqlite_path)
    parsed_bbox = _parse_bbox(bbox)
    display_name = name if name else slug.replace("-", " ").replace("_", " ").title()
    rec = repo.create_aoi(slug, display_name, parsed_bbox, region_profile=region, grid_res_m=grid_res)
    typer.echo(
        f"Created AOI {rec.slug} ({rec.aoi_id}) crs={rec.metric_crs} "
        f"origin=({rec.grid_origin_x},{rec.grid_origin_y}) geoid={rec.geoid_undulation_m:.2f}m"
    )


@aoi_app.command("list")
def cmd_aoi_list(
    active_only: Annotated[bool, typer.Option("--active-only", help="List only active AOIs")] = False,
) -> None:
    """List configured AOIs."""
    settings = _load_settings()
    repo = TerranRepository(settings.sqlite_path)
    for aoi in repo.list_aois(active_only=active_only):
        typer.echo(f"{aoi.slug}\t{aoi.aoi_id}\t{aoi.metric_crs}\tactive={aoi.active}")


@geology_app.command("etl")
def cmd_geology_etl(
    source_path: Annotated[Path, typer.Argument(help="Path to input GeoJSON/GPKG/FGDB vector layer")],
    domain: Annotated[
        Literal["bedrock", "quaternary", "seabed_substrate", "geohazard", "bathymetry_zone", "line"],
        typer.Option("--domain", help="Canonical geology domain"),
    ] = "bedrock",
    source_dataset: Annotated[str, typer.Option("--source-dataset", help="Attribution registry key")] = "ngu_berggrunn",
    source_crs: Annotated[str, typer.Option("--source-crs", help="Input CRS")] = "EPSG:25833",
    lith_field: Annotated[str, typer.Option("--lith-field", help="Lithology property name")] = "hovedbergart",
    age_field: Annotated[str | None, typer.Option("--age-field", help="Age property name")] = None,
    line_type_field: Annotated[str | None, typer.Option("--line-type-field", help="Line type property name")] = None,
    clip_coastline: Annotated[Path | None, typer.Option("--clip-coastline", help="Optional coastline mask")] = None,
    pmtiles_out: Annotated[Path | None, typer.Option("--pmtiles-out", help="Optional output PMTiles path")] = None,
) -> None:
    """Run static geology harmonization, ST_Subdivide(256) ETL, and optional PMTiles build."""
    settings = _load_settings()
    settings.ensure_data_dirs()
    spec = GeologySourceSpec(
        path=source_path,
        domain=domain,
        source_dataset=source_dataset,
        source_crs=source_crs,
        license_tier=LicenseTier.PERMISSIVE,
        lith_field=lith_field,
        age_field=age_field,
        line_type_field=line_type_field,
        clip_coastline_path=clip_coastline,
    )
    units_pq, lines_pq = run_geology_etl([spec], settings)
    typer.echo(f"Wrote {units_pq} and {lines_pq}")
    if pmtiles_out is not None:
        pm = build_geology_pmtiles(units_pq, lines_pq, pmtiles_out, settings)
        typer.echo(f"Built PMTiles {pm}")


@stac_app.command("sync")
def cmd_stac_sync(
    aoi_slug: Annotated[str, typer.Argument(help="AOI slug")],
    start: Annotated[str, typer.Option("--start", help="Start UTC ISO-8601 timestamp")],
    end: Annotated[str, typer.Option("--end", help="End UTC ISO-8601 timestamp")],
    catalog: Annotated[
        Literal["earth_search", "planetary_computer", "nasa_opera", "cdse"],
        typer.Option("--catalog", help="STAC catalog identifier"),
    ] = "earth_search",
    collection: Annotated[str, typer.Option("--collection", help="STAC collection name")] = "sentinel-2-c1-l2a",
    max_cloud: Annotated[float | None, typer.Option("--max-cloud", help="Max optical cloud cover %")] = 80.0,
) -> None:
    """Discover EO STAC scenes for an AOI and upsert into local STAC-GeoParquet."""
    settings = _load_settings()
    repo = TerranRepository(settings.sqlite_path)
    aoi = _require_aoi(repo, aoi_slug)
    items = discover_stac_items(
        aoi,
        start,
        end,
        collections=(collection,),
        catalog=catalog,
        max_cloud_cover=max_cloud,
    )
    out = upsert_stac_geoparquet(items, catalog, aoi, settings.stac_items_path)
    typer.echo(f"Synced {len(items)} items from {catalog} into {out}")


@cube_app.command("build")
def cmd_cube_build(
    aoi_slug: Annotated[str, typer.Argument(help="AOI slug")],
) -> None:
    """Initialize or verify the aligned Zarr v3 ARD cube structure for an AOI."""
    settings = _load_settings()
    settings.ensure_data_dirs()
    repo = TerranRepository(settings.sqlite_path)
    aoi = _require_aoi(repo, aoi_slug)
    cube_path = ArdCubeBuilder(settings, repo).ensure_cube_structure(aoi)
    typer.echo(f"Ensured Zarr v3 ARD cube at {cube_path}")


@backfill_app.command("hais")
def cmd_backfill_hais(
    parquet_path: Annotated[Path, typer.Argument(help="Path to Kystverket HAIS Parquet file")],
    aoi: Annotated[str, typer.Option("--aoi", help="Target AOI slug")],
) -> None:
    """Ingest a historical Kystverket HAIS Parquet export scoped to an AOI."""
    settings = _load_settings()
    repo = TerranRepository(settings.sqlite_path)
    aoi_rec = _require_aoi(repo, aoi)
    out = ingest_hais_parquet(parquet_path, aoi_rec, settings)
    typer.echo(f"Ingested HAIS archive to {out}")


@backfill_app.command("dma")
def cmd_backfill_dma(
    zip_path: Annotated[Path, typer.Argument(help="Path to DMA daily AIS CSV zip file")],
    aoi: Annotated[str, typer.Option("--aoi", help="Target AOI slug")],
) -> None:
    """Ingest a historical Danish Maritime Authority AIS CSV zip scoped to an AOI."""
    settings = _load_settings()
    repo = TerranRepository(settings.sqlite_path)
    aoi_rec = _require_aoi(repo, aoi)
    out = ingest_dma_csv_zip(zip_path, aoi_rec, settings)
    typer.echo(f"Ingested DMA archive to {out}")


@tracks_app.command("compact")
def cmd_tracks_compact(
    domain: Annotated[Literal["ais", "adsb", "all"], typer.Option("--domain", help="ais, adsb, or all")] = "all",
    keep_staging: Annotated[bool, typer.Option("--keep-staging", help="Retain staging files after compaction")] = False,
) -> None:
    """Compact hourly staging GeoParquet into Hilbert-sorted Hive-partitioned GeoParquet 1.1."""
    settings = _load_settings()
    domains: tuple[Literal["ais", "adsb"], ...] = ("ais", "adsb") if domain == "all" else (domain,)
    stats = {d: compact_staging_tracks(settings, d, unlink_staging=not keep_staging) for d in domains}
    typer.echo(json.dumps(stats, sort_keys=True))


@cv_app.command("run")
def cmd_cv_run(
    aoi_slug: Annotated[str, typer.Argument(help="AOI slug")],
    detector: Annotated[
        str, typer.Option("--detector", help="Detector name (s2_omni_cva|s1_rtc_cusum|alphaearth_cosine)")
    ],
    t0: Annotated[str, typer.Option("--t0", help="Window start ISO-8601 UTC")],
    t1: Annotated[str, typer.Option("--t1", help="Window end ISO-8601 UTC")],
    source_catalog: Annotated[str, typer.Option("--source-catalog", help="Source EO catalog")] = "planetary_computer",
    orbit: Annotated[
        Literal["ASCENDING", "DESCENDING", "OPTICAL", "FUSED"],
        typer.Option("--orbit", help="Orbit direction / modality"),
    ] = "OPTICAL",
    relative_orbit: Annotated[int | None, typer.Option("--relative-orbit", help="SAR relative orbit number")] = None,
    correlate: Annotated[
        bool, typer.Option("--correlate/--no-correlate", help="Run provisional correlation after CV")
    ] = True,
) -> None:
    """Execute a registered change detector on an AOI's Zarr v3 ARD cube."""
    settings = _load_settings()
    repo = TerranRepository(settings.sqlite_path)
    aoi = _require_aoi(repo, aoi_slug)
    run_id = new_uuid7()
    ctx = DetectorContext(
        run_id=run_id,
        aoi_id=aoi.aoi_id,
        aoi_slug=aoi.slug,
        metric_crs=aoi.metric_crs,
        zarr_uri=str(settings.cubes_dir / f"{aoi.slug}.zarr"),
        source_catalog=source_catalog,
        orbit_direction=orbit,
        relative_orbit=relative_orbit,
        t0_utc=t0,
        t1_utc=t1,
        output_dir=settings.detections_dir / aoi.slug / run_id,
        params={},
    )
    run_rec, result = run_detector(detector, aoi, ctx, repo)
    if correlate and run_rec.status == "succeeded":
        correlate_detector_run(run_rec.run_id, settings, repo, mode="provisional")
    typer.echo(f"Run {run_rec.run_id} status={run_rec.status} raw_events={result.raw_events_parquet_path}")


@app.command("re-correlate")
def cmd_recorrelate(
    license_profile: Annotated[
        LicenseProfile,
        typer.Option("--license-profile", help="Target TERRAN_LICENSE_PROFILE"),
    ],
    aoi: Annotated[str | None, typer.Option("--aoi", help="Optional AOI slug filter")] = None,
) -> None:
    """Re-correlate runs strictly under target TERRAN_LICENSE_PROFILE (Spec §6.5)."""
    settings = _load_settings()
    repo = TerranRepository(settings.sqlite_path)
    count = recorrelate_for_license_profile(settings, repo, license_profile, aoi_slug=aoi)
    typer.echo(f"Re-correlated {count} run(s) under license_profile={license_profile.value}")


@manifest_app.command("export")
def cmd_manifest_export(
    aoi_slug: Annotated[str, typer.Argument(help="AOI slug")],
) -> None:
    """Export HITL-labeled review events to SampleManifest Parquet."""
    settings = _load_settings()
    repo = TerranRepository(settings.sqlite_path)
    aoi = _require_aoi(repo, aoi_slug)
    out = export_sample_manifest(aoi, repo, settings)
    typer.echo(f"Exported sample manifest to {out}")


@probe_app.command("train")
def cmd_probe_train(
    manifest_path: Annotated[Path, typer.Argument(help="Path to SampleManifest Parquet")],
    out: Annotated[Path, typer.Option("--out", help="Output joblib model path")],
    min_labels: Annotated[int, typer.Option("--min-labels", help="Minimum labeled HITL samples")] = 25,
) -> None:
    """Train a lightweight scikit-learn Tier 2 probe classifier from a SampleManifest."""
    metrics = train_tier2_probe(manifest_path, out, min_labels=min_labels)
    typer.echo(json.dumps(metrics, sort_keys=True))


@app.command("backup")
def cmd_backup(
    retain_days: Annotated[int, typer.Option("--retain-days", help="Snapshot retention window in days")] = 7,
) -> None:
    """Create a WAL-safe SQLite online .backup snapshot and prune old backups."""
    settings = _load_settings()
    snap = backup_sqlite_db(settings.sqlite_path, settings.backups_dir, retain_days=retain_days)
    typer.echo(f"Created SQLite online backup: {snap}")


@app.command("serve")
def cmd_serve(
    host: Annotated[str, typer.Option("--host", help="Bind host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port")] = 8000,
    scheduler: Annotated[bool, typer.Option("--scheduler/--no-scheduler", help="Enable APScheduler")] = True,
) -> None:
    """Launch the Terran Surveillance FastAPI + APScheduler server."""
    settings = _load_settings()
    fastapi_app = create_app(settings, start_scheduler=scheduler)
    uvicorn.run(fastapi_app, host=host, port=port)
