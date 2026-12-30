# Terran Surveillance Phase 0 & Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans (or coordinated `/swarm` wave execution) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver the complete Phase 0 (Foundation & Static Context) and Phase 1 (Traffic Collectors, Zarr v3 ARD Cubes, Tier 1/2 CV, DuckDB Correlation, FastAPI/Arrow-IPC, CLI & Marimo/Lonboard Triage UI) vertical slice for `terran_surveillance`.

**Architecture:** Ultra-Lean File-First Hybrid Lakehouse (`Approach A`, `Rust Depth 1`) on a single NVMe VPS: SQLite (WAL) stores operational metadata/registries/incidents/alerts, DuckDB 2.0 Spatial queries GeoParquet 1.1 and `ST_Subdivide(256)` geology directly off `/data`, Zarr v3 (`time=1` shards) stores aligned metric ARD cubes, `martin` serves static `.pmtiles`, stock `titiler.core`/`titiler.xarray` serves local COGs/Zarr with custom SAR algorithms, and `api-scheduler` + `collector-worker` orchestrate ingestion, CV, correlation, and triage.

**Tech Stack:** Python 3.12+, `uv`, `pytest`, `ruff`, SQLite (WAL), DuckDB `2.0.*` (`spatial`, `h3`), PyArrow/GeoParquet 1.1, `shapely`, `pyproj`, `h3`, `pyogrio`, `rasterio`/`rioxarray`, `zarr` v3 + `zarrs`, `pystac-client`/`planetary-computer`/`odc-stac`/`rustac`, `obstore`, `pyais`, `aiohttp`, `aiomqtt`, `scikit-learn`, `xxhash`, `FastAPI`/`APScheduler`, `titiler.core`/`titiler.xarray`, `Martin`, `Marimo`/`Lonboard v0.17`, `Typer`, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-29-terran-surveillance-architecture-design.md`

## Global Constraints

- **VM Toolchain:** Python `>=3.12` (3.12.16), `uv 0.13.9`, `pytest 9.2.0`, `ruff 0.17.5`, `sqlite3 3.50.6`, Docker 29.10.0 / Compose v5.8.0. `tippecanoe`, `ogr2ogr`, and standalone `duckdb` CLI are absent on bare host — use Python `duckdb`, `pyogrio`/`rasterio`, and invoke `tippecanoe` via configurable CLI path or Docker `felt/tippecanoe` (mocked subprocess in unit tests, real binary/image check in integration).
- **DuckDB 2.0 Spatial:** Pin `duckdb>=2.0.0,<2.1.0`; run `SET geometry_always_xy = true;` on every connection and pass `always_xy := true` in all `ST_Transform` calls.
- **SQLite WAL:** Execute `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;` on every connection; back up strictly via online `.backup` (never raw file copy).
- **Dual-CRS & Vertical Datum:** Vector interchange (`GeoParquet`, `PMTiles`, API GeoJSON/Arrow) uses `OGC:CRS84` (`lon,lat`); distances, areas, buffers, and ARD grids use per-AOI `metric_crs` (`EPSG:25833` Nordics; auto UTM `EPSG:326xx`/`327xx` globally) with `grid_origin_x/y` snapped to `10.0 m`. Cache AOI EGM2008 `geoid_undulation_m` and compute `alt_msl_m = COALESCE(alt_geom_m - geoid_undulation_m, alt_baro_m, 0.0)`.
- **GeoParquet 1.1 & Partitioning:** WKB `geometry`, explicit `bbox` struct (`{xmin,ymin,xmax,ymax: float32}`), Zstd level 3, Hilbert sorting on compaction, Hive key `h3_r5_hex` (`VARCHAR`, 15-char lowercase hex) distinct from interior `uint64 h3_r5`.
- **Zarr v3 ARD Cubes:** `time=1` outer shards (`1024×1024`) + `256×256` inner ML-patch chunks (`zarrs`, Zstd level 3). Materialize all 12 Sentinel-2 bands (`B01..B08, B8A, B09, B11, B12`) on 10 m grid with uniform `-1000` `BOA_ADD_OFFSET` normalization (`uint16`, `0..10000`, `scale=1e-4`, `nodata=65535`) for Collection 1 (`PB 05.xx`) and `PB >= 04.00`, plus sibling 3D `/s2_l2a/omni_mask` and `/s2_l2a/scl`.
- **Strict SAR Isolation:** Isolate Sentinel-1 RTC under `/s1_rtc/{source_catalog}/{asc|desc}_rel{NNN}/` (`backscatter` `int16` `dB*100`, `nodata=-32768`; per-orbit 2D `ls_mask` `uint8`, never in `/static_terrain`). Never mix catalogs, orbit directions, or relative orbits in one run/baseline.
- **Security, Privacy & License Isolation:** Hard-block `<50 m` bathymetry inside Norwegian 12 nm waters deeper than `30 m` unless `KARTVERKET_DECLASSIFIED_CERT_ID` is set (Norway Security Act). Hard-drop private Class B at ingest under `strip_private_class_b=true` (`ship_type_code IN (36, 37) OR (ais_class='B' AND COALESCE(ship_type_code,0)=0 AND COALESCE(length_m,0)<15.0)`). Enforce `LicenseTier` (`PERMISSIVE`, `SHARE_ALIKE_ODBL`, `NON_COMMERCIAL`, `SELF_OWNED_RF`) and `TERRAN_LICENSE_PROFILE` (`personal_research`, `odbl_compatible`, `commercial_permissive_only`) with `source_license_tiers_json` provenance.
- **Plain Proxied Rasters & Forbidden Anti-Goals:** `titiler` mounts strictly local `/data/{cubes,rasters,detections}` read-only (zero R2/STAC/SAS secrets); API returns plain relative `/cog/...`, `/zarr/...`, `/tiles/...` paths. Zero references to `aisstream.io`, `stackstac`, `pg_tileserv`, `timvt`, bare `titiler`, hardcoded `S1A`/`S1B`, legacy `stac.dataspace.copernicus.eu/v1` (use `https://stac.opensearch.dataspace.copernicus.eu/v1`), Earth Search requester-pays collections (`landsat-c2-l2`, `sentinel-1-grd`, `sentinel-2-l1c`), `eodata.cloudferro.com`, or Geonorge `DTM 10 UTM32` CC BY-NC.

## Review Focus

1. **Empty Parquet globs in `read_tracks()` (Task 3):** Zero staging or zero compacted Parquet files must not crash DuckDB — dynamically omit missing branch(es) and return an empty typed Arrow table.
2. **S2 C1 `BOA_ADD_OFFSET` nodata vs low-water underflow (Task 6):** Raw pixel `0` (nodata) maps to `65535`, while valid `DN 1..999` clamps to `0` without `uint16` wraparound under `-1000` offset.
3. **Mixed corrupt & polymorphic traffic rows (Task 5):** Corrupt AIS (`lat=91, lon=181`, sentinels `511/102.3/360/±128`) or polymorphic ADS-B (`alt_baro="ground"`, missing `nic`) mixed with valid rows must drop/null cleanly per row without aborting batch flush.
4. **Correlation fan-out, landed aircraft & 365-day cap (Task 10):** Simultaneous AIS + ADS-B matches must not multiply `low_nic_jamming_pings` by AIS match count; landed helicopters (`on_ground=True, alt_baro_m=NULL`) must match; 365-day spans must cap to `[t1 - 14d, t1 + 24h]` with `correlation_window_capped=True`.
5. **Evicted R2 shard hydration & `TripsLayer` gap-splitting (Task 11):** `/api/v1/events/{id}/context` on an evicted R2-synced shard (`local_present=0, r2_synced=1`) must return `HTTP 202 {"status":"hydrating","retry_after_s":5}` (never silent nodata/500), and `/api/v1/tracks/arrow?mode=trips` must split gaps (`>15 min` AIS / `>2 min` ADS-B / `>50 km` jump) into separate `LineStringZ` segments with `float32 t_rel_s`.

## File Structure & Swarm Wave Map

| Wave | Task | Created Files | Dependency |
|---|---|---|---|
| **Wave 0a** | Task 1 | `pyproject.toml`, `.env.example`, `config/attributions.yaml`, `src/terran/__init__.py`, `src/terran/config.py`, `src/terran/geo_utils.py`, `tests/conftest.py`, `tests/test_config_and_geo.py` | None (root) |
| **Wave 0b** | Task 2 | `src/terran/db/__init__.py`, `src/terran/db/sqlite.py`, `src/terran/db/repositories.py`, `tests/test_sqlite_and_repos.py` | Wave 0a (Task 1) |
| **Wave 0b** | Task 3 | `src/terran/db/duckdb_client.py`, `tests/test_duckdb_read_tracks.py` | Wave 0a (Task 1) — parallel w/ Task 2 |
| **Wave 1** | Task 4 | `src/terran/geology/__init__.py`, `src/terran/geology/harmonize.py`, `src/terran/geology/etl.py`, `tests/test_geology_etl.py` | Wave 0b (4-way parallel) |
| **Wave 1** | Task 5 | `src/terran/traffic/__init__.py`, `src/terran/traffic/normalize.py`, `src/terran/traffic/thinner.py`, `src/terran/traffic/staging.py`, `tests/test_traffic_normalize_and_thin.py`, `tests/test_traffic_staging_and_compaction.py` | Wave 0b (4-way parallel) |
| **Wave 1** | Task 6 | `src/terran/eo/__init__.py`, `src/terran/eo/stac.py`, `src/terran/eo/cube.py`, `tests/test_eo_stac_and_cube.py` | Wave 0b (4-way parallel) |
| **Wave 1** | Task 7 | `src/terran/titiler_algos/__init__.py`, `src/terran/titiler_algos/sar.py`, `docker/Dockerfile.{api,collector,titiler}`, `docker-compose.yml`, `config/martin.yaml`, `config/Caddyfile`, `tests/test_titiler_sar_algos.py` | Wave 0b (4-way parallel) |
| **Wave 2** | Task 8 | `src/terran/traffic/adapters/{__init__,base,ais_nordic,adsb,backfills}.py`, `src/terran/traffic/worker.py`, `tests/test_traffic_adapters.py` | Wave 1 (Task 5) |
| **Wave 2** | Task 9 | `src/terran/cv/{__init__,contracts,tier1_optical,tier1_sar,tier2_embeddings,runner}.py`, `tests/test_cv_detectors.py` | Wave 1 (Task 6) |
| **Wave 2** | Task 10 | `src/terran/correlation/{__init__,engine,lifecycle}.py`, `tests/test_correlation_and_incidents.py` | Wave 1 (Tasks 4–5) |
| **Wave 3** | Task 11 | `src/terran/api/{__init__,arrow_tracks,scheduler,app}.py`, `tests/test_api_and_scheduler.py` | Wave 2 |
| **Wave 3** | Task 12 | `src/terran/cli.py`, `src/terran/ui/{__init__,triage_app}.py`, `tests/test_cli_and_e2e_vertical_slice.py` | Task 11 |

---

### Task 1: Project Packaging, Settings, License Policy & Dual-CRS Geo Utilities

**Files:** Create `pyproject.toml`, `.env.example`, `config/attributions.yaml`, `src/terran/__init__.py`, `src/terran/config.py`, `src/terran/geo_utils.py`, `tests/conftest.py`; Test `tests/test_config_and_geo.py`

**Interfaces:**
- Consumes: none.
- Produces:
  - `src/terran/config.py`: `LicenseTier(StrEnum)`, `LicenseProfile(StrEnum)`, `POSITIVE_CHANGE_LABELS: tuple[str, ...]` (6 Spec §9.4 classes), `NEGATIVE_ARTIFACT_LABELS: tuple[str, ...]` (5 Spec §9.4 classes), `ALL_TRUE_LABELS: tuple[str, ...]`, `allowed_license_tiers(profile: LicenseProfile) -> frozenset[LicenseTier]`, `is_tier_allowed(tier: LicenseTier, profile: LicenseProfile) -> bool`, `AttributionEntry(BaseModel)`, `load_attributions(path: Path | None = None) -> dict[str, AttributionEntry]`, `Settings(BaseSettings)` (`TERRAN_` prefix; `data_dir`, `license_profile`, `strip_private_class_b=True`, `kartverket_declassified_cert_id`, `duckdb_memory_limit="6GB"`, `duckdb_threads=4`, `tippecanoe_bin="tippecanoe"`, `tippecanoe_docker_image="felt/tippecanoe:latest"`, `alert_webhook_url`, `collector_ws_url`, `digitraffic_user`, optional R2/CDSE/BW/adsb.lol creds; path properties `sqlite_path`, `metadata_dir`, `backups_dir`, `tracks_staging_dir`, `tracks_compacted_dir`, `geology_raw_dir`, `geology_parquet_dir`, `tiles_dir`, `stac_items_path`, `cubes_dir`, `rasters_dir`, `detections_dir`, `manifests_dir`; `ensure_data_dirs() -> None`).
  - `src/terran/geo_utils.py`: `new_uuid7() -> str`, `select_metric_crs(bbox: tuple[float, float, float, float], region_profile: Literal["nordic", "global"]) -> str`, `snap_grid_origin(x: float, y: float, res_m: float = 10.0) -> tuple[float, float]`, `compute_geoid_undulation_m(lon: float, lat: float) -> float`, `compute_h3_cells_uint64(lon: float, lat: float) -> tuple[int, int]`, `h3_uint64_to_hex(cell: int) -> str`, `bbox_to_h3_r5_cover(bbox: tuple[float, float, float, float], k_ring: int = 1) -> list[int]`, `bbox_to_wkt(bbox: tuple[float, float, float, float]) -> str`, `compute_alt_msl_m(alt_geom_m: float | None, alt_baro_m: float | None, geoid_undulation_m: float) -> float`, `write_geoparquet_1_1(table: pa.Table, path: Path, geometry_column: str = "geometry", crs: str = "OGC:CRS84") -> Path`.
  - `tests/conftest.py`: fixtures `narvik_bbox` `(17.20, 68.35, 17.65, 68.55)` and `tmp_settings(tmp_path: Path) -> Settings`.

- [ ] **Step 1: Write the failing test in `tests/test_config_and_geo.py`**
```python
def test_license_policy_and_attributions():
    assert allowed_license_tiers(LicenseProfile.personal_research) == frozenset(LicenseTier)
    assert allowed_license_tiers(LicenseProfile.odbl_compatible) == frozenset(
        {LicenseTier.PERMISSIVE, LicenseTier.SHARE_ALIKE_ODBL, LicenseTier.SELF_OWNED_RF})
    assert allowed_license_tiers(LicenseProfile.commercial_permissive_only) == frozenset(
        {LicenseTier.PERMISSIVE, LicenseTier.SELF_OWNED_RF})
    assert not is_tier_allowed(LicenseTier.NON_COMMERCIAL, LicenseProfile.odbl_compatible)
    assert len(POSITIVE_CHANGE_LABELS) == 6 and len(NEGATIVE_ARTIFACT_LABELS) == 5
    reg = load_attributions(Path("config/attributions.yaml"))
    for k in ("esa_copernicus", "kystverket_tcp", "barentswatch", "ngu_berggrunn", "emodnet_geology",
              "kartverket_bathymetry", "mapterhorn", "digitraffic", "alphaearth", "satlas_pretrain",
              "adsb_lol", "adsb_fi", "macrostrat"):
        assert k in reg and reg[k].attribution_text

def test_crs_grid_geoid_h3_and_geoparquet_1_1(tmp_path: Path):
    assert select_metric_crs((17.2, 68.35, 17.65, 68.55), "nordic") == "EPSG:25833"
    assert select_metric_crs((-122.5, 37.7, -122.3, 37.8), "global") == "EPSG:32610"
    assert select_metric_crs((151.1, -33.9, 151.3, -33.8), "global") == "EPSG:32756"
    assert snap_grid_origin(591234.7, 7584129.9, 10.0) == (591230.0, 7584120.0)
    assert 25.0 <= compute_geoid_undulation_m(17.43, 68.44) <= 48.0
    assert compute_alt_msl_m(1035.0, 1000.0, 35.0) == pytest.approx(1000.0)
    assert compute_alt_msl_m(None, 500.0, 35.0) == 500.0 and compute_alt_msl_m(None, None, 35.0) == 0.0
    r5, r8 = compute_h3_cells_uint64(17.43, 68.44)
    assert r5 > 0 and r8 > 0 and len(h3_uint64_to_hex(r5)) == 15
    assert r5 in bbox_to_h3_r5_cover((17.2, 68.35, 17.65, 68.55), k_ring=1) and len(new_uuid7()) == 36
    out = write_geoparquet_1_1(
        pa.table({"id": ["p1"], "geometry": pa.array([wkb.dumps(Point(17.43, 68.44))], pa.binary())}),
        tmp_path / "pts.parquet",
    )
    geo = json.loads(pq.read_schema(out).metadata[b"geo"].decode())
    assert geo["version"] == "1.1.0" and geo["columns"]["geometry"]["covering"]["bbox"]["xmin"] == ["bbox", "xmin"]
    assert pq.read_table(out).schema.field("bbox").type == pa.struct(
        [("xmin", pa.float32()), ("ymin", pa.float32()), ("xmax", pa.float32()), ("ymax", pa.float32())])
```
- [ ] **Step 2: Run test to verify it fails** — `pytest tests/test_config_and_geo.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran'`).
- [ ] **Step 3: Implement packaging, config, attributions, geo utilities, and fixtures**
  - `pyproject.toml`: Hatchling `src/` layout, `requires-python = ">=3.12"`, core deps (`pydantic>=2.9`, `pydantic-settings>=2.6`, `pyyaml>=6.0`, `duckdb>=2.0.0,<2.1.0`, `pyarrow>=18.0`, `shapely>=2.0`, `pyproj>=3.6`, `h3>=4.0`, `xxhash>=3.5`, `numpy>=1.26`, `scipy>=1.14`, `scikit-learn>=1.5`, `joblib>=1.4`, `rasterio>=1.4`, `rioxarray>=0.17`, `xarray>=2024.10`, `zarr>=3.0`, `zarrs>=0.1`, `pyogrio>=0.10`, `pystac-client>=0.8`, `planetary-computer>=1.0`, `odc-stac>=0.5.3`, `rustac>=0.5`, `obstore>=0.4`, `fastapi>=0.115`, `uvicorn[standard]>=0.32`, `apscheduler>=3.10,<4.0`, `aiohttp>=3.11`, `aiomqtt>=2.3`, `pyais>=2.9`, `typer>=0.15`, `httpx>=0.28`), extras `titiler` (`titiler.core`, `titiler.xarray`, `titiler.mosaic`), `ui` (`marimo`, `lonboard>=0.17.0`), `ml` (`omnicloudmask>=1.7`), `dev` (`pytest`, `pytest-asyncio`, `ruff`, `respx`), console script `terran = "terran.cli:app"`.
  - `.env.example` + `config/attributions.yaml` (all Spec §11.5 #3 sources with `license_tier`, `license_name`, `attribution_text`, `url`).
  - `src/terran/config.py`: implement `Settings`, enums, label tuples, and `load_attributions()`.
  - `src/terran/geo_utils.py`: `compute_geoid_undulation_m` tries offline `pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4326+3855", always_xy=True)` with `network=False`, falling back to a compact deterministic bilinear EGM2008 table (Norway `28–46 m`) with a logged warning when PROJ grids are absent locally; `write_geoparquet_1_1` computes missing `bbox` struct (`float32`), embeds GeoParquet `1.1.0` `b"geo"` metadata with `covering.bbox`, writes atomically via `.tmp` + `os.replace` (`compression="zstd", compression_level=3`).
  - `tests/conftest.py`: define `narvik_bbox` and `tmp_settings`.
- [ ] **Step 4: Create local `.venv`, install editable workspace, and verify pass + lint** — `uv venv && uv pip install -e ".[dev,titiler]" && uv run pytest tests/test_config_and_geo.py -v && uv run ruff check src/terran tests/test_config_and_geo.py` → Expected: PASS, zero ruff warnings.
- [ ] **Step 5: Commit** — `git add pyproject.toml .env.example config/attributions.yaml src/terran/__init__.py src/terran/config.py src/terran/geo_utils.py tests/conftest.py tests/test_config_and_geo.py && git commit -m "feat: scaffold terran package, license policy, attributions, and dual-CRS geo utilities"`

---

### Task 2: SQLite WAL Schema (10 Tables + 7 Indexes + Online `.backup`) & Typed Repositories + Registry Parquet Mirrors

**Files:** Create `src/terran/db/__init__.py`, `src/terran/db/sqlite.py`, `src/terran/db/repositories.py`; Test `tests/test_sqlite_and_repos.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseTier`, `select_metric_crs`, `snap_grid_origin`, `compute_geoid_undulation_m`, `bbox_to_h3_r5_cover`, `bbox_to_wkt`, `new_uuid7`, `POSITIVE_CHANGE_LABELS`, `ALL_TRUE_LABELS`.
- Produces:
  - `src/terran/db/sqlite.py`: `SCHEMA_SQL: str` (verbatim Spec §7.2 DDL), `open_sqlite(db_path: Path) -> sqlite3.Connection`, `init_sqlite_db(db_path: Path) -> Path`, `backup_sqlite_db(db_path: Path, backup_dir: Path, retain_days: int = 7, now_utc: datetime | None = None) -> Path`.
  - `src/terran/db/repositories.py`: Pydantic records `AoiRecord`, `CollectorStateRecord`, `VesselRecord`, `AircraftRecord`, `CubeSliceRecord`, `IngestionJobRecord`, `DetectorRunRecord`, `IncidentRecord`, `ReviewEventRecord`, `AlertRecord`; class `TerranRepository(db_path: Path)`:
    - `create_aoi(slug: str, name: str, bbox: tuple[float, float, float, float], region_profile: Literal["nordic", "global"] = "nordic", grid_res_m: float = 10.0) -> AoiRecord`, `get_aoi(aoi_id: str) -> AoiRecord | None`, `get_aoi_by_slug(slug: str) -> AoiRecord | None`, `list_aois(active_only: bool = False) -> list[AoiRecord]`, `update_aoi(aoi_id: str, *, name: str | None = None, active: bool | None = None) -> AoiRecord | None`
    - `upsert_collector_state(rec: CollectorStateRecord) -> None`, `list_collector_states() -> list[CollectorStateRecord]`, `upsert_vessel(rec: VesselRecord) -> None`, `upsert_aircraft(rec: AircraftRecord) -> None`, `export_registry_mirrors(metadata_dir: Path) -> tuple[Path, Path]`
    - `upsert_cube_slice(rec: CubeSliceRecord) -> None`, `list_cube_slices(aoi_id: str | None = None, sensor_group: str | None = None) -> list[CubeSliceRecord]`, `get_evictable_slices(older_than_utc: str, limit: int = 50) -> list[CubeSliceRecord]`, `mark_slice_evicted(slice_id: str) -> None`, `mark_slice_hydrated(slice_id: str, accessed_at: str) -> None`, `mark_slice_r2_synced(slice_id: str) -> None`
    - `create_job(job_type: str, params: dict, aoi_id: str | None = None, max_attempts: int = 3) -> IngestionJobRecord`, `update_job_status(job_id: str, status: str, *, attempt: int | None = None, artifact_uri: str | None = None, error_text: str | None = None) -> None`, `list_jobs(status: str | None = None) -> list[IngestionJobRecord]`
    - `create_detector_run(rec: DetectorRunRecord) -> None`, `update_detector_run(run_id: str, status: str, *, mask_cog_uri: str | None = None, score_cog_uri: str | None = None, sar_change_pair_cog_uri: str | None = None, raw_events_uri: str | None = None, correlated_events_uri: str | None = None, metrics_json: str | None = None) -> None`, `get_detector_run(run_id: str) -> DetectorRunRecord | None`, `list_detector_runs(aoi_id: str | None = None) -> list[DetectorRunRecord]`
    - `create_incident(rec: IncidentRecord) -> None`, `update_incident(incident_id: str, *, last_seen_utc: str | None = None, status: str | None = None, corroborating_run_count: int | None = None, corroborating_sensors_json: str | None = None, source_license_tiers_json: str | None = None, geom_wkb: bytes | None = None) -> None`, `find_open_incidents_in_cells(aoi_id: str, h3_r8_cells: list[int], since_utc: str) -> list[IncidentRecord]`, `list_incidents(aoi_id: str | None = None, status: str | None = None) -> list[IncidentRecord]`
    - `upsert_review_event(rec: ReviewEventRecord) -> None`, `get_review_event(event_id: str) -> ReviewEventRecord | None`, `list_review_events(*, aoi_id: str | None = None, review_status: str | None = None, correlation_status: str | None = None, detector_name: str | None = None, min_confidence: float | None = None, t0_utc: str | None = None, t1_utc: str | None = None) -> list[ReviewEventRecord]`, `find_provisional_events_ready_for_final(cutoff_t1_utc: str) -> list[ReviewEventRecord]`, `record_review_verdict(event_id: str, review_status: str, true_label: str | None, reviewer_notes: str | None) -> ReviewEventRecord`
    - `create_alert(alert_category: Literal["change_detection", "system_health"], severity: Literal["info", "warning", "critical"], summary: str, *, aoi_id: str | None = None, incident_id: str | None = None, event_id: str | None = None, details: dict | None = None) -> AlertRecord`, `list_alerts(unacked_only: bool = True, category: str | None = None) -> list[AlertRecord]`, `acknowledge_alert(alert_id: str) -> AlertRecord | None`.

- [ ] **Step 1: Write the failing test in `tests/test_sqlite_and_repos.py`**
```python
def test_schema_pragmas_tables_indexes_and_sar_orbit_check(tmp_settings):
    con = open_sqlite(init_sqlite_db(tmp_settings.sqlite_path))
    assert con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert con.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"aois", "collector_state", "vessel_registry", "aircraft_registry", "cube_slices",
            "ingestion_jobs", "detector_runs", "incidents", "review_events", "alerts"}.issubset(tables)
    idxs = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"idx_incidents_aoi_h3", "idx_review_events_queue", "idx_review_events_recorr",
            "idx_detector_runs_aoi", "idx_cube_slices_lru", "idx_jobs_status", "idx_alerts_unacked"}.issubset(idxs)
    repo = TerranRepository(tmp_settings.sqlite_path)
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")
    assert aoi.metric_crs == "EPSG:25833" and aoi.grid_origin_x % 10.0 == 0.0
    with pytest.raises(sqlite3.IntegrityError):  # SAR ASCENDING without relative_orbit rejected by CHECK
        repo.create_detector_run(DetectorRunRecord(
            run_id="r1", aoi_id=aoi.aoi_id, detector_name="s1_rtc_cusum", detector_tier=1, model_version="1.0",
            source_catalog="planetary_computer", orbit_direction="ASCENDING", relative_orbit=None,
            t0_utc="2026-11-01T00:00:00Z", t1_utc="2026-11-15T00:00:00Z", status="queued", created_at="2026-11-15T01:00:00Z"))

def test_registry_mirrors_review_rollup_alerts_and_online_backup(tmp_settings):
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    v0, a0 = repo.export_registry_mirrors(tmp_settings.metadata_dir)  # empty mirrors still typed Parquet
    assert pq.read_table(v0).num_rows == 0 and "mmsi" in pq.read_schema(v0).names
    assert pq.read_table(a0).num_rows == 0 and "icao24" in pq.read_schema(a0).names
    repo.upsert_vessel(VesselRecord(mmsi=257123456, vessel_name="KV NORDKAPP", ship_type_code=52,
                                    ais_class="A", length_m=45.0, source_adapter="kystverket_msg5", updated_at="2026-12-01T00:00:00Z"))
    repo.upsert_aircraft(AircraftRecord(icao24="478123", registration="LN-OHE", aircraft_type="S92",
                                        category="A7", is_military_hint=0, source_adapter="adsb_lol", updated_at="2026-12-01T00:00:00Z"))
    v1, a1 = repo.export_registry_mirrors(tmp_settings.metadata_dir)
    assert pq.read_table(v1).num_rows == 1 and pq.read_table(a1).num_rows == 1
    # Seed AOI + run + incident + review_event -> record_review_verdict rolls up incidents.status
    # Create host-wide system_health alert (aoi_id=None) -> acknowledge_alert sets acknowledged=1
    assert backup_sqlite_db(tmp_settings.sqlite_path, tmp_settings.backups_dir).exists()
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_sqlite_and_repos.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.db'`).
- [ ] **Step 3: Implement `src/terran/db/sqlite.py` and `src/terran/db/repositories.py`**
  - `sqlite.py`: verbatim Spec §7.2 `SCHEMA_SQL` (10 tables, 7 indexes, `CHECK` constraints); `open_sqlite` executes all 4 PRAGMAs and sets `sqlite3.Row`; `backup_sqlite_db` runs `src.backup(dst)` into `terran-YYYYMMDD.db` and prunes snapshots older than `retain_days`.
  - `repositories.py`: `create_aoi` transforms `(min_lon, min_lat)` via `pyproj.Transformer("OGC:CRS84", metric_crs, always_xy=True)` and snaps via `snap_grid_origin`; `export_registry_mirrors` atomically writes typed Arrow Parquet via `.tmp` + `os.replace` even when empty; `record_review_verdict` sets `reviewed_at` and rolls up `incidents.status` (`confirmed_change` takes precedence; else all-artifact/FP updates incident).
- [ ] **Step 4: Run test + lint to verify pass** — `uv run pytest tests/test_sqlite_and_repos.py -v && uv run ruff check src/terran/db tests/test_sqlite_and_repos.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/db/__init__.py src/terran/db/sqlite.py src/terran/db/repositories.py tests/test_sqlite_and_repos.py && git commit -m "feat: add SQLite WAL schema, online backup, repositories, and registry Parquet mirrors"`

---

### Task 3: DuckDB 2.0 Spatial Client & Unified `read_tracks()` Helper

**Files:** Create `src/terran/db/duckdb_client.py`; Test `tests/test_duckdb_read_tracks.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseProfile`, `LicenseTier`, `allowed_license_tiers`, `write_geoparquet_1_1`.
- Produces:
  - `src/terran/db/duckdb_client.py`: `AIS_TRACK_SCHEMA: pa.Schema`, `ADSB_TRACK_SCHEMA: pa.Schema` (Spec §7.3A/B), `open_duckdb(settings: Settings, *, load_h3: bool = True) -> duckdb.DuckDBPyConnection`, `register_tracks_view(con: duckdb.DuckDBPyConnection, settings: Settings, domain: Literal["ais", "adsb"], *, view_name: str | None = None, start_utc: str, end_utc: str, h3_r5_cells: list[int] | None = None, license_profile: LicenseProfile | None = None) -> str`, `read_tracks(con: duckdb.DuckDBPyConnection, settings: Settings, domain: Literal["ais", "adsb"], *, start_utc: str, end_utc: str, h3_r5_cells: list[int] | None = None, license_profile: LicenseProfile | None = None) -> pa.Table`.

- [ ] **Step 1: Write the failing test in `tests/test_duckdb_read_tracks.py` (pins Review Focus #1)**
```python
def test_read_tracks_empty_compacted_and_staging_never_crashes(tmp_settings):
    """Review Focus #1: empty staging and/or compacted globs return empty typed Arrow table."""
    con = open_duckdb(tmp_settings, load_h3=False)
    assert con.execute("SELECT current_setting('geometry_always_xy')").fetchone()[0] is True
    for domain, key_col in (("ais", "mmsi"), ("adsb", "icao24")):
        tbl = read_tracks(con, tmp_settings, domain,
                          start_utc="2026-12-01T00:00:00Z", end_utc="2026-12-02T00:00:00Z")
        assert tbl.num_rows == 0 and key_col in tbl.column_names

def test_read_tracks_unions_compacted_staging_dedups_precedence_enriches_and_filters_license(tmp_settings):
    # Compacted row under license=PERMISSIVE/.../h3_r5_hex=<15hex>/part-000.parquet (adapter='hais', ts=12:00:01Z)
    # Staging rows at 12:00:03Z (same 5s bucket): kystverket_tcp (PERMISSIVE) + gfw (NON_COMMERCIAL)
    # vessel_registry.parquet supplies ship_type_code=33, vessel_name='DREDGER 1'; also verify staging-only & compacted-only modes
    con = open_duckdb(tmp_settings, load_h3=False)
    out = read_tracks(con, tmp_settings, "ais", start_utc="2026-12-10T11:00:00Z",
                      end_utc="2026-12-10T13:00:00Z", h3_r5_cells=[r5],
                      license_profile=LicenseProfile.commercial_permissive_only)
    assert out.num_rows == 1
    row = out.to_pylist()[0]
    assert row["source_adapter"] == "kystverket_tcp" and row["ship_type_code"] == 33 and row["vessel_name"] == "DREDGER 1"
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_duckdb_read_tracks.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.db.duckdb_client'`).
- [ ] **Step 3: Implement `src/terran/db/duckdb_client.py`**
  - `open_duckdb`: configures `memory_limit`, `threads`, `SET geometry_always_xy = true;`, loads `spatial` (and community `h3` when `load_h3=True`, attempting `LOAD` before `INSTALL`).
  - `register_tracks_view`: globs `tracks/compacted/{domain}/**/*.parquet` and `tracks/staging/{domain}/*.parquet` in Python first; omits any empty branch dynamically; if both empty, registers an empty Arrow table matching `AIS_TRACK_SCHEMA`/`ADSB_TRACK_SCHEMA`. Otherwise runs Spec §8.2 `read_tracks()` CTE (`hive_partitioning := true` filtering `license IN (...)` on compacted; `union_by_name := true` filtering `license_tier IN (...)` on staging; `QUALIFY row_number() OVER (PARTITION BY entity_id, time_bucket(INTERVAL '5 SECONDS', ts_utc) ORDER BY src_prio ASC, ts_utc DESC) = 1` with AIS precedence `rtl_sdr(1) > kystverket_tcp/barentswatch(2) > digitraffic(3) > else(4)` and ADS-B precedence `rtl_sdr(1) > adsb_lol(2) > adsb_fi(3) > else(4)`; conditional `LEFT JOIN` to `/data/metadata/{vessel|aircraft}_registry.parquet` when file exists).
- [ ] **Step 4: Run test + lint to verify pass** — `uv run pytest tests/test_duckdb_read_tracks.py -v && uv run ruff check src/terran/db/duckdb_client.py tests/test_duckdb_read_tracks.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/db/duckdb_client.py tests/test_duckdb_read_tracks.py && git commit -m "feat: add DuckDB 2.0 spatial client and unified read_tracks helper with empty-glob safety"`

---

### Task 4: Static Geology Harmonization, `ST_Subdivide(256)` ETL, Bathymetry Security Guard & PMTiles Builder

**Files:** Create `src/terran/geology/__init__.py`, `src/terran/geology/harmonize.py`, `src/terran/geology/etl.py`; Test `tests/test_geology_etl.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseTier`, `load_attributions`, `write_geoparquet_1_1`.
- Consumes (Task 3): `open_duckdb`.
- Produces:
  - `src/terran/geology/harmonize.py`: `NGU_LITHOLOGY_PALETTE: dict[str, tuple[str, str]]`, `harmonize_lithology(code_or_name: str, domain: Literal["bedrock", "quaternary", "seabed_substrate", "geohazard", "bathymetry_zone"]) -> tuple[str, str]`.
  - `src/terran/geology/etl.py`: `BathymetrySecurityError(ValueError)`, `validate_bathymetry_ingest(resolution_m: float, inside_norway_12nm: bool, max_depth_m: float, settings: Settings) -> None`, `GeologySourceSpec(BaseModel)` (`path: Path`, `layer: str | None = None`, `domain: Literal["bedrock", "quaternary", "seabed_substrate", "geohazard", "bathymetry_zone", "line"]`, `source_dataset: str`, `source_crs: str = "EPSG:25833"`, `license_tier: LicenseTier = LicenseTier.PERMISSIVE`, `lith_field: str = "hovedbergart"`, `age_field: str | None = None`, `geohazard_field: str | None = None`, `line_type_field: str | None = None`, `clip_coastline_path: Path | None = None`), `subdivide_polygon(geom: BaseGeometry, max_vertices: int = 256) -> list[Polygon]`, `run_geology_etl(sources: list[GeologySourceSpec], settings: Settings, *, max_vertices: int = 256) -> tuple[Path, Path]`, `build_geology_pmtiles(units_parquet: Path, lines_parquet: Path | None, output_pmtiles: Path, settings: Settings, *, layer_name: str = "geology", domains: tuple[str, ...] | None = None) -> Path`.

- [ ] **Step 1: Write the failing test in `tests/test_geology_etl.py`**
```python
def test_norway_security_act_bathymetry_guard(tmp_settings):
    validate_bathymetry_ingest(50.0, True, 120.0, tmp_settings)   # 50m open nationwide -> OK
    validate_bathymetry_ingest(5.0, False, 200.0, tmp_settings)   # >12nm offshore -> OK
    validate_bathymetry_ingest(10.0, True, 25.0, tmp_settings)    # <=30m shallow -> OK
    with pytest.raises(BathymetrySecurityError):
        validate_bathymetry_ingest(25.0, True, 80.0, tmp_settings)  # <50m inside 12nm >30m -> BLOCKED
    validate_bathymetry_ingest(25.0, True, 80.0, tmp_settings.model_copy(update={"kartverket_declassified_cert_id": "KV-CERT-2026-01"}))

def test_geology_etl_subdivides_256_clips_losmasser_bakes_colors_and_builds_pmtiles(tmp_settings, tmp_path):
    assert harmonize_lithology("granitt", "bedrock") == ("Granite", "#E88B8B")
    # 600-vertex bedrock polygon, Losmasser extending past coastline mask, and 1 fault LineString in EPSG:25833
    units_pq, lines_pq = run_geology_etl([bedrock_spec, losmasser_spec, fault_spec], tmp_settings, max_vertices=256)
    units, lines = pq.read_table(units_pq), pq.read_table(lines_pq)
    bedrock_rows = [r for r in units.to_pylist() if r["domain"] == "bedrock"]
    assert len(bedrock_rows) >= 3 and all(r["parent_feature_id"] == "NGU-1" and r["color_hex"].startswith("#") for r in bedrock_rows)
    assert all(len(wkb.loads(r["geometry"]).exterior.coords) <= 256 for r in bedrock_rows)
    # Clipped Losmasser area strictly smaller than unclipped input; 1 fault line emitted
    assert lines.num_rows == 1 and lines.to_pylist()[0]["line_type"] == "fault"
    with patch("subprocess.run", side_effect=_fake_tippecanoe) as mock_run:
        pm = build_geology_pmtiles(units_pq, lines_pq, tmp_settings.tiles_dir / "nordic_bedrock.pmtiles", tmp_settings)
        cmd = mock_run.call_args.args[0]
        assert pm.exists() and "-pn" in cmd and "--coalesce" not in cmd and "color_hex" in cmd
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_geology_etl.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.geology'`).
- [ ] **Step 3: Implement `src/terran/geology/harmonize.py` and `src/terran/geology/etl.py`**
  - `harmonize.py`: NGU/EMODnet lookup (`granitt`→`("Granite", "#E88B8B")`, `gneis`→`("Gneiss", "#D9A7C7")`, `gabbro`, `glimmerskifer`, `kalkstein`, `sandstein`, `morene`, `marin_leire`, `bart_fjell`, `sand`, `mud`, `gravel`, `quick_clay`, `rockslide`) + deterministic muted `#RRGGBB` hash fallback.
  - `etl.py`: `validate_bathymetry_ingest` enforces Spec §11.5 #1; `subdivide_polygon` recursively bisects polygons with `> max_vertices` along longer bbox axis preserving total area and `parent_feature_id`; `run_geology_etl` reads via `pyogrio`/GeoJSON, clips `quaternary` (`Losmasser`) against `clip_coastline_path`, transforms to `OGC:CRS84` (`always_xy=True`), writes `geology_units.parquet` + `geology_lines.parquet` via `write_geoparquet_1_1`; `build_geology_pmtiles` prefers `shutil.which(settings.tippecanoe_bin)` else `docker run --rm -v ... felt/tippecanoe`, passing `-zg -pn --drop-densest-as-needed --extend-zooms-if-still-dropping -y lith_en -y age_en -y color_hex -y source_attribution` and atomically swapping `.tmp.pmtiles`.
- [ ] **Step 4: Run test + lint to verify pass** — `uv run pytest tests/test_geology_etl.py -v && uv run ruff check src/terran/geology tests/test_geology_etl.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/geology/__init__.py src/terran/geology/harmonize.py src/terran/geology/etl.py tests/test_geology_etl.py && git commit -m "feat: add geology harmonization, ST_Subdivide(256) ETL, bathymetry guard, and PMTiles builder"`

---

### Task 5: Traffic Normalization, Stateful Live Thinning & Staging/Hilbert Compaction

**Files:** Create `src/terran/traffic/__init__.py`, `src/terran/traffic/normalize.py`, `src/terran/traffic/thinner.py`, `src/terran/traffic/staging.py`; Test `tests/test_traffic_normalize_and_thin.py`, `tests/test_traffic_staging_and_compaction.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseTier`, `compute_h3_cells_uint64`, `h3_uint64_to_hex`, `write_geoparquet_1_1`.
- Consumes (Task 3): `open_duckdb`, `AIS_TRACK_SCHEMA`, `ADSB_TRACK_SCHEMA`.
- Produces:
  - `src/terran/traffic/normalize.py`: `is_private_class_b_vessel(ship_type_code: int | None, ais_class: str, length_m: float | None) -> bool`, `normalize_ais_record(raw: dict, *, source_adapter: str, license_tier: LicenseTier, privacy_filtered_source: bool, strip_private_class_b: bool = True) -> dict | None`, `normalize_adsb_record(raw: dict, *, source_adapter: str, license_tier: LicenseTier) -> dict | None`, `normalize_batch(records: list[dict], domain: Literal["ais", "adsb"], **kwargs) -> tuple[list[dict], int]`.
  - `src/terran/traffic/thinner.py`: `StatefulTrackThinner(ais_interval_s: float = 30.0, adsb_interval_s: float = 15.0, course_delta_deg: float = 15.0, speed_rel_delta: float = 0.20, ais_max_jump_kn: float = 50.0)` with `should_emit(domain: Literal["ais", "adsb"], row: dict) -> tuple[bool, bool]`.
  - `src/terran/traffic/staging.py`: `StagingBuffer(settings: Settings, domain: Literal["ais", "adsb"], adapter_name: str, max_spill_bytes: int = 256 * 1024 * 1024)` (`append(row: dict) -> None`, `flush(now_utc: datetime | None = None) -> Path | None`, `buffered_count: int`), `compact_staging_tracks(settings: Settings, domain: Literal["ais", "adsb"], *, unlink_staging: bool = True) -> dict[str, int]`.

- [ ] **Step 1: Write the failing tests (pins Review Focus #3)**

`tests/test_traffic_normalize_and_thin.py`:
```python
def test_mixed_corrupt_ais_and_polymorphic_adsb_batch_drops_per_row():
    """Review Focus #3: corrupt AIS & polymorphic ADS-B mixed with valid rows never abort batch flush."""
    ais_valid, ais_dropped = normalize_batch([
        {"ts_utc": t0, "mmsi": 257111222, "lat": 91.0, "lon": 181.0, "ais_class": "A"},  # drop
        {"ts_utc": t0, "mmsi": 257111333, "lat": 68.4, "lon": 17.4, "ais_class": "B", "ship_type_code": 37},  # GDPR drop
        {"ts_utc": t0, "mmsi": 257111444, "lat": 68.4, "lon": 17.4, "ais_class": "B", "ship_type_code": 0, "length_m": 12.0},  # GDPR drop
        {"ts_utc": t0, "mmsi": 257111555, "lat": 68.44, "lon": 17.43, "ais_class": "A",
         "sog_kn": 102.3, "cog_deg": 360.0, "heading_deg": 511, "rot_deg_min": -128},  # sentinels -> None
        {"ts_utc": t0, "mmsi": 257111666, "lat": 68.45, "lon": 17.44, "ais_class": "A", "sog_kn": 10.0, "cog_deg": 180.0},
    ], "ais", source_adapter="dma", license_tier=LicenseTier.PERMISSIVE, privacy_filtered_source=False, strip_private_class_b=True)
    assert ais_dropped == 3 and len(ais_valid) == 2
    sent = next(r for r in ais_valid if r["mmsi"] == 257111555)
    assert sent["sog_mps"] is None and sent["cog_deg"] is None and sent["heading_deg"] is None and sent["rot_deg_min"] is None

    adsb_valid, adsb_dropped = normalize_batch([
        {"ts_utc": t0, "hex": "478ABC", "lat": 68.44, "lon": 17.43, "alt_baro": "ground", "flight": "LN123   "},
        {"ts_utc": t0, "hex": "478DEF", "lat": 68.45, "lon": 17.44, "alt_baro": 1000, "gs": 100.0, "baro_rate": 500, "nic": 3},
        {"ts_utc": t0, "hex": "BAD", "lat": 95.0, "lon": 17.0, "alt_baro": 1000},
    ], "adsb", source_adapter="adsb_fi", license_tier=LicenseTier.NON_COMMERCIAL)
    assert adsb_dropped == 1 and len(adsb_valid) == 2
    g = next(r for r in adsb_valid if r["icao24"] == "478abc")
    f = next(r for r in adsb_valid if r["icao24"] == "478def")
    assert g["on_ground"] is True and g["alt_baro_m"] is None and g["callsign"] == "LN123"
    assert f["on_ground"] is False and f["alt_baro_m"] == pytest.approx(304.8) and f["gnss_anomaly_flag"] is True

def test_stateful_thinner_bypass_and_50kn_jump():
    # First emit -> (True, False); +10s steady -> (False, False); +12s 20deg turn across 360/0 -> (True, False);
    # ADS-B on_ground flip -> (True, False); +33s 100km AIS jump (>50 kn) -> (True, True).
```
`tests/test_traffic_staging_and_compaction.py`: `test_staging_flush_spill_and_hilbert_compaction_roundtrip(tmp_settings)` appends 10 AIS rows → `StagingBuffer.flush` writes `YYYYMMDD_HH_<adapter>.parquet` → `compact_staging_tracks` writes `rows_written == 10` under `h3_r5_hex=<15hex>/part-000.parquet` and unlinks staging → `read_tracks()` returns all 10 rows.

- [ ] **Step 2: Run tests to verify they fail** — `uv run pytest tests/test_traffic_normalize_and_thin.py tests/test_traffic_staging_and_compaction.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.traffic'`).
- [ ] **Step 3: Implement `normalize.py`, `thinner.py`, and `staging.py`**
  - `normalize.py`: exact Spec §6.6 #1, #2, #4 unit conversions (`*0.514444` kt→m/s, `*0.3048` ft→m, `*0.00508` fpm→m/s), sentinel nulling, finite coordinate bounds, GDPR Class B drop, H3 uint64 cells, WKB Point, per-row exception isolation in `normalize_batch`.
  - `thinner.py`: circular heading delta `min(|a-b|, 360-|a-b|) > 15°`, speed ratio `|Δsog|/max(sog, 1.0) > 0.20`, `on_ground` flip bypass, and haversine implied speed `> 25.7222 m/s` (`50 kn`) anomaly flag.
  - `staging.py`: `StagingBuffer` flushes GeoParquet 1.1 with bounded `<= 256 MB` JSONL spill fallback on transient `OSError`; `compact_staging_tracks` groups by `(license_tier, year, month, day, h3_r5_hex)`, orders via DuckDB `ST_Hilbert(ST_GeomFromWKB(geometry), ST_Extent(...))`, writes atomically via `.tmp` + `os.replace`, verifies written row count before unlinking staging files.
- [ ] **Step 4: Run tests + lint to verify pass** — `uv run pytest tests/test_traffic_normalize_and_thin.py tests/test_traffic_staging_and_compaction.py -v && uv run ruff check src/terran/traffic tests/test_traffic_*.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/traffic/__init__.py src/terran/traffic/normalize.py src/terran/traffic/thinner.py src/terran/traffic/staging.py tests/test_traffic_normalize_and_thin.py tests/test_traffic_staging_and_compaction.py && git commit -m "feat: add traffic normalization, GDPR Class B drop, stateful thinning, and Hilbert compaction"`

---

### Task 6: EO STAC Discovery (PC/Earth Search/OPERA + `rustac` STAC-GeoParquet) & `time=1` Sharded Zarr v3 ARD Cube Builder

**Files:** Create `src/terran/eo/__init__.py`, `src/terran/eo/stac.py`, `src/terran/eo/cube.py`; Test `tests/test_eo_stac_and_cube.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseTier`, `bbox_to_h3_r5_cover`, `write_geoparquet_1_1`.
- Consumes (Task 2): `TerranRepository`, `AoiRecord`, `CubeSliceRecord`.
- Produces:
  - `src/terran/eo/stac.py`: `PC_STAC_URL`, `EARTH_SEARCH_STAC_URL`, `NASA_OPERA_ASF_STAC_URL`, `CDSE_STAC_URL = "https://stac.opensearch.dataspace.copernicus.eu/v1"`, `FORBIDDEN_EARTH_SEARCH_COLLECTIONS`, `S2_ALL_12_BANDS`, `sas_seconds_remaining(signed_url: str, now_utc: datetime | None = None) -> float | None`, `sign_pc_item_if_needed(item: Any, min_remaining_s: int = 600, signer: Callable | None = None) -> Any`, `discover_stac_items(aoi: AoiRecord, start_utc: str, end_utc: str, *, collections: tuple[str, ...] = ("sentinel-2-c1-l2a",), catalog: Literal["earth_search", "planetary_computer", "nasa_opera", "cdse"] = "earth_search", max_cloud_cover: float | None = 80.0, client_factory: Callable | None = None) -> list[dict]`, `upsert_stac_geoparquet(items: list[dict], source_catalog: str, aoi: AoiRecord, output_path: Path) -> Path`.
  - `src/terran/eo/cube.py`: `STATIC_TERRAIN_VARS = ("elev_egm2008_m", "slope_deg", "aspect_deg", "water_mask", "bathy_lat_m")`, `load_stac_item_to_aoi_grid(item: Any, aoi: AoiRecord, bands: tuple[str, ...]) -> xr.Dataset`, `compute_omni_mask(bands_12: np.ndarray, scl: np.ndarray | None = None) -> np.ndarray`, `normalize_s2_boa_offset(raw_dn: np.ndarray, *, is_collection1: bool = True, processing_baseline: float | None = None, stac_offset: float | None = None) -> np.ndarray`, `quantize_s1_db_int16(gamma0: np.ndarray, *, is_linear: bool = True) -> np.ndarray`, `dequantize_s1_int16_db(arr: np.ndarray) -> np.ndarray`, `s1_group_path(source_catalog: str, orbit_direction: Literal["ASCENDING", "DESCENDING"], relative_orbit: int) -> str`, `ArdCubeBuilder(settings: Settings, repo: TerranRepository)`:
    - `ensure_cube_structure(aoi: AoiRecord) -> Path`
    - `append_s2_slice(aoi: AoiRecord, acquisition_utc: str, bands_12_raw: np.ndarray, scl: np.ndarray, *, solar_zenith_deg: float, omni_mask: np.ndarray | None = None, is_collection1: bool = True, processing_baseline: float | None = None) -> CubeSliceRecord`
    - `append_s1_slice(aoi: AoiRecord, source_catalog: str, orbit_direction: Literal["ASCENDING", "DESCENDING"], relative_orbit: int, acquisition_utc: str, vv_vh: np.ndarray, *, is_linear: bool = True, ls_mask: np.ndarray | None = None, platform: str = "sentinel-1c", stac_item_id: str = "") -> CubeSliceRecord`
    - `write_static_terrain(aoi: AoiRecord, layers: dict[str, np.ndarray]) -> Path`
    - `append_alphaearth_slice(aoi: AoiRecord, year: int, emb_64_int8: np.ndarray) -> CubeSliceRecord`.

- [ ] **Step 1: Write the failing test in `tests/test_eo_stac_and_cube.py` (pins Review Focus #2)**
```python
def test_s2_boa_offset_nodata_and_low_water_no_uint16_underflow():
    """Review Focus #2: raw 0 -> 65535 nodata; DN 1..999 clamps to 0 without uint16 wraparound."""
    raw = np.array([0, 1, 500, 999, 1000, 2500, 11500], dtype=np.uint16)
    norm = normalize_s2_boa_offset(raw, is_collection1=True, processing_baseline=5.11)
    assert norm.dtype == np.uint16 and norm.tolist() == [65535, 0, 0, 0, 0, 1500, 10000]
    legacy = normalize_s2_boa_offset(np.array([0, 500, 2500], np.uint16), is_collection1=False, processing_baseline=3.01)
    assert legacy.tolist() == [65535, 500, 2500]
    # compute_omni_mask deterministic fallback maps SCL cloud/shadow classes (3,8,9,10) to 1..3 and clear (4) to 0
    mask = compute_omni_mask(np.zeros((12, 4, 4), np.uint16), scl=np.array([[4, 9, 10, 3]] * 4, np.uint8))
    assert mask.dtype == np.uint8 and mask[0].tolist() == [0, 1, 2, 3]

def test_stac_requester_pays_guard_sas_expiry_and_stac_geoparquet(tmp_settings):
    assert CDSE_STAC_URL == "https://stac.opensearch.dataspace.copernicus.eu/v1"
    with pytest.raises(ValueError, match="requester-pays"):
        discover_stac_items(aoi, "2026-11-01T00:00:00Z", "2026-12-01T00:00:00Z",
                            collections=("sentinel-1-grd",), catalog="earth_search")
    assert sas_seconds_remaining("https://ex.blob/a.tif?se=2026-12-10T12:05:00Z",
                                 now_utc=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)) == 300.0
    assert upsert_stac_geoparquet([sample_s1c_item], "planetary_computer", aoi, tmp_settings.stac_items_path).exists()

def test_zarr_v3_time1_shards_s1_orbit_isolation_and_static_terrain_guard(tmp_settings):
    # Append S2 (12, 64, 64) with raw[:,0,0]=0 & raw[:,1,1]=2000; append S1 PC Asc rel139 & Desc rel066
    # Mock odc.stac.load and assert load_stac_item_to_aoi_grid passes crs=aoi.metric_crs, resolution=aoi.grid_res_m, groupby="solar_day"
    # Assert s2_l2a/bands.shards[0] == 1, bands[0,0,0,0] == 65535, bands[0,0,1,1] == 1000, sibling omni_mask & scl exist
    # Assert s1_rtc/planetary_computer/asc_rel139/backscatter.shards[0] == 1 & per-orbit ls_mask exists
    # Assert write_static_terrain rejects 'ls_mask' with ValueError; cube_slices rows persisted in SQLite
    assert np.allclose(dequantize_s1_int16_db(quantize_s1_db_int16(np.array([0.1]))), [-10.0], atol=0.02)
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_eo_stac_and_cube.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.eo'`).
- [ ] **Step 3: Implement `src/terran/eo/stac.py` and `src/terran/eo/cube.py`**
  - `stac.py`: enforce `FORBIDDEN_EARTH_SEARCH_COLLECTIONS`; parse SAS `se` query param; 5-attempt exponential backoff + jitter on HTTP `429/503/504`; never filter on `S1A`/`S1B`; merge deduplicated `stac_items.parquet` via `rustac` / Arrow.
  - `cube.py`:
    - `load_stac_item_to_aoi_grid`: wraps `odc.stac.load([item], bands=list(bands), crs=aoi.metric_crs, resolution=aoi.grid_res_m, bbox=json.loads(aoi.bbox_json), groupby="solar_day")` and aligns coordinates to `(aoi.grid_origin_x, aoi.grid_origin_y)`.
    - `compute_omni_mask`: invokes `omnicloudmask.predict_from_array` on normalized `(R=B04, G=B03, NIR=B08)` when `omnicloudmask` is installed; falls back deterministically to ESA SCL mapping (`0`→`255`, `3`→`3` shadow, `8`/`9`→`1` thick cloud, `10`→`2` thin cloud, else `0` clear) when optional `ml` extra is absent.
    ```python
    def normalize_s2_boa_offset(raw_dn: np.ndarray, *, is_collection1: bool = True,
                                processing_baseline: float | None = None, stac_offset: float | None = None) -> np.ndarray:
        nodata = raw_dn == 0
        work = raw_dn.astype(np.int32)
        if stac_offset is not None and stac_offset < 0:
            work -= round(-stac_offset * 10000)
        elif is_collection1 or (processing_baseline is not None and processing_baseline >= 4.0):
            work -= 1000
        out = np.clip(work, 0, 10000).astype(np.uint16)
        out[nodata] = 65535
        return out
    ```
    `ArdCubeBuilder` creates Zarr v3 arrays with Zstd level 3 (`zarrs` codec when enabled) and `shards[0] == 1` (`(1, 12, 1024, 1024)` / `(1, 1, 256, 256)` S2, `(1, 2, 1024, 1024)` / `(1, 1, 256, 256)` S1, `(1, 64, 1024, 1024)` / `(1, 64, 256, 256)` AlphaEarth), calls `compute_omni_mask` when `omni_mask is None`, rejects `"ls_mask"` in `write_static_terrain`, and inserts `cube_slices` into SQLite.
- [ ] **Step 4: Run test + lint to verify pass** — `uv run pytest tests/test_eo_stac_and_cube.py -v && uv run ruff check src/terran/eo tests/test_eo_stac_and_cube.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/eo/__init__.py src/terran/eo/stac.py src/terran/eo/cube.py tests/test_eo_stac_and_cube.py && git commit -m "feat: add EO STAC discovery with SAS/requester-pays guards and time=1 sharded Zarr v3 ARD cube builder"`

---

### Task 7: TiTiler Custom SAR Algorithms (`sar_dualpol_rgb`, `sar_change_rgb`) & Docker Compose / Martin / Caddy Infrastructure

**Files:** Create `src/terran/titiler_algos/__init__.py`, `src/terran/titiler_algos/sar.py`, `docker/Dockerfile.{api,collector,titiler}`, `docker-compose.yml`, `config/martin.yaml`, `config/Caddyfile`; Test `tests/test_titiler_sar_algos.py`

**Interfaces:**
- Consumes: `titiler.core.algorithm.BaseAlgorithm`, `rio_tiler.models.ImageData`.
- Produces:
  - `src/terran/titiler_algos/sar.py`: `SarDualPolRGB(BaseAlgorithm)`, `SarChangeRGB(BaseAlgorithm)`, `TERRAN_ALGORITHMS`, `create_titiler_app() -> FastAPI`.
  - Operational configs: `docker-compose.yml`, `docker/Dockerfile.{api,collector,titiler}`, `config/martin.yaml`, `config/Caddyfile`.

- [ ] **Step 1: Write the failing test in `tests/test_titiler_sar_algos.py`**
```python
def test_sar_dualpol_and_change_rgb_color_semantics():
    assert "sar_dualpol_rgb" in TERRAN_ALGORITHMS.data and "sar_change_rgb" in TERRAN_ALGORITHMS.data
    dual = np.ma.array([[[0, -2500]], [[-500, -3000]]], dtype=np.int16)  # bright metal vs calm water
    out = SarDualPolRGB(input_scale="db_int16")(ImageData(dual))
    assert out.array.dtype == np.uint8 and out.array.shape == (3, 1, 2)
    assert (out.array[0, 0, 0], out.array[1, 0, 0]) == (255, 255) and (out.array[0, 0, 1], out.array[1, 0, 1]) == (0, 0)
    # px0 arrived (-25->0 dB = Cyan 0,255,255); px1 departed (0->-25 dB = Red 255,0,0); px2 static = gray
    pair = np.ma.array([[[-25.0, 0.0, -12.5]], [[0.0, -25.0, -12.5]]], dtype=np.float32)
    chg = SarChangeRGB(pol="vv")(ImageData(pair))
    assert chg.array[:, 0, 0].tolist() == [0, 255, 255] and chg.array[:, 0, 1].tolist() == [255, 0, 0]
    assert chg.array[0, 0, 2] == chg.array[1, 0, 2] == chg.array[2, 0, 2]

def test_docker_compose_enforces_titiler_ro_no_secrets_and_localhost_bindings():
    svcs = yaml.safe_load(Path("docker-compose.yml").read_text())["services"]
    assert {"collector-worker", "api-scheduler", "martin", "titiler"}.issubset(svcs)
    assert all(":ro" in v for v in svcs["titiler"]["volumes"])
    tit_env = str(svcs["titiler"]["environment"])
    assert "VSI_CACHE_SIZE" in tit_env and "R2_" not in tit_env and "CDSE_" not in tit_env
    for s in ("api-scheduler", "martin", "titiler"):
        assert all(str(p).startswith("127.0.0.1:") for p in svcs[s].get("ports", []))
    assert Path("config/martin.yaml").exists() and Path("config/Caddyfile").exists()
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_titiler_sar_algos.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.titiler_algos'`).
- [ ] **Step 3: Implement TiTiler SAR algorithms and Docker/Martin/Caddy configs**
  - `sar.py`: `SarDualPolRGB` supports `linear`/`db`/`db_int16`, clips `R=VV[-25,0]`, `G=VH[-30,-5]`, `B=(VV-VH)[0,15]` → `uint8`; `SarChangeRGB` selects `(0,1)` for `pol="vv"` or `(2,3)` for `pol="vh"`, clips `[-25,0]` → `R=T0, G=T1, B=T1` `uint8`; `create_titiler_app` mounts `titiler.core.factory.TilerFactory` (`/cog`) and `titiler.xarray.factory.TilerFactory` (`/zarr`) with `TERRAN_ALGORITHMS`.
  - `docker/Dockerfile.{api,collector,titiler}`, `docker-compose.yml` (4 core services + optional `caddy` under `profiles: ["public-https"]`, `127.0.0.1` ports, `titiler` RO mounts + Spec §5.2 GDAL env vars), `config/martin.yaml`, `config/Caddyfile`.
- [ ] **Step 4: Run test + lint + compose validation** — `uv run pytest tests/test_titiler_sar_algos.py -v && uv run ruff check src/terran/titiler_algos tests/test_titiler_sar_algos.py && docker compose config -q` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/titiler_algos/__init__.py src/terran/titiler_algos/sar.py docker/ docker-compose.yml config/martin.yaml config/Caddyfile tests/test_titiler_sar_algos.py && git commit -m "feat: add TiTiler SAR dual-pol/change algorithms and Docker Compose, Martin, Caddy configs"`

---

### Task 8: Live & Historical Traffic Adapters (Kystverket TCP, BarentsWatch, Digitraffic MQTT, `adsb.fi`, `adsb.lol`, HAIS/DMA Backfills) & `collector-worker`

**Files:** Create `src/terran/traffic/adapters/{__init__,base,ais_nordic,adsb,backfills}.py`, `src/terran/traffic/worker.py`; Test `tests/test_traffic_adapters.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseTier`, `LicenseProfile`, `is_tier_allowed`.
- Consumes (Task 2): `TerranRepository`, `AoiRecord`, `CollectorStateRecord`, `VesselRecord`, `AircraftRecord`.
- Consumes (Task 5): `normalize_ais_record`, `normalize_adsb_record`, `normalize_batch`, `StatefulTrackThinner`, `StagingBuffer`.
- Produces:
  - `src/terran/traffic/adapters/base.py`: `TokenBucket(rate_per_sec: float, capacity: float)` (`async acquire() -> None`), `DailyQuotaTracker(daily_limit: int)` (`consume() -> bool`), `TrafficAdapter(Protocol)`.
  - `src/terran/traffic/adapters/ais_nordic.py`: `parse_nmea_aivdm_line(line: str, now_utc: datetime) -> tuple[dict | None, VesselRecord | None]`, `KystverketTcpAdapter`, `BarentsWatchAdapter` (`async backfill_gap(bbox: tuple[float, float, float, float], start_utc: str, end_utc: str) -> list[dict]`), `DigitrafficMqttAdapter` (`build_headers() -> dict[str, str]`, `subscriptions: tuple[str, ...]`, `normalize_mqtt_payload(topic: str, payload: dict) -> dict | None`).
  - `src/terran/traffic/adapters/adsb.py`: `coalesce_aoi_circles(aois: list[AoiRecord], max_radius_nm: float = 250.0) -> list[tuple[float, float, float]]`, `AdsbFiAdapter` (`NON_COMMERCIAL`, `0.5 req/s`), `AdsbLolAdapter` (`SHARE_ALIKE_ODBL`, 500/1000/7200 daily cap), `LocalRtlSdrAdapter` (`SELF_OWNED_RF`).
  - `src/terran/traffic/adapters/backfills.py`: `ingest_hais_parquet(parquet_path: Path, aoi: AoiRecord, settings: Settings) -> Path`, `ingest_dma_csv_zip(zip_path: Path, aoi: AoiRecord, settings: Settings) -> Path`.
  - `src/terran/traffic/worker.py`: `CollectorWorker(settings: Settings, repo: TerranRepository)` (`select_enabled_adapters() -> list[TrafficAdapter]`, `process_position(domain: Literal["ais", "adsb"], raw: dict, adapter: TrafficAdapter) -> bool`, `async handle_tcp_reconnect_gap(down_seconds: float, aoi: AoiRecord) -> int`, `create_health_app() -> FastAPI`).

- [ ] **Step 1: Write the failing test in `tests/test_traffic_adapters.py`**
```python
def test_nmea_digitraffic_and_250nm_circle_coalescing(tmp_settings):
    circles = coalesce_aoi_circles([narvik_aoi, tromso_aoi], max_radius_nm=250.0)
    assert len(circles) == 1 and circles[0][2] <= 250.0  # Narvik & Tromso (~76 NM) -> 1 circle
    pos, vessel = parse_nmea_aivdm_line("!AIVDM,1,1,,B,13u?etPv2;0n:dDPwUM1U1Cb069D,0*24", t0)
    assert pos is not None and pos["mmsi"] == 265547250 and vessel is None
    dt = DigitrafficMqttAdapter(tmp_settings)
    assert dt.build_headers()["Accept-Encoding"] == "gzip" and "Digitraffic-User" in dt.build_headers()
    assert "vessels-v2/status" in dt.subscriptions
    assert dt.normalize_mqtt_payload("vessels-v2/230123456/location",
                                     {"time": 1796904000, "lat": 60.1, "lon": 24.9})["ts_utc"].year == 2026

def test_license_gating_and_hais_dma_backfills(tmp_settings, tmp_path):
    # commercial_permissive_only marks adsb_fi & adsb_lol 'disabled_by_license'; enables kystverket_tcp
    # DMA zip with 1 Class B Pleasure (type 37) + 2 duplicate multi-station Cargo rows -> outputs 1 row
    # HAIS Parquet with 1 row inside AOI -> outputs 1 staging GeoParquet row
    assert pq.read_table(ingest_dma_csv_zip(dma_zip, aoi, commercial)).num_rows == 1
    assert pq.read_table(ingest_hais_parquet(hais_pq, aoi, commercial)).num_rows == 1
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_traffic_adapters.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.traffic.adapters'`).
- [ ] **Step 3: Implement traffic adapters and `CollectorWorker`**
  - `base.py`: async `TokenBucket` (`0.5 req/s` for `adsb.fi`) and `DailyQuotaTracker` (500 keyless / 1000 adhoc / 7200 feeder for `adsb.lol`).
  - `ais_nordic.py`: `pyais.decode` routing Msg 1/2/3/18/27 → position dict and Msg 5/24 → `VesselRecord`; `BarentsWatchAdapter` OAuth2 `client_credentials` + `backfill_gap`; `DigitrafficMqttAdapter` enforcing gzip header, `Digitraffic-User`, `vessels-v2/status`, and ms-vs-s timestamp detection (`> 1e12`).
  - `adsb.py`: greedy circle cover `<= 250 NM`; `AdsbFiAdapter`, `AdsbLolAdapter`, `LocalRtlSdrAdapter`.
  - `backfills.py`: `ingest_hais_parquet` and `ingest_dma_csv_zip` (dedups multi-station `(mmsi, ts_utc)` keeping richest row; drops private Class B under `settings.strip_private_class_b`).
  - `worker.py`: `CollectorWorker` checks `is_tier_allowed`, records `disabled_by_license` in `collector_state`, runs exponential reconnect `2s->60s`, triggers BarentsWatch backfill on TCP drops `>300 s`, emits `system_health`/`warning` alert if down `>600 s`, serves `/health` & ring-buffer `/ws` on `:8090`.
- [ ] **Step 4: Run test + lint to verify pass** — `uv run pytest tests/test_traffic_adapters.py -v && uv run ruff check src/terran/traffic tests/test_traffic_adapters.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/traffic/adapters/ src/terran/traffic/worker.py tests/test_traffic_adapters.py && git commit -m "feat: add Nordic AIS, coalesced ADS-B, HAIS/DMA backfill adapters, and collector-worker"`

---

### Task 9: Pluggable CV Contracts, Tier 1 (`s2_omni_cva`, `s1_rtc_cusum` + `sar_change_pair.tif`) & Tier 2 (`alphaearth_cosine`, `SampleManifest`, sklearn Probe)

**Files:** Create `src/terran/cv/{__init__,contracts,tier1_optical,tier1_sar,tier2_embeddings,runner}.py`; Test `tests/test_cv_detectors.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseTier`, `compute_h3_cells_uint64`, `write_geoparquet_1_1`, `new_uuid7`.
- Consumes (Task 2): `TerranRepository`, `AoiRecord`, `DetectorRunRecord`, `ReviewEventRecord`.
- Consumes (Task 6): `ArdCubeBuilder`, `dequantize_s1_int16_db`, `s1_group_path`, `S2_ALL_12_BANDS`.
- Produces:
  - `src/terran/cv/contracts.py`: Spec §9.2 `DetectorSpec`, `DetectorContext`, `DetectorResult`, `ChangeDetector(Protocol)`, `write_cog(arr: np.ndarray, path: Path, transform: Affine, crs: str, nodata: float | int, band_descriptions: tuple[str, ...] | None = None) -> Path`, `vectorize_change_mask(mask: np.ndarray, score: np.ndarray, transform: Affine, metric_crs: str, *, run_id: str, aoi_id: str, detector_name: str, t0_utc: str, t1_utc: str, orbit_direction: str, static_elev: np.ndarray, min_area_m2: float = 300.0, simplify_m: float = 2.0, default_change_type: str = "other_change") -> pa.Table`.
  - `src/terran/cv/tier1_optical.py`: `S2OmniCvaDetector` (`spec.name="s2_omni_cva"`, `tier=1`, `orbit_policy="optical_only"`).
  - `src/terran/cv/tier1_sar.py`: `S1RtcCusumDetector` (`spec.name="s1_rtc_cusum"`, `tier=1`, `orbit_policy="separate_orbit_and_catalog"`).
  - `src/terran/cv/tier2_embeddings.py`: `AlphaEarthCosineDetector` (`spec.name="alphaearth_cosine"`, `tier=2`, `orbit_policy="multimodal_fused"`), `compute_spatial_split(h3_r6: int) -> Literal["train", "val", "test"]`, `export_sample_manifest(aoi: AoiRecord, repo: TerranRepository, settings: Settings) -> Path`, `train_tier2_probe(manifest_path: Path, model_out_path: Path, min_labels: int = 25) -> dict`.
  - `src/terran/cv/runner.py`: `DETECTOR_REGISTRY: dict[str, ChangeDetector]`, `run_detector(detector_name: str, aoi: AoiRecord, ctx: DetectorContext, repo: TerranRepository) -> tuple[DetectorRunRecord, DetectorResult]`.

- [ ] **Step 1: Write the failing test in `tests/test_cv_detectors.py`**
```python
def test_tier1_sar_optical_and_tier2_detectors_with_guardrails(tmp_settings):
    # 64x64 cube with static_terrain elev=15.0m:
    # 1) S1 Asc rel139 (9 passes): pass 8 adds -4 dB regional wet-snow drop + 10x10 +10 dB target + anomaly inside ls_mask=2
    run_rec, res_s1 = run_detector("s1_rtc_cusum", aoi, ctx_s1, repo)
    assert run_rec.status == "succeeded" and res_s1.sar_change_pair_cog_path.exists()
    assert res_s1.metrics["wet_snow_or_freeze_thaw_risk"] is True
    raw_s1 = pq.read_table(res_s1.raw_events_parquet_path)
    assert raw_s1.num_rows == 1  # layover masked; 10,000 m2 target detected
    assert {"t0_utc", "t1_utc", "event_elev_m", "h3_r5", "h3_r8", "bbox", "geometry"}.issubset(raw_s1.column_names)
    assert raw_s1.to_pylist()[0]["event_elev_m"] == pytest.approx(15.0, abs=0.1)
    # 2) S2 Optical (4 clear passes, pass 3 drops B08 NIR / raises B04 Red on 10x10 patch) -> >=1 raw event;
    #    solar_zenith_deg=85.0 sets metrics["optical_polar_night_or_cloud_gap"] is True
    # 3) AlphaEarth (2024 vs 2025 orthogonal 64-D vector flip on 10x10 patch) -> >=1 raw event

def test_spatial_split_deterministic_and_tier2_probe_trains_on_25_labels(tmp_settings):
    assert compute_spatial_split(604123456789) == compute_spatial_split(604123456789)
    # Seed 28 reviewed events (14 confirmed_change, 14 false_positive) -> export_sample_manifest -> train_tier2_probe
    metrics = train_tier2_probe(manifest_path, tmp_settings.detections_dir / "probe.joblib", min_labels=25)
    assert metrics["n_samples"] == 28 and metrics["train_accuracy"] >= 0.8
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_cv_detectors.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.cv'`).
- [ ] **Step 3: Implement CV contracts, Tier 1 optical/SAR, Tier 2 embeddings/manifest/probe, and runner**
  - `contracts.py`: Spec §9.2 dataclasses/Protocol; `write_cog` writes tiled GeoTIFF + overviews `[2,4,8]`; `vectorize_change_mask` extracts `mask==1` via `rasterio.features.shapes`, filters `area >= 300.0 m²`, simplifies `2.0 m`, samples `event_elev_m` from `/static_terrain[0]`, reprojects to `OGC:CRS84`, writes immutable `raw_events.parquet`.
  - `tier1_optical.py`: selects latest clear pass (`cloud_free_aoi_frac >= 0.70`) vs 3-pass clear median, computes `dNDVI/dNDWI/dNBR/CVA`, MAD Z-score (`> 3.5`), 3×3 `binary_opening`; flags `optical_polar_night_or_cloud_gap` on `solar_zenith_deg > 80.0` or clear overlap `< 0.20`.
  - `tier1_sar.py`: validates `relative_orbit is not None`, reads isolated `/s1_rtc/{catalog}/{asc|desc}_rel{NNN}/`, stateless last 8–12 passes, 3×3 Lee filter, computes AOI median `ΔdB` across `ls_mask==0` (if `|ΔdB| >= 3.0 dB`, subtracts shift and sets `wet_snow_or_freeze_thaw_risk=True`), masks `ls_mask > 0` (`mask=255`), writes `sar_change_pair.tif` (`[VV_t0_dB, VV_t1_dB, VH_t0_dB, VH_t1_dB]`), `change_score.tif`, `change_mask.tif`, `raw_events.parquet`.
  - `tier2_embeddings.py`: `AlphaEarthCosineDetector` (`1 - dot(e_t0, e_t1)`); `compute_spatial_split` (`xxhash.xxh64_intdigest(str(h3_r6)) % 10`: `0..6` train, `7..8` val, `9` test); `export_sample_manifest` (all Spec §9.1 columns); `train_tier2_probe` (`LogisticRegression` persisted via `joblib`, enforcing `>= min_labels`).
  - `runner.py`: registers all 3 detectors and updates `detector_runs` status/URIs in SQLite.
- [ ] **Step 4: Run test + lint to verify pass** — `uv run pytest tests/test_cv_detectors.py -v && uv run ruff check src/terran/cv tests/test_cv_detectors.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/cv/ tests/test_cv_detectors.py && git commit -m "feat: add pluggable CV contracts, Tier 1 optical/SAR detectors, Tier 2 embeddings, manifest, and probe"`

---

### Task 10: Cross-Layer Spatiotemporal Correlation Engine (Patterns 1–3, Caveat Flags) & Incident/Re-Correlation Lifecycle

**Files:** Create `src/terran/correlation/{__init__,engine,lifecycle}.py`; Test `tests/test_correlation_and_incidents.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseProfile`, `LicenseTier`, `allowed_license_tiers`, `write_geoparquet_1_1`, `new_uuid7`.
- Consumes (Task 2): `TerranRepository`, `AoiRecord`, `DetectorRunRecord`, `IncidentRecord`, `ReviewEventRecord`.
- Consumes (Task 3): `open_duckdb`, `register_tracks_view`.
- Produces:
  - `src/terran/correlation/engine.py`: `correlate_geology_pattern1(con: duckdb.DuckDBPyConnection, raw_events_parquet: Path, aoi: AoiRecord, settings: Settings) -> dict[str, dict]`, `correlate_traffic_pattern2(con: duckdb.DuckDBPyConnection, raw_events_parquet: Path, aoi: AoiRecord, settings: Settings, *, license_profile: LicenseProfile | None = None) -> dict[str, dict]`, `interpolate_overpass_pattern3(con: duckdb.DuckDBPyConnection, aoi: AoiRecord, settings: Settings, *, t_sat_utc: str, event_lon: float, event_lat: float, license_profile: LicenseProfile | None = None) -> dict[str, list[dict]]`, `build_caveat_flags(*, aoi: AoiRecord, traffic_row: dict, run_metrics: dict, correlation_window_capped: bool, overlaps_norway_12nm_deep: bool = False) -> dict[str, bool]`.
  - `src/terran/correlation/lifecycle.py`: `correlate_detector_run(run_id: str, settings: Settings, repo: TerranRepository, *, mode: Literal["provisional", "final"] = "provisional", license_profile: LicenseProfile | None = None) -> Path`, `run_deferred_recorrelation(settings: Settings, repo: TerranRepository, *, now_utc: datetime | None = None) -> int`, `recorrelate_for_license_profile(settings: Settings, repo: TerranRepository, target_profile: LicenseProfile, *, aoi_slug: str | None = None) -> int`.

- [ ] **Step 1: Write the failing test in `tests/test_correlation_and_incidents.py` (pins Review Focus #4)**
```python
def test_pattern2_no_fanout_landed_heli_365d_cap_and_license_recorrelation(tmp_settings):
    """Review Focus #4: AIS+ADSB never multiplies jamming pings; landed heli matches; 365d capped to 14d."""
    # Stage 3 AIS vessels (t1-2h, ship_type_code=33) + 1 AIS vessel at t1-30d (excluded by 14d cap)
    # Stage 2 ADS-B pings (t1±5m) from landed heli (alt_baro='ground', category='A7', nic=3, adapter='adsb_fi', NON_COMMERCIAL)
    # Correlate 365-day annual event (2025-12-10 -> 2026-12-10)
    corr_pq = correlate_detector_run("run-ann", tmp_settings, repo, mode="provisional")
    assert corr_pq.exists() and raw_pq.exists()
    ev = repo.get_review_event("ev-1")
    summary, caveats = json.loads(ev.correlation_summary_json), json.loads(ev.caveat_flags_json)
    assert summary["unique_vessels"] == 3 and summary["workboat_or_dredger_present"] is True
    assert summary["landed_aircraft_present"] is True and summary["helicopter_present"] is True
    assert summary["low_nic_jamming_pings"] == 2  # NOT 6 (zero 3x AIS fan-out!)
    assert caveats["correlation_window_capped"] is True and caveats["gnss_jamming_risk"] is True
    assert "NON_COMMERCIAL" in json.loads(ev.source_license_tiers_json)
    assert run_deferred_recorrelation(tmp_settings, repo, now_utc=t1 + timedelta(hours=25)) == 1
    assert repo.get_review_event("ev-1").correlation_status == "final"
    assert recorrelate_for_license_profile(tmp_settings, repo, LicenseProfile.commercial_permissive_only) == 1
    assert "NON_COMMERCIAL" not in json.loads(repo.get_review_event("ev-1").source_license_tiers_json)
    assert json.loads(repo.get_review_event("ev-1").correlation_summary_json)["unique_low_alt_aircraft"] == 0

def test_pattern3_overpass_gap_refusal_and_incident_clustering(tmp_settings):
    # AIS pings at t_sat±4m (480s <= 600s) -> interpolated match returned; t_sat±8m (960s > 600s) -> refused
    # Second corroborating S1 DESC run within 50m & 45d attaches to existing incident_id (corroborating_run_count == 2)
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_correlation_and_incidents.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.correlation'`).
- [ ] **Step 3: Implement `src/terran/correlation/engine.py` and `src/terran/correlation/lifecycle.py`**
  - `engine.py`: implement Spec §8.2 SQL Patterns 1–3 (`Pattern 1`: bbox filter → `ST_Intersects` → `SUM(overlap_m2)` before `arg_max` + 250 m `geology_lines` proximity; `Pattern 2`: separate `ais_agg` and `adsb_agg` CTEs before `LEFT JOIN`, `GREATEST(t0 - 24h, t1 - 14d)` window cap, `on_ground = TRUE OR COALESCE(alt_geom_m - $geoid_undulation_m, alt_baro_m) - event_elev_m <= 1500.0`; `Pattern 3`: `LEAD()` linear interpolation over `[t_sat - 15m, t_sat + 15m]` refusing `> 600 s` gaps within `500 m` vessels / `2,000 m` aircraft) and `build_caveat_flags` covering all 6 Spec §8.3 keys.
  - `lifecycle.py`: `correlate_detector_run` leaves `raw_events.parquet` untouched, writes `correlated_events.parquet` atomically via `.tmp` + `os.replace`, clusters open incidents within `h3.grid_disk(h3_r8, 1)` + `<= 100.0 m` + 45 days, merges `corroborating_sensors_json` / `source_license_tiers_json`, suppresses duplicate alerts unless new incident or cross-orbit/cross-sensor corroboration; `run_deferred_recorrelation` promotes `provisional -> final` when `t1_utc <= now - 24h`; `recorrelate_for_license_profile` regenerates outputs under `target_profile`.
- [ ] **Step 4: Run test + lint to verify pass** — `uv run pytest tests/test_correlation_and_incidents.py -v && uv run ruff check src/terran/correlation tests/test_correlation_and_incidents.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/correlation/ tests/test_correlation_and_incidents.py && git commit -m "feat: add DuckDB Patterns 1-3 correlation engine, caveat flags, incident dedup, and re-correlation lifecycle"`

---

### Task 11: FastAPI API Contract, GeoArrow IPC (`mode=points|trips`), APScheduler Jobs & Disk Watchdog

**Files:** Create `src/terran/api/{__init__,arrow_tracks,scheduler,app}.py`; Test `tests/test_api_and_scheduler.py`

**Interfaces:**
- Consumes (Task 1): `Settings`, `LicenseProfile`, `compute_alt_msl_m`.
- Consumes (Task 2): `TerranRepository`, `CubeSliceRecord`, `AlertRecord`, `backup_sqlite_db`.
- Consumes (Task 3): `open_duckdb`, `read_tracks`.
- Consumes (Task 5): `compact_staging_tracks`.
- Consumes (Task 6): `ArdCubeBuilder`, `discover_stac_items`, `upsert_stac_geoparquet`, `load_stac_item_to_aoi_grid`.
- Consumes (Task 9): `run_detector`, `export_sample_manifest`.
- Consumes (Task 10): `correlate_detector_run`, `interpolate_overpass_pattern3`, `run_deferred_recorrelation`, `recorrelate_for_license_profile`.
- Produces:
  - `src/terran/api/arrow_tracks.py`: `build_tracks_arrow_ipc(table: pa.Table, domain: Literal["ais", "adsb"], mode: Literal["points", "trips"], *, window_start_s: float, geoid_undulation_m: float) -> bytes`.
  - `src/terran/api/scheduler.py`: `DiskWatchdogResult(BaseModel)`, `run_disk_watchdog(settings: Settings, repo: TerranRepository, *, usage_ratio_override: float | None = None, now_utc: datetime | None = None) -> DiskWatchdogResult`, `hydrate_evicted_slice(slice_rec: CubeSliceRecord, settings: Settings, repo: TerranRepository, *, downloader: Callable[[str, Path], None] | None = None) -> bool`, `dispatch_alert_webhook(alert: AlertRecord, webhook_url: str | None) -> bool`, `build_scheduler(settings: Settings, repo: TerranRepository) -> AsyncIOScheduler`.
  - `src/terran/api/app.py`: `create_app(settings: Settings | None = None, *, start_scheduler: bool = False) -> FastAPI` exposing all 8 Spec §10.3 endpoints (`/api/v1/aois`, `/api/v1/incidents`, `/api/v1/events`, `/api/v1/events/{id}/context`, `/api/v1/events/{id}/review`, `/api/v1/tracks/arrow`, `/api/v1/live/traffic`, `/api/v1/alerts`, `/api/v1/alerts/{id}/ack`, `/api/v1/jobs/trigger`, `/api/v1/health`).

- [ ] **Step 1: Write the failing test in `tests/test_api_and_scheduler.py` (pins Review Focus #5)**
```python
def test_evicted_shard_202_hydrating_arrow_points_and_trips_gap_split_and_review_endpoints(tmp_settings):
    """Review Focus #5: evicted R2 shard -> HTTP 202 hydrating; trips Arrow splits >15m/>2m/>50km gaps with float32 t_rel_s."""
    # POST /api/v1/aois -> 201; seed evicted slice (local_present=0, r2_synced=1) + matching event
    resp_202 = client.get("/api/v1/events/ev-hydr/context")
    assert resp_202.status_code == 202 and resp_202.json()["status"] == "hydrating"
    repo.mark_slice_hydrated("sl-evicted", "2026-12-10T00:00:00Z")
    ok = client.get("/api/v1/events/ev-hydr/context")
    assert ok.status_code == 200 and ok.json()["preview_chips"]["sar_change_rgb"].startswith("/cog/")
    assert "sig=" not in ok.json()["preview_chips"]["sar_change_rgb"]

    # Stage 5 ADS-B pings with 5-min gap (>2m) & 100km jump (>50km) -> mode=points=5 rows, mode=trips=3 LineStringZ rows
    r_pts = client.get("/api/v1/tracks/arrow", params={"aoi_id": aoi_id, "domain": "adsb", "mode": "points", "t0": t0, "t1": t1})
    assert r_pts.headers["content-type"] == "application/vnd.apache.arrow.stream"
    assert ipc.open_stream(r_pts.content).read_all().num_rows == 5
    r_trp = client.get("/api/v1/tracks/arrow", params={"aoi_id": aoi_id, "domain": "adsb", "mode": "trips", "t0": t0, "t1": t1})
    trp_tbl = ipc.open_stream(r_trp.content).read_all()
    assert trp_tbl.num_rows == 3 and trp_tbl.schema.field("t_rel_s").type == pa.list_(pa.float32())
    assert wkb.loads(trp_tbl["geometry"][0].as_py()).has_z
    # PATCH /api/v1/events/{id}/review, GET/POST /api/v1/alerts/{id}/ack, GET /api/v1/health return 200

def test_disk_watchdog_75_warn_and_85_db_before_unlink(tmp_settings):
    assert run_disk_watchdog(tmp_settings, repo, usage_ratio_override=0.78, now_utc=now).evicted_slice_ids == []
    assert run_disk_watchdog(tmp_settings, repo, usage_ratio_override=0.88, now_utc=now).evicted_slice_ids == ["old-synced"]
    assert not shard_file.exists() and repo.list_cube_slices(aoi_id=aoi.aoi_id)[0].local_present == 0
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_api_and_scheduler.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.api'`).
- [ ] **Step 3: Implement `arrow_tracks.py`, `scheduler.py`, and `app.py`**
  - `arrow_tracks.py`: `mode="points"` emits flat GeoArrow Point + `float32 t_rel_s` (`ts_epoch_s - window_start_s`) + `float32 alt_msl_m`; `mode="trips"` splits entity trajectories whenever `Δt > 900.0 s` (AIS) / `Δt > 120.0 s` (ADS-B) or haversine jump `> 50_000.0 m`, emitting WKB `LineStringZ` (`z=alt_msl_m` ADS-B, `0.0` AIS) + parallel `list<float32> t_rel_s` serialized via `pa.ipc.new_stream`.
  - `scheduler.py`: `run_disk_watchdog` alerts at `>= 0.75`, and at `>= 0.85` flips `cube_slices.local_present = 0` before unlinking >90d R2-synced shard files; `build_scheduler` registers all Spec §11.1 cron jobs with `asyncio.Lock` `compute_lock` and `io_lock`; `dispatch_alert_webhook` POSTs warning/critical alerts to `TERRAN_ALERT_WEBHOOK_URL` if set.
  - `app.py`: implements all 8 Spec §10.3 endpoints; `GET /api/v1/events/{id}/context` returns `HTTP 202 {"status":"hydrating","retry_after_s":5}` when a required shard is `(local_present=0, r2_synced=1)` and schedules background hydration; emits plain relative `/cog/preview.png?...` URLs.
- [ ] **Step 4: Run test + lint to verify pass** — `uv run pytest tests/test_api_and_scheduler.py -v && uv run ruff check src/terran/api tests/test_api_and_scheduler.py` → Expected: PASS.
- [ ] **Step 5: Commit** — `git add src/terran/api/ tests/test_api_and_scheduler.py && git commit -m "feat: add FastAPI contract, GeoArrow points/trips IPC, APScheduler jobs, and disk watchdog"`

---

### Task 12: `terran` CLI, Phase 1 Marimo + Lonboard v0.17 Triage App & Full Offline End-to-End Vertical Slice Verification

**Files:** Create `src/terran/cli.py`, `src/terran/ui/__init__.py`, `src/terran/ui/triage_app.py`; Test `tests/test_cli_and_e2e_vertical_slice.py`

**Interfaces:**
- Consumes (Tasks 1–11): `Settings`, `LicenseProfile`, `init_sqlite_db`, `backup_sqlite_db`, `TerranRepository`, `run_geology_etl`, `build_geology_pmtiles`, `compact_staging_tracks`, `ingest_hais_parquet`, `ingest_dma_csv_zip`, `discover_stac_items`, `upsert_stac_geoparquet`, `load_stac_item_to_aoi_grid`, `ArdCubeBuilder`, `run_detector`, `export_sample_manifest`, `train_tier2_probe`, `correlate_detector_run`, `recorrelate_for_license_profile`, `create_app`.
- Produces:
  - `src/terran/cli.py`: Typer `app` (`init`, `aoi add|list`, `geology etl`, `stac sync`, `cube build`, `backfill hais|dma`, `tracks compact`, `cv run`, `re-correlate --license-profile`, `manifest export`, `probe train`, `backup`, `serve`).
  - `src/terran/ui/triage_app.py`: Marimo + Lonboard v0.17 reactive app (~150–250 LOC) with pure testable helpers `load_triage_queue(repo: TerranRepository, aoi_slug: str | None = None) -> list[dict]`, `build_event_chip_urls(run: DetectorRunRecord, event: ReviewEventRecord) -> dict[str, str]`, `submit_triage_verdict(repo: TerranRepository, event_id: str, review_status: str, true_label: str | None, notes: str | None) -> ReviewEventRecord`.

- [ ] **Step 1: Write the failing vertical slice test in `tests/test_cli_and_e2e_vertical_slice.py`**
```python
def test_full_offline_phase0_phase1_vertical_slice(tmp_settings, tmp_path, monkeypatch):
    # 1) CLI `terran init` + `terran aoi add narvik-fjord --bbox 17.20,68.35,17.65,68.55 --region nordic`
    # 2) Run geology ETL (NGU gneis bedrock + nearby fault line in EPSG:25833)
    # 3) Build synthetic Zarr v3 cube (static_terrain + 8 S1 Asc rel139 passes w/ 10x10 change target) -> run `s1_rtc_cusum`
    # 4) Ingest compacted AIS dredger (PERMISSIVE) + staging landed heli (adsb_fi, NON_COMMERCIAL) + export registry mirrors
    # 5) Correlate provisional -> promote final at t1+25h -> verify Marimo helpers (queue, /cog/ chip URLs, verdict write)
    # 6) GET /api/v1/events/{id}/context -> dominant_bedrock_en == "Gneiss", workboat_or_dredger_present is True, overpass_matches["ais"] non-empty
    # 7) CLI `terran re-correlate --license-profile commercial_permissive_only` strips NON_COMMERCIAL from source_license_tiers_json
    # 8) CLI `terran backup` creates verified SQLite snapshot
    assert dossier["correlation_summary"]["dominant_bedrock_en"] == "Gneiss"
    assert "NON_COMMERCIAL" not in json.loads(repo.get_review_event(ev_id).source_license_tiers_json)
```
- [ ] **Step 2: Run test to verify it fails** — `uv run pytest tests/test_cli_and_e2e_vertical_slice.py -v` → Expected: FAIL (`ModuleNotFoundError: No module named 'terran.cli'`).
- [ ] **Step 3: Implement `src/terran/cli.py` and `src/terran/ui/triage_app.py`**
  - `cli.py`: thin Typer wrapper invoking `Settings()` and delegating directly to Tasks 2–11 functions (zero duplicated business logic).
  - `ui/triage_app.py`: ~180 LOC Marimo app (`marimo.App()`) exposing the 3 pure helper functions at module top level (importable without a live browser/lonboard runtime) plus reactive cells rendering Lonboard v0.17 interleaved MapLibre (`Map`, `PolygonLayer`, `TripsLayer`), TiTiler `sar_change_rgb` / `change_score` chips, caveat badges, and verdict submission to SQLite.
- [ ] **Step 4: Run full test suite + lint + static anti-goal audit** — `uv run pytest -v && uv run ruff check src/ tests/ && ! rg -n "aisstream\.io|stackstac|pg_tileserv|timvt|stac\.dataspace\.copernicus\.eu/v1|eodata\.cloudferro\.com" src/ config/ docker/ docker-compose.yml pyproject.toml` → Expected: All tests across all 12 tasks PASS, zero ruff warnings, zero anti-goal matches.
- [ ] **Step 5: Commit** — `git add src/terran/cli.py src/terran/ui/__init__.py src/terran/ui/triage_app.py tests/test_cli_and_e2e_vertical_slice.py && git commit -m "feat: add terran CLI, Marimo+Lonboard triage app, and offline E2E vertical slice tests"`
