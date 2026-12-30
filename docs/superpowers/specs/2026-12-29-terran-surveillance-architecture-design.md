# `terran_surveillance` — Architecture Blueprint & System Design

**Status:** Draft v2 — Reconciled Post-Verifier Audit (#16/#17)  
**Date:** 2026-12-29  
**Target Repository:** `/home/antigravity/AleksanderStorm/terran_surveillance`  
**Operating Profile:** Solo developer, single NVMe VPS / home server + optional Cloudflare R2 + burst serverless GPU  
**Primary Region:** Norway & Nordics first (configurable multi-AOI architecture with global fallbacks)

---

## Decision Provenance Legend

To prevent silent assumptions, every consequential technical decision in this document is explicitly tagged:

- **`[User-Settled]`** — Decided directly with the user during discovery. Builders **must** implement as specified.
- **`[Architect Call (to confirm)]`** — Concrete default chosen by the architecture team to remove builder guesswork. Treat as the binding build contract unless overridden prior to implementation.
- **`[Left to Builder]`** — Implementation detail intentionally delegated to the builder (internal package structure, styling, test harness details, etc.) provided all public contracts are respected.

---

## 1. Executive Summary & Intent ("The Why")

`terran_surveillance` is a personal, solo-maintainable geospatial surveillance, change-detection, and cross-layer investigation system. Its core mission **`[User-Settled]`** is detecting and explaining land, coastal, and infrastructure changes — construction, earthworks, clearing, coastal activity, and terrain anomalies — across configurable Areas of Interest (AOIs), starting in **Norway and the Nordics** with clean fallback adapters for **global** AOIs.

Detecting a pixel change in satellite imagery is rarely useful in isolation. A bright radar return on a fjord shoreline could be a new concrete pier, a moored work barge, wet-snow melt, or a landslide on unstable bedrock. To turn raw Earth Observation (EO) pixels into defensible insight, `terran_surveillance` fuses four orthogonal domains onto a single aligned spatiotemporal frame:

1. **Multi-Sensor Satellite & Elevation Observation:** Optical (`Sentinel-2 L2A`, all 12 bands normalized), all-weather Radar/SAR (`Sentinel-1 RTC` 10 m, strictly isolated by `(source_catalog, orbit_direction, relative_orbit)`), and high-resolution terrain/bathymetry (Kartverket 1 m DTM / 50 m bathymetry via Mapterhorn & Geonorge; global COP-DEM GLO-30 & GEBCO fallback).
2. **Real-Time & Historical Traffic Context:** Continuous AOI capture and historical backfills of maritime **AIS** (Kystverket, BarentsWatch, HAIS, Digitraffic, DMA) and aerial **ADS-B** (`adsb.fi`, `adsb.lol`, optional local RTL-SDR feeder) to correlate physical surface changes with vessels, dredgers, helicopters, and low-altitude aircraft.
3. **Subsurface, Seabed & Geohazard Context:** Harmonized bedrock, quaternary deposits, seabed substrate, submarine landslides, faults, and unstable rock slopes (NGU, EMODnet, Macrostrat, USGS).
4. **Dual-Contract CV / ML & Human-in-the-Loop Review:** Analysis-Ready Data (ARD) cubes (`Zarr v3` + `COG` + `GeoParquet` sample manifests) for custom Python/PyTorch research alongside standardized change-detection outputs supporting three progressive detector tiers (CPU physics baselines → zero-inference 10 m AlphaEarth embeddings → GPU foundation models) and an interactive human review loop.

### Architectural Thesis (`Approach A` + `Rust Depth 1`)

Most geospatial platforms fail solo developers by introducing massive operational drag (Postgres/PostGIS/TimescaleDB tuning, extension lockstep, `pgSTAC`, Kafka, Airflow, Kubernetes) before a single change event is detected. `terran_surveillance` deliberately adopts an **Ultra-Lean File-First Hybrid Lakehouse (`Approach A`)** **`[User-Settled]`**:

- **4 core Docker Compose containers** on a single NVMe VPS (8 vCPU, 16–32 GB RAM, 200–500 GB NVMe, ~\$30–60/mo): `collector-worker`, `api-scheduler`, `martin`, and `titiler` (+ optional `caddy` / host Tailscale).
- **Zero heavy GIS database administration:** **SQLite (WAL mode)** stores operational metadata (AOIs, registries, cube slice inventory, job state, incidents, review labels, alerts); **DuckDB 2.0 LTS Spatial** queries **GeoParquet 1.1** (tracks, subdivided geology, STAC catalog, events) and **Zarr v3** directly off local NVMe `/data`, with optional nightly sync to **Cloudflare R2** (\$0 egress) for browser PMTiles/COGs and burst cloud GPU (**Modal / RunPod**).
- **Rust-Under-the-Hood (`Depth 1`)** **`[User-Settled]`**: Zero custom Rust code in MVP — capture ~90% of Rust's performance via prebuilt `Martin` + PyO3 Rust wheels (`obstore`, `rustac`, `async-geotiff`, `geoarrow-rust`/`arro3`, `zarrs-python`, `uv`/`ruff`) while keeping backend/CV unified in Python and the web cockpit in TypeScript, with a clean 1-container swap boundary (**Depth 2**) for a standalone Rust collector if traffic throughput ever requires it.

### Non-Negotiable Day-1 Engineering Invariants

| # | Invariant | Concrete Rule | Failure Prevented |
|---|---|---|---|
| 1 | **Dual-CRS Discipline** | Store all vector interchange in `OGC:CRS84` (EPSG:4326, strict `lon,lat`); perform all distance, area, buffer, and raster/ML grid alignment in per-AOI metric CRS (`EPSG:25833` in Nordics; local UTM globally). Always set `geometry_always_xy = true` in DuckDB. | Indian Ocean axis-flip bugs; 2× high-latitude planar distance distortion in Web Mercator/WGS84. |
| 2 | **Strict SAR Orbit & Catalog Isolation** | Never mix Sentinel-1 `ASCENDING`/`DESCENDING` passes, different `relative_orbit` tracks, or different RTC catalogs (10 m Planetary Computer Catalyst vs. 30 m OPERA vs. CDSE openEO) in a single baseline, Zarr group, differencing run, or change RGB; fuse corroborating alerts only downstream via `incidents`. | Severe false positives from opposite fjord layover/shadow geometry, differing incidence angles across high-lat relative orbits, and cross-processor radiometric steps. |
| 3 | **Pre-Subdivided Geology** | Shatter all geology/seabed multipolygons once at ingest via `ST_Subdivide(geom, 256)` while retaining `parent_feature_id`. | R-tree bounding-box collapse causing `O(N × M)` point-in-polygon stalls on giant NGU/EMODnet polygons. |
| 4 | **Vertical Datum Explicitness** | Tag every elevation/bathymetry layer with its vertical datum (`NN2000`, `LAT`, `EGM2008`, `WGS84_ELLIPSOID`), cache AOI `geoid_undulation_m` (EGM2008), and apply PROJ datum shifts before cross-shore merging or 3D Mapterhorn altitude rendering. | 1–50 m coastal cliff artifacts between Kartverket land (`NN2000`), sea (`LAT`), GLO-30 (`EGM2008`), and GPS/ADS-B (`WGS84`). |
| 5 | **WebGL2 Single-Mesh Terrain Rule** | Render static ground layers (geology PMTiles, CV masks, TiTiler imagery) **natively in MapLibre**; restrict interleaved `MapLibreOverlay` Deck.gl (WebGL2) to elevated 3D ADS-B, sea-level AIS, and flat-2D `ClipExtension` swipe. | 3D terrain mesh z-fighting/clipping between MapLibre and Deck.gl; WebGPU/WebGL2 context crashes. |
| 6 | **Float32 Shader Time Offset** | Always subtract window start (`t_rel_s = ts_epoch_s - window_start_s`) before uploading timestamps to Deck.gl `TripsLayer` / `DataFilterExtension`. | Jerky ~64-second animation stepping from `float32` precision loss on `~1.79e9` Unix timestamps. |
| 7 | **License & Legal Hard Isolation** | Tag every adapter, partition, derived event, and manifest with `license_tier` (`PERMISSIVE`, `SHARE_ALIKE_ODBL`, `NON_COMMERCIAL`, `SELF_OWNED_RF`); enforce Norway Security Act (<50 m bathymetry restriction inside 12 nm >30 m depth) and GDPR Class B drop-at-ingest. | Viral ODbL/NC contamination of ML datasets; Norwegian Security Act violations; GDPR re-identification exposure. |

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals (`[User-Settled]`)
- **General Change Detection:** Detect land, coastal, and infrastructure changes across 1–10 configurable AOIs, working reliably through Nordic clouds and polar night (Nov–Feb) via all-weather SAR + optical + terrain fusion.
- **Nordics First, Global Fallback:** First-class ingestion for Norwegian/Nordic open datasets (NGU, Kartverket/Mapterhorn, Kystverket/BarentsWatch/HAIS, Digitraffic, DMA) with clean global fallback adapters (Macrostrat, COP-DEM GLO-30, GEBCO, Planetary Computer, Earth Search, OPERA, `adsb.lol`).
- **Dual CV/ML Contract:** Expose clean, ML-patch-chunked `Zarr v3` ARD cubes + `COG`s + `GeoParquet` sample manifests for custom algorithm research, while running a pluggable 3-tier detector stack (Tier 1 CPU physics → Tier 2 AlphaEarth embeddings → Tier 3 GPU foundation models) behind one Python interface.
- **Visual + Automated Cross-Layer Fusion:** Correlate detected change events visually on 3D maps **and** programmatically in DuckDB 2.0 Spatial against AIS vessels, ADS-B aircraft, geology, faults, geohazards, and DEM slope/elevation — complete with automated privacy-gap, GNSS-jamming, and seasonal caveat flags.
- **Self-Archived Traffic + Optional Local RF:** Continuously capture AOI AIS/ADS-B snapshots into compacted GeoParquet, backfill multi-year history from public archives, and expose a clean adapter hook for a local ~\$50 RTL-SDR feeder (`readsb` + `AIS-catcher`).
- **2-Phase Rich Visualization & HITL Loop:** Deliver immediate exploratory and triage workflows via `GeoLibre` + `Marimo`/`Lonboard` (Phase 1), graduating to a lean `MapLibre GL JS` + `@deck.gl/maplibre` cockpit (Phase 2) with human review feedback flowing back into CV models.

### Non-Goals (Out of Scope for v1) (`[Architect Call (to confirm)]`)
- **Multi-Tenant SaaS & Public User Management:** No user registration, billing, org RBAC, or multi-tenant row-level isolation (private single-operator deployment).
- **Global Live AIS/ADS-B Firehose:** Do not ingest worldwide live traffic streams; restrict live capture strictly to configured AOI envelopes (and coalesced regional queries).
- **Training Foundation Models from Scratch:** Fine-tune lightweight heads/probes or run inference on pre-trained open EO foundation models (`SatlasPretrain`, `OlmoEarth v1.3`, `TerraMind 1.0`) rather than pretraining backbones.
- **Safety-of-Navigation / Hydrographic Certification:** Bathymetry, AIS, and geology overlays are strictly analytical and investigative — never for marine/aerial navigation.
- **Full Raw Satellite Archive Mirroring:** Never mirror full Sentinel-1/2 global or national `.SAFE` archives; materialize only AOI-clipped, aligned ARD cubes on demand.

### Anti-Goals (Explicitly Rejected 2026 Traps) (`[User-Settled]` / Verified Dec 2026)

| Rejected Component / Pattern | Verified Dec 2026 Reason to Reject | Approved Replacement |
|---|---|---|
| **`aisstream.io`** | Permanently shutting down **31 Dec 2026 UTC**; new signups/keys disabled. | Kystverket TCP, BarentsWatch API, Digitraffic MQTT, optional RTL-SDR. |
| **`pg_tileserv` & `timvt`** | `pg_tileserv` confirmed unmaintained (2025); `timvt` archived (Apr 2026). | **Martin** (MapLibre org, Rust, actively maintained). |
| **`stackstac`** | Stagnant (last release Aug 2024); defaults to `float64` (4–8× RAM bloat); skips COG overviews. | **`odc-stac`** (v0.5.3+) + `rioxarray`. |
| **Bare `titiler` PyPI metapackage** | Dropped late 2025. | `titiler.core`, `titiler.xarray`, `titiler.mosaic` or `ghcr.io/developmentseed/titiler`. |
| **Legacy CDSE STAC URL & `S1A` hardcoding** | `stac.dataspace.copernicus.eu/v1` retired **12 Jan 2027**; Sentinel-1A terminated **29 Jun 2026**. | `https://stac.opensearch.dataspace.copernicus.eu/v1`; platform-agnostic `sentinel-1` filters (S1C+S1D active). |
| **Self-hosted `pgSTAC` / `eoAPI` & PostGIS Raster** | Unnecessary Postgres ops burden under 100k STAC items; PostGIS Raster is slow for ML. | Upstream STAC APIs + local `STAC-GeoParquet` (`rustac`/DuckDB) + Zarr v3/COGs. |
| **Rust WASM Map Frontend (Depth 3)** | `maplibre-rs` stalled; `mln-rs` experimental; `Galileo` lacks 3D terrain/Deck.gl/swipe; Leptos/Dioxus JS wrappers hurt velocity. | **TypeScript + MapLibre GL JS v5/v6 + `@deck.gl/maplibre`**. |
| **Live Proxy of NGU / EMODnet WMS/WFS** | Strict rate limits & DDoS blocks on tiled queries; WMS 1.3.0 axis flips. | Quarterly bulk download → DuckDB ETL → self-hosted **PMTiles** + GeoParquet. |
| **MobilityDB + TimescaleDB Hybrid** | Trajectories span chunk boundaries; custom Docker maintenance; SQL complexity. | Raw points in partitioned GeoParquet + DuckDB `LAG`/`LEAD` linear interpolation. |

---

## 3. Constraints, Scale Envelope & Sizing Math

### Target Hardware & Budget Envelope (`[User-Settled]`)
- **Primary Compute Node:** Single Linux VPS or home server — **8 vCPU**, **16–32 GB RAM** (16 GB minimum floor; 32 GB recommended for comfortable concurrent DuckDB + TiTiler + Tier 1/2 CV), **200–500 GB NVMe SSD**, flat predictable cost **~\$30–60/mo**.
- **Optional Cloud Object Storage:** **Cloudflare R2** (\$0.015/GB-month storage, **\$0 egress** — avoids surprise AWS/Azure tile-egress bills when serving PMTiles/COGs to browsers or burst GPUs).
- **Optional Burst GPU:** Serverless **Modal** or **RunPod** GPU (A10G / L4 / RTX 4090, 16–24 GB VRAM) billed per second only during Tier 3 batch runs (**\$0 idle**).
- **Scale Envelope:** **1–10 active AOIs**, typical AOI footprint **20×20 km (400 km²)** to **50×50 km (2,500 km²)** (and up to 100×100 km regional corridors), 1–3 year lookback + continuous daily updates, 1–3 concurrent operator browser sessions.

### Storage Sizing Math (Reference Unit: One `50 km × 50 km` AOI at `10 m` GSD = `5,000 × 5,000 = 25M px`)

| Data Layer | Calculation Basis | Per AOI / Year | 10 AOIs × 2 Yrs (Steady State) | Storage Tier |
|---|---|---|---|---|
| **Sentinel-2 L2A ARD (`Zarr v3`, all 12 bands)** | 12 bands `uint16` + 2 `uint8` masks (`omni_mask` + `scl`) = 26 B/px raw (650 MB/date) → ~180 MB/date Zstd; ~30 usable cloud-filtered Nordic dates/yr | **~5.4 GB** | ~108 GB | NVMe hot (1 yr) + R2 cold |
| **Sentinel-1 RTC ARD (`Zarr v3`, Asc + Desc per relative orbit)** | VV+VH `int16` (dB×100) = 4 B/px raw (100 MB/pass) → ~45 MB/pass Zstd; ~130 passes/yr (1–3 d Nordic revisit) + static per-orbit `ls_mask` (~20 MB total) | **~5.9 GB** | ~118 GB | NVMe hot (1 yr) + R2 cold |
| **AlphaEarth 10 m Embeddings (64-D)** | `int8` quantized COGs (~35 B/px compressed) = ~0.9 GB/AOI/annual slice; 5 historical slices (2021–2025) | **~0.9 GB** (+3.6 GB backfill) | ~55 GB (or stream directly from AWS Open Data) | Stream remote or cache hot AOIs |
| **CV Outputs (Change COGs + `sar_change_pair.tif` + Event Parquet)** | 3–4 COGs per run (~35 MB/run compressed) × ~24–40 runs/yr + tiny GeoParquet polygons | **~1.0–1.4 GB** | ~20–28 GB | NVMe + R2 sync |
| **AIS + ADS-B Tracks (`GeoParquet 1.1`, thinned)** | Coastal AOI after stateful 30 s AIS / 15–30 s ADS-B thinning: ~1.5M AIS + ~3.5M ADS-B pings/mo × ~22 B/row Zstd = ~110 MB/mo | **~1.3 GB** (range 0.6–3 GB) | ~26 GB | NVMe + R2 sync |
| **Static Geology, Seabed & Bathymetry** | Full Norway NGU (Bedrock N50/N250, Losmasser, MAREANO) + EMODnet subsets + Kartverket 50 m: subdivided Parquet (~5 GB) + PMTiles (~4 GB) | **~9 GB total** (shared across AOIs) | ~12 GB (incl. global extracts) | NVMe + R2 |
| **SQLite WAL + Registries + Backups + STAC-GeoParquet** | Operational DB (<250 MB), vessel/aircraft Parquet mirrors (<50 MB), 7 rolling local `.backup` snapshots, local STAC index (<100 MB) | **<2 GB total** | ~2.5 GB | NVMe + R2 sync |
| **Total (With 500 GB NVMe + R2 Offload)** | All 10 AOIs hot for 12 mo on NVMe; >12 mo `time=1` Zarr shards offloaded to R2 | **~16–22 GB/AOI/yr** | **~200–280 GB NVMe** (+ ~165 GB R2) | Fits 500 GB NVMe (<56% full) |

> **200 GB NVMe Floor Note:** On a 200 GB disk, keep 1–4 active AOIs fully materialized on NVMe (~70–110 GB) and rely on direct lazy streaming for AlphaEarth COGs + R2 cold offload for `time=1` Zarr shards older than 90 days.

### RAM Budget (Single VPS: 16 GB Minimum vs. 32 GB Recommended)

| Component | Idle RAM | Active Peak RAM | Docker / Engine Cap (`16 GB` / `32 GB` Host) |
|---|---|---|---|
| `collector-worker` (Python asyncio + `pyais` + thinning state + buffer) | 120 MB | 300 MB | `512 MB` / `1 GB` |
| `martin` (prebuilt Rust tile server) | 40 MB | 120 MB | `256 MB` / `512 MB` |
| `titiler` (2 Uvicorn workers + GDAL `VSI_CACHE=128MB`) | 350 MB | 1.5 GB | `2 GB` / `4 GB` |
| `api-scheduler` (FastAPI + SQLite + embedded DuckDB 2.0) | 250 MB | 6–12 GB (during joins/compaction) | DuckDB `memory_limit='6GB'` / `'12GB'`, `threads=4` |
| Batch Tier 1/2 CV Job (serialized via `compute_lock`) | 0 MB | 3–6 GB | Runs mutually exclusive with nightly compaction |
| `caddy` / Tailscale + Linux OS + Page Cache | 1.5 GB | 3–8 GB | Uncapped OS page cache |
| **Total Worst-Case Concurrent Footprint** | **~2.3 GB** | **~11.5 GB (16 GB box)** / **~20 GB (32 GB box)** | Safe headroom against OOM killer |

### Bandwidth & Polling Quota Math (Critical Rate-Limit Sizing)

A naive polling loop will trigger immediate HTTP 429 bans on open ADS-B networks if AOI count and intervals are not sized carefully:

- **ADS-B Polling Arithmetic (`[Architect Call (to confirm)]`):**
  - Polling every **60 s** = `1,440 req/day` per query circle; every **30 s** = `2,880 req/day`.
  - **Coalescing Rule:** Group nearby AOIs into minimal covering circles up to **250 NM (463 km) radius** (`adsb.fi` max radius) — just **2–3 circles cover virtually all of mainland Norway**!
  - **Personal Research Mode (`TERRAN_LICENSE_PROFILE=personal_research`):** Primary live ADS-B poller uses **`adsb.fi` `/v3/lat/lon/dist`** (public cap: `1 req/s` = `86,400 req/day`). Polling 3 Norwegian circles every 30 s consumes `8,640 req/day` (~10% of quota, safe with a strict 0.5 req/s token bucket).
  - **ODbL / Commercial-Clean Mode (`odbl_compatible`):** Uses **`adsb.lol`**. Keyless cap is **500 req/day** (max 1 poll / 180 s for 1 circle); free `adhoc` key is **1,000 req/day** (1 poll / 90 s); running a local **\$50 RTL-SDR feeder** unlocks the free `feeder` key (**7,200 req/day** → 1 poll / 30 s across 2 circles!). For historical backfill without burning API quota, stream-filter `adsblol/globe_history_YYYY` daily dumps (~6.3 GB/day raw → ~2–10 MB/day after AOI bbox filtering!).
- **AIS Streaming Arithmetic:** Kystverket TCP (`153.44.253.27:5631`) pushes continuous Norwegian EEZ traffic (~200–1,500 msg/s peak, ~20–120 KB/s = **~2–10 GB/day raw network**; AOI filtering + stateful 30 s thinning reduces disk output to **~50–250 MB/mo Parquet**). BarentsWatch REST/SSE is AOI-filtered at source (≤500 km² per area request), keeping bandwidth negligible.
- **Satellite Download Arithmetic:** Planetary Computer & Earth Search COGs are read via HTTP range requests against AOI windows only (<15 GB/month across 10 AOIs). CDSE free S3 quota is **12 TB / 30-day rolling** (max 4 concurrent connections, 20 MB/s/conn), leaving >99% headroom for S2/DEM/direct S3 reads; optional Phase 2+ CDSE openEO RTC jobs draw from a separate **10,000 openEO credits/month** pool.

---

## 4. Architectural Approaches & Rust GIS / GeoLibre Verdict

### 4.1 Core System Architecture Comparison (Approaches A, B, C)

| Dimension | **Approach A: Ultra-Lean File-First Hybrid Lakehouse** (`[User-Settled]`) | **Approach B: Relational + Lakehouse Hybrid** (Named Upgrade Path) | **Approach C: Enterprise Distributed / Serverless Cloud** (Rejected) |
|---|---|---|---|
| **Core Stack** | **SQLite (WAL)** + **DuckDB 2.0 Spatial** over **GeoParquet 1.1** & **Zarr v3** + **PMTiles/COGs** on NVMe `/data` (+ optional R2) + **Martin** + **TiTiler** + **FastAPI/APScheduler** | **Postgres 17/18 + PostGIS 3.7 + TimescaleDB 2.3x** (hot 7–30 d traffic + AOIs + `pgvector`) + DuckDB 2.0 + R2 cold archives + Martin + TiTiler | K8s / Cloud Run / Lambda (GDAL) + Airflow/Dagster + Spark/Sedona + Iceberg + self-hosted `eoAPI`/`pgSTAC` + MobilityDB |
| **Live AIS/ADS-B Ingest** | Stateful thinning + in-memory buffer + spill queue in `collector-worker` → hourly GeoParquet flush + nightly DuckDB Hilbert compaction (`read_tracks()` unions staging + compacted). | Native MVCC concurrent writes into TimescaleDB hypertables + nightly Parquet archive. | Kafka/Redpanda + stream processors. |
| **Analytical Joins (Tracks × Sat × Geo)** | **Excellent:** DuckDB 2.0 `SPATIAL_JOIN` ephemeral R-tree + H3 pruning directly over Parquet/NVMe/R2 with zero ETL load step. | **Excellent:** Fast hot indexed lookups in PostGIS + bulk DuckDB joins on cold R2 Parquet. | Fast at petabyte scale; massive overhead at 10-AOI scale. |
| **Vector & Raster Serving** | Static geology/seabed via **Martin** (PMTiles); rasters via stateless **TiTiler**; live/filtered tracks via FastAPI Arrow-IPC / WebSocket. | Martin serves live PostGIS MVT + static PMTiles; TiTiler serves COGs/Zarr. | Multi-service `titiler-pgstac` + distributed tile caches. |
| **CV / ML Integration** | **First-Class:** Direct zero-copy `Zarr v3` + `GeoParquet` + `COG` files on disk/R2 into Python/PyTorch/Modal. | **Good:** Clean file contract for tensors, but requires syncing detections/metadata back into Postgres. | Complex IAM/VPC/catalog wiring. |
| **Solo Ops Burden** | **Lowest:** 4 stateless/file-backed containers, zero DB vacuum/upgrade/extension-coupling pain, trivial `.backup` + `rclone` DR. | **Medium:** Must manage Postgres/PostGIS/TimescaleDB minor-version lockstep, compressed-chunk GiST loss (`segmentby = h3_r5`), autovacuum, and WAL bloat. | **Prohibitive:** Multi-day DevOps maintenance for a 1-person project; GDAL Lambda bloat & cloud egress traps. |
| **Monthly Infra Cost** | **~\$30–60/mo** (1 VPS + R2 pennies + \$0 idle GPU) | ~\$45–90/mo (needs more RAM/IOPS for Postgres + DuckDB) | \$200–\$1,000+/mo |
| **Decision** | **SELECTED (`[User-Settled]`)** | **Deferred — Explicit Phase 3 Upgrade Trigger** | **REJECTED** |

#### Why Approach A Wins & When to Graduate to Approach B
For a solo developer with limited GIS administration experience monitoring 1–10 AOIs, **Approach A** eliminates the single largest failure mode in self-hosted GIS stacks: Postgres + PostGIS + TimescaleDB extension version skew, compressed hypertable spatial-index pitfalls, and disk bloat. Its only inherent trade-off — avoiding small-file explosion and same-day visibility lag from continuous streaming — is completely solved by hourly Parquet batch flushes + nightly DuckDB Hilbert compaction + unified `read_tracks()` staging union (Sections 8 & 11).

**Concrete Promotion Triggers (`Approach A → Approach B`):** Only introduce Postgres + PostGIS + TimescaleDB if one or more of the following become hard requirements:
1. Sub-second continuous geofence alerting across >50,000 live tracked objects simultaneously.
2. >50 concurrent multi-user API write transactions per second (beyond SQLite WAL's single-writer comfort envelope).
3. Managing >100,000 custom local STAC items where `STAC-GeoParquet` scans exceed interactive latency targets and justify `pgSTAC`.

---

### 4.2 Rust GIS & GeoLibre Assessment (Explicit Verdict)

#### Clarifying the Dec 2026 Ecosystem (`GeoLibre` vs. `RustGIS` vs. `MapLibre` vs. `GeoRust`)
- **`opengeos/GeoLibre` (v3.15.0, MIT, 9.5k★):** **Not** a Rust map rendering SDK. It is a full **cloud-native GIS workbench application** (browser, Tauri v2 desktop, Docker self-hosted) built on **React + TypeScript + MapLibre GL JS + deck.gl + DuckDB-WASM Spatial + `opengeos/geolibre-rust`** (1,000+ Whitebox geoprocessing tools compiled to WASI/WASM). *Role in `terran_surveillance`*: Adopt immediately as our **Phase 1 zero-code exploratory & visual-QA workbench** (drag-and-drop COGs/Zarr/PMTiles/GeoParquet, 12-pane small multiples, swipe compare, CesiumJS 3D globe) — **not** as the custom app framework for live AIS/ADS-B WebSocket tracking or HITL triage writes.
- **`opengeos/RustGIS` (v0.13.0, Dec 2026):** Pure-Rust desktop + WASM GIS file inspector (`egui` + `wgpu` + GeoRust). Useful as an optional fast local desktop inspector; unsuitable as a bespoke web surveillance UI framework.
- **MapLibre & Pure-Rust Renderers (Dec 2026):**
  - **MapLibre GL JS (v5/v6):** Production gold-standard browser WebGL2 map engine (Globe view, 3D terrain, native PMTiles, Deck.gl interleaving).
  - **`maplibre-rs`:** Stalled experimental WebGPU renderer — **not production-ready**.
  - **`maplibre/mln-rs` (v0.0.27, onboarded Nov 2026):** Experimental Rust rewrite of MapLibre Native powering static server rendering in Martin 2.0, explicitly marked experimental/in-flux for interactive client applications.
  - **`Galileo` (`wgpu`):** Early-stage pure-Rust renderer lacking mature 3D Mapterhorn terrain, Deck.gl `TripsLayer`/GeoArrow/COG shaders, swipe compare, and full MapLibre Style Spec parity.

#### Rust Adoption Depth Comparison (on Approach A)

| Adoption Depth | Code & Boundary Split | Verdict | Honest Engineering Tradeoffs |
|---|---|---|---|
| **Depth 1: Rust-Under-the-Hood (Zero Custom Rust)** | **Prebuilt Rust binaries** (`Martin`, `uv`, `ruff`) + **PyO3 Rust wheels** (`obstore`, `rustac`, `async-geotiff`, `geoarrow-rust`/`arro3`, `zarrs-python`, `polars`, optional `SedonaDB 0.5.0`). Custom app code: **Python** (collector, API, DuckDB, STAC/CV) + **TypeScript** (MapLibre/Deck.gl). | **SELECTED DEFAULT (`[User-Settled]`)** | Captures **~90% of Rust's runtime speed with 0% of Rust's solo maintenance tax**. Single Python language shares Pydantic/Arrow schemas across collector, API, DuckDB, and PyTorch. Nordic AOI telemetry (~100–2,000 msg/s) uses <5% of 1 vCPU and ~150–300 MB RAM in Python `asyncio` + `pyais`. |
| **Depth 2: Targeted Rust Collector + Python CV/API + TS UI** | Swap **ONLY** `collector-worker` to a standalone Rust binary (`tokio` + `marlin-ais`/`nmea-kit` + `h3o` + `parquet`/`object_store`) writing identical GeoParquet files + SQLite heartbeats/registries. Keep API, DuckDB, STAC/Zarr, CV in Python and UI in TS. | **OPT-IN PHASE 3 UPGRADE (`[User-Settled]`)** | Cuts collector RAM to ~15–30 MB and handles >20k msg/s effortlessly. **Only worth the dual-language schema tax if** scaling to global >10k msg/s streams or running the collector on a constrained <2 GB edge box. Avoid `duckdb-rs` (`arrow-rs` 53–59 version skew + 2–8 min cold compiles) and never embed `martin` as a crate. |
| **Depth 3: Full Rust Backend + Rust WASM Frontend** | Rust backend + `Leptos`/`Dioxus`/`egui` + `Galileo`/`maplibre-rs`/`mln-rs` in WASM. | **EXPLICITLY REJECTED (`[User-Settled]`)** | Severe visual & velocity cliff: no mature 3D terrain + animated Deck.gl `TripsLayer` + COG shaders + swipe; pure-Rust EO libraries (`oxigdal`, `proj4rs`) cannot yet replace GDAL/PROJ for Norway's `NN2000`/`LAT`/`EGM2008` datum shifts or `TorchGeo`/`TerraTorch`. Even `GeoLibre` itself uses React/TS + MapLibre GL JS + Deck.gl. |

---

## 5. System Architecture & Single-VPS Deployment Topology

### 5.1 High-Level System Architecture

```mermaid
flowchart TB
    subgraph UP["Upstream Open Data Feeds"]
        SAT["Satellite STAC & COGs (Planetary Computer / Earth Search / OPERA / CDSE / AlphaEarth)"]
        AIS["Maritime AIS Feeds (Kystverket TCP / BarentsWatch / Digitraffic / HAIS / DMA)"]
        ADSB["Aerial ADS-B Feeds (adsb.fi / adsb.lol / Local RTL-SDR Hook)"]
        GEO["Geology & Terrain (NGU / EMODnet / Kartverket / Mapterhorn / Macrostrat)"]
    end

    subgraph VPS["Single NVMe VPS - Docker Compose Stack"]
        ING["caddy or Tailscale Serve (Private TLS + Auth Proxy)"]
        COL["collector-worker (Python asyncio + pyais / Depth-2 Rust Swap Boundary)"]
        API["api-scheduler (FastAPI + APScheduler + DuckDB 2.0 + Tier 1-2 CV + SAS Refresh)"]
        MAR["martin (Rust Tile Server - PMTiles + Sprites)"]
        TIT["titiler (titiler.core + xarray + Custom SAR/Change Algorithms - Local Mounts Only)"]
    end

    subgraph DATA["Local NVMe Primary Store (/data)"]
        SQL["/data/sqlite/terran.db + /data/metadata/ (SQLite WAL + Registry Parquet Mirrors)"]
        TRK["/data/tracks/ (staging/ + compacted/ Hilbert GeoParquet 1.1)"]
        GLG["/data/geology/ & /data/tiles/ (Subdivided GeoParquet + PMTiles)"]
        CUB["/data/cubes/ & /data/rasters/ (Zarr v3 time=1 Sharded ARD Cubes + Local COGs)"]
        DET["/data/stac/ & /data/detections/ (STAC-GeoParquet + Change COGs + Raw/Correlated Events)"]
    end

    subgraph CLOUD["Optional Cloud Offload ($0 Egress + $0 Idle GPU)"]
        R2["Cloudflare R2 (Synced PMTiles / COGs / Zarr Shards / GeoParquet / SQLite Backups)"]
        GPU["Burst Serverless GPU - Modal or RunPod (Tier 3: SatlasPretrain / OlmoEarth / TerraMind)"]
    end

    subgraph UI["2-Phase Visualization & Review Clients"]
        P1["Phase 1: GeoLibre Workbench + Marimo/Lonboard Triage + QGIS QA"]
        P2["Phase 2: Vite React/TS Cockpit (MapLibre v5/v6 + Deck.gl MapLibreOverlay)"]
    end

    AIS --> COL
    ADSB --> COL
    SAT --> API
    GEO --> API

    COL --> TRK
    COL --> SQL
    API --> SQL
    API --> TRK
    API --> GLG
    API --> CUB
    API --> DET

    GLG --> MAR
    CUB --> TIT
    DET --> TIT

    ING --> API
    ING --> MAR
    ING --> TIT

    API -- "Nightly rclone/obstore sync + on-demand shard hydration" --> R2
    R2 -- "Read Zarr Cube (Inference) or SampleManifest (Training)" --> GPU
    GPU -- "Write Change COGs + raw_events.parquet" --> R2
    R2 -- "Pull raw_events + COGs" --> API

    ING --> P1
    ING --> P2
    R2 -. "Direct Range Reads (Optional)" .-> P1
    R2 -. "Direct Mapterhorn / Public PMTiles" .-> P2
```

> **Server-Mediated Upstream STAC/COG Rule (`[Architect Call (to confirm)]`):** `titiler` mounts strictly local `/data/cubes`, `/data/rasters`, and `/data/detections` read-only (zero upstream STAC/SAS/R2 credentials in `titiler`). All upstream satellite discovery, 24 h Planetary Computer SAS token signing, and AOI window ingestion happen inside `api-scheduler`.

### 5.2 Docker Compose Service Contracts (`[User-Settled]` Core Topology)

All four core services share one Docker bridge network (`terran-net`). Only `caddy` (or host Tailscale) exposes ports outside `127.0.0.1`.

| Service | Image / Runtime | Internal Port | Volume Mounts | Resource Limits (16 / 32 GB) | Ownership & Responsibilities |
|---|---|---|---|---|---|
| **`collector-worker`** | Custom Python 3.12 (`uv`, `pyais`, `aiohttp`, `aiomqtt`, `pyarrow`, `h3`, `obstore`) *(Depth-2 Rust swap target)* | `8090` (internal `/health` + ring-buffer WS feed) | `/data/tracks/staging:rw`, `/data/sqlite:rw` | 1 vCPU, 512 MB / 1 GB RAM | 24/7 Kystverket TCP `:5631`, BarentsWatch SSE, Digitraffic MQTT, coalesced `adsb.fi`/`adsb.lol` pollers, optional local `readsb`/`AIS-catcher` sockets. Applies stateful per-entity thinning + GDPR Class B drop-at-ingest; upserts `vessel_registry`/`aircraft_registry` from static messages; buffers in-memory + disk spill queue; flushes hourly GeoParquet 1.1; updates `collector_state` heartbeats. |
| **`api-scheduler`** | Custom Python 3.12 (`uv`, `fastapi`, `uvicorn --workers 1`, `apscheduler`, `duckdb==2.0.*`, `odc-stac`, `pystac-client`, `rustac`, `zarrs`, `rioxarray`, `omnicloudmask`, `scikit-learn`) | `8000` | `/data:rw` | 4–6 vCPU, 8 GB / 16 GB RAM | Single-process FastAPI + APScheduler (guarantees zero duplicate cron fires & clean SQLite WAL serialization). Serves REST + Arrow-IPC + WS proxy; runs STAC discovery, Zarr cube builds, shard hydration from R2, nightly Parquet compaction, DuckDB correlation + deferred `t1 + 24h` re-correlation, Tier 1/2 CV detectors, registry Parquet mirrors, HITL exports, backups, and R2 sync. |
| **`martin`** | `ghcr.io/maplibre/martin` (pinned v1.x/v2.x tag) | `3000` | `/data/tiles:ro`, `/config/martin.yaml:ro` | 1 vCPU, 256 MB / 512 MB RAM | Zero-overhead Rust tile server serving compiled geology, seabed, contour, and optional AOI terrain `.pmtiles`, sprites, and styles with HTTP ETag/Cache-Control and config hot-reload. |
| **`titiler`** | Custom thin image on `ghcr.io/developmentseed/titiler` (`titiler.core`, `titiler.xarray`, `titiler.mosaic` + custom `sar_dualpol_rgb` & `sar_change_rgb` `BaseAlgorithm` module) | `8080` | `/data/rasters:ro`, `/data/cubes:ro`, `/data/detections:ro` | 2 vCPU, 2 GB / 4 GB RAM | Dynamic local COG & Zarr tile rendering with server-side SAR Dual-Pol dB RGB, T0/T1 Cyan-Red Change RGB (reading `sar_change_pair.tif`), and CV heatmaps. Tuned with `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`, `VSI_CACHE=TRUE`, `VSI_CACHE_SIZE=134217728`, `GDAL_HTTP_MERGE_CONSECUTIVE_RANGES=YES`, `GDAL_CACHEMAX=256`. |
| **`caddy`** *(optional)* | `caddy:2-alpine` (`[Architect Call (to confirm)]`) | `80`, `443` | `/config/Caddyfile:ro`, `/data/web:ro` | 0.5 vCPU, 128 MB RAM | Reverse proxy unifying `/api/*` → `api-scheduler`, `/tiles/*` → `martin`, `/cog/*` & `/zarr/*` → `titiler`, `/` → Phase 2 Vite static bundle. Omit if exposing exclusively via host `tailscale serve`. |

### 5.3 Canonical `/data` Directory Layout (`[Architect Call (to confirm)]`)

Single-writer discipline per directory prevents file races across containers:

```text
/data/
├── sqlite/
│   └── terran.db                        # SQLite WAL DB (rw: api-scheduler, collector-worker heartbeats/registries)
├── metadata/                            # Zero-lock Parquet mirrors refreshed by api-scheduler for DuckDB joins
│   ├── vessel_registry.parquet
│   └── aircraft_registry.parquet
├── backups/
│   └── terran-YYYYMMDD.db               # Rolling 7-day online .backup snapshots (rw: api-scheduler)
├── tracks/
│   ├── staging/                         # Hourly raw flushes (rw: collector-worker; unlinked post-compaction by api-scheduler)
│   │   ├── ais/YYYYMMDD_HH_<adapter>.parquet
│   │   └── adsb/YYYYMMDD_HH_<adapter>.parquet
│   └── compacted/                       # Compacted Hilbert-sorted GeoParquet 1.1 (rw: api-scheduler; ro: DuckDB/UI)
│       ├── ais/license=<tier>/year=YYYY/month=MM/day=DD/h3_r5_hex=<15hex>/part-000.parquet
│       └── adsb/license=<tier>/year=YYYY/month=MM/day=DD/h3_r5_hex=<15hex>/part-000.parquet
├── geology/
│   ├── raw/                             # Quarterly bulk downloads (NGU GPKG/FGDB, EMODnet zips, Kartverket GeoTIFF)
│   └── parquet/                         # Canonical 2-file split: ST_Subdivide(256) polygons + lines (OGC:CRS84)
│       ├── geology_units.parquet        # All polygon domains: bedrock, quaternary, seabed_substrate, geohazard, bathymetry_zone
│       └── geology_lines.parquet        # Linear faults, shear zones, fold axes, contacts
├── tiles/                               # Compiled PMTiles v3 served by Martin (rw: api-scheduler; ro: martin)
│   ├── nordic_bedrock.pmtiles
│   ├── nordic_quaternary.pmtiles
│   ├── nordic_seabed_geohazards.pmtiles
│   └── aoi_terrain/                     # Optional local Mapterhorn AOI extracts
├── stac/
│   └── stac_items.parquet               # Local STAC-GeoParquet catalog across configured AOIs (via rustac)
├── cubes/                               # Aligned metric-grid Zarr v3 ARD cubes (time=1 sharded; rw: api-scheduler; ro: titiler)
│   └── <aoi_slug>.zarr/
│       ├── s2_l2a/
│       │   ├── bands/                   # 12 bands uint16 offset-corrected reflectance
│       │   ├── omni_mask/               # 3D (time, y, x) uint8 OmniCloudMask
│       │   └── scl/                     # 3D (time, y, x) uint8 ESA SCL
│       ├── s1_rtc/
│       │   └── <source_catalog>/        # e.g. planetary_computer, nasa_opera, cdse_openeo
│       │       └── <asc|desc>_rel<NNN>/ # Strictly isolated by (catalog, orbit_direction, relative_orbit)
│       │           ├── backscatter/     # 4D (time, pol=2, y, x) int16 dB*100
│       │           └── ls_mask/         # 2D (y, x) uint8 per-orbit layover/shadow mask
│       ├── static_terrain/              # 3D (var=5, y, x) float32 (no single layover mask!)
│       └── alphaearth/                  # 4D (year, dim=64, y, x) int8
├── rasters/                             # Local DEM/bathymetry COGs & cached static rasters (ro: titiler)
│   └── <aoi_slug>/
└── detections/                          # Standardized CV outputs & ML training manifests (rw: api-scheduler; ro: titiler)
    ├── <aoi_slug>/
    │   └── <run_id>/
    │       ├── change_score.tif         # Float32 COG (immutable detector artifact)
    │       ├── change_mask.tif          # Uint8 COG (immutable detector artifact)
    │       ├── sar_change_pair.tif      # Tier 1B 2-band/4-band T0/T1 dB COG for stock TiTiler Cyan-Red RGB
    │       ├── raw_events.parquet       # Pre-correlation immutable detector GeoParquet (incl. t0_utc, t1_utc, event_elev_m)
    │       ├── correlated_events.parquet# Post-correlation atomic GeoParquet written by api-scheduler
    │       └── embeddings.parquet       # Optional event embeddings
    └── manifests/
        └── <aoi_slug>_samples.parquet   # Training / offline-eval SampleManifest (NOT required for scheduled inference)
```

### 5.4 Cloudflare R2 Sync & Burst Cloud GPU Workflow

```mermaid
sequenceDiagram
    participant VPS as VPS api-scheduler
    participant R2 as Cloudflare R2 Bucket
    participant GPU as Burst GPU Worker (Modal or RunPod)
    participant DB as SQLite terran.db

    VPS->>DB: Record detector_run status = queued (run_id, aoi_id, tier=3)
    VPS->>R2: Sync Zarr v3 AOI cube shards + optional model weights (obstore / rclone)
    VPS->>GPU: Dispatch inference job with DetectorContext (run_id, r2_cube_uri, model_spec, scoped R2 creds)
    GPU->>R2: Stream Zarr v3 time=1 shards (zarrs-python, $0 egress)
    Note over GPU: Run SatlasPretrain ONNX or OlmoEarth/TerraMind PyTorch bf16 with 2D Hann-window tiling
    GPU->>R2: Write change_score.tif, change_mask.tif, raw_events.parquet, embeddings.parquet
    GPU-->>VPS: Webhook or polled completion (metrics_json, artifact_uris)
    VPS->>R2: Pull raw_events.parquet + change COGs to /data/detections/{aoi_slug}/{run_id}/
    VPS->>VPS: Run DuckDB 2.0 provisional correlation -> write correlated_events.parquet + cluster incidents
    VPS->>DB: Insert incidents, review_events (provisional), alerts; mark detector_run = succeeded
```

*(For offline Tier 3 fine-tuning jobs, `api-scheduler` additionally syncs `/data/detections/manifests/<aoi_slug>_samples.parquet` to R2 and invokes the training entrypoint separately from scheduled inference.)*

---

## 6. Open Data Sources, Ingestion Adapters & License Matrix

### 6.1 Satellite Imagery & Elevation Sources (Verified Dec 2026)

| Source | Endpoint / Access | Role & Coverage | Auth, Quotas & Format | License Tier | Critical 2026 Gotchas |
|---|---|---|---|---|---|
| **Microsoft Planetary Computer (Open STAC)** | `https://planetarycomputer.microsoft.com/api/stac/v1` | **Primary Phase 1 S1 RTC (`sentinel-1-rtc`, 10 m Gamma0 Catalyst COGs)** + backup `sentinel-2-l2a`, `landsat-c2-l2`, `cop-dem-glo-30`. Azure `westeurope` (low latency to Norway). | Keyless STAC + free **24-hour public SAS tokens** (`planetary-computer` SDK; legacy sub keys revoked in 2026). Backoff on 503/504. | `PERMISSIVE` (CC BY 4.0 / PD) | Always inspect SAS `msft:expiry`/`se` before long jobs. No openEO client needed in Phase 1. Isolate S1 RTC baselines under `source_catalog='planetary_computer'`. |
| **Element 84 Earth Search** | `https://earth-search.aws.element84.com/v1` | **Primary zero-auth S2 Collection 1 COG** (`sentinel-2-c1-l2a`, all 12 bands), `cop-dem-glo-30`, + free SNS push topic `arn:aws:sns:us-west-2:608149789419:cirrus-es-prod-publish`. | Zero auth on HTTPS COGs. Community STAC-GeoParquet mirrors (`taylor-geospatial/s2-stac-geoparquet`). | `PERMISSIVE` (Copernicus Open) | **CRITICAL:** `landsat-c2-l2`, `sentinel-1-grd`, and `sentinel-2-l1c` are **Requester-Pays S3** — NEVER read those from Earth Search! **`sentinel-2-c1-l2a` (PB 05.xx) still carries `+1000` BOA_ADD_OFFSET on all dates** — subtract `1000` on ingest (see §6.6 #5). |
| **NASA CMR-STAC / OPERA** | `https://cmr.earthdata.nasa.gov/stac/ASF` & `/LPCLOUD` | **Catalog-isolated S1 RTC fallback** (`OPERA_L2_RTC-S1`, 30 m burst Gamma0 COGs + per-burst `mask` since 2016) & `HLS`/`OPERA DIST-HLS`. | Free NASA Earthdata Login (EDL) JWT via `earthaccess`. | `PERMISSIVE` (NASA Open) | Store strictly under `/s1_rtc/nasa_opera/...` — never mix 30 m OPERA into 10 m Planetary Computer baselines. Skip USGS LandsatLook direct S3 (requester-pays). |
| **Copernicus Data Space Ecosystem (CDSE)** | **NEW SFEOS STAC 1.1.0:** `https://stac.opensearch.dataspace.copernicus.eu/v1` ; S3: `https://eodata.dataspace.copernicus.eu` | Low-latency (~2 h) S2/DEM backup & **Phase 2+ optional low-latency S1C/S1D openEO Gamma0 RTC fallback** (deferred out of Phase 1). | Free CDSE account; OAuth2 (10 m access / 60 m refresh) or static S3 keys. S3: **12 TB / 30-day rolling** (4 conns, 20 MB/s/conn). openEO: separate **10k credits/mo** (2 concurrent jobs). | `PERMISSIVE` (Copernicus Open) | Legacy `stac.dataspace.copernicus.eu/v1` **retired 12 Jan 2027**. **S1A terminated 29 Jun 2026** (never filter on `S1A`/`S1B`). **Avoid** `eodata.cloudferro.com` (requester-pays). S2 on CDSE S3 is `.jp2` in `.SAFE`; PB ≥ 04.00 carries `+1000` DN offset. |
| **AlphaEarth Foundations** | AWS Open Data `s3://us-west-2.opendata.source.coop/tge-labs/aef` | **Tier 2 zero-inference 10 m 64-D annual embeddings** (2017–2025, fuses optical+SAR+DEM). | Free, zero-auth HTTPS/S3 COGs. | `PERMISSIVE` (CC BY 4.0) | Free archive is **annual-only** (sub-annual Custom Satellite Embeddings is paid GMP; weights closed). |
| **Mapterhorn & Kartverket DTM / Bathymetry** | `source.coop/mapterhorn/mapterhorn` (Terrarium PMTiles); `hoydedata.no` / Geonorge | **Primary 3D terrain** (Mapterhorn already fuses **Norway 1 m Kartverket DTM** + global GLO-30 up to z18!) + **Kartverket 50 m nationwide bathymetry** (5 m/25 m offshore >12 nm). | Mapterhorn: no API key (attribution required). Geonorge/Kartverket: open GeoTIFF/WCS. | `PERMISSIVE` (CC BY 4.0 / Copernicus) | **CRITICAL:** Legacy Geonorge `DTM 10 UTM32` is **CC BY-NC 4.0** — use NDH `EPSG:25833` only! **Norway Security Act:** `<50 m` bathymetry inside 12 nm (>30 m depth) is Restricted/Confidential. Land = `NN2000`, Bathymetry = `LAT`, GLO-30 = `EGM2008`. |

### 6.2 Maritime AIS Sources (Verified Dec 2026)

| Source | Live / Historical | Coverage | Auth, Protocol & Quotas | License Tier | Gotchas & Privacy Rules |
|---|---|---|---|---|---|
| **Kystverket Raw TCP** | **Live** push | Norwegian EEZ + Svalbard + Jan Mayen (shore + offshore + **Norwegian AIS satellites**) | `153.44.253.27:5631`, no auth, raw IEC 62320-1 / NMEA `!AIVDM` | `PERMISSIVE` (**NLOD 2.0**) | Excludes fishing `<15 m` & leisure `<45 m` at source. Position msgs lack `ship_type_code` — parse Msg 5/24 into `vessel_registry`. Apply stateful 30 s thinning. |
| **BarentsWatch AIS API** | **Live** (SSE/NDJSON/REST) + **14-day** history + static vessel info | Same Norwegian EEZ / Svalbard / Jan Mayen open area | Free OAuth2 `client_credentials` (`scope=ais`); polite single-thread batch; area query ≤500 km² | `PERMISSIVE` (**NLOD 2.0**, credit Kystverket + BW) | Same `<15 m`/`<45 m` privacy filter; ideal gap-filler if TCP drops >5 min & authoritative seed for `vessel_registry`. |
| **Kystverket HAIS & Kystdatahuset** | **Historical** (`2005-02-24` to T-3 d) | Same Norwegian open area | Email order (no account): ≤1 yr & ≤50,000 km² WKT/order; 5 orders/24 h/IP, max 2 concurrent; **Parquet w/ EPSG:4326** | `PERMISSIVE` (**NLOD 2.0**) | Positions only (AIS msg 1, 2, 3, 18, 27) — no vessel name/IMO/`ship_type_code` inline; enrich at query time via `vessel_registry.parquet`. |
| **Finnish Digitraffic Maritime** | **Live** + ~60 s snapshot | Finnish waters, Gulf of Finland/Bothnia, N. Baltic (**Class A only**, fishing removed) | No auth; **mandatory `Accept-Encoding: gzip`** (else HTTP 406) + `Digitraffic-User` header; 60 rpm REST + MQTT/WSS | `PERMISSIVE` (**CC BY 4.0**) | MQTT mixes **ms** (`metadata.timestamp`) and **s** (`location.time`); **must subscribe to `vessels-v2/status`** or idle broker drops client. |
| **Danish Maritime Authority (DMA)** | **Historical ONLY** (Mar 2006 to T-2/3 d) | Danish waters, Skagerrak, Kattegat, Danish Straits, W. Baltic (Class A & B) | Open HTTP daily zips (`aisdata.ais.dk`, ~500–600 MB/day zipped CSV) | `PERMISSIVE` (Danish PSI Act + DMA Policy) | **GDPR private Class B drop-at-ingest** required under `strip_private_class_b=true` (§6.6 #4); deduplicate multi-station rows. |
| **NOAA MarineCadastre** | **Historical ONLY** (2009–2026, 1-min downsampled) | U.S. EEZ (Contiguous US, Great Lakes, HI, PR) — **ALL ALASKA REMOVED** | Direct Azure Blob **GeoParquet** (2024–2025) & Zstd CSV | `PERMISSIVE` (**CC0 1.0**) | Ideal permissive global/US benchmark archive; do not expect Alaska coverage. |
| **Global Fishing Watch (GFW) v3** | Delayed analytics ONLY (AIS 3–4 d; S1 dark vessels 1–2 mo) | Global | Free Bearer token; 50k req/d, 1.5M/mo | **`NON_COMMERCIAL`** (**CC BY-NC 4.0**) | Strictly non-commercial research adapter; isolated from permissive/commercial pipelines. |
| **Local RTL-SDR (`AIS-catcher`)** | **Live** 1 Hz + self-archived | Local line-of-sight (~10–40 NM VHF) | Local JSON/NMEA/MQTT socket; zero rate limits | `SELF_OWNED_RF` | 100% owned RF (apply stateful 30 s thinning & GDPR Class B drop-at-ingest); feeding also unlocks AISHub give-to-get. |
| ~~**AISStream.io**~~ | **DEAD 31 Dec 2026 UTC** | N/A | Disabled | N/A | **DO NOT INTEGRATE.** Also note Open Waters' AISHub global feed ends 1 Jan 2027. |

### 6.3 Aerial ADS-B Sources (Verified Dec 2026)

| Source | Live / Historical | Coverage | Auth, Protocol & Quotas | License Tier | Gotchas |
|---|---|---|---|---|---|
| **`adsb.fi`** | **Live** REST only (no public archive) | Global unfiltered (strong Nordic/EU base) | No auth; **1 req/s** (`/v3/lat/lon/dist` ≤250 NM); feeder IP gets `/v2/snapshot` (1 req/30 s). **4xx/429 count toward IP ban!** | **`NON_COMMERCIAL`** (Personal research only; mandatory citation + homepage link) | Primary live poller in `personal_research` mode; auto-disabled in commercial/ODbL profiles. `alt_baro` can be `"ground"`. |
| **`adsb.lol`** | **Live** REST + **Daily GitHub Dumps** (`adsblol/globe_history_YYYY`, ~2.3 TiB/yr) | Global unfiltered (ADS-B, MLAT, TIS-B, mil/LADD) | Keyless **500/d**; free `adhoc` key **1,000/d**; free `feeder` key **7,200/d** + 2 GB/d. ADSBx v2 `readsb` JSON. | **`SHARE_ALIKE_ODBL`** (**ODbL 1.0**) | Only major free ADS-B network permitting commercial use (with share-alike on publicly used derived DBs). Stream-filter daily dumps to AOI bboxes! |
| **OpenSky Network** | Live REST (≤1 h) + Trino (academic/gov only) | Global crowdsourced (strong EU/US; no MLAT in REST) | **OAuth2 `client_credentials` ONLY** (Basic Auth retired). Daily credits: 400 anon / 4,000 reg / 8,000 feeder. SI units (m, m/s). | **`NON_COMMERCIAL`** (Bans even automated live operational non-profit use without written license!) | Keep disabled by default; optional manual research backfill adapter only. Optional OpenSky aircraft metadata CSV may seed `aircraft_registry` in `personal_research` mode only. |
| **Local RTL-SDR (`readsb` / `adsb.im`)** | **Live** 1 Hz + self-archived | Local line-of-sight (~100–250 NM @ cruise) | Local `aircraft.json`, TCP Beast `:30005`, SBS-1 `:30003`. ~\$35–\$100 hardware. | `SELF_OWNED_RF` | Apply stateful 15–30 s thinning (bypass on turn/landing); enrich static type/category via `aircraft_registry`. **Feeding unlocks free upgraded tiers** on `adsb.lol` (7,200/d), `adsb.fi` (`/v2/snapshot`), OpenSky (8k/d), and `airplanes.live`. |
| ~~**`airplanes.live` / `ADS-B Exchange`**~~ | Paid only in 2026 | Global | `airplanes.live` \$25–\$125/mo (free for feeders only); ADSBx \$10/10k reqs (strictly NC). | Paid / NC | Excluded from MVP free stack (feeder hook supported if user feeds later). |

### 6.4 Geology, Seabed & Contextual Base Sources (Verified Dec 2026)

| Source | Layers & Format | Coverage | License Tier | Integration Strategy & Gotchas |
|---|---|---|---|---|
| **NGU (Geological Survey of Norway)** | `Berggrunn` (N50/N250/1:1.35M + faults), `Losmasser` (Quaternary), `MarinBunnsedimenter` (MAREANO), `MarinGeofarer`, `SkredUstabileFjellparti`, `MarinGassoppkommer`. Bulk **GPKG/FGDB** via Geonorge/Atom (skip legacy SOSI); read-only OGC API Features (`geo.ngu.no/api/features/`). | Norway onshore + MAREANO seabed | `PERMISSIVE` (**NLOD 2.0**) | Native **`EPSG:25833`**. Harmonize Norwegian `hovedbergart` codes to `lith_en` + baked `color_hex`. **Clip `Losmasser` polygons** along coastline (they extend artificially into sea). Never proxy live WMS in production. |
| **EMODnet Geology Phase V & Bathymetry v2024** | Seabed substrates (Folk 5/7/16), seafloor bedrock/faults, submarine landslides, minerals + ~115 m European bathymetry DTM (LAT & MSL). Bulk zips via GeoNetwork CSW. | European seas (Canary Is. → Barents Sea) | `PERMISSIVE` (**CC BY 4.0**) | Download bulk zips quarterly and self-tile — live GeoServer WFS/WMS trips DDoS rate limits. Expect scale jumps across national EEZ borders. |
| **Macrostrat** | Vector MVT (`tiles.macrostrat.org/carto-slim/{z}/{x}/{y}`) + REST API v2 (`/api/v2/geologic_units/map`; avoid unstable v3). Layers: `units`, `lines`. | **Global onshore fallback** | `PERMISSIVE` (**CC BY 4.0** + per-`source_id` credit) | Single-scale tile layers disabled; `carto` blends uneven scales (dense North America, coarser elsewhere). Fine for global fallback, not Norway detail. |
| **USGS SGMC 2026 GeMS & GEBCO 2026** | SGMC 2026 (`doi:10.5066/P1A3DQZK`, updated Jun 2026) US geology; GEBCO 2026 ~450 m global ocean bathymetry. | US onshore / Global ocean fallback | `PERMISSIVE` (US PD / CC0 / CC BY 4.0) | SGMC units unreconciled across state borders; GEBCO is global fallback outside Kartverket/EMODnet. |
| **Overture Maps v2.0** | Base cartography/infrastructure (`buildings`, `transportation`, `base`, `places`, `addresses`) via Overture STAC GeoParquet/PMTiles. | Global (optional base context — NOT geology) | **SPLIT:** `base`/`buildings`/`divisions`/`transportation` = **`SHARE_ALIKE_ODBL`**; `places`/`addresses` = `PERMISSIVE` | Public S3 releases expire after **60 days** — discover via Overture STAC, never hardcode dates. Keep ODbL themes strictly isolated. |

### 6.5 License Hygiene, Provenance Propagation & Hard Adapter Isolation (`[User-Settled]` + `[Architect Call (to confirm)]`)

Every ingestion adapter and ML model asset registers a mandatory `license_tier` constant (note: `SatlasPretrain`'s `ODC-BY` weights + Apache 2.0 code classify explicitly under **`PERMISSIVE`**, attribution required). Every output Parquet partition encodes `license=<tier>`, and every derived artifact (`review_events`, `incidents`, `correlated_events.parquet`, `SampleManifest`) records `source_license_tiers_json` (the sorted set of all contributing `license_tier` values).

A global policy flag `TERRAN_LICENSE_PROFILE` enforces isolation at both ingest and query/export time:

- `personal_research` *(default for MVP exploration)*: Enables `PERMISSIVE` + `SHARE_ALIKE_ODBL` + `NON_COMMERCIAL` + `SELF_OWNED_RF` (activates `adsb.fi` live polling and optional GFW/OpenSky queries).
- `odbl_compatible`: Blocks `NON_COMMERCIAL` adapters and excludes `license=NON_COMMERCIAL` partitions from `read_tracks()` and ML exports.
- `commercial_permissive_only`: Allows **only** `PERMISSIVE` + `SELF_OWNED_RF` (hard-blocks `adsb.fi`, OpenSky, GFW, `adsb.lol`, and Overture ODbL layers).

**Profile Promotion Reversibility (`[Architect Call (to confirm)]`):** If an operator begins in `personal_research` and later tightens `TERRAN_LICENSE_PROFILE`, running `terran re-correlate --license-profile <commercial_permissive_only|odbl_compatible>` filters out any previously `NON_COMMERCIAL`-tainted correlations, re-runs DuckDB correlation strictly over permitted partitions, atomically regenerates `correlated_events.parquet` + `review_events` + `incidents` + `SampleManifest`, and updates `source_license_tiers_json`.

### 6.6 Mandatory Ingestion Normalization Checklist (Preventing Silent Corruption)

1. **`readsb`/ADSBx v2 `alt_baro` Polymorphism:** Parse `"ground"` → `on_ground = True, alt_baro_m = NULL`; parse numeric feet → `on_ground = False, alt_baro_m = val * 0.3048`. Trim space-padded `flight`/`callsign`. Convert knots → m/s (`* 0.514444`), ft/min → m/s (`* 0.00508`).
2. **AIS Sentinel Cleaning:** Map `heading == 511`, `sog >= 102.2`, `cog >= 360.0`, `rot in (128, -128)` → `NULL`; reject corrupt coordinates (`abs(lat) > 90` or `abs(lon) > 180`, e.g., AIS `91`/`181` default).
3. **Digitraffic MQTT Quirks:** Send `Accept-Encoding: gzip` + `Digitraffic-User: terran_surveillance/<contact>`; normalize mixed ms (`metadata.timestamp`) vs. seconds (`location.time`); subscribe to `vessels-v2/status` to avoid idle disconnect.
4. **DMA Historical Dedup & GDPR Class B Drop-at-Ingest (`[Architect Call (to confirm)]`):** Deduplicate simultaneous multi-station pings by `(mmsi, ts_utc)` keeping highest-precision row. When `strip_private_class_b=true` (default enabled for DMA & RTL-SDR), **hard-drop private Class B leisure rows at ingest** matching:
   `ship_type_code IN (36, 37) OR (ais_class = 'B' AND COALESCE(ship_type_code, 0) = 0 AND COALESCE(length_m, 0) < 15.0)`
   — never rely on unsalted MMSI hashing (9-digit space is trivially reversible).
5. **Sentinel-2 Radiometric `BOA_ADD_OFFSET` Normalization (`[Architect Call (to confirm)]`):** **Sentinel-2 Collection 1 (`sentinel-2-c1-l2a`, PB `05.xx`) STILL carries the `+1000` `BOA_ADD_OFFSET` on all dates**, just like non-C1 PB `>= 04.00` products. On ingest into `/s2_l2a/bands`, normalize **every** S2 L2A scene to offset-corrected `uint16` surface reflectance (`0..10000`, scale `1e-4`, `nodata = 65535`): preserve raw `0` pixels as `nodata = 65535`, then subtract `1000` clamped at `0` for **all** Collection 1 AND `processing_baseline >= 04.00` scenes (preferring STAC `raster:bands` `offset`/`scale` metadata when present). This eliminates the `+0.10` reflectance step error across Earth Search C1, Planetary Computer, and CDSE.
6. **Stateful Live Stream Thinning (`collector-worker`, `[Architect Call (to confirm)]`):** Retain at most **1 ping / 30 s per `mmsi`** (AIS) and **1 ping / 15–30 s per `icao24`** (ADS-B), **bypassing throttle immediately** on course change `|Δcog| > 15°`, speed change `|Δsog| / max(sog, 1.0) > 0.20`, or `on_ground` state flip (`False ↔ True`).

---

## 7. Canonical Data Model, Schemas, CRS/Datum Policy & Indexing Strategy

### 7.1 CRS, Axis-Order & Vertical Datum Policy (`[User-Settled]` + `[Architect Call (to confirm)]`)

| Layer / Operation | Canonical CRS | Axis Order | Vertical Reference | Enforcement Rule |
|---|---|---|---|---|
| **Stored Vectors (`GeoParquet`, `PMTiles`, API GeoJSON/Arrow)** | `OGC:CRS84` (`EPSG:4326`) | Strict `(lon, lat)` = `(X, Y)` | `alt_geom_m` (WGS84 ellipsoid) & `alt_baro_m` (pressure) for ADS-B; `z=0` for AIS | Every DuckDB connection runs `SET geometry_always_xy = true;` at init; explicit `always_xy := true` in all `ST_Transform` calls. |
| **Metric Analysis & ARD Raster/Zarr Cubes** | Per-AOI `metric_crs`: **`EPSG:25833`** (ETRS89 / UTM 33N) for Nordics; auto-assigned local UTM (`EPSG:326xx`/`327xx`) globally | Strict `(Easting, Northing)` in meters | Stored per static grid (`elevation_datum`, `bathymetry_datum`) | Snap AOI grid origin `(grid_origin_x, grid_origin_y)` to integer multiples of `10 m` so S2, S1, DEM, and AlphaEarth pixels share identical centroids. |
| **Coastal Land + Seabed & 3D Mapterhorn Altitude Alignment (`[Architect Call (to confirm)]`)** | `aoi.metric_crs` | `(X, Y)` meters | **EGM2008 orthometric** for unified land/terrain cubes; raw `LAT` bathymetry kept in separate `bathy_lat_m` band | Never naively mosaic Kartverket `NN2000` land DTM with Kartverket `LAT` bathymetry or raw `WGS84 ellipsoid` heights (~30–48 m geoid separation in Norway). Cache `aois.geoid_undulation_m` (EGM2008 from PROJ) on AOI creation; compute 3D Mapterhorn aircraft altitude as `alt_msl_m = COALESCE(alt_geom_m - geoid_undulation_m, alt_baro_m, 0.0)`. |

### 7.2 SQLite Operational Schema (`WAL` Mode) (`[Architect Call (to confirm)]`)

Initialized on every connection with `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;`.

```sql
CREATE TABLE aois (
    aoi_id             TEXT PRIMARY KEY,              -- UUIDv7
    slug               TEXT NOT NULL UNIQUE,          -- e.g. 'narvik-fjord', 'stavanger-coast'
    name               TEXT NOT NULL,
    region_profile     TEXT NOT NULL CHECK (region_profile IN ('nordic', 'global')),
    bbox_json          TEXT NOT NULL,                 -- [min_lon, min_lat, max_lon, max_lat] CRS84
    geom_wkt           TEXT NOT NULL,                 -- Polygon in OGC:CRS84
    metric_crs         TEXT NOT NULL,                 -- 'EPSG:25833' or 'EPSG:326xx'/'327xx'
    grid_origin_x      REAL NOT NULL,                 -- Snapped to 10m multiple in metric_crs
    grid_origin_y      REAL NOT NULL,
    grid_res_m         REAL NOT NULL DEFAULT 10.0,
    geoid_undulation_m REAL NOT NULL,                 -- EGM2008 geoid height N at AOI centroid (from PROJ)
    h3_r5_cells_json   TEXT NOT NULL,                 -- JSON array of uint64 H3 res5 cover + 1-ring
    active             INTEGER NOT NULL DEFAULT 1,
    created_at         TEXT NOT NULL,                 -- ISO-8601 UTC
    updated_at         TEXT NOT NULL
);

CREATE TABLE collector_state (
    adapter_name       TEXT PRIMARY KEY,              -- 'kystverket_tcp', 'adsb_fi', etc.
    license_tier       TEXT NOT NULL CHECK (license_tier IN ('PERMISSIVE','SHARE_ALIKE_ODBL','NON_COMMERCIAL','SELF_OWNED_RF')),
    status             TEXT NOT NULL CHECK (status IN ('running','degraded','stopped','disabled_by_license')),
    last_heartbeat_at  TEXT NOT NULL,
    last_flush_at      TEXT,
    rows_buffered      INTEGER NOT NULL DEFAULT 0,
    rows_flushed_total INTEGER NOT NULL DEFAULT 0,
    last_error         TEXT
);

CREATE TABLE vessel_registry (
    mmsi               INTEGER PRIMARY KEY,           -- 9-digit MMSI
    imo                INTEGER,
    vessel_name        TEXT,
    ship_type_code     INTEGER,                       -- AIS type code (31-34/52-53=workboat/dredger/tug, 36-37=pleasure)
    ais_class          TEXT CHECK (ais_class IN ('A','B','SAT','UNKNOWN')),
    length_m           REAL,
    draught_m          REAL,
    source_adapter     TEXT NOT NULL,                 -- 'kystverket_msg5', 'barentswatch_static', 'digitraffic'
    updated_at         TEXT NOT NULL
);

CREATE TABLE aircraft_registry (
    icao24             TEXT PRIMARY KEY,              -- Lowercase 6-char hex
    registration       TEXT,
    aircraft_type      TEXT,                          -- ICAO type designator e.g. 'S92', 'AW139'
    category           TEXT,                          -- ADS-B emitter category e.g. 'A7' = rotorcraft
    is_military_hint   INTEGER NOT NULL DEFAULT 0,
    source_adapter     TEXT NOT NULL,                 -- 'adsb_lol', 'adsb_fi', 'opensky_csv'
    updated_at         TEXT NOT NULL
);

CREATE TABLE cube_slices (
    slice_id           TEXT PRIMARY KEY,
    aoi_id             TEXT NOT NULL REFERENCES aois(aoi_id),
    sensor_group       TEXT NOT NULL,                 -- 's2_l2a', 's1_rtc/planetary_computer/asc_rel139', 'alphaearth'
    time_index         INTEGER NOT NULL,              -- Zarr time axis coordinate index (time=1 per shard)
    acquisition_utc    TEXT NOT NULL,
    shard_relpath      TEXT NOT NULL,                 -- Relative path prefix under /data/cubes/<aoi_slug>.zarr/
    local_present      INTEGER NOT NULL DEFAULT 1,
    r2_synced          INTEGER NOT NULL DEFAULT 0,
    last_accessed_at   TEXT NOT NULL,
    UNIQUE (aoi_id, sensor_group, time_index)
);

CREATE TABLE ingestion_jobs (
    job_id             TEXT PRIMARY KEY,
    job_type           TEXT NOT NULL,                 -- 'stac_sync','cube_build','compact_tracks','geology_etl','cv_run','recorrelate','r2_sync','hydrate_shard'
    aoi_id             TEXT REFERENCES aois(aoi_id),
    params_json        TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed','retrying')),
    attempt            INTEGER NOT NULL DEFAULT 0,
    max_attempts       INTEGER NOT NULL DEFAULT 3,
    started_at         TEXT,
    finished_at        TEXT,
    artifact_uri       TEXT,
    error_text         TEXT
);

CREATE TABLE detector_runs (
    run_id                  TEXT PRIMARY KEY,
    aoi_id                  TEXT NOT NULL REFERENCES aois(aoi_id),
    detector_name           TEXT NOT NULL,            -- 's1_rtc_cusum', 's2_omni_cva', 'alphaearth_cosine', 'olmoearth_v13', etc.
    detector_tier           INTEGER NOT NULL CHECK (detector_tier IN (1, 2, 3)),
    model_version           TEXT NOT NULL,
    source_catalog          TEXT NOT NULL,            -- 'planetary_computer', 'earth_search', 'nasa_opera', 'cdse_openeo', 'alphaearth', 'multi'
    orbit_direction         TEXT NOT NULL CHECK (orbit_direction IN ('ASCENDING','DESCENDING','OPTICAL','FUSED')),
    relative_orbit          INTEGER,                  -- Mandatory for SAR ASCENDING/DESCENDING runs
    t0_utc                  TEXT NOT NULL,
    t1_utc                  TEXT NOT NULL,
    status                  TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed')),
    mask_cog_uri            TEXT,
    score_cog_uri           TEXT,
    sar_change_pair_cog_uri TEXT,                     -- Tier 1B 2-band/4-band T0/T1 dB COG for stock TiTiler Cyan-Red RGB
    raw_events_uri          TEXT,                     -- Immutable pre-correlation GeoParquet
    correlated_events_uri   TEXT,                     -- Atomic post-correlation GeoParquet
    metrics_json            TEXT,                     -- e.g. {"event_count": 14, "regional_db_shift": -0.4}
    created_at              TEXT NOT NULL,
    CHECK (orbit_direction NOT IN ('ASCENDING','DESCENDING') OR relative_orbit IS NOT NULL)
);

CREATE TABLE incidents (
    incident_id                TEXT PRIMARY KEY,      -- Deduplicates persistent changes & Asc/Desc/S1+S2 corroborations
    aoi_id                     TEXT NOT NULL REFERENCES aois(aoi_id),
    h3_r8                      INTEGER NOT NULL,      -- Valid H3 cell indices have MSB=0 (safe in SQLite signed int64)
    geom_wkb                   BLOB NOT NULL,         -- Representative union/latest polygon in OGC:CRS84
    first_seen_utc             TEXT NOT NULL,
    last_seen_utc              TEXT NOT NULL,
    status                     TEXT NOT NULL DEFAULT 'open'
                               CHECK (status IN ('open','confirmed_change','false_positive','seasonal_artifact','resolved')),
    corroborating_run_count    INTEGER NOT NULL DEFAULT 1,
    corroborating_sensors_json TEXT NOT NULL,         -- e.g. ["s1_pc_asc_rel139","s1_pc_desc_rel066","s2_l2a"]
    source_license_tiers_json  TEXT NOT NULL,         -- Sorted distinct license_tiers contributing to incident
    updated_at                 TEXT NOT NULL
);

CREATE TABLE review_events (
    event_id                  TEXT PRIMARY KEY,
    run_id                    TEXT NOT NULL REFERENCES detector_runs(run_id),
    incident_id               TEXT NOT NULL REFERENCES incidents(incident_id),
    aoi_id                    TEXT NOT NULL REFERENCES aois(aoi_id),
    detector_name             TEXT NOT NULL,
    t0_utc                    TEXT NOT NULL,
    t1_utc                    TEXT NOT NULL,
    centroid_lon              REAL NOT NULL,
    centroid_lat              REAL NOT NULL,
    event_elev_m              REAL NOT NULL,
    area_m2                   REAL NOT NULL,
    h3_r8                     INTEGER NOT NULL,       -- Valid H3 cell indices have MSB=0 (safe in SQLite signed int64)
    confidence                REAL NOT NULL,
    change_type_pred          TEXT NOT NULL
                              CHECK (change_type_pred IN (
                                  'construction','earthworks','clearing',
                                  'coastal_maritime','landslide_geohazard','other_change'
                              )),
    caveat_flags_json         TEXT NOT NULL,          -- {"ais_privacy_gap_possible":true,"correlation_window_capped":false,...}
    correlation_status        TEXT NOT NULL DEFAULT 'provisional'
                              CHECK (correlation_status IN ('provisional','final')),
    correlated_at             TEXT,
    correlation_summary_json  TEXT,                   -- Cached AIS/ADS-B/geology/fault snapshot for instant drawer load
    overpass_matches_json     TEXT,                   -- Cached Pattern 3 overpass matches populated on final correlation
    source_license_tiers_json TEXT NOT NULL,          -- Distinct license_tiers contributing to correlation/model outputs
    review_status             TEXT NOT NULL DEFAULT 'unreviewed'
                              CHECK (review_status IN ('unreviewed','confirmed_change','false_positive','seasonal_artifact','needs_followup')),
    true_label                TEXT CHECK (true_label IS NULL OR true_label IN (
                                  'construction','earthworks','clearing',
                                  'coastal_maritime','landslide_geohazard','other_change',
                                  'false_positive_cloud','false_positive_snow_thaw',
                                  'false_positive_tide_sea','false_positive_sar_speckle','benign_seasonal'
                              )),
    reviewer_notes            TEXT,
    reviewed_at               TEXT,
    exported_for_training     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE alerts (
    alert_id        TEXT PRIMARY KEY,
    alert_category  TEXT NOT NULL CHECK (alert_category IN ('change_detection','system_health')),
    severity        TEXT NOT NULL CHECK (severity IN ('info','warning','critical')),
    aoi_id          TEXT REFERENCES aois(aoi_id),           -- Nullable for host-wide system_health alerts
    incident_id     TEXT REFERENCES incidents(incident_id), -- Nullable
    event_id        TEXT REFERENCES review_events(event_id),-- Nullable
    summary         TEXT NOT NULL,
    details_json    TEXT,
    acknowledged    INTEGER NOT NULL DEFAULT 0,
    acknowledged_at TEXT,
    created_at      TEXT NOT NULL
);

CREATE INDEX idx_incidents_aoi_h3     ON incidents (aoi_id, h3_r8, last_seen_utc DESC);
CREATE INDEX idx_review_events_queue  ON review_events (aoi_id, review_status, confidence DESC);
CREATE INDEX idx_review_events_recorr ON review_events (correlation_status, t1_utc);
CREATE INDEX idx_detector_runs_aoi    ON detector_runs (aoi_id, source_catalog, orbit_direction, relative_orbit, created_at DESC);
CREATE INDEX idx_cube_slices_lru      ON cube_slices (local_present, r2_synced, last_accessed_at ASC);
CREATE INDEX idx_jobs_status          ON ingestion_jobs (status, job_type);
CREATE INDEX idx_alerts_unacked       ON alerts (acknowledged, severity, created_at DESC);
```

### 7.3 GeoParquet 1.1 Analytical Schemas

**Format Choice (`[Architect Call (to confirm)]`):** Use **GeoParquet 1.1** with WKB `geometry`, explicit `bbox` struct (`{xmin: float32, ymin: float32, xmax: float32, ymax: float32}`), Zstd compression (`level=3`), and **Hilbert-curve spatial sorting** on compaction. While GeoParquet 2.0 shipped Nov 2026 with native Parquet `GEOMETRY` stats, GeoParquet 1.1 + explicit `bbox` guarantees zero-friction interoperability across DuckDB 2.0, PyArrow, `geoarrow-rust`, GDAL, QGIS, GeoLibre, and Lonboard without writer edge-case regressions.

**Hive Partition Naming Rule (`[Architect Call (to confirm)]`):** Compacted track directories partition on **`h3_r5_hex=<15-char-hex>`** (`VARCHAR`), while the interior Parquet column remains **`h3_r5`** (`uint64`). This completely prevents DuckDB `hive_partitioning := true` from colliding the string directory name with the integer `h3_r5` column!

#### A. `ais_positions` (`tracks/compacted/ais/license=<tier>/year=YYYY/month=MM/day=DD/h3_r5_hex=<15hex>/part-000.parquet`)
| Column | Parquet / Arrow Type | Nullable | Notes |
|---|---|---|---|
| `ts_utc` | `timestamp[us, tz=UTC]` | No | Normalized UTC event timestamp |
| `mmsi` | `int64` | No | 9-digit MMSI (private Class B dropped at ingest under `strip_private_class_b=true`) |
| `imo`, `vessel_name` | `int64`, `string` | Yes | Inline when present; enriched via `vessel_registry.parquet` for HAIS/NMEA position msgs |
| `ship_type_code`, `ais_class` | `int16`, `string` | Yes / No | AIS ship type (e.g., 33=dredger, 52=tug); `A\|B\|SAT\|UNKNOWN` |
| `lon`, `lat` | `float64` | No | `OGC:CRS84` (validated `[-180,180]`, `[-90,90]`) |
| `sog_mps`, `cog_deg`, `heading_deg`, `rot_deg_min` | `float32` | Yes | SI normalized; AIS sentinels (`511`, `102.3`, `360`, `±128`) mapped to `NULL` |
| `nav_status`, `length_m`, `draught_m` | `int16`, `float32`, `float32` | Yes | Static/voyage context |
| `source_adapter`, `license_tier` | `string` | No | Provenance & hard license tag |
| `privacy_filtered_source`, `gnss_anomaly_flag` | `bool` | No | True if source drops small vessels; true on kinematic jumps (>50 kn) |
| `h3_r5`, `h3_r8` | `uint64` | No | Precomputed integer H3 cell indexes (interior columns distinct from `h3_r5_hex` partition dir) |
| `bbox` | `struct<xmin:float32, ymin:float32, xmax:float32, ymax:float32>` | No | GeoParquet 1.1 row-group spatial pruning |
| `geometry` | `binary` (WKB Point) | No | `OGC:CRS84` |

#### B. `adsb_positions` (`tracks/compacted/adsb/license=<tier>/year=YYYY/month=MM/day=DD/h3_r5_hex=<15hex>/part-000.parquet`)
| Column | Parquet / Arrow Type | Nullable | Notes |
|---|---|---|---|
| `ts_utc` | `timestamp[us, tz=UTC]` | No | Snapshot or receiver UTC timestamp |
| `icao24`, `callsign`, `registration`, `aircraft_type`, `category` | `string` | No / Yes | `icao24` lowercase 6-hex; `callsign` trimmed; `category` (`A7`=rotorcraft/heli); enriched via `aircraft_registry.parquet` |
| `lon`, `lat` | `float64` | No | `OGC:CRS84` |
| `on_ground` | `bool` | No | Normalized from `alt_baro == "ground"` |
| `alt_baro_m`, `alt_geom_m`, `gs_mps`, `track_deg`, `baro_rate_mps` | `float32` | Yes | SI normalized (`ft→m`, `kt→m/s`, `fpm→m/s`); `alt_baro_m` NULL if `on_ground` |
| `squawk`, `nic`, `nac_p`, `sil` | `string`, `int16` | Yes | Navigation integrity (`nic <= 4` or `nac_p <= 4` drives GNSS jamming detection) |
| `is_mlat`, `is_military_hint` | `bool` | No | Derived from source metadata/dbFlags |
| `source_adapter`, `license_tier`, `gnss_anomaly_flag` | `string`, `string`, `bool` | No | Provenance, license tag, integrity anomaly flag |
| `h3_r5`, `h3_r8`, `bbox`, `geometry` | `uint64`, `uint64`, `struct`, `binary` | No | Same spatial index contract as AIS |

#### C. Canonical 2-File Geology Parquet (`geology/parquet/`)
1. **`geology_units.parquet`** (ALL polygon domains: `bedrock`, `quaternary`, `seabed_substrate`, `geohazard`, `bathymetry_zone`): Every polygon is pre-shattered via `ST_Subdivide(geom, 256)` during quarterly ETL so no polygon exceeds 256 vertices. Columns: `sub_id` (`string`), `parent_feature_id` (`string`), `domain`, `source_dataset`, `source_attribution`, `license_tier`, `lith_code_orig`, `lith_en`, `age_en`, `geohazard_class` (nullable), **`color_hex`** (`#RRGGBB` baked at ETL!), `bbox`, `geometry` (WKB Polygon, `OGC:CRS84`).
2. **`geology_lines.parquet`** (linear faults, shear zones, fold axes, contacts): Columns: `line_id`, `line_type` (`fault|shear_zone|fold|contact`), `source_dataset`, `source_attribution`, `license_tier`, `label_en`, `bbox`, `geometry` (WKB LineString, `OGC:CRS84`).

#### D. `stac_items.parquet` (`stac/stac_items.parquet`)
Generated via `rustac` (`STAC-GeoParquet` spec) storing AOI-scoped search caches (`id`, `collection`, `source_catalog`, `datetime`, `platform`, `eo:cloud_cover`, `sat:orbit_state`, `sat:relative_orbit`, `assets`, `bbox`, `geometry`, `h3_r5_cells`). Eliminates repeated slow upstream STAC queries for batch analytics and historical lookups.

### 7.4 Zarr v3 Analysis-Ready Data (ARD) Cube Layout (`[User-Settled]` + `[Architect Call (to confirm)]`)

Materialized per AOI via `odc-stac` → `xarray` → `zarr` v3 using **`zarrs-python`** Rust codecs (`Zstd` level 3) and **`time = 1` Zarr v3 Sharding**. Setting the shard time dimension to **`time = 1`** makes every individual acquisition pass map cleanly to discrete shard files per `1024×1024` spatial tile, enabling atomic >90-day LRU eviction to R2 and single-slice hydration without rewriting neighboring timestamps:

| Array Path (`<aoi_slug>.zarr/...`) | Dimensions | Outer Shard (`time=1`) | Inner Chunk (ML Patch) | Storage Dtype & Scaling | Notes |
|---|---|---|---|---|---|
| `/s2_l2a/bands` | `(time, band=12, y, x)` | `(1, 12, 1024, 1024)` | `(1, 1, 256, 256)` | `uint16` (`0..10000`, `scale=1e-4`, `nodata=65535`) | **All 12 bands** (`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12`) resampled to 10 m grid; `+1000` `BOA_ADD_OFFSET` already removed uniformly across C1 & PB ≥ 04.00. |
| `/s2_l2a/omni_mask` | `(time, y, x)` | `(1, 1024, 1024)` | `(1, 256, 256)` | `uint8` (`nodata=255`) | Sibling 3D array: `0=clear, 1=thick_cloud, 2=thin_cloud, 3=shadow` (`OmniCloudMask`) + `solar_zenith_deg` time coord. |
| `/s2_l2a/scl` | `(time, y, x)` | `(1, 1024, 1024)` | `(1, 256, 256)` | `uint8` (`nodata=255`) | Sibling 3D array: native ESA Scene Classification Layer (`0..11`). |
| `/s1_rtc/{catalog}/{asc\|desc}_rel{NNN}/backscatter` | `(time, pol=2, y, x)` | `(1, 2, 1024, 1024)` | `(1, 1, 256, 256)` | `int16` (`dB * 100`, `nodata=-32768`) | **Strictly isolated by `(source_catalog, orbit_direction, relative_orbit)`.** `pol = ['VV', 'VH']`. Coords include `platform`, `stac_item_id`. |
| `/s1_rtc/{catalog}/{asc\|desc}_rel{NNN}/ls_mask` | `(y, x)` | `(1024, 1024)` | `(256, 256)` | `uint8` (`nodata=255`) | **Per-orbit layover/shadow mask** (`0=valid, 1=shadow, 2=layover, 3=both`) sourced from RTC `ls_mask`/validity assets with DEM incidence-angle fallback. |
| `/static_terrain` | `(var=5, y, x)` | `(5, 1024, 1024)` | `(1, 256, 256)` | `float32` | Vars: `elev_egm2008_m`, `slope_deg`, `aspect_deg`, `water_mask`, `bathy_lat_m` *(no single layover mask here)*. |
| `/alphaearth` | `(year, dim=64, y, x)` | `(1, 64, 1024, 1024)` | `(1, 64, 256, 256)` | `int8` (dequantize to unit `float32` on read) | Cached AOI slices of 10 m 64-D annual embeddings (2017–2025). |

### 7.5 Hybrid Spatial Indexing Strategy (`[User-Settled]`)
- **`h3_r5` (~253 km², edge ~8.5 km):** Directory partition key (`h3_r5_hex`) + interior `uint64` hash-join prefilter (`a.h3_r5 = b.h3_r5`), expanded by a 1-ring (`h3_grid_disk(cell, 1)`) for boundary safety on point tables.
- **`h3_r8` (~0.74 km², edge ~460 m):** Analytics rollup cell for traffic heatmaps, incident clustering/deduplication (`incidents` table), and ML feature aggregation.
- **Exact Metric Geometry Verification:** DuckDB 2.0 `SPATIAL_JOIN` ephemeral in-memory R-tree over `ST_Subdivide(geom, 256)` geology polygons, `geology_lines`, and event polygons transformed into `aoi.metric_crs` (`EPSG:25833`) with `always_xy := true`.

---

## 8. Cross-Layer Spatiotemporal Correlation Engine

Automated correlation runs in **DuckDB 2.0 LTS Spatial** (with community `h3` extension loaded) immediately after every CV detector run emits `raw_events.parquet`, producing an immutable `correlated_events.parquet` + SQLite `incidents` / `review_events` rows. To prevent DuckDB's `SPATIAL_JOIN` from silently falling back to an `O(N × M)` nested loop on compound spatiotemporal predicates, every correlation query uses a **two-stage CTE pipeline**: (1) prune aggressively via Parquet Hive partitions + row-group `bbox` / `h3_r5` equijoins + time bounds, then (2) run exact metric geometry predicates in `aoi.metric_crs`.

### 8.1 Default Spatiotemporal Correlation Buffers & Lifecycle (`[Architect Call (to confirm)]`)

| Correlated Layer | Spatial Buffer (`metric_crs`) | Temporal Window Rule | Lifecycle & Rationale |
|---|---|---|---|
| **Geology / Seabed / Geohazards** | `0 m` (exact intersection) + `250 m` (fault/line proximity) | Static | Identifies exact substrate/bedrock/seabed beneath the change (`geology_units.parquet`) plus nearby faults/shear zones (`geology_lines.parquet`). |
| **AIS Ship Traffic** | `1,000 m` (coastal/marine AOIs) | `[t0 - 24h, t1 + 24h]` if `t1 - t0 <= 14 d`; **capped** to `[t1 - 14d, t1 + 24h]` if `t1 - t0 > 14 d` (`correlation_window_capped=true`) | Prevents matching months/years of noise on seasonal S2 or annual AlphaEarth runs while keeping full `[t0, t1]` queryable ad-hoc in DuckDB. |
| **ADS-B Air Traffic** | `3,000 m` AND (`on_ground = TRUE` OR `alt_msl_m - event_elev_m <= 1,500 m`) | Same capped window rule as AIS | Includes landed helicopters/aircraft (`on_ground=TRUE`, `alt_baro_m=NULL`) and low-level flights while filtering FL350 commercial airliners. |
| **Exact Overpass Co-Registration** | `500 m` (vessels) / `2,000 m` (aircraft) | `[t_sat - 15m, t_sat + 15m]` | Computed on-demand in `GET /api/v1/events/{id}/context` and cached into `review_events.overpass_matches_json` upon `final` correlation. |

#### Provisional → Final Correlation & Incident Deduplication (`[Architect Call (to confirm)]`)
1. **Staging + Compacted Union (`read_tracks`):** Because CV often runs at `t1 + 2–6 h` while same-day traffic still resides in uncompacted `/data/tracks/staging/`, both correlation and `/api/v1/tracks/arrow` read through one canonical DuckDB helper `read_tracks()` that **unions** `compacted/` with `staging/`, LEFT JOINs `/data/metadata/{vessel|aircraft}_registry.parquet`, and deduplicates overlapping adapters in 5-second buckets using deterministic source precedence.
2. **Provisional → Final Re-Correlation:** Immediate post-detection correlation sets `correlation_status = 'provisional'`. A scheduled job re-correlates every provisional event once `now() >= t1_utc + 24h` (and after HAIS/DMA historical backfills), atomically rewriting `correlated_events.parquet`, populating `overpass_matches_json`, and promoting to `correlation_status = 'final'`.
3. **Incident Clustering & Anti-Spam Dedup:** Each correlated event checks open `incidents` in the same `aoi_id` within `h3_grid_disk(h3_r8, 1)` AND metric distance `<= 100 m` (or intersecting) seen within the last 45 days. Matches attach to the existing `incident_id` (incrementing `corroborating_run_count`, appending to `corroborating_sensors_json`, and merging `source_license_tiers_json`), suppressing repeat daily alerts unless severity escalates (e.g., independent Asc+Desc or S1+S2 corroboration).

### 8.2 Concrete DuckDB 2.0 Spatial Query Patterns

#### Shared Helper Pattern: Unified `read_tracks()` View (Staging Union + Registry Enrichment + Source-Precedence Dedup)
```sql
-- Python helper dynamically omits the compacted or staging UNION ALL branch when its file list is empty (avoids DuckDB empty-glob IO Error right after nightly compaction).
-- Analogous ADS-B helper joins /data/metadata/aircraft_registry.parquet on icao24.
-- Deterministic AIS precedence: rtl_sdr (1) > kystverket_tcp/barentswatch (2) > digitraffic (3) > hais/dma (4)
-- Deterministic ADS-B precedence: rtl_sdr (1) > adsb_lol (2) > adsb_fi (3) > opensky (4)
WITH raw_union AS (
    SELECT ts_utc, mmsi, imo, vessel_name, ship_type_code, ais_class, lon, lat,
           sog_mps, cog_deg, heading_deg, length_m, source_adapter, license_tier,
           privacy_filtered_source, gnss_anomaly_flag, h3_r5, h3_r8, geometry
    FROM read_parquet($compacted_ais_glob, hive_partitioning := true)
    WHERE license IN (SELECT UNNEST($allowed_licenses))
      AND h3_r5 = ANY($h3_r5_list)
      AND ts_utc BETWEEN $start_utc AND $end_utc
    UNION ALL
    SELECT ts_utc, mmsi, imo, vessel_name, ship_type_code, ais_class, lon, lat,
           sog_mps, cog_deg, heading_deg, length_m, source_adapter, license_tier,
           privacy_filtered_source, gnss_anomaly_flag, h3_r5, h3_r8, geometry
    FROM read_parquet($staging_ais_glob, union_by_name := true)
    WHERE license_tier IN (SELECT UNNEST($allowed_licenses))
      AND h3_r5 = ANY($h3_r5_list)
      AND ts_utc BETWEEN $start_utc AND $end_utc
),
deduped AS (
    SELECT *,
        CASE source_adapter
            WHEN 'rtl_sdr' THEN 1
            WHEN 'kystverket_tcp' THEN 2
            WHEN 'barentswatch' THEN 2
            WHEN 'digitraffic' THEN 3
            ELSE 4
        END AS src_prio
    FROM raw_union
    QUALIFY row_number() OVER (
        PARTITION BY mmsi, time_bucket(INTERVAL '5 SECONDS', ts_utc)
        ORDER BY src_prio ASC, ts_utc DESC
    ) = 1
)
SELECT
    d.ts_utc, d.mmsi,
    COALESCE(d.imo, r.imo) AS imo,
    COALESCE(d.vessel_name, r.vessel_name) AS vessel_name,
    COALESCE(d.ship_type_code, r.ship_type_code) AS ship_type_code,
    COALESCE(d.ais_class, r.ais_class) AS ais_class,
    d.lon, d.lat, d.sog_mps, d.cog_deg, d.heading_deg,
    COALESCE(d.length_m, r.length_m) AS length_m,
    d.source_adapter, d.license_tier,
    d.privacy_filtered_source, d.gnss_anomaly_flag, d.h3_r5, d.h3_r8, d.geometry
FROM deduped d
LEFT JOIN read_parquet('/data/metadata/vessel_registry.parquet') r
  ON r.mmsi = d.mmsi;
```

#### Pattern 1: Change Event × Subdivided Geology Polygons + 250 m Fault-Line Proximity
*(Uses GeoParquet `bbox` row-group pruning + DuckDB 2.0 ephemeral R-tree `SPATIAL_JOIN` on `ST_Subdivide(256)` polygons, sums subdivided fragment areas before `arg_max`, and checks `geology_lines.parquet` within `250 m`.)*
```sql
INSTALL spatial; LOAD spatial;
INSTALL h3 FROM community; LOAD h3;
SET geometry_always_xy = true;

WITH events AS (
    SELECT
        event_id,
        ST_Transform(ST_GeomFromWKB(geometry), 'OGC:CRS84', $metric_crs, always_xy := true) AS geom_m
    FROM read_parquet($raw_events_parquet)
),
geo_aoibbox AS (
    SELECT
        parent_feature_id, domain, lith_en, age_en, geohazard_class, color_hex,
        ST_Transform(ST_GeomFromWKB(geometry), 'OGC:CRS84', $metric_crs, always_xy := true) AS geom_m
    FROM read_parquet('/data/geology/parquet/geology_units.parquet')
    WHERE bbox.xmax >= $aoi_min_lon AND bbox.xmin <= $aoi_max_lon
      AND bbox.ymax >= $aoi_min_lat AND bbox.ymin <= $aoi_max_lat
),
geo_hits AS (
    SELECT
        e.event_id, g.domain, g.lith_en, g.geohazard_class,
        ST_Area(ST_Intersection(e.geom_m, g.geom_m)) AS overlap_m2
    FROM events e
    JOIN geo_aoibbox g ON ST_Intersects(e.geom_m, g.geom_m)
),
geo_summed AS (
    SELECT event_id, domain, lith_en, SUM(overlap_m2) AS total_overlap_m2
    FROM geo_hits
    GROUP BY event_id, domain, lith_en
),
geohazards AS (
    SELECT event_id, list(DISTINCT geohazard_class) FILTER (WHERE geohazard_class IS NOT NULL) AS overlapping_geohazards
    FROM geo_hits
    GROUP BY event_id
),
fault_aoibbox AS (
    SELECT
        line_type, label_en,
        ST_Transform(ST_GeomFromWKB(geometry), 'OGC:CRS84', $metric_crs, always_xy := true) AS geom_m
    FROM read_parquet('/data/geology/parquet/geology_lines.parquet')
    WHERE bbox.xmax >= ($aoi_min_lon - 0.02) AND bbox.xmin <= ($aoi_max_lon + 0.02)
      AND bbox.ymax >= ($aoi_min_lat - 0.01) AND bbox.ymin <= ($aoi_max_lat + 0.01)
),
fault_hits AS (
    SELECT
        e.event_id,
        MIN(ST_Distance(e.geom_m, f.geom_m)) AS nearest_fault_m,
        list(DISTINCT f.line_type) AS nearby_line_types_250m
    FROM events e
    JOIN fault_aoibbox f ON ST_DWithin(e.geom_m, f.geom_m, 250.0)
    GROUP BY e.event_id
)
SELECT
    e.event_id,
    arg_max(s.lith_en, s.total_overlap_m2) FILTER (WHERE s.domain = 'bedrock') AS dominant_bedrock_en,
    arg_max(s.lith_en, s.total_overlap_m2) FILTER (WHERE s.domain = 'quaternary') AS dominant_quaternary_en,
    arg_max(s.lith_en, s.total_overlap_m2) FILTER (WHERE s.domain = 'seabed_substrate') AS dominant_seabed_en,
    gh.overlapping_geohazards,
    fh.nearest_fault_m,
    fh.nearby_line_types_250m
FROM events e
LEFT JOIN geo_summed s ON s.event_id = e.event_id
LEFT JOIN geohazards gh ON gh.event_id = e.event_id
LEFT JOIN fault_hits fh ON fh.event_id = e.event_id
GROUP BY e.event_id, gh.overlapping_geohazards, fh.nearest_fault_m, fh.nearby_line_types_250m;
```

#### Pattern 2: Change Event × Unified AIS & ADS-B Traffic Summary (With On-Ground & Geoid Fix)
```sql
-- Assumes temp views `ais_tracks` and `adsb_tracks` materialized via the `read_tracks()` helper above.
-- Capped temporal window: start = GREATEST(e.t0_utc - INTERVAL '24 HOURS', e.t1_utc - INTERVAL '14 DAYS').
WITH events AS (
    SELECT DISTINCT
        event_id, t0_utc, t1_utc, event_elev_m,
        GREATEST(t0_utc - INTERVAL '24 HOURS', t1_utc - INTERVAL '14 DAYS') AS corr_start_utc,
        (t1_utc + INTERVAL '24 HOURS') AS corr_end_utc,
        ST_Transform(ST_GeomFromWKB(geometry), 'OGC:CRS84', $metric_crs, always_xy := true) AS geom_m,
        UNNEST(h3_grid_disk(h3_r5, 1)) AS disk_h3_r5
    FROM read_parquet($raw_events_parquet)
),
ais_matched AS (
    SELECT
        e.event_id, a.mmsi, a.ship_type_code, a.sog_mps, a.license_tier,
        a.privacy_filtered_source, a.gnss_anomaly_flag,
        ST_Distance(e.geom_m, ST_Transform(ST_GeomFromWKB(a.geometry), 'OGC:CRS84', $metric_crs, always_xy := true)) AS dist_m
    FROM events e
    JOIN ais_tracks a
      ON a.h3_r5 = e.disk_h3_r5
     AND a.ts_utc BETWEEN e.corr_start_utc AND e.corr_end_utc
    WHERE ST_DWithin(e.geom_m, ST_Transform(ST_GeomFromWKB(a.geometry), 'OGC:CRS84', $metric_crs, always_xy := true), 1000.0)
),
adsb_matched AS (
    SELECT
        e.event_id, b.icao24, b.category, b.on_ground, b.nic, b.nac_p, b.license_tier, b.gnss_anomaly_flag,
        ST_Distance(e.geom_m, ST_Transform(ST_GeomFromWKB(b.geometry), 'OGC:CRS84', $metric_crs, always_xy := true)) AS dist_m
    FROM events e
    JOIN adsb_tracks b
      ON b.h3_r5 = e.disk_h3_r5
     AND b.ts_utc BETWEEN e.corr_start_utc AND e.corr_end_utc
    WHERE ST_DWithin(e.geom_m, ST_Transform(ST_GeomFromWKB(b.geometry), 'OGC:CRS84', $metric_crs, always_xy := true), 3000.0)
      -- Explicitly matches landed aircraft (on_ground = TRUE, alt_baro_m IS NULL) AND low-altitude flights <= 1500m AGL
      AND (b.on_ground = TRUE OR COALESCE(b.alt_geom_m - $geoid_undulation_m, b.alt_baro_m) - e.event_elev_m <= 1500.0)
),
ais_agg AS (
    SELECT
        event_id,
        COUNT(DISTINCT mmsi) AS unique_vessels,
        MIN(dist_m) AS nearest_vessel_m,
        BOOL_OR(ship_type_code IN (31, 32, 33, 34, 52, 53)) AS workboat_or_dredger_present,
        COUNT(DISTINCT mmsi) FILTER (WHERE sog_mps < 0.5) AS loitering_vessels,
        BOOL_OR(privacy_filtered_source) AS any_privacy_filtered_source,
        BOOL_OR(gnss_anomaly_flag) AS ais_gnss_anomaly
    FROM ais_matched
    GROUP BY event_id
),
adsb_agg AS (
    SELECT
        event_id,
        COUNT(DISTINCT icao24) AS unique_low_alt_aircraft,
        BOOL_OR(category = 'A7') AS helicopter_present,
        BOOL_OR(on_ground) AS landed_aircraft_present,
        COUNT(*) FILTER (WHERE nic <= 4 OR nac_p <= 4) AS low_nic_jamming_pings,
        BOOL_OR(gnss_anomaly_flag) AS adsb_gnss_anomaly
    FROM adsb_matched
    GROUP BY event_id
)
SELECT
    e.event_id,
    COALESCE(a.unique_vessels, 0) AS unique_vessels,
    a.nearest_vessel_m,
    COALESCE(a.workboat_or_dredger_present, FALSE) AS workboat_or_dredger_present,
    COALESCE(a.loitering_vessels, 0) AS loitering_vessels,
    COALESCE(b.unique_low_alt_aircraft, 0) AS unique_low_alt_aircraft,
    COALESCE(b.helicopter_present, FALSE) AS helicopter_present,
    COALESCE(b.landed_aircraft_present, FALSE) AS landed_aircraft_present,
    COALESCE(b.low_nic_jamming_pings, 0) AS low_nic_jamming_pings,
    COALESCE(a.any_privacy_filtered_source, FALSE) AS any_privacy_filtered_source,
    COALESCE(a.ais_gnss_anomaly, FALSE) OR COALESCE(b.adsb_gnss_anomaly, FALSE) AS any_gnss_anomaly
FROM (SELECT DISTINCT event_id FROM events) e
LEFT JOIN ais_agg a ON a.event_id = e.event_id
LEFT JOIN adsb_agg b ON b.event_id = e.event_id;
```

#### Pattern 3: Exact Satellite Overpass Interpolation (`LAG`/`LEAD`, Zero MobilityDB)
Computed on-demand in `/api/v1/events/{event_id}/context` and cached into `overpass_matches_json` on final correlation over the unified deduplicated `ais_tracks` / `adsb_tracks` views:
```sql
WITH bracketing AS (
    SELECT
        mmsi, ts_utc, lon, lat, sog_mps,
        LEAD(ts_utc) OVER (PARTITION BY mmsi ORDER BY ts_utc) AS next_ts,
        LEAD(lon)    OVER (PARTITION BY mmsi ORDER BY ts_utc) AS next_lon,
        LEAD(lat)    OVER (PARTITION BY mmsi ORDER BY ts_utc) AS next_lat
    FROM ais_tracks
    WHERE ts_utc BETWEEN ($t_sat - INTERVAL '15 MINUTES') AND ($t_sat + INTERVAL '15 MINUTES')
)
SELECT
    mmsi,
    $t_sat AS overpass_utc,
    lon + COALESCE((next_lon - lon) * ((epoch($t_sat) - epoch(ts_utc)) / NULLIF(epoch(next_ts) - epoch(ts_utc), 0)), 0.0) AS interp_lon,
    lat + COALESCE((next_lat - lat) * ((epoch($t_sat) - epoch(ts_utc)) / NULLIF(epoch(next_ts) - epoch(ts_utc), 0)), 0.0) AS interp_lat,
    (epoch(next_ts) - epoch(ts_utc)) AS interp_gap_s
FROM bracketing
WHERE ts_utc <= $t_sat AND next_ts >= $t_sat
  AND (epoch(next_ts) - epoch(ts_utc)) <= 600 -- Refuse linear interpolation across >10 min blackout gaps
QUALIFY row_number() OVER (PARTITION BY mmsi ORDER BY ts_utc DESC) = 1;
```

### 8.3 Mandatory Caveat & Data-Quality Flags

Every correlated `review_event` attaches a structured `caveat_flags_json` object so operators and downstream ML filters never misinterpret sensor, window, or legal blind spots:

| Flag Key | Trigger Condition | Interpretation Guidance Surfaced in UI |
|---|---|---|
| `ais_privacy_gap_possible` | Event overlaps Norwegian open AIS area (`<15 m` fishing / `<45 m` leisure omitted) or Finnish Class B/fishing omission zone. | "Unmatched coastal/marine SAR target may be a legitimate small vessel excluded from open AIS — do not assume 'dark ship'." |
| `gnss_jamming_risk` | AOI intersects known High North (Finnmark/Barents) or Eastern Baltic jamming zones **or** ADS-B `nic <= 4` / `nac_p <= 4` / AIS speed jump `>50 kn` observed in window. | "Elevated GNSS spoofing/jamming indicators in window; verify vessel/aircraft positions against SAR signatures." |
| `wet_snow_or_freeze_thaw_risk` | Regional AOI SAR median backscatter shifted by `|ΔdB| >= 3.0 dB` across static reference pixels between `t0` and `t1`. | "Likely seasonal wet-snow melt or freeze-thaw event causing widespread C-band drop; verify before confirming change." |
| `optical_polar_night_or_cloud_gap` | Solar zenith `> 80°` or AOI cloud cover `> 80%` across `[t0, t1]`. | "Optical Sentinel-2 blind during window; detection relies on SAR / static context only." |
| `correlation_window_capped` | Detector temporal span `t1 - t0 > 14 days`, so automated traffic correlation was capped to `[t1 - 14d, t1 + 24h]`. | "Traffic summary reflects the 14 days prior to `t1`; run ad-hoc DuckDB query for full historical span." |
| `bathymetry_security_resolution_cap` | Coastal event inside Norway 12 nm territorial waters (`>30 m` depth). | "Open bathymetry capped at 50 m under Norway Security Act." |

---

## 9. 3-Tier Pluggable CV & Change-Detection Pipeline Contract

### 9.1 Dual CV / Algorithm Contract (`[User-Settled]` + `[Architect Call (to confirm)]`)

`terran_surveillance` strictly separates **geospatial data wrangling** from **algorithmic research**:

1. **Input Contract (ARD for Custom Algorithms & Offline Training):**
   - **Scheduled Inference Input:** Consumes `DetectorContext` pointing to the AOI's aligned `Zarr v3` cube (`/data/cubes/<aoi_slug>.zarr`) and run metadata — does **not** require a `SampleManifest`.
   - **Training / Offline Evaluation / Custom-CV Interchange (`SampleManifest`):** Exported to `/data/detections/manifests/<aoi_slug>_samples.parquet` with columns:
     `(sample_id, aoi_id, incident_id, t0_utc, t1_utc, source_catalog, orbit_direction, relative_orbit, zarr_uri, stac_refs_json, tile_bounds_metric, h3_r6, h3_r8, geology_context_json, traffic_context_json, tier1_features_json, review_status, true_label, source_license_tiers_json, split)`.
   - **Deterministic Spatial-Block Split (`[Architect Call (to confirm)]`):** Compute `split` via stable `xxhash64(h3_r6) % 10`: `0..6 → 'train'` (70%), `7..8 → 'val'` (20%), `9 → 'test'` (10%) to eliminate spatial leakage between overlapping tiles or multi-pass detections of the same site.
2. **Output Contract (Immutable Detector Artifacts vs. Correlated Output):**
   Every detector writes an **immutable** artifact bundle into `/data/detections/<aoi_slug>/<run_id>/`:
   - `change_score.tif` (`float32` COG, `[0.0, 1.0]` normalized probability or signed magnitude, internal overviews, `aoi.metric_crs`)
   - `change_mask.tif` (`uint8` COG: `0=no_change`, `1=change_candidate`, `255=nodata/cloud/shadow`)
   - `sar_change_pair.tif` *(Tier 1B SAR runs)*: lightweight 2-band (`VV_t0_dB`, `VV_t1_dB`; optional 4-band adding `VH_t0_dB`, `VH_t1_dB`) COG so stock `titiler.core` renders Cyan-Red Change RGB with zero custom dual-time Zarr router.
   - **`raw_events.parquet`** (immutable pre-correlation GeoParquet 1.1 polygons vectorized via `rasterio.features.shapes`, min-area ≥300 m² / 3 px, Douglas-Peucker simplified `2.0 m`, transformed to `OGC:CRS84`, **explicitly including**: `event_id`, `run_id`, `aoi_id`, `detector_name`, `t0_utc`, `t1_utc`, `orbit_direction`, `confidence`, `change_type_pred`, `area_m2`, `event_elev_m` sampled from `/static_terrain`, `features_json` nullable Tier-1/detector summary metrics, `h3_r5`, `h3_r8`, `bbox`, `geometry`)
   - `embeddings.parquet` *(optional)*: `(event_id, model_version, embedding float32[D])`.
   - **`correlated_events.parquet`** is then written **atomically** in the same directory by `api-scheduler` after DuckDB correlation (never mutating `raw_events.parquet` in place!).

### 9.2 Abstract Python Detector Interface (`[Architect Call (to confirm)]`)

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

@dataclass(frozen=True)
class DetectorSpec:
    name: str                                    # e.g. "s1_rtc_cusum"
    tier: Literal[1, 2, 3]
    version: str
    required_modalities: tuple[str, ...]         # ("s1_rtc",), ("s2_l2a/bands", "s2_l2a/omni_mask"), ("alphaearth",)
    orbit_policy: Literal["separate_orbit_and_catalog", "optical_only", "multimodal_fused"]
    requires_gpu: bool
    license_tier: Literal["PERMISSIVE", "SHARE_ALIKE_ODBL", "NON_COMMERCIAL"]

@dataclass(frozen=True)
class DetectorContext:
    run_id: str
    aoi_id: str
    aoi_slug: str
    metric_crs: str
    zarr_uri: str                                # Local /data/cubes/... or s3://r2/...
    source_catalog: str                          # e.g. "planetary_computer", "earth_search", "nasa_opera"
    orbit_direction: Literal["ASCENDING", "DESCENDING", "OPTICAL", "FUSED"]
    relative_orbit: int | None                   # Required when orbit_direction in ("ASCENDING", "DESCENDING")
    t0_utc: str
    t1_utc: str
    output_dir: Path                             # /data/detections/<aoi_slug>/<run_id>
    params: dict

@dataclass(frozen=True)
class DetectorResult:
    score_cog_path: Path
    mask_cog_path: Path
    raw_events_parquet_path: Path
    sar_change_pair_cog_path: Path | None
    embeddings_parquet_path: Path | None
    metrics: dict                                # e.g. regional_db_shift, cloud_frac, runtime_s

class ChangeDetector(Protocol):
    spec: DetectorSpec
    def run(self, ctx: DetectorContext) -> DetectorResult: ...
```

### 9.3 Progressive 3-Tier Detector Specifications (`[User-Settled]` + `[Architect Call (to confirm)]`)

| Tier | Detector(s) | Compute & Runtime | Inputs, Temporal Window & Core Algorithm | Mandatory Guardrails & Zero-Shot / Supervised Modes |
|---|---|---|---|---|
| **Tier 1A (Optical Baseline)** | `s2_omni_cva` | **CPU-only** (~5–20 s / AOI on VPS) | **Window:** Latest clear pass (`cloud_free_aoi_frac >= 0.70`) at `t1` vs. rolling **3-pass clear median baseline** (`t0` = oldest pass in baseline; optional YoY mode). Uses `/s2_l2a/omni_mask` (**`OmniCloudMask` v1.7/1.8**, ONNX/CPU, R+G+NIR) instead of naive SCL; computes `dNDVI`, `dNDWI`, `dNBR`, and CVA magnitude; robust Z-score threshold + 3×3 opening. | Skip/flag when solar zenith `>80°` (Nordic polar night) or clear-pixel overlap `<20%`. |
| **Tier 1B (SAR Backbone)** | `s1_rtc_cusum` | **CPU-only** (~10–30 s / AOI on VPS) | **Strict `(source_catalog, orbit_direction, relative_orbit)` isolation.** **Stateless rolling window** of the last **8–12** passes ending at `t1` (no persisted binary CUSUM state file!). Dequantizes Gamma0 dB; 3×3 Lee filter; dual-pol (`VV`, `VH`) log-ratio + RADD-style Bayesian / CUSUM / Canty omnibus likelihood-ratio; also writes `sar_change_pair.tif` (`VV_t0_dB`, `VV_t1_dB`). Corroborating Asc/Desc alerts merge downstream via `incidents`. | **Wet-snow / freeze-thaw guardrail:** compute AOI-wide median `ΔdB`; if `|ΔdB| >= 3.0 dB`, apply scene-level normalization and set `wet_snow_or_freeze_thaw_risk=true`. Mask layover/shadow via per-orbit `/s1_rtc/{catalog}/{asc\|desc}_rel{NNN}/ls_mask`. |
| **Tier 2 (Zero-Inference Embeddings & Lightweight Probes)** | `alphaearth_cosine` & `alphaearth_probe` | **CPU-only** (~5–15 s / AOI on VPS) | Unsupervised mode reads **AlphaEarth 10 m 64-D** annual COGs (CC BY 4.0, AWS Open Data `tge-labs/aef`, 2017–2025) and computes cosine distance `1 - dot(e_t0, e_t1)`. Supervised **`alphaearth_probe`** trains `scikit-learn` LogisticRegression / RandomForest on **193-D annual pair features `[e_t0, e_t1, e_t1 - e_t0, cos_dist]`** (for historical annual audits) and/or **static `e_latest` context + Tier 1 intra-year features** (`dNDVI/dNDWI/dNBR/ΔdB/CUSUM/slope/area`) on ≥25 HITL labels! | Annual archive is 2017–2025; combining `e_latest` context with Tier 1 features makes Tier 2 supervised triage immediately effective on 2026 intra-year detections! |
| **Tier 3A (Object / Asset Detection)** | `satlas_pretrain_onnx` | **CPU or Single GPU** (ONNX FP16/INT8, ~100 MB runtime) | Ai2 **`SatlasPretrain`** (Swin-v2-B / ResNet; code Apache 2.0, weights **ODC-BY** → `PERMISSIVE`) exported to **ONNX Runtime**. Inside `ChangeDetector.run()`, runs single-date object detection on both `t0` and `t1` slices, then performs **spatial IoU set-differencing** (`IoU < 0.3` unmatched) to emit `new`/`removed`/`moved` asset polygons into `raw_events.parquet` + `change_mask.tif`. | Detects vessels, offshore platforms, wind turbines, and buildings cleanly on S1 or S2. |
| **Tier 3B (Multimodal EO Foundation Models)** | `olmoearth_v13` & `terramind_v10` | **Burst Single GPU** (Modal / RunPod, 4–8 GB VRAM, PyTorch `bf16` + `torch.compile`) | **`OlmoEarth v1.3`** (Ai2, Oct 2026, fully open weights/code/data) and **`TerraMind 1.0`** (IBM/ESA, Apache 2.0, native 12-band S2 + S1 + DEM). **Zero-shot mode (<100 HITL labels):** dense Hann-windowed patch-embedding extraction on `t0` and `t1` → cosine-distance `change_score.tif` (plus optional `TerraMind` SAR→optical synthesis into Tier 1A during winter clouds). **Supervised mode (≥100 HITL labels):** fine-tuned probe / `TerraTorch` CD head via `TorchGeo` v0.8+. | **Keep ViT GFMs in PyTorch `bf16`/`fp16`** (avoid brittle ViT ONNX exports). **Mandatory 2D Hann-window overlapping tiled inference** (`256×256` or `512×512` tiles, 25–50% overlap, blended by $w(x,y)=\sin^2(\pi x/W)\sin^2(\pi y/H)$) eliminates tile-seam grid artifacts within 4–8 GB VRAM. |

### 9.4 Human-in-the-Loop (HITL) Review & Retraining Loop

- **Label Taxonomy (`[Architect Call (to confirm)]`):** Positive change classes shared across `change_type_pred` and `true_label`: `construction`, `earthworks`, `clearing`, `coastal_maritime`, `landslide_geohazard`, `other_change`. Explicit negative/artifact classes in `true_label`: `false_positive_cloud`, `false_positive_snow_thaw`, `false_positive_tide_sea`, `false_positive_sar_speckle`, `benign_seasonal`. Binary training target: `review_status == 'confirmed_change' → 1`; `review_status IN ('false_positive', 'seasonal_artifact') → 0`.

```mermaid
flowchart LR
    DET["Detectors (Tier 1 / 2 / 3 -> raw_events.parquet)"] --> COR["DuckDB 2.0 Correlation + Incident Dedup (correlated_events.parquet)"]
    COR --> REV["SQLite incidents + review_events Queue (provisional -> final)"]
    REV --> UI["Operator Review (Phase 1 Marimo/Lonboard or Phase 2 Cockpit)"]
    UI -- "PATCH review verdict (confirmed / false_positive / seasonal_artifact + true_label)" --> DB["Updated review_events + incidents"]
    DB --> EXP["Manifest Exporter (SampleManifest w/ xxhash64 h3_r6 spatial split)"]
    EXP -- "25+ labels (CPU, minutes)" --> T2["Retrain Tier 2 Probe (Tier 1 features + AlphaEarth/OlmoEarth embeddings)"]
    EXP -- "100+ labels (Burst GPU)" --> T3["Fine-Tune Tier 3 TerraTorch / OlmoEarth CD Heads"]
    T2 --> DET
    T3 --> DET
```

---

## 10. 2-Phase Visualization & Review Cockpit Architecture

### 10.1 Phase 1: Zero-Boilerplate Exploration & Triage (`[User-Settled]`)

Deliver complete visual power in Week 1–2 with **zero frontend JavaScript build overhead**:

1. **Exploratory & Visual-QA Workbench — `opengeos/GeoLibre` (v3.15.0):** Run via browser, Tauri v2 desktop, or optional local Docker profile pointed at local/R2 COGs, Zarr v3 cubes, PMTiles, GeoParquet, and STAC. Delivers out-of-the-box before/after swipe, up to 12 synced small-multiples, `maplibre-gl-time-slider`, CesiumJS 3D globe, and DuckDB-WASM SQL inspection. Supplement with desktop **QGIS 3.40+/4.x** (native PMTiles/COG/GeoParquet + Elevation Profile Tool) for validating raw NGU/Kartverket datum alignment.
2. **Reactive Python Triage & Traffic Replay App — `Marimo` + `Lonboard v0.17.0` (~150–250 LOC Python):**
   - Uses Lonboard 0.17's default **interleaved MapLibre** + GeoArrow `TripsLayer.from_movingpandas()` (AIS/ADS-B replay), `RasterLayer` (direct COGs & raster PMTiles), GPU `DataFilterExtension`, and Linked Maps.
   - Click callbacks select any detected incident/event polygon, render side-by-side TiTiler T0/T1/SAR-change chips + correlated AIS/ADS-B/geology/fault summary cards, and write review verdicts directly into SQLite `review_events` + `incidents`.

### 10.2 Phase 2: Lean Operational Surveillance Cockpit (`[User-Settled]` + `[Architect Call (to confirm)]`)

Once Phase 1 validates the operator workflow, build a thin (~600–1,000 LOC) **Vite + React + TypeScript** web application using **MapLibre GL JS (v5/v6)** + **`@deck.gl/maplibre` (`MapLibreOverlay`, WebGL2 `interleaved: true`)** + **`@geoarrow/deck.gl-layers`** (+ optional `@developmentseed/deck.gl-geotiff` / `deck.gl-zarr` for zero-server single-scene inspection).

> **Hard Rendering Constraint:** MapLibre GL JS runs on **WebGL2**. `MapLibreOverlay({ interleaved: true })` **must** share the WebGL2 context — **never** enable Deck.gl experimental WebGPU while interleaving. Because MapLibre and Deck.gl construct 3D terrain meshes independently, **never** render ground-draped Deck.gl polygons over MapLibre 3D terrain (causes severe mountain z-fighting/clipping).

#### Ordered Map Layer Stack (Bottom → Top)

| Z-Order | Layer Group | Rendering Engine | Data Source | Key Visual & Performance Engineering Rules |
|---|---|---|---|---|
| **1 (Base)** | **3D Terrain & Hillshade** | **MapLibre Native** | **Mapterhorn** WebP Terrarium PMTiles (`encoding: "terrarium"`) — includes 1 m Norway DTM + global GLO-30 | Native 3D terrain + multidirectional `hillshade` + optional `maplibre-contour` live elevation contours. |
| **2** | **Satellite Optical, SAR RGB & CV Heatmaps** | **MapLibre Native** (via TiTiler) or **Deck.gl `ClipExtension` (2D mode)** | Reverse-proxied local **TiTiler** (`/cog/tiles/...`, `/zarr/tiles/...`) | Use named TiTiler algorithms below for human-readable SAR & change imagery; `inferno` colormap + `rescale` + nodata transparency for float CV score COGs. |
| **3** | **Geology, Seabed & Geohazard Polygons + Fault Lines** | **MapLibre Native** (auto-drapes cleanly on 3D terrain!) | **Martin** serving compiled `.pmtiles` (global fallback: `tiles.macrostrat.org/carto-slim/{z}/{x}/{y}`) | **`fill-opacity: 0.35–0.50`** above hillshade/imagery and **below** place/road labels (`beforeId`). Style directly via `'fill-color': ['get', 'color_hex']` baked during DuckDB ETL (no 200-class `match` expressions!). Crisp `line` strokes for faults/contacts. |
| **4** | **CV Change Incident & Event Polygons** | **MapLibre Native** | FastAPI GeoJSON (`correlated_events.parquet` / `incidents`, typically <1,000 polygons) | High-contrast outline colored by `review_status` (`unreviewed`=amber, `confirmed_change`=cyan, `false_positive`=muted gray); clickable feature-state highlight. |
| **5 (Top)** | **Animated 3D ADS-B & Sea-Level AIS Traffic** | **Deck.gl `MapLibreOverlay` (Interleaved WebGL2)** | FastAPI binary **Arrow IPC** (`/api/v1/tracks/arrow?mode=points\|trips`) | **Never** ship >50k track points as GeoJSON. `mode=points` → `GeoArrowScatterplotLayer` + GPU `DataFilterExtension`; `mode=trips` → server-segmented `LineStringZ` + `float32[] t_rel_s` → `TripsLayer`. Plot ADS-B at MSL-corrected `alt_msl_m = COALESCE(alt_geom_m - geoid_undulation_m, alt_baro_m, 0.0)` and AIS at `z=0`. Subtract `window_start_s` (`t_rel_s`) before GPU upload to eliminate WebGL `float32` timestamp stepping! |

#### Named Server-Side TiTiler Visual Algorithms (`[User-Settled]` + `[Architect Call (to confirm)]`)

Register two clean `titiler.core.algorithm.BaseAlgorithm` plugins on stock `titiler.core` / `titiler.xarray`:

1. **`sar_dualpol_rgb` (Human-Readable Dual-Pol SAR False-Color RGB):**
   - Input: Single-slice Sentinel-1 Gamma0 RTC (`VV`, `VH`; converts linear to `10 * log10(max(x, 1e-6))` if linear, or dequantizes `int16 / 100.0` dB from Zarr).
   - Channel mapping: **R = `VV` clipped `[-25, 0] dB`**, **G = `VH` clipped `[-30, -5] dB`**, **B = `VV - VH` clipped `[0, 15] dB`** → rescaled to `0..255`.
   - Visual semantics: calm water = dark blue/black, forest = green, **vessels / urban structures / metal = bright yellow-white**.
2. **`sar_change_rgb` (Multi-Temporal Same-Orbit SAR Change RGB):**
   - Input: Pre-materialized Tier 1B **`sar_change_pair.tif`** COG (`band1 = VV_t0_dB`, `band2 = VV_t1_dB`; optional `VH` pair selected via `pol=vv|vh` query param) — eliminates any need for a custom dual-timestamp Zarr TiTiler router!
   - Channel mapping: **R = `T0 dB`**, **G = `T1 dB`**, **B = `T1 dB`** (uniform `[-25, 0] dB` clip).
   - Visual semantics: static terrain = neutral grayscale, **new structures / arrived vessels glow bright cyan**, **demolitions / departures glow bright red**.

#### Before/After Comparison (2D vs. 3D), Dynamic Legends & Cross-Sections (`[Architect Call (to confirm)]`)
- **2D Mode (`pitch = 0`, terrain flat):** Use single-canvas Deck.gl **`ClipExtension`** swipe over `T0`/`T1` imagery (zero duplicate WebGL basemap/terrain VRAM).
- **3D Mapterhorn Terrain Mode (Default):** Use single-canvas **`T0 ↔ T1` opacity slider / flicker toggle** + native MapLibre-draped **`sar_change_rgb` (Cyan-Red)** overlay.
- **On-Demand "Split 3D Compare" Modal/Toggle:** Because Deck.gl cannot split MapLibre's native 3D terrain canvas inside `MapLibreOverlay`, provide an explicit **"Split 3D Compare"** button that mounts a second synced MapLibre GL JS instance (`syncMove` on camera center/zoom/pitch/bearing) **only while active**, and cleanly unmounts (`map.remove()`) on close to reclaim VRAM.
- **Viewport-Scoped Geology Legend:** Query `map.queryRenderedFeatures({ layers: ['geology-fill'] })` on `moveend` (debounced 250 ms), deduplicate by `(lith_en, color_hex, source_attribution)`, and display only the 5–12 formations actually visible in the viewport alongside active source attributions.
- **~50-LOC Elevation & Geology Cross-Section:** Let the operator draw a 2-point transect line; sample `N=100` interpolated points via `map.queryTerrainElevation(lngLat)` + `map.queryRenderedFeatures(project(lngLat), { layers: ['geology-fill'] })` to render a compact SVG elevation profile shaded by underlying rock/quaternary unit.

### 10.3 Core Backend API Contract (`api-scheduler`, FastAPI) (`[Architect Call (to confirm)]`)

All tile/chip URLs returned by `api-scheduler` are **plain reverse-proxied relative paths** (`/cog/...`, `/zarr/...`, `/tiles/...`) protected by Tailscale / Caddy ingress — zero client-side HMAC signing or embedded secrets.

| Endpoint | Method / Protocol | Response Format | Purpose & Exact Wire Contract |
|---|---|---|---|
| `/api/v1/aois` | `GET`, `POST`, `PATCH` | JSON | List/configure AOIs (auto-computes `metric_crs`, snapped 10 m grid origin, PROJ EGM2008 `geoid_undulation_m`, and `h3_r5` cover). |
| `/api/v1/incidents` & `/api/v1/events` | `GET` | JSON / GeoJSON | Filterable HITL review queue (`aoi_id`, `review_status`, `correlation_status`, `detector_name`, `min_confidence`, `t0`, `t1`). |
| `/api/v1/events/{event_id}/context` | `GET` | JSON | Full investigation dossier: correlated AIS/ADS-B tables, dominant geology + nearby 250 m faults, `caveat_flags_json`, Pattern 3 overpass matches (cached or on-demand), `source_license_tiers_json`, and plain proxied TiTiler preview chip paths (`/cog/preview.png?...`). Returns `HTTP 202` (`{"status":"hydrating","retry_after_s":5}`) if a requested historical Zarr shard is currently hydrating from R2. |
| `/api/v1/events/{event_id}/review` | `PATCH` | JSON | Persist operator verdict (`review_status`, `true_label`, `reviewer_notes`) to SQLite `review_events` and roll up `incidents.status`. |
| `/api/v1/tracks/arrow` | `GET` | `application/vnd.apache.arrow.stream` | Queries unified `read_tracks()` (staging + compacted, deduplicated, license-filtered). Params: `aoi_id`, `domain=ais\|adsb`, `t0`, `t1`, **`mode=points\|trips`**. `mode=points` returns flat GeoArrow `Point` + `t_rel_s` (`float32`) + `alt_msl_m` (`float32`) + static attributes for `GeoArrowScatterplotLayer` + `DataFilterExtension`; `mode=trips` returns server-assembled `LineStringZ` (`z = alt_msl_m` or `0.0`) + parallel `list<float32> t_rel_s`, gap-split at `>15 min` (AIS) / `>2 min` (ADS-B) or `>50 km` spatial jump for Deck.gl `TripsLayer`. |
| `/api/v1/live/traffic` | `WS` | Binary / JSON frames | Proxies live throttled (1–5 s) AOI positions from `collector-worker`'s in-memory ring buffer. |
| `/api/v1/alerts` & `/api/v1/alerts/{alert_id}/ack` | `GET` / `POST` | JSON | List unacknowledged `change_detection` & `system_health` alerts (`category`, `severity`); mark alert acknowledged (`acknowledged=1, acknowledged_at`). |
| `/api/v1/jobs/trigger` & `/api/v1/health` | `POST` / `GET` | JSON | Manually trigger STAC sync, compaction, Tier 1/2/3 CV runs, `re-correlate`, or HITL export; report NVMe disk %, collector heartbeats, and quota usage. |

---

## 11. Operations, Reliability, Security & Legal Compliance

### 11.1 Scheduling & Job Orchestration (`[Architect Call (to confirm)]`)

Use **`APScheduler`** embedded inside the single-worker `api-scheduler` process (backed by SQLite `ingestion_jobs` + exclusive asyncio/file locks `compute_lock` / `io_lock`; easily mirrored as `systemd` timers if preferred). Avoid Airflow, Celery/Redis, or Kubernetes.

| Job | Schedule | Concurrency / Lock | Action |
|---|---|---|---|
| **Live Traffic Collector** | Continuous (`collector-worker`) | Dedicated container | Streams AIS + polls coalesced ADS-B; applies stateful thinning + GDPR Class B drop; updates `vessel_registry`/`aircraft_registry`; flushes hourly Parquet to `/data/tracks/staging/`. |
| **Registry Mirror Refresh** | Hourly (`:10`) | `io_lock` | Atomically exports SQLite `vessel_registry` & `aircraft_registry` to `/data/metadata/*.parquet` for lock-free DuckDB joins. |
| **STAC Discovery & Cube Update** | Every 6 h (or instant Earth Search SNS webhook) | `io_lock` | Queries Planetary Computer (`sentinel-1-rtc`), Earth Search (`sentinel-2-c1-l2a`), and fallback catalogs; appends `stac_items.parquet`; writes `time=1` sharded Zarr slices + records `cube_slices` rows. |
| **Daily Tier 1/2 CV + Provisional Correlation** | Daily `03:30 UTC` (or event-triggered after cube update) | `compute_lock` | Runs `s1_rtc_cusum` per `(source_catalog, orbit_direction, relative_orbit)` + `s2_omni_cva` (+ `alphaearth_cosine` on annual boundaries) → runs DuckDB provisional correlation → writes `correlated_events.parquet`, clusters `incidents`, inserts `review_events` & `alerts`. |
| **Deferred Final Re-Correlation** | Hourly (`:40`) + post-backfill | `compute_lock` | Finds `review_events` where `correlation_status='provisional' AND t1_utc <= now() - 24h`, re-runs DuckDB correlation + Pattern 3 overpass cache, atomically replaces `correlated_events.parquet`, promotes to `correlation_status='final'`. |
| **Nightly Parquet Compaction** | Daily `02:00 UTC` | `compute_lock` | Merges `/data/tracks/staging/` into Hilbert-sorted Zstd GeoParquet 1.1 under `/data/tracks/compacted/{domain}/license=<tier>/year=YYYY/month=MM/day=DD/h3_r5_hex=<15hex>/` via atomic write-to-`.tmp` + rename; verifies row counts before unlinking staging files. |
| **Nightly Backup & R2 Sync** | Daily `02:45 UTC` | `io_lock` | Runs SQLite online `.backup`, syncs compacted tracks, detections, PMTiles, `time=1` Zarr shards (marking `cube_slices.r2_synced=1`), and backups to Cloudflare R2 via `rclone`/`obstore`; enforces disk watchdog. |
| **Quarterly Static Geology Refresh** | Quarterly / Manual CLI | `compute_lock` | Pulls updated NGU / EMODnet / Kartverket bulk archives, runs DuckDB ETL (`ST_Subdivide(256)` + `color_hex` → `geology_units.parquet` & `geology_lines.parquet`), rebuilds `.pmtiles` via `felt/tippecanoe -zg -pn --drop-densest-as-needed --extend-zooms-if-still-dropping -y lith_en -y age_en -y color_hex -y source_attribution` (note: `-pn` prevents shared-border slivers and replaces deprecated `--detect-shared-borders`, and is incompatible with `--coalesce`; use `--coalesce-densest-as-needed` without `-pn` only if tile sizes exceed limits), atomically swaps files for Martin hot-reload. |

### 11.2 Resilience, Retries, Token Lifecycle, Disk Watchdog & Alerts
- **Planetary Computer SAS Expiry (Primary Phase 1 S1 RTC):** Always parse `msft:expiry`/`se` query param on signed URLs inside `api-scheduler`; refresh proactively when `<10 min` remains. Retry HTTP `429/503/504` with exponential backoff + jitter (max 5 attempts). On sustained outage, fail over S1 RTC to catalog-isolated **NASA OPERA RTC-S1** (30 m, separate `/s1_rtc/nasa_opera/...` group), with optional Phase 2+ CDSE openEO low-latency fallback.
- **CDSE OAuth & Bandwidth Budget:** Refresh 10-min OAuth access tokens at minute 8; hard-cap concurrent CDSE S3 downloads at `<= 4`; track rolling 30-day bytes in SQLite and emit a `system_health` `warning` alert at `9 TB / 30 d` (75% of 12 TB rolling quota).
- **Collector Disconnection & Rate-Limit Protection:** Exponential backoff (`2 s → 60 s` capped) on Kystverket TCP / Digitraffic MQTT drops; if TCP drops `>5 min`, auto-backfill gap from BarentsWatch 14-day history API and emit a `system_health` `warning` alert if down `>10 min`. Enforce strict client-side token-bucket limiters **below** `adsb.fi` (`<= 0.5 req/s`) and `adsb.lol` daily budgets so 429 IP bans never occur. Maintain a bounded 256 MB local disk spill file if hourly Parquet flush transiently fails.
- **Disk Budget Watchdog & Atomic `time=1` Shard Eviction (`[Architect Call (to confirm)]`):** Check `/data` free space hourly.
  - At **75% full**: insert `alerts` (`alert_category='system_health', severity='warning'`).
  - At **85% full**: select oldest LRU slices in `cube_slices` where `local_present=1 AND r2_synced=1 AND acquisition_utc < now() - 90 days`; atomically update `local_present=0` **before** unlinking the `time=1` shard files (preserving SQLite, tracks, geology, and detections). If a user later inspects an evicted slice, `api-scheduler` hydrates the single shard from R2 via `obstore` and returns `HTTP 202 Hydrating` — never silent `nodata`.
- **Alert Delivery (`[Architect Call (to confirm)]`):** All `change_detection` and `system_health` alerts surface in the Cockpit/Marimo inbox (`GET /api/v1/alerts`). Optionally set `TERRAN_ALERT_WEBHOOK_URL` to push `warning`/`critical` alerts as a simple JSON POST (compatible with ntfy, Discord, or Slack).

### 11.3 Security & Private Single-User Authentication (`[Architect Call (to confirm)]`)
- **Primary Deployment Mode (Recommended): Private Tailscale Mesh.** Bind all Docker Compose services strictly to `127.0.0.1` (zero public ports exposed to the internet) and access the Cockpit, Marimo, GeoLibre, and API over **Tailscale** (`tailscale serve` automatic HTTPS + WireGuard device identity). Zero auth boilerplate, zero tile-scraping exposure.
- **Optional Public HTTPS Mode:** Front `caddy` behind **Cloudflare Tunnel + Cloudflare Access** (Zero Trust email/SSO OTP) OR Caddy TLS + bcrypt Basic Auth + strict CORS + rate limiting (`30 req/s` burst) on Martin/TiTiler to prevent public R2/upstream scraping.
- **Secrets Hygiene:** Store CDSE, BarentsWatch, Earthdata, `adsb.lol`, `TERRAN_ALERT_WEBHOOK_URL`, and R2 credentials in `/etc/terran/.env` (`chmod 600`, outside git). Never bake secrets into images, logs, or client URLs; use separate R2 credentials for read-only tile buckets vs. pipeline writes; pass zero R2/STAC credentials into `titiler`.

### 11.4 Backup & Disaster Recovery
- **SQLite Safe Online Backup:** Nightly `sqlite3 /data/sqlite/terran.db ".backup '/data/backups/terran-YYYYMMDD.db'"` (safe during live WAL writes — **never** raw `cp` a WAL database!), retaining 7 days locally + 30 days on R2.
- **RPO / RTO:** **RPO ≤ 24 hours** (SQLite + compacted tracks/detections on R2); **RTO < 1 hour** on a fresh VPS (`git clone` + `docker compose up` + R2 restore of SQLite/tracks/PMTiles/detections; Zarr ARD cubes restore on-demand via `cube_slices` hydration or regenerate deterministically from upstream STAC).

### 11.5 Legal, Regulatory & Attribution Compliance (`[User-Settled]`)
1. **Norway Security Act (Bathymetry):** Hard-code an ingest guardrail prohibiting ingestion or serving of `<50 m` bathymetry grids inside Norwegian territorial waters (12 nm) deeper than `30 m` unless an explicit declassification license flag (`KARTVERKET_DECLASSIFIED_CERT_ID`) is supplied by the operator. Default strictly to nationwide open **50 m Kartverket** + offshore **5 m/25 m** (`>12 nm`) + EMODnet 115 m / GEBCO 450 m.
2. **GDPR & Personal Data Minimization:** Never attempt re-identification of private individuals in AIS/ADS-B data. Honor Kystverket/BarentsWatch `<15 m`/`<45 m` filtering; under `strip_private_class_b=true` (DMA / RTL-SDR), hard-drop private Class B leisure vessels at ingest per §6.6 #4.
3. **Dynamic Attribution Registry:** Maintain a machine-readable `attributions.yaml` mapped to `source_adapter` and `source_dataset`, automatically rendered in the Phase 1/2 UI footer and exported GeoParquet metadata (covering ESA/Copernicus, DLR/Airbus, Kystverket & BarentsWatch NLOD 2.0, Kartverket CC BY 4.0, NGU NLOD, EMODnet/EC CC BY 4.0, Macrostrat + per-`source_id`, Digitraffic CC BY 4.0, AlphaEarth CC BY 4.0, SatlasPretrain ODC-BY, `adsb.lol` ODbL 1.0, and `adsb.fi` homepage link).

---

## 12. Phased Delivery Roadmap, Architect Calls Summary & Explicitly Left to Builder

### 12.1 Phased Delivery Roadmap (`Phase 0 → Phase 3`)

| Phase | Target Horizon | Core Deliverables | Verifiable Exit Criteria ("Done Looks Like") |
|---|---|---|---|
| **Phase 0: Foundation & Static Context** | Week 1 | Docker Compose stack (`api-scheduler`, `martin`, `titiler`, optional `caddy`/Tailscale); SQLite WAL schema (incl. `aois.geoid_undulation_m`, registries, `cube_slices`, `incidents`, `alerts`); `/data` layout; DuckDB 2.0 Spatial helper (`always_xy`); quarterly geology ETL for Norway (NGU Bedrock/Losmasser/MAREANO → `geology_units.parquet` + `geology_lines.parquet` w/ `ST_Subdivide(256)` + baked `color_hex` + `tippecanoe -pn` PMTiles + Kartverket 50 m bathymetry); first Nordic AOI configured. | `docker compose up` healthy <30 s; geology `.pmtiles` served by Martin and Mapterhorn 3D terrain open cleanly in `GeoLibre` with zero coastline overhangs or CRS drift; DuckDB Pattern 1 point-in-polygon + 250 m fault proximity runs in <50 ms. |
| **Phase 1: Traffic, ARD Cubes, Tier 1+2 CV & Phase 1 Triage UI** | Weeks 2–3 | `collector-worker` (Kystverket TCP + BarentsWatch fallback + coalesced `adsb.fi`/`adsb.lol` + stateful thinning + GDPR Class B drop + `vessel_registry`/`aircraft_registry` upserts + hourly flush + nightly `h3_r5_hex` Hilbert compaction); HAIS & DMA backfill CLI; STAC discovery (`pystac-client`/`rustac`) + `odc-stac` → `time=1` sharded `Zarr v3` cubes (all 12 offset-corrected S2 bands + sibling `omni_mask`/`scl` + `(catalog, orbit, rel_orbit)`-isolated S1 RTC & `ls_mask` from Planetary Computer primary); TiTiler `sar_dualpol_rgb` & `sar_change_rgb` (reading `sar_change_pair.tif`); Tier 1 (`s2_omni_cva`, stateless rolling `s1_rtc_cusum` w/ wet-snow guardrail) & Tier 2 (`alphaearth_cosine`); unified `read_tracks()` DuckDB correlation + `incidents` dedup + deferred `t1 + 24h` re-correlation; **Marimo + Lonboard v0.17** reactive triage app. | 72 h continuous collector soak (<350 MB RSS) with verified nightly compaction & staging-union visibility; end-to-end Tier 1 & Tier 2 runs produce `raw_events.parquet`, `correlated_events.parquet`, `sar_change_pair.tif`, and deduplicated `incidents` on a real Norwegian AOI; operator replays AIS/ADS-B `TripsLayer` and saves verdicts in Marimo → SQLite. |
| **Phase 2: Operational Cockpit, R2 Sync & Tier 3 Burst GPU** | Weeks 4–6 | Lean **Vite + React/TS + MapLibre v5/v6 + `@deck.gl/maplibre`** (`MapLibreOverlay` WebGL2) cockpit: Mapterhorn 3D terrain, native geology PMTiles + viewport-scoped legend + 50-LOC elevation/geology cross-section, Arrow-IPC `mode=points\|trips` with MSL-corrected `alt_msl_m` & `t_rel_s` + GPU `DataFilterExtension`, 2D `ClipExtension` swipe + 3D opacity/flicker + on-demand "Split 3D Compare" toggle, HITL review & alerts drawer; Cloudflare R2 sync + `cube_slices` shard hydration (`202 Hydrating`) + SQLite `.backup` DR test; Tier 3 burst GPU worker (Modal/RunPod) running `SatlasPretrain` ONNX (IoU set-diff) + zero-shot `OlmoEarth v1.3` / `TerraMind 1.0` (`TerraTorch`, Hann-window tiling); HITL retraining pipeline. | 60 fps time-scrubbing on 250k+ Arrow-IPC track points with zero 3D terrain z-fighting and smooth sub-second `t_rel_s` playback; burst GPU job completes end-to-end via R2 with zero tile-seam artifacts; lightweight Tier 2 probe/classifier retrains cleanly from ≥25 SQLite HITL labels using Tier 1 features (+ AlphaEarth/OlmoEarth patch embeddings); `terran re-correlate --license-profile commercial_permissive_only` verified; full VPS restore from R2 verified <1 h. |
| **Phase 3: Trigger-Gated Extensions** | Post-MVP (On Demand) | (a) **Depth 2 Rust `collector-worker`** swap (only if >10k msg/s or <2 GB edge host); (b) **Local ~\$50 RTL-SDR feeder** (`readsb` + `AIS-catcher` adapter unlocking feeder quotas); (c) **CDSE openEO** low-latency S1D RTC fallback; (d) **Global AOI adapters** (Macrostrat, USGS SGMC 2026, NOAA MarineCadastre, OPERA RTC-S1); (e) **Approach B Postgres/PostGIS/TimescaleDB** migration (only if sub-second multi-user live geofencing trigger is hit). | Each extension ships cleanly behind existing adapter/file contracts without altering downstream CV or UI layers. |

### 12.2 Summary Decision Ledger

#### A. User-Settled Decisions (Binding — Do Not Alter)
- General land, coastal & infrastructure change detection; Norway & Nordics first with global fallbacks.
- Multi-sensor optical (`Sentinel-2 L2A`) + SAR (`Sentinel-1 RTC` 10 m, **Asc/Desc strictly separated**) + DEM on common metric AOI grid (`EPSG:25833` / local UTM) with `OGC:CRS84` vector interchange.
- Dual CV contract (ARD Zarr v3 + COGs + GeoParquet manifests + standardized detector outputs) across Tier 1 (CPU physics + wet-snow guardrails), Tier 2 (AlphaEarth 10 m embeddings), and Tier 3 (`SatlasPretrain` ONNX + `OlmoEarth v1.3` / `TerraMind 1.0` via `TerraTorch`/`TorchGeo` + Hann-window tiling).
- Automated DuckDB 2.0 Spatial cross-layer correlation (`h3_r5`/`h3_r8`, `ST_Subdivide(256)`, traffic time/space buffers, `LAG`/`LEAD` overpass interpolation, privacy/jamming caveat flags).
- Approach A Ultra-Lean File-First Hybrid Lakehouse on 1 NVMe VPS (4 core Docker Compose containers + SQLite WAL + DuckDB 2.0 + GeoParquet + Zarr v3 + optional R2 & burst GPU).
- Rust Depth 1 default (prebuilt Martin + PyO3 wheels, Python backend, TS frontend), clean Depth 2 swap boundary for collector only, Depth 3 Rust WASM frontend explicitly rejected.
- 2-Phase Visualization: Phase 1 (`GeoLibre` + `Marimo`/`Lonboard v0.17`) → Phase 2 (`Vite` + React/TS + MapLibre v5/v6 + `@deck.gl/maplibre` `MapLibreOverlay` WebGL2, native MapLibre ground layers, Arrow-IPC `t_rel_s` Deck.gl tracks, baked geology colors, viewport legend, 50-LOC cross-section, HITL review loop).
- License isolation (`PERMISSIVE` / `SHARE_ALIKE_ODBL` / `NON_COMMERCIAL`), Norway Security Act bathymetry compliance, GDPR Class B hygiene, and optional local RTL-SDR hook.

#### B. Architect Calls (to confirm before build)
1. **S1 RTC Primary, Relative-Orbit/Catalog Isolation & Per-Orbit Masks:** Planetary Computer (`sentinel-1-rtc`, 10 m COGs) is Primary in Phase 1 (no openEO client in Phase 1); NASA OPERA RTC-S1 (30 m) is catalog-isolated fallback; CDSE openEO is deferred to Phase 2+. Isolate S1 Zarr groups & `detector_runs` by `(source_catalog, orbit_direction, relative_orbit)` under `/s1_rtc/{catalog}/{asc|desc}_rel{NNN}/` with per-orbit `ls_mask` (removed from `/static_terrain`).
2. **S2 12-Band Cube & Uniform Collection 1 `-1000` Offset Normalization:** Materialize all **12 Sentinel-2 L2A bands** on the 10 m grid from Day 1 (zero padding for `TerraMind 1.0`/`OlmoEarth v1.3`), split `/s2_l2a/omni_mask` and `/s2_l2a/scl` into sibling 3D arrays, and subtract `+1000` `BOA_ADD_OFFSET` (clamped at `0`, `nodata=65535`) uniformly across **both** Collection 1 and PB ≥ 04.00 scenes.
3. **Stateless CV Windows, `incidents` Dedup, `read_tracks()` Union & `t1 + 24h` Re-Correlation:** `s2_omni_cva` compares latest clear pass (`>=70%` clear) vs. 3-pass clear median; `s1_rtc_cusum` is a stateless 8–12 pass rolling window; automated traffic correlation caps spans `>14 d` to `[t1 - 14d, t1 + 24h]` (`correlation_window_capped=true`); `incidents` table merges persistent/multi-orbit detections (`<=100 m`, `h3_r8` 1-ring); `read_tracks()` unions `compacted/` + `staging/` with 5 s source-precedence dedup; deferred re-correlation promotes `provisional → final` at `t1 + 24h` and caches Pattern 3 overpass matches.
4. **Zarr v3 `time=1` Sharding & Explicit R2 Shard Hydration:** Shard temporal arrays with `time=1` (`(1, all_bands, 1024, 1024)`, inner chunks `(1, 1, 256, 256)`), track presence in SQLite `cube_slices`, keep `titiler` reading strictly local `/data` mounts (zero R2/STAC credentials in `titiler`), evict LRU >90 d synced shards at 85% NVMe, and hydrate evicted shards on-demand via `api-scheduler` (`HTTP 202 Hydrating`, never silent `nodata`).
5. **TiTiler `sar_change_pair.tif` & Plain Proxied URLs:** Tier 1B emits `sar_change_pair.tif` per run so stock `titiler.core` renders Cyan-Red RGB without a custom dual-time Zarr router; API returns plain Tailscale/Caddy reverse-proxied tile/preview paths (no HMAC signing or client secrets).
6. **Phase 2 3D Comparison Mode:** Flat 2D uses single-canvas Deck.gl `ClipExtension` swipe; 3D Mapterhorn terrain uses single-canvas `T0 ↔ T1` opacity/flicker + `sar_change_rgb` by default, plus an optional on-demand **"Split 3D Compare"** toggle mounting a second synced MapLibre instance only while open.
7. **Tier 2/3 ML, `SampleManifest` Boundary & HITL Taxonomy:** `SampleManifest` is training/offline-eval only (deterministic `xxhash64(h3_r6) % 10` spatial split); scheduled inference uses `DetectorContext`. Standardized 6-class positive + 5-class artifact/negative `true_label` enum. `SatlasPretrain` performs `t0`/`t1` IoU set-differencing inside `ChangeDetector.run()` (`ODC-BY` classified `PERMISSIVE`); Tier 3B runs zero-shot Hann-windowed embedding cosine diff until ≥100 HITL labels; Tier 2 probes combine Tier 1 features + AlphaEarth/OlmoEarth context for 2026 detections.
8. **Arrow Wire Contract, Geoid Correction & On-Ground ADS-B:** `/api/v1/tracks/arrow?mode=points|trips` supports both flat GeoArrow `Point` (`GeoArrowScatterplotLayer`) and server-segmented `LineStringZ` + `float32[] t_rel_s` (`TripsLayer`, gap-split >15 m AIS / >2 m ADS-B / >50 km jump); AOI caches PROJ EGM2008 `geoid_undulation_m` for MSL 3D altitude; Pattern 2 explicitly includes `on_ground = TRUE` aircraft.
9. **Persistent Registries, Stateful Live Thinning & Cross-Adapter Dedup:** Add SQLite `vessel_registry` & `aircraft_registry` mirrored to `/data/metadata/*.parquet`; throttle live collector to 1 ping/30 s AIS and 1 ping/15–30 s ADS-B with kinematic bypass (`>15°` turn, `>20%` speed change, `on_ground` flip); apply deterministic source precedence in 5 s buckets.
10. **License Provenance, Profile Reversibility & GDPR Drop-at-Ingest:** Persist `source_license_tiers_json` on derived artifacts; provide `terran re-correlate --license-profile ...`; hard-drop private Class B leisure vessels at ingest under `strip_private_class_b=true` (no unsalted MMSI hashing).
11. **Canonical Contract Reconciliations & Alerts:** GeoParquet 1.1 + explicit `bbox` struct; Hive partition key `h3_r5_hex` distinct from interior `uint64 h3_r5`; immutable `raw_events.parquet` (incl. `t0_utc`, `t1_utc`, `event_elev_m`) separate from `correlated_events.parquet`; canonical 2-file geology (`geology_units.parquet` + `geology_lines.parquet`); unified `alerts` table (`change_detection` + `system_health`, nullable FKs, `GET /api/v1/alerts`, `POST /ack`, optional `TERRAN_ALERT_WEBHOOK_URL`); `APScheduler` + private **Tailscale** default auth + 75% warn / 85% eviction NVMe watchdog.

#### C. Explicitly Left to Builder
- Internal Python package layout (`src/terran/...`), dependency lockfile mechanics (`uv.lock`), and pytest fixture generation / mocking strategy.
- Exact TypeScript/React state management library (Zustand/TanStack Query/plain React hooks) and CSS styling framework (Tailwind/CSS Modules) for the Phase 2 cockpit.
- Visual cosmetics of MapLibre basemap styling, icon SVGs for vessel/aircraft categories, and drawer layout details (provided all Z-order, WebGL2, `t_rel_s`, and attribution constraints in Section 10 are upheld).
- Specific Modal vs. RunPod CLI/SDK wrapper implementation for dispatching the standardized Tier 3 container image.
- Exact Docker Compose `.env.example` and developer local-dev override compose files.
