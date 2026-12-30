# terran_surveillance

[![CI](https://github.com/AleksanderStorm/terran_surveillance/actions/workflows/ci.yml/badge.svg)](https://github.com/AleksanderStorm/terran_surveillance/actions/workflows/ci.yml)

A solo-maintainable, **free-to-run** system that ingests open satellite imagery (Sentinel-1 SAR, Sentinel-2 optical), detects changes over time, and correlates them with open **AIS ship traffic**, **ADS-B air traffic** and **geology** layers. Data is stored in open formats so computer-vision and ML tooling can consume it directly. Norway/the Nordics are supported first, with global fallbacks.

> **Status:** Phase 0/1 (foundation + MVP) is implemented. Phase 2+ items are listed under [Roadmap](#roadmap) and are **not built yet**.

## Architecture (Approach A: "Ultra-Lean File-First Hybrid Lakehouse")

| Layer | Technology |
|---|---|
| Metadata / state | SQLite (WAL) |
| Analytics | DuckDB 2.x + `spatial` + `h3` |
| Vector data | GeoParquet 1.1 |
| Raster cubes | Zarr v3 |
| Vector tiles | [Martin](https://github.com/maplibre/martin) |
| Raster tiles | [TiTiler](https://developmentseed.org/titiler/) (SAR algorithms in `src/terran/titiler_algos`) |
| API / scheduler | FastAPI + Arrow IPC |
| UI (Phase 1) | Marimo triage app, Lonboard / GeoLibre |
| Rust | "Depth 1": prebuilt Rust tools only (Martin, PyO3 wheels); no custom Rust code |

Docker Compose runs 4 services, all bound to `127.0.0.1`: `collector-worker` (:8090), `api-scheduler` (:8000), `martin` (:3000), `titiler` (:8080). Optional `caddy` runs under the `public-https` profile.

Design details: [architecture spec](docs/superpowers/specs/2026-12-29-terran-surveillance-architecture-design.md) · [Phase 0/1 plan](docs/superpowers/plans/2026-12-29-phase-0-1-foundation-and-mvp.md)

## Quickstart

Requirements: Python ≥ 3.12, [`uv`](https://docs.astral.sh/uv/), optionally Docker.

```bash
git clone https://github.com/AleksanderStorm/terran_surveillance.git
cd terran_surveillance
cp .env.example .env              # review values

uv venv && uv pip install -e ".[dev,titiler,ui]"
uv run pytest -v -W error         # run the tests

export TERRAN_DATA_DIR=./data
uv run terran init
uv run terran aoi add narvik-fjord --bbox 17.20,68.35,17.65,68.55 --region nordic
uv run terran serve               # API on :8000
uv run marimo run src/terran/ui/triage_app.py   # triage UI
```

Full stack with Docker:

```bash
docker compose up -d --build
docker compose --profile public-https up -d   # optional Caddy HTTPS front
```

For remote access, prefer a private network (e.g. Tailscale) over exposing ports.

## CLI

`uv run terran --help` lists: `init`, `aoi`, `geology`, `stac`, `cube`, `backfill`, `tracks`, `cv`, `re-correlate`, `manifest`, `probe`, `backup`, `serve`.

## API (`/api/v1`)

`aois`, `incidents`, `events`, `events/{id}/context`, `events/{id}/review`, `tracks/arrow?mode=points|trips`, `live/traffic` (WebSocket), `alerts`, `alerts/{id}/ack`, `jobs/trigger`, `health`.

## Configuration

Set via environment / `.env` (see [`.env.example`](.env.example)). Key variables:

- `TERRAN_DATA_DIR` – data root (`/data` in Docker, `./data` locally)
- `TERRAN_LICENSE_PROFILE` – `personal_research` | `odbl_compatible` | `commercial_permissive_only`
- `TERRAN_STRIP_PRIVATE_CLASS_B` – drop private-vessel (GDPR Class B) data at ingest
- `TERRAN_DUCKDB_MEMORY_LIMIT` / `TERRAN_DUCKDB_THREADS`
- Optional credentials: R2, CDSE, BarentsWatch, adsb.lol, Earthdata, GFW, OpenSky

## Cost & licensing

Phase 0/1 is free to run: all sources are keyless or free-account. Optional paid items (Cloudflare R2, burst GPU on Modal/RunPod, a VPS, RTL-SDR hardware) are off by default.

The default `personal_research` profile is for **non-commercial use**. `commercial_permissive_only` disables sources with restrictive terms (adsb.fi, OpenSky, GFW, adsb.lol, ODbL layers). Attributions live in [`config/attributions.yaml`](config/attributions.yaml). Verify each provider's current terms before relying on them.

Intentionally not used: aisstream.io (shutting down 31 Dec 2026), stackstac, pg_tileserv, timvt, the legacy CDSE STAC URL, requester-pays Earth Search collections.

## Compliance notes

- Norwegian Security Act: guard against publishing bathymetry finer than 50 m.
- GDPR: private-vessel data (Class B) can be dropped at ingest.
- CRS: storage in OGC:CRS84; metric work in EPSG:25833 / UTM.
- Sentinel-1 is isolated per (catalog, orbit direction, relative orbit); Sentinel-2 uses 12 bands with a uniform −1000 BOA offset.

## Repository layout

```
src/terran/   config, geo_utils, db, geology, traffic, eo, cv, correlation, api, titiler_algos, ui, cli.py
config/       attributions.yaml, Caddyfile, martin.yaml
docker/       Dockerfile.api / .collector / .titiler
docs/         architecture spec and plans
tests/        pytest suite
.github/workflows/ci.yml
```

## Development & CI

```bash
uv run ruff check src/ tests/
uv run pytest -v -W error
docker compose config -q
```

CI (GitHub Actions) runs Ruff lint, pytest + CLI smoke test on Python 3.12, and a Docker Compose / anti-goal audit.

## Roadmap

Not yet implemented:

- **Phase 2:** Vite/React/MapLibre/Deck.gl cockpit, Cloudflare R2 sync, Tier 3 burst-GPU models (SatlasPretrain / OlmoEarth / TerraMind), RTL-SDR feeder adapter.
- **Phase 3 (conditional):** Rust collector (Depth 2) if profiling justifies it.