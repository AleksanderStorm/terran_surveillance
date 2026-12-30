"""Tests for TiTiler custom SAR algorithms and Docker/Martin/Caddy infrastructure."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from fastapi.testclient import TestClient
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_bounds
from rio_tiler.models import ImageData

from terran.titiler_algos import (
    TERRAN_ALGORITHMS,
    SarChangeRGB,
    SarDualPolRGB,
    create_titiler_app,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sar_dualpol_rgb_color_semantics_all_scales() -> None:
    """Verify bright metal (yellow-white) vs calm water (dark/black) across db_int16, db, and linear."""
    assert "sar_dualpol_rgb" in TERRAN_ALGORITHMS.data
    assert "sar_change_rgb" in TERRAN_ALGORITHMS.data

    # 1) db_int16 (Zarr int16 dB*100, nodata=-32768):
    # px0: bright metal (VV=0 dB, VH=-5 dB) -> R=255, G=255, B=85 (bright yellow-white)
    # px1: calm water (VV=-25 dB, VH=-30 dB) -> R=0, G=0, B=85 (dark blue)
    # px2: deep calm water (VV=-30 dB, VH=-30 dB) -> R=0, G=0, B=0 (black)
    # px3: nodata (-32768) -> masked
    dual_int16 = np.ma.array(
        [
            [[0, -2500, -3000, -32768]],
            [[-500, -3000, -3000, -32768]],
        ],
        dtype=np.int16,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_int16 = SarDualPolRGB(input_scale="db_int16")(ImageData(dual_int16))
    assert not caught
    assert out_int16.array.dtype == np.uint8
    assert out_int16.array.shape == (3, 1, 4)
    assert (int(out_int16.array[0, 0, 0]), int(out_int16.array[1, 0, 0])) == (255, 255)
    assert int(out_int16.array[2, 0, 0]) == 85
    assert (int(out_int16.array[0, 0, 1]), int(out_int16.array[1, 0, 1])) == (0, 0)
    assert out_int16.array[:, 0, 2].tolist() == [0, 0, 0]
    assert bool(np.all(np.ma.getmaskarray(out_int16.array)[:, 0, 3])) is True
    assert bool(np.any(np.ma.getmaskarray(out_int16.array)[:, 0, :3])) is False

    # 2) db (float32 dB directly)
    dual_db = np.ma.array(
        [
            [[0.0, -25.0, -30.0, np.nan]],
            [[-5.0, -30.0, -30.0, -10.0]],
        ],
        dtype=np.float32,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_db = SarDualPolRGB(input_scale="db")(ImageData(dual_db))
    assert not caught
    assert out_db.array.dtype == np.uint8
    assert (int(out_db.array[0, 0, 0]), int(out_db.array[1, 0, 0])) == (255, 255)
    assert (int(out_db.array[0, 0, 1]), int(out_db.array[1, 0, 1])) == (0, 0)
    assert out_db.array[:, 0, 2].tolist() == [0, 0, 0]
    assert bool(np.all(np.ma.getmaskarray(out_db.array)[:, 0, 3])) is True

    # 3) linear Gamma0 (10 * log10(max(x, 1e-6))):
    # px0: VV=1.0 (0 dB), VH=10^-0.5 (-5 dB) -> bright yellow-white (255, 255, 85)
    # px1: VV=10^-2.5 (-25 dB), VH=10^-3.0 (-30 dB) -> dark (0, 0, 85)
    # px2: VV=0.0, VH=0.0 -> clamped to 1e-6 (-60 dB) -> black (0, 0, 0), no log10 warnings
    dual_linear = np.ma.array(
        [
            [[1.0, 10.0**-2.5, 0.0]],
            [[10.0**-0.5, 10.0**-3.0, 0.0]],
        ],
        dtype=np.float32,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_lin = SarDualPolRGB(input_scale="linear")(ImageData(dual_linear))
    assert not caught
    assert out_lin.array.dtype == np.uint8
    assert (int(out_lin.array[0, 0, 0]), int(out_lin.array[1, 0, 0])) == (255, 255)
    assert (int(out_lin.array[0, 0, 1]), int(out_lin.array[1, 0, 1])) == (0, 0)
    assert out_lin.array[:, 0, 2].tolist() == [0, 0, 0]

    # Single-band input must fail explicitly
    with pytest.raises(ValueError, match="at least 2 bands"):
        SarDualPolRGB(input_scale="db")(ImageData(np.ma.zeros((1, 2, 2), dtype=np.float32)))


def test_sar_change_rgb_vv_and_vh_color_semantics() -> None:
    """Verify arrival=Cyan [0,255,255], departure=Red [255,0,0], static=neutral gray for VV and VH."""
    # 2-band VV pair:
    # px0 arrived (-25->0 dB = Cyan 0,255,255); px1 departed (0->-25 dB = Red 255,0,0); px2 static = gray
    vv_pair = np.ma.array(
        [
            [[-25.0, 0.0, -12.5]],
            [[0.0, -25.0, -12.5]],
        ],
        dtype=np.float32,
    )
    chg_vv = SarChangeRGB(pol="vv")(ImageData(vv_pair))
    assert chg_vv.array.dtype == np.uint8
    assert chg_vv.array.shape == (3, 1, 3)
    assert chg_vv.array[:, 0, 0].tolist() == [0, 255, 255]
    assert chg_vv.array[:, 0, 1].tolist() == [255, 0, 0]
    assert chg_vv.array[0, 0, 2] == chg_vv.array[1, 0, 2] == chg_vv.array[2, 0, 2]

    # 4-band sar_change_pair.tif layout [VV_t0, VV_t1, VH_t0, VH_t1] with distinct VH changes
    quad = np.ma.array(
        [
            [[-12.5, -12.5, -12.5, np.nan]],  # VV_t0 (static)
            [[-12.5, -12.5, -12.5, -12.5]],  # VV_t1 (static)
            [[-25.0, 0.0, -10.0, -10.0]],  # VH_t0 (px0 arrival, px1 departure, px2 static)
            [[0.0, -25.0, -10.0, -10.0]],  # VH_t1
        ],
        dtype=np.float32,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chg_vh = SarChangeRGB(pol="vh")(ImageData(quad))
    assert not caught
    assert chg_vh.array[:, 0, 0].tolist() == [0, 255, 255]
    assert chg_vh.array[:, 0, 1].tolist() == [255, 0, 0]
    assert chg_vh.array[0, 0, 2] == chg_vh.array[1, 0, 2] == chg_vh.array[2, 0, 2]
    # VV NaN on px3 must NOT mask VH when pol="vh"
    assert bool(np.any(np.ma.getmaskarray(chg_vh.array)[:, 0, 3])) is False

    # pol="vh" on a 2-band raster must fail clearly
    with pytest.raises(ValueError, match="at least 4 bands"):
        SarChangeRGB(pol="vh")(ImageData(vv_pair))


@pytest.mark.filterwarnings("ignore:Use `@` matmul:PendingDeprecationWarning:rio_tiler")
def test_create_titiler_app_routes_and_cog_preview_smoke(tmp_path: Path) -> None:
    """Smoke-test FastAPI app routes, algorithm discovery, and live /cog/preview.png rendering."""
    app = create_titiler_app()
    client = TestClient(app)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    algos_resp = client.get("/algorithms")
    assert algos_resp.status_code == 200
    algo_ids = {entry["id"] for entry in algos_resp.json()["algorithms"]}
    assert {"sar_dualpol_rgb", "sar_change_rgb"}.issubset(algo_ids)

    for algo_id in ("sar_dualpol_rgb", "sar_change_rgb"):
        meta_resp = client.get(f"/algorithms/{algo_id}")
        assert meta_resp.status_code == 200

    openapi_paths = set(client.get("/openapi.json").json()["paths"].keys())
    assert "/cog/preview.{format}" in openapi_paths
    assert "/cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}" in openapi_paths
    assert "/zarr/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}" in openapi_paths
    assert "/zarr/info" in openapi_paths

    # Write a real 4-band sar_change_pair.tif and render via /cog/preview.png
    pair_tif = tmp_path / "sar_change_pair.tif"
    transform = from_bounds(17.2, 68.35, 17.65, 68.55, 8, 8)
    data = np.zeros((4, 8, 8), dtype=np.float32)
    data[0] = -25.0
    data[1] = 0.0
    data[2] = 0.0
    data[3] = -25.0
    with rasterio.open(
        pair_tif,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=4,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)

    def _read_png_rgb(png_bytes: bytes) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.io.MemoryFile(png_bytes) as mem, mem.open() as src:
                return src.read()

    resp_vv = client.get(
        "/cog/preview.png",
        params={"url": str(pair_tif), "algorithm": "sar_change_rgb"},
    )
    assert resp_vv.status_code == 200
    assert resp_vv.headers["content-type"] == "image/png"
    assert resp_vv.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert _read_png_rgb(resp_vv.content)[:3, 0, 0].tolist() == [0, 255, 255]

    resp_vh = client.get(
        "/cog/preview.png",
        params={
            "url": str(pair_tif),
            "algorithm": "sar_change_rgb",
            "algorithm_params": json.dumps({"pol": "vh"}),
        },
    )
    assert resp_vh.status_code == 200
    assert resp_vh.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert _read_png_rgb(resp_vh.content)[:3, 0, 0].tolist() == [255, 0, 0]

    resp_bad = client.get(
        "/cog/preview.png",
        params={
            "url": str(pair_tif),
            "algorithm": "sar_change_rgb",
            "algorithm_params": json.dumps({"db_min": 0.0, "db_max": -25.0}),
        },
    )
    assert resp_bad.status_code == 400

    # Write a 2-band int16 dual-pol GeoTIFF and render via /cog/preview.png
    dual_tif = tmp_path / "s1_dualpol.tif"
    dual_arr = np.stack(
        [np.full((8, 8), 0, dtype=np.int16), np.full((8, 8), -500, dtype=np.int16)],
        axis=0,
    )
    with rasterio.open(
        dual_tif,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=2,
        dtype="int16",
        crs="EPSG:4326",
        transform=transform,
        nodata=-32768,
    ) as dst:
        dst.write(dual_arr)

    resp_dual = client.get(
        "/cog/preview.png",
        params={
            "url": str(dual_tif),
            "algorithm": "sar_dualpol_rgb",
            "algorithm_params": json.dumps({"input_scale": "db_int16"}),
        },
    )
    assert resp_dual.status_code == 200
    assert resp_dual.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert _read_png_rgb(resp_dual.content)[:3, 0, 0].tolist() == [255, 255, 85]


def test_docker_compose_martin_caddy_and_dockerfiles_invariants() -> None:
    """Verify Compose topology, RO mounts, GDAL VSI env, secret isolation, localhost bindings, and anti-goals."""
    compose_path = REPO_ROOT / "docker-compose.yml"
    martin_path = REPO_ROOT / "config" / "martin.yaml"
    caddy_path = REPO_ROOT / "config" / "Caddyfile"
    dockerfiles = [
        REPO_ROOT / "docker" / "Dockerfile.api",
        REPO_ROOT / "docker" / "Dockerfile.collector",
        REPO_ROOT / "docker" / "Dockerfile.titiler",
    ]

    for path in [compose_path, martin_path, caddy_path, *dockerfiles]:
        assert path.is_file(), f"Missing required infrastructure file: {path}"

    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    svcs = compose["services"]

    # 4 core services + optional caddy under profiles: ["public-https"]
    core_services = {"collector-worker", "api-scheduler", "martin", "titiler"}
    assert core_services.issubset(svcs)
    for core_name in core_services:
        assert "profiles" not in svcs[core_name], f"Core service {core_name} must not require a profile"
    assert "caddy" in svcs
    assert svcs["caddy"].get("profiles") == ["public-https"]

    # Shared bridge network
    assert "terran-net" in compose.get("networks", {})
    for svc_name, svc in svcs.items():
        assert "terran-net" in svc.get("networks", []), f"{svc_name} must join terran-net"

    # TiTiler strictly read-only mounts (/data/rasters, /data/cubes, /data/detections)
    titiler_vols = svcs["titiler"].get("volumes", [])
    assert len(titiler_vols) == 3
    assert all(str(v).endswith(":ro") for v in titiler_vols)
    joined_vols = " ".join(str(v) for v in titiler_vols)
    for target in ("/data/rasters:ro", "/data/cubes:ro", "/data/detections:ro"):
        assert target in joined_vols

    # TiTiler GDAL VSI tuning env vars present & zero upstream/cloud secrets
    assert "env_file" not in svcs["titiler"], "titiler must never mount .env with upstream secrets"
    tit_env = svcs["titiler"].get("environment", {})
    tit_env_str = str(tit_env)
    for required_var in (
        "GDAL_DISABLE_READDIR_ON_OPEN",
        "VSI_CACHE",
        "VSI_CACHE_SIZE",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES",
        "GDAL_CACHEMAX",
    ):
        assert required_var in tit_env_str, f"Missing {required_var} in titiler environment"
    for forbidden_secret in ("R2_", "CDSE_", "STAC", "SAS", "EARTHDATA", "BARENTSWATCH", "ADSB"):
        assert forbidden_secret not in tit_env_str.upper(), f"Secret token {forbidden_secret} leaked into titiler"

    # All published ports across ALL services strictly bound to 127.0.0.1:
    for svc_name, svc in svcs.items():
        ports = svc.get("ports", [])
        for port_spec in ports:
            assert str(port_spec).startswith("127.0.0.1:"), (
                f"Service {svc_name} port {port_spec!r} must bind strictly to 127.0.0.1:"
            )
    for exposed_svc in ("api-scheduler", "martin", "titiler", "caddy"):
        assert svcs[exposed_svc].get("ports"), f"Expected localhost port mapping on {exposed_svc}"

    # Martin config verification
    martin_cfg = yaml.safe_load(martin_path.read_text(encoding="utf-8"))
    assert ":3000" in str(martin_cfg.get("listen_addresses", ""))
    pmtiles_cfg = martin_cfg.get("pmtiles", {})
    assert "/data/tiles" in pmtiles_cfg.get("paths", [])
    assert pmtiles_cfg.get("allow_http") is False

    # Caddyfile routing verification
    caddy_text = caddy_path.read_text(encoding="utf-8")
    assert "api-scheduler:8000" in caddy_text
    assert "martin:3000" in caddy_text
    assert "titiler:8080" in caddy_text
    for route_prefix in ("/api/*", "/tiles/*", "/cog/*", "/zarr/*"):
        assert route_prefix in caddy_text
    assert "/data/web" in caddy_text

    # Anti-goal audit across all Task 7 infrastructure & source files
    forbidden_tokens = [
        "aisstream" + ".io",
        "stack" + "stac",
        "pg_" + "tileserv",
        "ti" + "mvt",
        "stac.dataspace." + "copernicus.eu/v1",
        "eodata." + "cloudferro.com",
    ]
    forbidden_re = re.compile("|".join(re.escape(tok) for tok in forbidden_tokens), re.IGNORECASE)
    bare_titiler_pip_re = re.compile(r"pip\s+install[^\n]*\btitiler(?:\s|$|['\"])")
    for path in [
        compose_path,
        martin_path,
        caddy_path,
        *dockerfiles,
        REPO_ROOT / "src" / "terran" / "titiler_algos" / "__init__.py",
        REPO_ROOT / "src" / "terran" / "titiler_algos" / "sar.py",
    ]:
        text = path.read_text(encoding="utf-8")
        assert not forbidden_re.search(text), f"Forbidden anti-goal reference found in {path}"
        assert not bare_titiler_pip_re.search(text), f"Forbidden bare titiler install found in {path}"

    # Dockerfile.titiler must install modular titiler.core & titiler.xarray
    df_titiler = (REPO_ROOT / "docker" / "Dockerfile.titiler").read_text(encoding="utf-8")
    assert "titiler.core" in df_titiler and "titiler.xarray" in df_titiler
