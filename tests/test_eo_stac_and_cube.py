"""Unit tests for Task 6: EO STAC discovery, SAS/requester-pays guards, and Zarr v3 ARD cube builder."""

from __future__ import annotations

import json
import sys
import types
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow.parquet as pq
import pytest
import rustac
import xarray as xr
import zarr

from terran.db.repositories import AoiRecord, TerranRepository
from terran.db.sqlite import init_sqlite_db
from terran.eo.cube import (
    STATIC_TERRAIN_VARS,
    ArdCubeBuilder,
    compute_omni_mask,
    dequantize_s1_int16_db,
    load_stac_item_to_aoi_grid,
    normalize_s2_boa_offset,
    quantize_s1_db_int16,
    s1_group_path,
)
from terran.eo.stac import (
    CDSE_STAC_URL,
    EARTH_SEARCH_STAC_URL,
    FORBIDDEN_EARTH_SEARCH_COLLECTIONS,
    NASA_OPERA_ASF_STAC_URL,
    PC_STAC_URL,
    S2_ALL_12_BANDS,
    discover_stac_items,
    sas_seconds_remaining,
    sign_pc_item_if_needed,
    upsert_stac_geoparquet,
)


def _make_repo_and_aoi(tmp_settings, narvik_bbox) -> tuple[TerranRepository, AoiRecord]:
    init_sqlite_db(tmp_settings.sqlite_path)
    repo = TerranRepository(tmp_settings.sqlite_path)
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", narvik_bbox, "nordic")
    return repo, aoi


def _sample_s1c_item(
    item_id: str = "S1C_IW_GRDH_1SDV_20261110T050000_RTC",
    *,
    orbit_state: str = "ascending",
    relative_orbit: int = 139,
    platform: str = "sentinel-1c",
    dt: str = "2026-11-10T05:00:00Z",
) -> dict:
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": item_id,
        "collection": "sentinel-1-rtc",
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [17.20, 68.35],
                    [17.65, 68.35],
                    [17.65, 68.55],
                    [17.20, 68.55],
                    [17.20, 68.35],
                ]
            ],
        },
        "bbox": [17.20, 68.35, 17.65, 68.55],
        "properties": {
            "datetime": dt,
            "platform": platform,
            "sat:orbit_state": orbit_state,
            "sat:relative_orbit": relative_orbit,
        },
        "assets": {
            "vv": {"href": "https://ex.blob/vv.tif", "type": "image/tiff; application=geotiff"},
            "vh": {"href": "https://ex.blob/vh.tif", "type": "image/tiff; application=geotiff"},
        },
        "links": [],
    }


def _sample_s2_c1_item(item_id: str = "S2B_33WWR_20261111_0_L2A", cloud_cover: float = 12.5) -> dict:
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": item_id,
        "collection": "sentinel-2-c1-l2a",
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [17.20, 68.35],
                    [17.65, 68.35],
                    [17.65, 68.55],
                    [17.20, 68.55],
                    [17.20, 68.35],
                ]
            ],
        },
        "bbox": [17.20, 68.35, 17.65, 68.55],
        "properties": {
            "datetime": "2026-11-11T10:20:00Z",
            "platform": "sentinel-2b",
            "eo:cloud_cover": cloud_cover,
        },
        "assets": {
            "red": {"href": "https://earth-search.example/B04.tif", "type": "image/tiff; application=geotiff"},
            "scl": {"href": "https://earth-search.example/SCL.tif", "type": "image/tiff; application=geotiff"},
        },
        "links": [],
    }


# ---------------------------------------------------------------------------
# Review Focus #2: S2 BOA_ADD_OFFSET & OmniCloudMask deterministic fallback
# ---------------------------------------------------------------------------


def test_s2_boa_offset_nodata_and_low_water_no_uint16_underflow():
    """Review Focus #2: raw 0 -> 65535 nodata; DN 1..999 clamps to 0 without uint16 wraparound."""
    raw = np.array([0, 1, 500, 999, 1000, 2500, 11500], dtype=np.uint16)
    norm = normalize_s2_boa_offset(raw, is_collection1=True, processing_baseline=5.11)
    assert norm.dtype == np.uint16
    assert norm.tolist() == [65535, 0, 0, 0, 0, 1500, 10000]

    # Legacy PB < 4.00 (non-C1): no offset subtracted, raw 0 still -> 65535
    legacy = normalize_s2_boa_offset(
        np.array([0, 500, 2500, 12000], dtype=np.uint16),
        is_collection1=False,
        processing_baseline=3.01,
    )
    assert legacy.dtype == np.uint16
    assert legacy.tolist() == [65535, 500, 2500, 10000]

    # Non-C1 PB >= 4.00: -1000 offset applies
    pb4 = normalize_s2_boa_offset(
        np.array([0, 999, 2500], dtype=np.uint16),
        is_collection1=False,
        processing_baseline=4.0,
    )
    assert pb4.tolist() == [65535, 0, 1500]

    # Explicit STAC raster:bands offset overrides defaults cleanly
    stac_neg = normalize_s2_boa_offset(
        np.array([0, 500, 2500], dtype=np.uint16),
        is_collection1=False,
        processing_baseline=3.01,
        stac_offset=-0.1,
    )
    assert stac_neg.tolist() == [65535, 0, 1500]

    stac_zero = normalize_s2_boa_offset(
        np.array([0, 500, 2500], dtype=np.uint16),
        is_collection1=True,
        processing_baseline=5.11,
        stac_offset=0.0,
    )
    assert stac_zero.tolist() == [65535, 500, 2500]


def test_compute_omni_mask_scl_fallback_and_optional_omnicloudmask(monkeypatch):
    """Deterministic SCL fallback when omnicloudmask absent; uses R=B04, G=B03, NIR=B08 when present."""
    bands = np.full((12, 4, 4), 1000, dtype=np.uint16)
    scl = np.array([[4, 9, 10, 3]] * 4, dtype=np.uint8)
    mask = compute_omni_mask(bands, scl=scl)
    assert mask.dtype == np.uint8
    assert mask.shape == (4, 4)
    assert mask[0].tolist() == [0, 1, 2, 3]

    # Exhaustive ESA SCL mapping: 0->255, 8/9->1, 10->2, 3->3, clear classes->0
    full_scl = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]], dtype=np.uint8)
    full_mask = compute_omni_mask(np.full((12, 1, 12), 1500, dtype=np.uint16), scl=full_scl)
    assert full_mask[0].tolist() == [255, 0, 0, 3, 0, 0, 0, 0, 1, 1, 2, 0]

    # Fallback when scl is None marks all-65535 nodata pixels as 255 and valid pixels as 0
    bands_nd = np.full((12, 2, 2), 1500, dtype=np.uint16)
    bands_nd[:, 0, 0] = 65535
    mask_no_scl = compute_omni_mask(bands_nd, scl=None)
    assert mask_no_scl.dtype == np.uint8
    assert mask_no_scl.tolist() == [[255, 0], [0, 0]]

    # When omnicloudmask IS installed, verify R=B04 (idx 3), G=B03 (idx 2), NIR=B08 (idx 7) passed
    captured: dict[str, np.ndarray] = {}

    def _fake_predict(arr: np.ndarray) -> np.ndarray:
        captured["arr"] = arr.copy()
        return np.array([[[0, 1], [2, 3]]], dtype=np.uint8)

    fake_mod = types.ModuleType("omnicloudmask")
    fake_mod.predict_from_array = _fake_predict  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "omnicloudmask", fake_mod)

    b_test = np.zeros((12, 2, 2), dtype=np.uint16)
    b_test[2] = 300  # B03 Green
    b_test[3] = 400  # B04 Red
    b_test[7] = 800  # B08 NIR
    out = compute_omni_mask(b_test, scl=np.full((2, 2), 4, dtype=np.uint8))
    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 1], [2, 3]]
    assert captured["arr"].shape == (3, 2, 2)
    assert captured["arr"][0, 0, 0] == 400  # R = B04
    assert captured["arr"][1, 0, 0] == 300  # G = B03
    assert captured["arr"][2, 0, 0] == 800  # NIR = B08


# ---------------------------------------------------------------------------
# STAC discovery, requester-pays guard, SAS expiry/signing, STAC-GeoParquet
# ---------------------------------------------------------------------------


def test_stac_constants_requester_pays_guard_and_retry_backoff(tmp_settings, narvik_bbox, monkeypatch):
    _, aoi = _make_repo_and_aoi(tmp_settings, narvik_bbox)

    assert PC_STAC_URL == "https://planetarycomputer.microsoft.com/api/stac/v1"
    assert EARTH_SEARCH_STAC_URL == "https://earth-search.aws.element84.com/v1"
    assert NASA_OPERA_ASF_STAC_URL == "https://cmr.earthdata.nasa.gov/stac/ASF"
    assert CDSE_STAC_URL == "https://stac.opensearch.dataspace.copernicus.eu/v1"
    assert FORBIDDEN_EARTH_SEARCH_COLLECTIONS == frozenset(
        {"landsat-c2-l2", "sentinel-1-grd", "sentinel-2-l1c"}
    )
    assert len(S2_ALL_12_BANDS) == 12
    assert S2_ALL_12_BANDS == ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")

    # All three Earth Search requester-pays collections must be hard-blocked before any HTTP call
    never_called = MagicMock()
    for col in ("landsat-c2-l2", "sentinel-1-grd", "sentinel-2-l1c"):
        with pytest.raises(ValueError, match="requester-pays"):
            discover_stac_items(
                aoi,
                "2026-11-01T00:00:00Z",
                "2026-12-01T00:00:00Z",
                collections=(col,),
                catalog="earth_search",
                client_factory=never_called,
            )
    never_called.assert_not_called()

    # Transient HTTP 429 / 503 / 504 retries up to 5 attempts with backoff + jitter
    sleep_calls: list[float] = []
    monkeypatch.setattr("terran.eo.stac.time.sleep", lambda s: sleep_calls.append(s))

    class _FakeHttpError(RuntimeError):
        def __init__(self, status_code: int) -> None:
            super().__init__(f"HTTP {status_code}")
            self.status_code = status_code

    attempts = {"n": 0}
    recorded_search_kwargs: list[dict] = []

    class _FakeSearch:
        def items(self):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise _FakeHttpError(429)
            if attempts["n"] == 2:
                raise _FakeHttpError(503)
            if attempts["n"] == 3:
                raise _FakeHttpError(504)
            return [_sample_s1c_item(platform="sentinel-1c"), _sample_s1c_item("s1d-1", platform="sentinel-1d")]

    class _FakeClient:
        def search(self, **kwargs):
            recorded_search_kwargs.append(kwargs)
            return _FakeSearch()

    items = discover_stac_items(
        aoi,
        "2026-11-01T00:00:00Z",
        "2026-12-01T00:00:00Z",
        collections=("sentinel-1-rtc",),
        catalog="planetary_computer",
        client_factory=lambda url: _FakeClient(),
    )
    assert len(items) == 2
    assert {it["properties"]["platform"] for it in items} == {"sentinel-1c", "sentinel-1d"}
    assert attempts["n"] == 4
    assert len(sleep_calls) == 3
    # Never filter SAR on eo:cloud_cover or hardcoded S1A/S1B
    assert "query" not in recorded_search_kwargs[0] or "platform" not in recorded_search_kwargs[0].get("query", {})
    assert "eo:cloud_cover" not in recorded_search_kwargs[0].get("query", {})

    # Exhausting 5 attempts re-raises the transient error
    class _Always503Client:
        def search(self, **kwargs):
            raise _FakeHttpError(503)

    sleep_calls.clear()
    with pytest.raises(_FakeHttpError):
        discover_stac_items(
            aoi,
            "2026-11-01T00:00:00Z",
            "2026-12-01T00:00:00Z",
            collections=("sentinel-2-c1-l2a",),
            catalog="earth_search",
            client_factory=lambda url: _Always503Client(),
        )
    assert len(sleep_calls) == 4  # 5 total attempts -> 4 sleeps

    # Non-retryable HTTP 400 fails immediately on attempt 1 without sleeping
    class _Client400:
        def search(self, **kwargs):
            raise _FakeHttpError(400)

    sleep_calls.clear()
    with pytest.raises(_FakeHttpError):
        discover_stac_items(
            aoi,
            "2026-11-01T00:00:00Z",
            "2026-12-01T00:00:00Z",
            collections=("sentinel-2-c1-l2a",),
            catalog="earth_search",
            client_factory=lambda url: _Client400(),
        )
    assert sleep_calls == []

    # Optical Earth Search passes eo:cloud_cover filter; CDSE & OPERA route to canonical URLs
    seen_urls: list[str] = []
    seen_kwargs: list[dict] = []

    class _CaptureClient:
        def search(self, **kwargs):
            seen_kwargs.append(kwargs)
            s = MagicMock()
            s.items.return_value = [_sample_s2_c1_item()]
            return s

    def _capture_factory(url: str):
        seen_urls.append(url)
        return _CaptureClient()

    s2_res = discover_stac_items(
        aoi,
        "2026-11-01T00:00:00Z",
        "2026-12-01T00:00:00Z",
        collections=("sentinel-2-c1-l2a",),
        catalog="earth_search",
        max_cloud_cover=40.0,
        client_factory=_capture_factory,
    )
    assert len(s2_res) == 1
    assert seen_kwargs[0]["query"] == {"eo:cloud_cover": {"lte": 40.0}}

    discover_stac_items(
        aoi, "2026-11-01T00:00:00Z", "2026-12-01T00:00:00Z",
        collections=("sentinel-2-l2a",), catalog="cdse", client_factory=_capture_factory,
    )
    discover_stac_items(
        aoi, "2026-11-01T00:00:00Z", "2026-12-01T00:00:00Z",
        collections=("OPERA_L2_RTC-S1_V1",), catalog="nasa_opera", client_factory=_capture_factory,
    )
    assert seen_urls == [EARTH_SEARCH_STAC_URL, CDSE_STAC_URL, NASA_OPERA_ASF_STAC_URL]


def test_stac_sas_expiry_proactive_signing_and_stac_geoparquet(tmp_settings, narvik_bbox):
    _, aoi = _make_repo_and_aoi(tmp_settings, narvik_bbox)

    now = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    assert sas_seconds_remaining("https://ex.blob/a.tif?se=2026-12-10T12:05:00Z", now_utc=now) == 300.0
    assert sas_seconds_remaining("https://ex.blob/a.tif?se=2026-12-10T11:55:00Z", now_utc=now) == -300.0
    assert sas_seconds_remaining("https://ex.blob/a.tif?sp=r&sv=2024-01-01", now_utc=now) is None

    # Proactive PC signing: >= 600s skips signer; < 600s or unsigned invokes signer (dict & Item-like)
    signer = MagicMock(side_effect=lambda x: {**x, "_signed": True} if isinstance(x, dict) else x)

    at_600 = {"id": "at600", "assets": {"vv": {"href": "https://ex.blob/vv.tif?se=2026-12-10T12:10:00Z"}}}
    assert sign_pc_item_if_needed(at_600, min_remaining_s=600, signer=signer, now_utc=now) is at_600
    signer.assert_not_called()

    at_599 = {"id": "at599", "assets": {"vv": {"href": "https://ex.blob/vv.tif?se=2026-12-10T12:09:59Z"}}}
    res_exp = sign_pc_item_if_needed(at_599, min_remaining_s=600, signer=signer, now_utc=now)
    assert res_exp["_signed"] is True
    assert signer.call_count == 1

    unsigned_item = {"id": "unsigned", "assets": {"vv": {"href": "https://ex.blob/vv.tif"}}}
    res_uns = sign_pc_item_if_needed(unsigned_item, min_remaining_s=600, signer=signer, now_utc=now)
    assert res_uns["_signed"] is True
    assert signer.call_count == 2

    # Object with .assets[k].href (pystac.Item-like)
    item_obj = types.SimpleNamespace(
        assets={"vv": types.SimpleNamespace(href="https://ex.blob/vv.tif?se=2026-12-10T12:05:00Z")},
        properties={},
    )
    sign_pc_item_if_needed(item_obj, min_remaining_s=600, signer=signer, now_utc=now)
    assert signer.call_count == 3

    # STAC-GeoParquet upsert: S1 then duplicate S1 + S2 merge with Spec §7.3D columns & GeoParquet 1.1
    s1_item = _sample_s1c_item()
    out_path = upsert_stac_geoparquet([s1_item], "planetary_computer", aoi, tmp_settings.stac_items_path)
    assert out_path.exists()

    tbl1 = pq.read_table(out_path)
    assert tbl1.num_rows == 1
    geo_meta = json.loads(tbl1.schema.metadata[b"geo"].decode())
    assert geo_meta["version"] == "1.1.0"
    required_cols = {
        "id",
        "collection",
        "source_catalog",
        "datetime",
        "platform",
        "eo:cloud_cover",
        "sat:orbit_state",
        "sat:relative_orbit",
        "assets",
        "bbox",
        "geometry",
        "h3_r5_cells",
    }
    assert required_cols.issubset(set(tbl1.column_names))

    # Upsert duplicate S1 (same id/catalog) and add S2 from earth_search -> deduped to 2 total rows
    upsert_stac_geoparquet([s1_item], "planetary_computer", aoi, tmp_settings.stac_items_path)
    s2_item = _sample_s2_c1_item()
    upsert_stac_geoparquet([s2_item], "earth_search", aoi, tmp_settings.stac_items_path)

    tbl2 = pq.read_table(out_path)
    assert tbl2.num_rows == 2
    assert set(tbl2["id"].to_pylist()) == {s1_item["id"], s2_item["id"]}
    assert set(tbl2["source_catalog"].to_pylist()) == {"planetary_computer", "earth_search"}

    # Round-trips cleanly through rustac
    loaded = rustac.read_sync(str(out_path), format="geoparquet")
    assert len(loaded["features"]) == 2

    # Empty items list on a fresh path writes a valid empty GeoParquet 1.1 table, then populates cleanly
    empty_path = tmp_settings.stac_items_path.parent / "empty_stac.parquet"
    upsert_stac_geoparquet([], "earth_search", aoi, empty_path)
    empty_tbl = pq.read_table(empty_path)
    assert empty_tbl.num_rows == 0
    assert required_cols.issubset(set(empty_tbl.column_names))
    upsert_stac_geoparquet([s1_item], "planetary_computer", aoi, empty_path)
    assert pq.read_table(empty_path).num_rows == 1


# ---------------------------------------------------------------------------
# odc-stac AOI grid loader, S1 quantization/isolation, Zarr v3 ARD Cube Builder
# ---------------------------------------------------------------------------


def test_load_stac_item_to_aoi_grid_passes_metric_crs_res_solar_day_and_aligns_origin(tmp_settings, narvik_bbox):
    _, aoi = _make_repo_and_aoi(tmp_settings, narvik_bbox)
    item = _sample_s2_c1_item()

    # Unaligned half-pixel coords (origin + 5.0) test snapping without banker's-rounding collision
    fake_x = aoi.grid_origin_x + 5.0 + np.arange(8, dtype=np.float64) * aoi.grid_res_m
    fake_y = aoi.grid_origin_y + 5.0 + np.arange(7, -1, -1, dtype=np.float64) * aoi.grid_res_m
    fake_ds = xr.Dataset(
        {
            "B04": (("time", "y", "x"), np.full((1, 8, 8), 2000, dtype=np.uint16)),
            "B08": (("time", "y", "x"), np.full((1, 8, 8), 3000, dtype=np.uint16)),
        },
        coords={"time": [np.datetime64("2026-11-11T10:20:00")], "y": fake_y, "x": fake_x},
    )

    with patch("odc.stac.load", return_value=fake_ds) as mock_load:
        ds = load_stac_item_to_aoi_grid(item, aoi, ("B04", "B08"))

    mock_load.assert_called_once()
    kwargs = mock_load.call_args.kwargs
    assert kwargs["crs"] == aoi.metric_crs
    assert kwargs["resolution"] == aoi.grid_res_m
    assert kwargs["groupby"] == "solar_day"
    assert kwargs["bands"] == ["B04", "B08"]
    assert tuple(kwargs["bbox"]) == aoi.bbox

    # Coordinates aligned to AOI snapped origin in exact grid_res_m steps without duplicates
    x_out = ds.coords["x"].to_numpy()
    y_out = ds.coords["y"].to_numpy()
    assert len(np.unique(x_out)) == 8 and len(np.unique(y_out)) == 8
    assert np.allclose((x_out - aoi.grid_origin_x) % aoi.grid_res_m, 0.0)
    assert np.allclose((y_out - aoi.grid_origin_y) % aoi.grid_res_m, 0.0)
    assert ds["B04"].dtype == np.uint16


def test_s1_quantization_and_group_path_isolation():
    # Round-trip linear 0.1 -> -10.0 dB -> int16 -1000 -> float32 -10.0 dB
    q = quantize_s1_db_int16(np.array([0.1, 1.0, 0.0, np.nan, -0.5], dtype=np.float32), is_linear=True)
    assert q.dtype == np.int16
    assert q[0] == -1000 and q[1] == 0
    assert q[2] == -32768 and q[3] == -32768 and q[4] == -32768

    deq = dequantize_s1_int16_db(q)
    assert deq.dtype == np.float32
    assert np.allclose(deq[:2], [-10.0, 0.0], atol=0.02)
    assert np.all(np.isnan(deq[2:]))

    # Direct dB input (is_linear=False)
    q_db = quantize_s1_db_int16(np.array([-15.25, np.nan], dtype=np.float32), is_linear=False)
    assert q_db.tolist() == [-1525, -32768]
    assert np.allclose(dequantize_s1_int16_db(q_db[:1]), [-15.25], atol=0.02)

    # Strict SAR catalog + orbit direction + zero-padded relative orbit group paths
    assert s1_group_path("planetary_computer", "ASCENDING", 139) == "s1_rtc/planetary_computer/asc_rel139"
    assert s1_group_path("planetary_computer", "DESCENDING", 66) == "s1_rtc/planetary_computer/desc_rel066"
    assert s1_group_path("nasa_opera", "ASCENDING", 7) == "s1_rtc/nasa_opera/asc_rel007"

    with pytest.raises(ValueError):
        s1_group_path("planetary_computer", "OPTICAL", 139)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        s1_group_path("planetary_computer", "ASCENDING", 0)


def test_zarr_v3_time1_shards_s1_orbit_isolation_and_static_terrain_guard(tmp_settings, narvik_bbox):
    repo, aoi = _make_repo_and_aoi(tmp_settings, narvik_bbox)
    builder = ArdCubeBuilder(tmp_settings, repo)

    cube_path = builder.ensure_cube_structure(aoi)
    assert cube_path == tmp_settings.cubes_dir / f"{aoi.slug}.zarr"
    root_meta = json.loads((cube_path / "zarr.json").read_text(encoding="utf-8"))
    assert root_meta["zarr_format"] == 3

    # 1) Append 2 Sentinel-2 L2A C1 slices (12, 64, 64)
    raw_s2 = np.full((12, 64, 64), 2500, dtype=np.uint16)
    raw_s2[:, 0, 0] = 0     # nodata -> 65535
    raw_s2[:, 0, 1] = 500   # low water DN < 1000 -> clamps to 0 (no uint16 wraparound)
    raw_s2[:, 1, 1] = 2000  # 2000 - 1000 -> 1000
    scl = np.full((64, 64), 4, dtype=np.uint8)
    scl[0, 0] = 0
    scl[0, 1] = 9
    scl[0, 2] = 10
    scl[0, 3] = 3

    sl_s2_0 = builder.append_s2_slice(
        aoi,
        "2026-11-01T10:20:00Z",
        raw_s2,
        scl,
        solar_zenith_deg=72.5,
        is_collection1=True,
        processing_baseline=5.11,
    )
    sl_s2_1 = builder.append_s2_slice(
        aoi,
        "2026-11-06T10:20:00Z",
        raw_s2,
        scl,
        solar_zenith_deg=83.0,
        is_collection1=True,
        processing_baseline=5.11,
    )
    assert sl_s2_0.sensor_group == "s2_l2a" and sl_s2_0.time_index == 0
    assert sl_s2_1.sensor_group == "s2_l2a" and sl_s2_1.time_index == 1
    assert (cube_path / sl_s2_0.shard_relpath).exists()
    assert (cube_path / sl_s2_1.shard_relpath).exists()

    # 2) Append S1 RTC across isolated (catalog, orbit_direction, relative_orbit) groups
    vv_vh_lin = np.full((2, 64, 64), 0.1, dtype=np.float32)  # -10.0 dB
    ls_asc = np.zeros((64, 64), dtype=np.uint8)
    ls_asc[10:20, 10:20] = 2  # layover

    sl_s1_asc = builder.append_s1_slice(
        aoi,
        "planetary_computer",
        "ASCENDING",
        139,
        "2026-11-10T05:00:00Z",
        vv_vh_lin,
        is_linear=True,
        ls_mask=ls_asc,
        platform="sentinel-1c",
        stac_item_id="S1C_ASC_139_1",
    )
    sl_s1_desc = builder.append_s1_slice(
        aoi,
        "planetary_computer",
        "DESCENDING",
        66,
        "2026-11-11T16:30:00Z",
        np.full((2, 64, 64), -12.5, dtype=np.float32),
        is_linear=False,
        platform="sentinel-1d",
        stac_item_id="S1D_DESC_066_1",
    )
    sl_s1_opera = builder.append_s1_slice(
        aoi,
        "nasa_opera",
        "ASCENDING",
        139,
        "2026-11-10T05:00:00Z",
        vv_vh_lin,
        is_linear=True,
        platform="sentinel-1c",
        stac_item_id="OPERA_ASC_139_1",
    )
    assert sl_s1_asc.sensor_group == "s1_rtc/planetary_computer/asc_rel139"
    assert sl_s1_desc.sensor_group == "s1_rtc/planetary_computer/desc_rel066"
    assert sl_s1_opera.sensor_group == "s1_rtc/nasa_opera/asc_rel139"
    assert (cube_path / sl_s1_asc.shard_relpath).exists()
    assert (cube_path / sl_s1_desc.shard_relpath).exists()

    # 3) Static terrain guard rejects ls_mask and unknown keys; persists 5-var float32 stack
    assert STATIC_TERRAIN_VARS == ("elev_egm2008_m", "slope_deg", "aspect_deg", "water_mask", "bathy_lat_m")
    with pytest.raises(ValueError, match="ls_mask"):
        builder.write_static_terrain(aoi, {"elev_egm2008_m": np.zeros((64, 64)), "ls_mask": ls_asc})
    with pytest.raises(ValueError):
        builder.write_static_terrain(aoi, {"unknown_var": np.zeros((64, 64))})

    st_path = builder.write_static_terrain(
        aoi,
        {
            "elev_egm2008_m": np.full((64, 64), 15.0, dtype=np.float32),
            "slope_deg": np.full((64, 64), 4.5, dtype=np.float32),
            "bathy_lat_m": np.full((64, 64), -42.0, dtype=np.float32),
        },
    )
    assert st_path == cube_path

    # 4) AlphaEarth annual 64-D int8 slices
    emb_2024 = np.full((64, 64, 64), 12, dtype=np.int8)
    emb_2025 = np.full((64, 64, 64), -12, dtype=np.int8)
    sl_ae_0 = builder.append_alphaearth_slice(aoi, 2024, emb_2024)
    sl_ae_1 = builder.append_alphaearth_slice(aoi, 2025, emb_2025)
    assert sl_ae_0.sensor_group == "alphaearth" and sl_ae_0.time_index == 0
    assert sl_ae_1.sensor_group == "alphaearth" and sl_ae_1.time_index == 1
    assert (cube_path / sl_ae_0.shard_relpath).exists()
    assert (cube_path / sl_ae_1.shard_relpath).exists()

    # 5) Reopen Zarr v3 cube read-only and verify all arrays, shards, codecs, values
    root = zarr.open_group(store=zarr.storage.LocalStore(cube_path), mode="r")

    s2_bands = root["s2_l2a/bands"]
    assert s2_bands.shape == (2, 12, 64, 64)
    assert s2_bands.shards == (1, 12, 1024, 1024) and s2_bands.shards[0] == 1
    assert s2_bands.chunks == (1, 1, 256, 256)
    assert s2_bands.dtype == np.uint16 and s2_bands.fill_value == 65535
    assert int(s2_bands[0, 0, 0, 0]) == 65535
    assert int(s2_bands[0, 0, 0, 1]) == 0
    assert int(s2_bands[0, 0, 1, 1]) == 1000

    # Verify Zstd level 3 codec serialized in Zarr v3 metadata
    s2_zarr_json = json.loads((cube_path / "s2_l2a" / "bands" / "zarr.json").read_text(encoding="utf-8"))
    assert s2_zarr_json["zarr_format"] == 3
    codecs_str = json.dumps(s2_zarr_json["codecs"])
    assert "sharding_indexed" in codecs_str and '"zstd"' in codecs_str and '"level": 3' in codecs_str

    s2_omni = root["s2_l2a/omni_mask"]
    s2_scl = root["s2_l2a/scl"]
    assert s2_omni.shape == (2, 64, 64) and s2_omni.shards == (1, 1024, 1024) and s2_omni.dtype == np.uint8
    assert s2_scl.shape == (2, 64, 64) and s2_scl.shards == (1, 1024, 1024) and s2_scl.dtype == np.uint8
    assert s2_omni[0, 0, :4].tolist() == [255, 1, 2, 3]
    assert np.allclose(root["s2_l2a/solar_zenith_deg"][:], [72.5, 83.0])

    s1_asc_bs = root["s1_rtc/planetary_computer/asc_rel139/backscatter"]
    s1_asc_ls = root["s1_rtc/planetary_computer/asc_rel139/ls_mask"]
    assert s1_asc_bs.shape == (1, 2, 64, 64)
    assert s1_asc_bs.shards == (1, 2, 1024, 1024) and s1_asc_bs.shards[0] == 1
    assert s1_asc_bs.chunks == (1, 1, 256, 256)
    assert s1_asc_bs.dtype == np.int16 and s1_asc_bs.fill_value == -32768
    assert np.allclose(dequantize_s1_int16_db(s1_asc_bs[0, 0, 0:1, 0:1]), [-10.0], atol=0.02)
    assert s1_asc_ls.shape == (64, 64) and s1_asc_ls.dtype == np.uint8 and int(s1_asc_ls[15, 15]) == 2
    assert list(root["s1_rtc/planetary_computer/asc_rel139/platform"][:]) == ["sentinel-1c"]

    s1_desc_bs = root["s1_rtc/planetary_computer/desc_rel066/backscatter"]
    s1_desc_ls = root["s1_rtc/planetary_computer/desc_rel066/ls_mask"]
    assert s1_desc_bs.shards[0] == 1 and int(s1_desc_bs[0, 0, 0, 0]) == -1250
    assert s1_desc_ls.shape == (64, 64) and int(s1_desc_ls[15, 15]) == 0  # isolated from Asc layover

    assert "s1_rtc/nasa_opera/asc_rel139/backscatter" in root

    st = root["static_terrain"]
    assert st.shape == (5, 64, 64) and st.dtype == np.float32
    assert st.shards == (5, 1024, 1024) and st.chunks == (1, 256, 256)
    assert float(st[0, 0, 0]) == pytest.approx(15.0)
    assert float(st[1, 0, 0]) == pytest.approx(4.5)
    assert np.isnan(float(st[2, 0, 0]))
    assert float(st[4, 0, 0]) == pytest.approx(-42.0)

    ae = root["alphaearth"]
    assert ae.shape == (2, 64, 64, 64) and ae.dtype == np.int8
    assert ae.shards == (1, 64, 1024, 1024) and ae.shards[0] == 1
    assert ae.chunks == (1, 64, 256, 256)
    assert ae.attrs["years"] == [2024, 2025]
    assert int(ae[0, 0, 0, 0]) == 12 and int(ae[1, 0, 0, 0]) == -12

    # 6) SQLite cube_slices persistence verified across all sensor groups
    all_slices = repo.list_cube_slices(aoi_id=aoi.aoi_id)
    assert len(all_slices) == 7  # 2 S2 + 3 S1 + 2 AlphaEarth
    assert all(s.local_present == 1 and s.r2_synced == 0 for s in all_slices)
    assert len(repo.list_cube_slices(aoi_id=aoi.aoi_id, sensor_group="s2_l2a")) == 2
    assert len(repo.list_cube_slices(aoi_id=aoi.aoi_id, sensor_group="alphaearth")) == 2

    # 7) Idempotent re-append on an existing acquisition_utc / year overwrites in place
    sl_s2_dup = builder.append_s2_slice(
        aoi,
        "2026-11-01T10:20:00Z",
        raw_s2,
        scl,
        solar_zenith_deg=71.0,
        is_collection1=True,
    )
    assert sl_s2_dup.time_index == 0
    assert len(repo.list_cube_slices(aoi_id=aoi.aoi_id, sensor_group="s2_l2a")) == 2
    sl_ae_dup = builder.append_alphaearth_slice(aoi, 2024, np.full((64, 64, 64), 42, dtype=np.int8))
    assert sl_ae_dup.time_index == 0
    assert int(zarr.open_group(store=zarr.storage.LocalStore(cube_path), mode="r")["alphaearth"][0, 0, 0, 0]) == 42

    # 8) xarray.open_zarr reads S2 and S1 groups cleanly preserving raw uint16/int16 dtypes & nodata
    ds_s2 = xr.open_zarr(cube_path, group="s2_l2a", consolidated=False)
    assert ds_s2["bands"].dtype == np.uint16
    assert int(ds_s2["bands"].values[0, 0, 0, 0]) == 65535
    assert int(ds_s2["bands"].values[0, 0, 1, 1]) == 1000

    ds_s1 = xr.open_zarr(cube_path, group="s1_rtc/planetary_computer/asc_rel139", consolidated=False)
    assert ds_s1["backscatter"].dtype == np.int16
    assert int(ds_s1["backscatter"].values[0, 0, 0, 0]) == -1000

