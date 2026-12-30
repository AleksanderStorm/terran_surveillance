"""EO STAC discovery, requester-pays guards, PC SAS lifecycle, and STAC-GeoParquet catalog."""

from __future__ import annotations

import copy
import random
import tempfile
import time
import urllib.error
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

import pyarrow as pa
import pyarrow.parquet as pq
import pystac_client
import rustac
from shapely import wkb
from shapely.geometry import box, mapping, shape

from terran.config import LicenseTier
from terran.db.repositories import AoiRecord
from terran.geo_utils import bbox_to_h3_r5_cover, write_geoparquet_1_1

PC_STAC_URL: str = "https://planetarycomputer.microsoft.com/api/stac/v1"
EARTH_SEARCH_STAC_URL: str = "https://earth-search.aws.element84.com/v1"
NASA_OPERA_ASF_STAC_URL: str = "https://cmr.earthdata.nasa.gov/stac/ASF"
CDSE_STAC_URL: str = "https://stac.opensearch.dataspace.copernicus.eu/v1"

FORBIDDEN_EARTH_SEARCH_COLLECTIONS: frozenset[str] = frozenset(
    {
        "landsat-c2-l2",
        "sentinel-1-grd",
        "sentinel-2-l1c",
    }
)

S2_ALL_12_BANDS: tuple[str, ...] = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12",
)

_CATALOG_URLS: dict[str, str] = {
    "earth_search": EARTH_SEARCH_STAC_URL,
    "planetary_computer": PC_STAC_URL,
    "nasa_opera": NASA_OPERA_ASF_STAC_URL,
    "cdse": CDSE_STAC_URL,
}

_RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 503, 504})
_MAX_RETRY_ATTEMPTS: int = 5
_BASE_BACKOFF_S: float = 0.5
_MAX_JITTER_S: float = 0.25

_CANONICAL_STAC_NULL_COLUMNS: tuple[tuple[str, pa.DataType], ...] = (
    ("id", pa.string()),
    ("collection", pa.string()),
    ("source_catalog", pa.string()),
    ("datetime", pa.timestamp("ms", tz="UTC")),
    ("platform", pa.string()),
    ("eo:cloud_cover", pa.float64()),
    ("sat:orbit_state", pa.string()),
    ("sat:relative_orbit", pa.int64()),
    ("assets", pa.string()),
    ("h3_r5_cells", pa.list_(pa.int64())),
)


def _parse_iso_utc(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _resolve_now_utc(now_utc: datetime | None) -> datetime:
    if now_utc is None:
        return datetime.now(UTC)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=UTC)
    return now_utc.astimezone(UTC)


def sas_seconds_remaining(signed_url: str, now_utc: datetime | None = None) -> float | None:
    """Return seconds remaining until Azure SAS `se` expiry on signed_url, or None if absent."""
    if not signed_url:
        return None
    parsed = urlparse(signed_url)
    params = parse_qs(parsed.query, keep_blank_values=False)
    se_values: list[str] | None = None
    for key, values in params.items():
        if key.lower() == "se" and values:
            se_values = values
            break
    if not se_values:
        return None
    expiry = _parse_iso_utc(se_values[0])
    if expiry is None:
        return None
    now = _resolve_now_utc(now_utc)
    return float((expiry - now).total_seconds())


def _extract_item_remaining_seconds(item: Any, now_utc: datetime | None = None) -> list[float]:
    remainings: list[float] = []

    if isinstance(item, str):
        rem = sas_seconds_remaining(item, now_utc=now_utc)
        if rem is not None:
            remainings.append(rem)
        return remainings

    assets = item.get("assets") if isinstance(item, dict) else getattr(item, "assets", None)
    if isinstance(assets, dict):
        for asset in assets.values():
            href = asset.get("href") if isinstance(asset, dict) else getattr(asset, "href", None)
            if isinstance(href, str):
                rem = sas_seconds_remaining(href, now_utc=now_utc)
                if rem is not None:
                    remainings.append(rem)

    props = item.get("properties") if isinstance(item, dict) else getattr(item, "properties", None)
    if isinstance(props, dict) and isinstance(props.get("msft:expiry"), str):
        expiry = _parse_iso_utc(props["msft:expiry"])
        if expiry is not None:
            now = _resolve_now_utc(now_utc)
            remainings.append(float((expiry - now).total_seconds()))

    return remainings


def _default_pc_sign(item: Any) -> Any:
    import planetary_computer

    return planetary_computer.sign(item)


def sign_pc_item_if_needed(
    item: Any,
    min_remaining_s: int = 600,
    signer: Callable | None = None,
    *,
    now_utc: datetime | None = None,
) -> Any:
    """Proactively sign or refresh a Planetary Computer item when unsigned or < min_remaining_s left."""
    remainings = _extract_item_remaining_seconds(item, now_utc=now_utc)
    if remainings and min(remainings) >= float(min_remaining_s):
        return item
    sign_fn = signer if signer is not None else _default_pc_sign
    return sign_fn(item)


def _extract_http_status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    resp_status = getattr(response, "status_code", None)
    if isinstance(resp_status, int):
        return resp_status
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code)
    return None


def _is_sar_collection(collection: str) -> bool:
    col = collection.lower()
    return "sentinel-1" in col or "rtc-s1" in col or "opera_l2_rtc" in col


def discover_stac_items(
    aoi: AoiRecord,
    start_utc: str,
    end_utc: str,
    *,
    collections: tuple[str, ...] = ("sentinel-2-c1-l2a",),
    catalog: Literal["earth_search", "planetary_computer", "nasa_opera", "cdse"] = "earth_search",
    max_cloud_cover: float | None = 80.0,
    client_factory: Callable | None = None,
) -> list[dict]:
    """Query an approved STAC catalog for AOI items with requester-pays guard and 429/503/504 backoff."""
    if catalog not in _CATALOG_URLS:
        raise ValueError(f"Unsupported STAC catalog: {catalog!r}")

    if catalog == "earth_search":
        forbidden = sorted(set(collections) & FORBIDDEN_EARTH_SEARCH_COLLECTIONS)
        if forbidden:
            raise ValueError(
                f"Earth Search collections {forbidden} are requester-pays S3 and forbidden; "
                "use Planetary Computer, NASA OPERA, or CDSE instead."
            )

    url = _CATALOG_URLS[catalog]
    search_kwargs: dict[str, Any] = {
        "collections": list(collections),
        "bbox": list(aoi.bbox),
        "datetime": f"{start_utc}/{end_utc}",
    }
    if max_cloud_cover is not None and not all(_is_sar_collection(c) for c in collections):
        search_kwargs["query"] = {"eo:cloud_cover": {"lte": float(max_cloud_cover)}}

    for attempt in range(1, _MAX_RETRY_ATTEMPTS + 1):
        try:
            if client_factory is not None:
                client = client_factory(url)
            elif catalog == "planetary_computer":
                import planetary_computer

                client = pystac_client.Client.open(url, modifier=planetary_computer.sign_inplace)
            else:
                client = pystac_client.Client.open(url)

            search = client.search(**search_kwargs)
            return [it.to_dict() if hasattr(it, "to_dict") else dict(it) for it in search.items()]
        except Exception as exc:
            status = _extract_http_status(exc)
            if status in _RETRYABLE_HTTP_STATUSES and attempt < _MAX_RETRY_ATTEMPTS:
                delay = _BASE_BACKOFF_S * (2 ** (attempt - 1)) + random.uniform(0.0, _MAX_JITTER_S)
                time.sleep(delay)
                continue
            raise

    return []  # pragma: no cover


def _normalize_stac_item_dict(raw_item: Any, source_catalog: str, aoi: AoiRecord) -> dict[str, Any]:
    item = copy.deepcopy(raw_item.to_dict() if hasattr(raw_item, "to_dict") else dict(raw_item))
    item.setdefault("type", "Feature")
    item.setdefault("stac_version", "1.0.0")
    item.setdefault("links", [])
    item.setdefault("assets", {})

    raw_bbox = item.get("bbox")
    raw_geom = item.get("geometry")

    if raw_bbox is None and raw_geom is not None:
        bounds = shape(raw_geom).bounds
        raw_bbox = [float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])]
    elif raw_bbox is None:
        raw_bbox = [float(v) for v in aoi.bbox]
    else:
        raw_bbox = [float(v) for v in raw_bbox[:4]]

    if raw_geom is None:
        raw_geom = mapping(box(*raw_bbox))

    item["bbox"] = raw_bbox
    item["geometry"] = raw_geom

    props = dict(item.get("properties") or {})
    props["source_catalog"] = source_catalog
    props["h3_r5_cells"] = bbox_to_h3_r5_cover(
        (raw_bbox[0], raw_bbox[1], raw_bbox[2], raw_bbox[3]),
        k_ring=1,
    )
    props.setdefault("license_tier", str(LicenseTier.PERMISSIVE))
    if not props.get("datetime") and props.get("start_datetime"):
        props["datetime"] = props["start_datetime"]
    item["properties"] = props
    return item


def _stac_item_dedup_key(item: dict[str, Any]) -> tuple[str, str, str]:
    props = item.get("properties") or {}
    return (
        str(props.get("source_catalog") or ""),
        str(item.get("collection") or ""),
        str(item.get("id") or ""),
    )


def _ensure_canonical_stac_columns(table: pa.Table) -> pa.Table:
    out = table
    for name, arrow_type in _CANONICAL_STAC_NULL_COLUMNS:
        if name not in out.column_names:
            out = out.append_column(name, pa.nulls(out.num_rows, type=arrow_type))
    return out


def _empty_stac_geoparquet_table() -> pa.Table:
    fields: dict[str, pa.Array] = {
        name: pa.array([], type=arrow_type) for name, arrow_type in _CANONICAL_STAC_NULL_COLUMNS
    }
    fields["geometry"] = pa.array([], type=pa.binary())
    return pa.table(fields)


def upsert_stac_geoparquet(
    items: list[dict],
    source_catalog: str,
    aoi: AoiRecord,
    output_path: Path,
) -> Path:
    """Merge and deduplicate STAC items via rustac and atomically write GeoParquet 1.1."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    merged_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}

    if target.exists():
        meta = pq.read_metadata(target)
        if meta.num_rows > 0:
            loaded = rustac.read_sync(str(target), format="geoparquet")
            existing_features = loaded.get("features", []) if isinstance(loaded, dict) else list(loaded)
            for feat in existing_features:
                merged_by_key[_stac_item_dedup_key(feat)] = feat

    for raw_item in items:
        normalized = _normalize_stac_item_dict(raw_item, source_catalog, aoi)
        merged_by_key[_stac_item_dedup_key(normalized)] = normalized

    merged_items = sorted(
        merged_by_key.values(),
        key=lambda it: (
            str((it.get("properties") or {}).get("datetime") or ""),
            str(it.get("id") or ""),
            str((it.get("properties") or {}).get("source_catalog") or ""),
        ),
    )

    if not merged_items:
        empty_tbl = _empty_stac_geoparquet_table()
        return write_geoparquet_1_1(empty_tbl, target, geometry_column="geometry", crs="OGC:CRS84")

    with tempfile.NamedTemporaryFile(
        prefix=f".{target.name}.rustac.",
        suffix=".parquet",
        dir=target.parent,
        delete=False,
    ) as tmp_fh:
        tmp_rustac = Path(tmp_fh.name)

    try:
        rustac.write_sync(
            str(tmp_rustac),
            merged_items,
            format="geoparquet",
            parquet_compression="zstd(3)",
        )
        tbl = pq.read_table(tmp_rustac)
    finally:
        tmp_rustac.unlink(missing_ok=True)

    tbl = _ensure_canonical_stac_columns(tbl)
    if "geometry" not in tbl.column_names:
        geoms = [wkb.dumps(shape(it["geometry"])) for it in merged_items]
        tbl = tbl.append_column("geometry", pa.array(geoms, type=pa.binary()))

    return write_geoparquet_1_1(tbl, target, geometry_column="geometry", crs="OGC:CRS84")
