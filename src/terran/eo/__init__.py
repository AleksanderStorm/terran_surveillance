"""Earth Observation STAC discovery and Zarr v3 ARD cube building."""

from __future__ import annotations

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

__all__ = [
    "ArdCubeBuilder",
    "CDSE_STAC_URL",
    "EARTH_SEARCH_STAC_URL",
    "FORBIDDEN_EARTH_SEARCH_COLLECTIONS",
    "NASA_OPERA_ASF_STAC_URL",
    "PC_STAC_URL",
    "S2_ALL_12_BANDS",
    "STATIC_TERRAIN_VARS",
    "compute_omni_mask",
    "dequantize_s1_int16_db",
    "discover_stac_items",
    "load_stac_item_to_aoi_grid",
    "normalize_s2_boa_offset",
    "quantize_s1_db_int16",
    "s1_group_path",
    "sas_seconds_remaining",
    "sign_pc_item_if_needed",
    "upsert_stac_geoparquet",
]
