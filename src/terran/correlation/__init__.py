"""Cross-layer DuckDB spatiotemporal correlation engine and incident lifecycle management."""

from __future__ import annotations

from terran.correlation.engine import (
    build_caveat_flags,
    correlate_geology_pattern1,
    correlate_traffic_pattern2,
    interpolate_overpass_pattern3,
)
from terran.correlation.lifecycle import (
    correlate_detector_run,
    recorrelate_for_license_profile,
    run_deferred_recorrelation,
)

__all__ = [
    "build_caveat_flags",
    "correlate_detector_run",
    "correlate_geology_pattern1",
    "correlate_traffic_pattern2",
    "interpolate_overpass_pattern3",
    "recorrelate_for_license_profile",
    "run_deferred_recorrelation",
]
