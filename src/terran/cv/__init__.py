"""Pluggable Tier 1/2 CV change detectors, contracts, SampleManifest export, and runner."""

from __future__ import annotations

from terran.cv.contracts import (
    ChangeDetector,
    DetectorContext,
    DetectorResult,
    DetectorSpec,
    vectorize_change_mask,
    write_cog,
)
from terran.cv.runner import DETECTOR_REGISTRY, run_detector
from terran.cv.tier1_optical import S2OmniCvaDetector
from terran.cv.tier1_sar import S1RtcCusumDetector
from terran.cv.tier2_embeddings import (
    AlphaEarthCosineDetector,
    compute_spatial_split,
    export_sample_manifest,
    train_tier2_probe,
)

__all__ = [
    "AlphaEarthCosineDetector",
    "ChangeDetector",
    "DETECTOR_REGISTRY",
    "DetectorContext",
    "DetectorResult",
    "DetectorSpec",
    "S1RtcCusumDetector",
    "S2OmniCvaDetector",
    "compute_spatial_split",
    "export_sample_manifest",
    "run_detector",
    "train_tier2_probe",
    "vectorize_change_mask",
    "write_cog",
]
