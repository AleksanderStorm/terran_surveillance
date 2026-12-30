"""Shared pytest fixtures for Terran Surveillance."""

from __future__ import annotations

from pathlib import Path

import pytest

from terran.config import LicenseProfile, Settings


@pytest.fixture
def narvik_bbox() -> tuple[float, float, float, float]:
    """Canonical Narvik Fjord test AOI bounding box (min_lon, min_lat, max_lon, max_lat)."""
    return (17.20, 68.35, 17.65, 68.55)


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Isolated Settings rooted in tmp_path with all required /data directories created."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        license_profile=LicenseProfile.personal_research,
        strip_private_class_b=True,
        kartverket_declassified_cert_id=None,
    )
    settings.ensure_data_dirs()
    return settings
