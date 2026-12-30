"""Application settings, license isolation policy, HITL labels, and attribution registry."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import AliasChoices, BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LicenseTier(StrEnum):
    """Canonical data and model license isolation tiers (Spec §6.5)."""

    PERMISSIVE = "PERMISSIVE"
    SHARE_ALIKE_ODBL = "SHARE_ALIKE_ODBL"
    NON_COMMERCIAL = "NON_COMMERCIAL"
    SELF_OWNED_RF = "SELF_OWNED_RF"


class LicenseProfile(StrEnum):
    """Global operator license enforcement profile (TERRAN_LICENSE_PROFILE, Spec §6.5)."""

    personal_research = "personal_research"
    odbl_compatible = "odbl_compatible"
    commercial_permissive_only = "commercial_permissive_only"


POSITIVE_CHANGE_LABELS: tuple[str, ...] = (
    "construction",
    "earthworks",
    "clearing",
    "coastal_maritime",
    "landslide_geohazard",
    "other_change",
)

NEGATIVE_ARTIFACT_LABELS: tuple[str, ...] = (
    "false_positive_cloud",
    "false_positive_snow_thaw",
    "false_positive_tide_sea",
    "false_positive_sar_speckle",
    "benign_seasonal",
)

ALL_TRUE_LABELS: tuple[str, ...] = POSITIVE_CHANGE_LABELS + NEGATIVE_ARTIFACT_LABELS

_ALLOWED_TIERS_BY_PROFILE: dict[LicenseProfile, frozenset[LicenseTier]] = {
    LicenseProfile.personal_research: frozenset(LicenseTier),
    LicenseProfile.odbl_compatible: frozenset(
        {
            LicenseTier.PERMISSIVE,
            LicenseTier.SHARE_ALIKE_ODBL,
            LicenseTier.SELF_OWNED_RF,
        }
    ),
    LicenseProfile.commercial_permissive_only: frozenset(
        {
            LicenseTier.PERMISSIVE,
            LicenseTier.SELF_OWNED_RF,
        }
    ),
}


def allowed_license_tiers(profile: LicenseProfile) -> frozenset[LicenseTier]:
    """Return the set of license tiers permitted under the given operator profile."""
    resolved = LicenseProfile(profile)
    return _ALLOWED_TIERS_BY_PROFILE[resolved]


def is_tier_allowed(tier: LicenseTier, profile: LicenseProfile) -> bool:
    """Return True iff the given license tier is permitted under the operator profile."""
    return LicenseTier(tier) in allowed_license_tiers(profile)


class AttributionEntry(BaseModel):
    """Single source attribution entry loaded from config/attributions.yaml."""

    license_tier: LicenseTier
    license_name: str
    attribution_text: str
    url: str


def _default_attributions_path() -> Path:
    cwd_candidate = Path("config/attributions.yaml")
    if cwd_candidate.is_file():
        return cwd_candidate
    return Path(__file__).resolve().parents[2] / "config" / "attributions.yaml"


def load_attributions(path: Path | None = None) -> dict[str, AttributionEntry]:
    """Load and validate the machine-readable source attribution registry."""
    target = path if path is not None else _default_attributions_path()
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {target}, got {type(raw).__name__}")
    entries_raw = raw["sources"] if list(raw.keys()) == ["sources"] and isinstance(raw["sources"], dict) else raw
    return {str(key): AttributionEntry.model_validate(value) for key, value in entries_raw.items()}


class Settings(BaseSettings):
    """Runtime settings populated from TERRAN_* environment variables and .env."""

    model_config = SettingsConfigDict(
        env_prefix="TERRAN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    data_dir: Path = Path("/data")
    license_profile: LicenseProfile = LicenseProfile.personal_research
    strip_private_class_b: bool = True
    kartverket_declassified_cert_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "kartverket_declassified_cert_id",
            "TERRAN_KARTVERKET_DECLASSIFIED_CERT_ID",
            "KARTVERKET_DECLASSIFIED_CERT_ID",
        ),
    )

    @field_validator("kartverket_declassified_cert_id", mode="before")
    @classmethod
    def _empty_cert_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    duckdb_memory_limit: str = "6GB"
    duckdb_threads: int = 4

    tippecanoe_bin: str = "tippecanoe"
    tippecanoe_docker_image: str = "felt/tippecanoe:latest"

    alert_webhook_url: str | None = None
    collector_ws_url: str = "ws://collector-worker:8090/ws"
    digitraffic_user: str = "terran_surveillance/dev"

    # Optional external credentials (never mounted into titiler)
    r2_endpoint_url: str | None = None
    r2_bucket: str | None = None
    r2_access_key_id: str | None = None
    r2_secret_access_key: str | None = None

    cdse_client_id: str | None = None
    cdse_client_secret: str | None = None
    cdse_s3_access_key: str | None = None
    cdse_s3_secret_key: str | None = None

    barentswatch_client_id: str | None = None
    barentswatch_client_secret: str | None = None

    adsb_lol_api_key: str | None = None
    earthdata_token: str | None = None
    gfw_api_token: str | None = None
    opensky_client_id: str | None = None
    opensky_client_secret: str | None = None

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "sqlite" / "terran.db"

    @property
    def metadata_dir(self) -> Path:
        return self.data_dir / "metadata"

    @property
    def backups_dir(self) -> Path:
        return self.data_dir / "backups"

    @property
    def tracks_staging_dir(self) -> Path:
        return self.data_dir / "tracks" / "staging"

    @property
    def tracks_compacted_dir(self) -> Path:
        return self.data_dir / "tracks" / "compacted"

    @property
    def geology_raw_dir(self) -> Path:
        return self.data_dir / "geology" / "raw"

    @property
    def geology_parquet_dir(self) -> Path:
        return self.data_dir / "geology" / "parquet"

    @property
    def tiles_dir(self) -> Path:
        return self.data_dir / "tiles"

    @property
    def stac_items_path(self) -> Path:
        return self.data_dir / "stac" / "stac_items.parquet"

    @property
    def cubes_dir(self) -> Path:
        return self.data_dir / "cubes"

    @property
    def rasters_dir(self) -> Path:
        return self.data_dir / "rasters"

    @property
    def detections_dir(self) -> Path:
        return self.data_dir / "detections"

    @property
    def manifests_dir(self) -> Path:
        return self.data_dir / "detections" / "manifests"

    def ensure_data_dirs(self) -> None:
        """Create the canonical /data directory layout idempotently."""
        dirs = (
            self.sqlite_path.parent,
            self.metadata_dir,
            self.backups_dir,
            self.tracks_staging_dir / "ais",
            self.tracks_staging_dir / "adsb",
            self.tracks_compacted_dir / "ais",
            self.tracks_compacted_dir / "adsb",
            self.geology_raw_dir,
            self.geology_parquet_dir,
            self.tiles_dir,
            self.stac_items_path.parent,
            self.cubes_dir,
            self.rasters_dir,
            self.detections_dir,
            self.manifests_dir,
        )
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
