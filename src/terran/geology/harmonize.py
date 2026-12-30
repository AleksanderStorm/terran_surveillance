"""NGU/EMODnet lithology harmonization and deterministic muted #RRGGBB color baking."""

from __future__ import annotations

import colorsys
import hashlib
import re
from typing import Literal

GeologyDomain = Literal["bedrock", "quaternary", "seabed_substrate", "geohazard", "bathymetry_zone"]

_VALID_DOMAINS: frozenset[str] = frozenset(
    {"bedrock", "quaternary", "seabed_substrate", "geohazard", "bathymetry_zone"}
)

# Canonical Norwegian NGU / EMODnet / geohazard lithology lookup -> (English label, baked #RRGGBB)
NGU_LITHOLOGY_PALETTE: dict[str, tuple[str, str]] = {
    # Bedrock (NGU Berggrunn)
    "granitt": ("Granite", "#E88B8B"),
    "granite": ("Granite", "#E88B8B"),
    "gneis": ("Gneiss", "#D9A7C7"),
    "gneiss": ("Gneiss", "#D9A7C7"),
    "gabbro": ("Gabbro", "#8C7AA9"),
    "glimmerskifer": ("Mica Schist", "#B7A69E"),
    "mica_schist": ("Mica Schist", "#B7A69E"),
    "kalkstein": ("Limestone", "#9CC5E8"),
    "limestone": ("Limestone", "#9CC5E8"),
    "sandstein": ("Sandstone", "#E6C88C"),
    "sandstone": ("Sandstone", "#E6C88C"),
    "kvartsitt": ("Quartzite", "#DEC8A8"),
    "quartzite": ("Quartzite", "#DEC8A8"),
    "amfibolitt": ("Amphibolite", "#6B8E78"),
    "amphibolite": ("Amphibolite", "#6B8E78"),
    "dioritt": ("Diorite", "#B88C9E"),
    "basalt": ("Basalt", "#787A88"),
    "fyllitt": ("Phyllite", "#A9B59E"),
    # Quaternary surficial deposits (NGU Losmasser)
    "morene": ("Moraine / Till", "#C8D69B"),
    "morenemateriale": ("Moraine / Till", "#C8D69B"),
    "till": ("Moraine / Till", "#C8D69B"),
    "marin_leire": ("Marine Clay", "#8FAFD1"),
    "hav_og_fjordavsetning": ("Marine Clay", "#8FAFD1"),
    "bart_fjell": ("Exposed Bedrock", "#D4B6A4"),
    "torv_og_myr": ("Peat / Bog", "#9E8D6F"),
    "breelvavsetning": ("Glaciofluvial Deposit", "#E8B87D"),
    "elveavsetning": ("Fluvial Deposit", "#E5D399"),
    "skredmateriale": ("Colluvium / Landslide Deposit", "#D49B82"),
    # Seabed substrates (EMODnet / MAREANO)
    "sand": ("Sand", "#E8D59E"),
    "mud": ("Mud / Silt", "#9CAAB8"),
    "silt": ("Mud / Silt", "#9CAAB8"),
    "gravel": ("Gravel / Coarse Sediment", "#C9AE8B"),
    "rock_and_boulders": ("Rock and Boulders", "#9B8E85"),
    # Geohazards (NGU / MAREANO / EMODnet)
    "quick_clay": ("Quick Clay Hazard", "#D67A7A"),
    "kvikkleire": ("Quick Clay Hazard", "#D67A7A"),
    "rockslide": ("Unstable Rockslope / Rockslide", "#CC8566"),
    "ustabilt_fjellparti": ("Unstable Rockslope / Rockslide", "#CC8566"),
    "submarine_landslide": ("Submarine Landslide", "#C48A78"),
    "pockmark": ("Seabed Gas Seep / Pockmark", "#8FB8B5"),
    # Bathymetry zones
    "shallow_shelf": ("Shallow Shelf (<30 m)", "#A7D4E6"),
    "coastal_slope": ("Coastal Slope (30-200 m)", "#79B2D4"),
    "deep_basin": ("Deep Basin (>200 m)", "#558BB5"),
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_key(raw: str) -> str:
    folded = (
        raw.strip()
        .lower()
        .replace("ø", "o")
        .replace("å", "a")
        .replace("æ", "ae")
    )
    return _NON_ALNUM_RE.sub("_", folded).strip("_")


def _muted_hash_hex(seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    hue = int.from_bytes(digest[0:2], "big") / 65535.0
    lightness = 0.58 + (digest[2] / 255.0) * 0.16  # muted cartographic range 0.58..0.74
    saturation = 0.30 + (digest[3] / 255.0) * 0.22  # muted saturation 0.30..0.52
    r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
    return f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}"


def harmonize_lithology(
    code_or_name: str,
    domain: GeologyDomain,
) -> tuple[str, str]:
    """Map an NGU/EMODnet lithology code or name to (English label, baked #RRGGBB hex)."""
    if domain not in _VALID_DOMAINS:
        raise ValueError(f"Unsupported geology domain: {domain!r}")

    norm = _normalize_key(code_or_name or "")
    if norm in NGU_LITHOLOGY_PALETTE:
        return NGU_LITHOLOGY_PALETTE[norm]

    if not norm:
        return ("Unknown", _muted_hash_hex(f"{domain}:unknown"))

    label = " ".join(part.capitalize() for part in norm.split("_"))
    return (label, _muted_hash_hex(f"{domain}:{norm}"))
