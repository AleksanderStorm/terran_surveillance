"""Unit tests for Task 5a: traffic normalization, GDPR Class B drop, and stateful thinning.

Explicitly pins Review Focus #3: mixed corrupt AIS (lat=91/lon=181, sentinels
511/102.3/360/±128) and polymorphic ADS-B (alt_baro='ground', missing nic) mixed with
valid rows must drop/null cleanly per row without aborting batch flush.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from shapely import wkb

from terran.config import LicenseTier
from terran.traffic.normalize import (
    is_private_class_b_vessel,
    normalize_adsb_record,
    normalize_ais_record,
    normalize_batch,
)
from terran.traffic.thinner import StatefulTrackThinner


def test_is_private_class_b_vessel_gdpr_predicate() -> None:
    """Exact Spec §6.6 #4 predicate: type 36/37 OR (Class B AND type 0/None AND length < 15m)."""
    assert is_private_class_b_vessel(36, "B", 20.0) is True
    assert is_private_class_b_vessel(37, "A", 30.0) is True
    assert is_private_class_b_vessel(0, "B", 12.0) is True
    assert is_private_class_b_vessel(None, "B", None) is True
    assert is_private_class_b_vessel(None, "b", 14.9) is True
    # Commercial / >=15m / Class A unknown type are retained
    assert is_private_class_b_vessel(0, "B", 15.0) is False
    assert is_private_class_b_vessel(33, "B", 12.0) is False
    assert is_private_class_b_vessel(0, "A", 12.0) is False
    assert is_private_class_b_vessel(None, "UNKNOWN", None) is False


def test_mixed_corrupt_ais_and_polymorphic_adsb_batch_drops_per_row() -> None:
    """Review Focus #3: corrupt AIS & polymorphic ADS-B mixed with valid rows never abort batch flush."""
    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)

    ais_valid, ais_dropped = normalize_batch(
        [
            {"ts_utc": t0, "mmsi": 257111222, "lat": 91.0, "lon": 181.0, "ais_class": "A"},  # corrupt coords -> drop
            {"ts_utc": t0, "mmsi": 257111333, "lat": 68.4, "lon": 17.4, "ais_class": "B", "ship_type_code": 37},  # GDPR
            {
                "ts_utc": t0,
                "mmsi": 257111444,
                "lat": 68.4,
                "lon": 17.4,
                "ais_class": "B",
                "ship_type_code": 0,
                "length_m": 12.0,
            },  # GDPR drop
            {
                "ts_utc": t0,
                "mmsi": 257111555,
                "lat": 68.44,
                "lon": 17.43,
                "ais_class": "A",
                "sog_kn": 102.3,
                "cog_deg": 360.0,
                "heading_deg": 511,
                "rot_deg_min": -128,
            },  # sentinels -> None
            {
                "ts_utc": t0,
                "mmsi": 257111666,
                "lat": 68.45,
                "lon": 17.44,
                "ais_class": "A",
                "sog_kn": 10.0,
                "cog_deg": 180.0,
                "heading_deg": 179.0,
                "rot_deg_min": 128,  # +128 sentinel -> None
            },
            # Malformed / unexpected per-row garbage must also drop without aborting batch
            {"ts_utc": "not-a-timestamp", "mmsi": 257111777, "lat": 68.4, "lon": 17.4},
            {"ts_utc": t0, "mmsi": "not-an-int", "lat": 68.4, "lon": 17.4},
            None,  # type: ignore[list-item]
        ],
        "ais",
        source_adapter="dma",
        license_tier=LicenseTier.PERMISSIVE,
        privacy_filtered_source=False,
        strip_private_class_b=True,
    )
    assert ais_dropped == 6 and len(ais_valid) == 2

    sent = next(r for r in ais_valid if r["mmsi"] == 257111555)
    assert sent["sog_mps"] is None
    assert sent["cog_deg"] is None
    assert sent["heading_deg"] is None
    assert sent["rot_deg_min"] is None
    assert sent["h3_r5"] > 0 and sent["h3_r8"] > 0
    assert wkb.loads(sent["geometry"]).coords[0] == pytest.approx((17.43, 68.44))

    good = next(r for r in ais_valid if r["mmsi"] == 257111666)
    assert good["sog_mps"] == pytest.approx(10.0 * 0.514444)
    assert good["cog_deg"] == pytest.approx(180.0)
    assert good["heading_deg"] == pytest.approx(179.0)
    assert good["rot_deg_min"] is None
    assert good["license_tier"] == "PERMISSIVE"
    assert good["privacy_filtered_source"] is False

    # When strip_private_class_b=False, Class B leisure row is retained
    retained = normalize_ais_record(
        {"ts_utc": t0, "mmsi": 257111333, "lat": 68.4, "lon": 17.4, "ais_class": "B", "ship_type_code": 37},
        source_adapter="rtl_sdr",
        license_tier=LicenseTier.SELF_OWNED_RF,
        privacy_filtered_source=False,
        strip_private_class_b=False,
    )
    assert retained is not None and retained["ship_type_code"] == 37

    # ADS-B polymorphic alt_baro, missing nic, corrupt coords, unit conversions
    adsb_valid, adsb_dropped = normalize_batch(
        [
            {"ts_utc": t0, "hex": "478ABC", "lat": 68.44, "lon": 17.43, "alt_baro": "ground", "flight": "LN123   "},
            {
                "ts_utc": t0,
                "hex": "478DEF",
                "lat": 68.45,
                "lon": 17.44,
                "alt_baro": 1000,
                "alt_geom": 1100,
                "gs": 100.0,
                "track": 270.0,
                "baro_rate": 500,
                "nic": 3,
                "dbFlags": 1,
            },
            {"ts_utc": t0, "hex": "BAD", "lat": 95.0, "lon": 17.0, "alt_baro": 1000},
            {"ts_utc": t0, "hex": "ZZZZZZ", "lat": 68.44, "lon": 17.43, "alt_baro": 1000},  # non-hex icao24 -> drop
            {"ts_utc": t0, "hex": "478111", "lat": float("nan"), "lon": 17.43},  # NaN -> drop
        ],
        "adsb",
        source_adapter="adsb_fi",
        license_tier=LicenseTier.NON_COMMERCIAL,
    )
    assert adsb_dropped == 3 and len(adsb_valid) == 2

    g = next(r for r in adsb_valid if r["icao24"] == "478abc")
    assert g["on_ground"] is True
    assert g["alt_baro_m"] is None
    assert g["callsign"] == "LN123"
    assert g["nic"] is None and g["nac_p"] is None
    assert g["gnss_anomaly_flag"] is False
    assert g["license_tier"] == "NON_COMMERCIAL"

    f = next(r for r in adsb_valid if r["icao24"] == "478def")
    assert f["on_ground"] is False
    assert f["alt_baro_m"] == pytest.approx(1000 * 0.3048)
    assert f["alt_geom_m"] == pytest.approx(1100 * 0.3048)
    assert f["gs_mps"] == pytest.approx(100.0 * 0.514444)
    assert f["baro_rate_mps"] == pytest.approx(500 * 0.00508)
    assert f["track_deg"] == pytest.approx(270.0)
    assert f["nic"] == 3
    assert f["gnss_anomaly_flag"] is True
    assert f["is_military_hint"] is True

    # Missing alt_baro + nac_p <= 4 also flags gnss_anomaly_flag cleanly
    nac_row = normalize_adsb_record(
        {"ts_utc": t0, "hex": "478999", "lat": 68.44, "lon": 17.43, "nac_p": 4},
        source_adapter="adsb_lol",
        license_tier=LicenseTier.SHARE_ALIKE_ODBL,
    )
    assert nac_row is not None and nac_row["gnss_anomaly_flag"] is True and nac_row["on_ground"] is False


def test_stateful_thinner_bypass_and_50kn_jump() -> None:
    """Verify time throttle, circular turn bypass across 360/0, speed bypass, on_ground flip, and >50 kn AIS jump."""
    thinner = StatefulTrackThinner(
        ais_interval_s=30.0,
        adsb_interval_s=15.0,
        course_delta_deg=15.0,
        speed_rel_delta=0.20,
        ais_max_jump_kn=50.0,
    )
    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)

    # 1) AIS first emit -> (True, False)
    r0 = {"mmsi": 257123456, "ts_utc": t0, "lon": 17.43, "lat": 68.44, "cog_deg": 350.0, "sog_mps": 5.0}
    assert thinner.should_emit("ais", r0) == (True, False)

    # 2) +10s steady (within 30s, small turn 5 deg, steady speed) -> suppressed (False, False)
    r1 = {
        "mmsi": 257123456,
        "ts_utc": t0 + timedelta(seconds=10),
        "lon": 17.4305,
        "lat": 68.4402,
        "cog_deg": 355.0,
        "sog_mps": 5.2,
    }
    assert thinner.should_emit("ais", r1) == (False, False)

    # 3) +12s 20deg turn across 360/0 (350 -> 10 deg => circular delta = 20 > 15) -> bypass (True, False)
    r2 = {
        "mmsi": 257123456,
        "ts_utc": t0 + timedelta(seconds=12),
        "lon": 17.4307,
        "lat": 68.4403,
        "cog_deg": 10.0,
        "sog_mps": 5.0,
    }
    assert thinner.should_emit("ais", r2) == (True, False)

    # 4) +17s (5s after r2) >20% speed change (5.0 -> 6.5 m/s => 30%) -> bypass (True, False)
    r3 = {
        "mmsi": 257123456,
        "ts_utc": t0 + timedelta(seconds=17),
        "lon": 17.4309,
        "lat": 68.4404,
        "cog_deg": 12.0,
        "sog_mps": 6.5,
    }
    assert thinner.should_emit("ais", r3) == (True, False)

    # 5) +50s (+33s after r3) 100 km AIS jump (> 50 kn = 25.7222 m/s) -> (True, True)
    r4 = {
        "mmsi": 257123456,
        "ts_utc": t0 + timedelta(seconds=50),
        "lon": 17.4309,
        "lat": 69.3404,  # ~100 km north in 33 s (~3030 m/s >> 25.7 m/s)
        "cog_deg": 12.0,
        "sog_mps": 6.5,
    }
    assert thinner.should_emit("ais", r4) == (True, True)

    # 6) ADS-B: first emit -> steady suppressed -> on_ground flip bypass -> interval emit
    a0 = {
        "icao24": "478abc",
        "ts_utc": t0,
        "lon": 17.43,
        "lat": 68.44,
        "track_deg": 90.0,
        "gs_mps": 30.0,
        "on_ground": False,
    }
    assert thinner.should_emit("adsb", a0) == (True, False)

    a1 = {**a0, "ts_utc": t0 + timedelta(seconds=5), "track_deg": 95.0, "gs_mps": 31.0}
    assert thinner.should_emit("adsb", a1) == (False, False)

    a2 = {**a0, "ts_utc": t0 + timedelta(seconds=8), "on_ground": True}
    assert thinner.should_emit("adsb", a2) == (True, False)

    # After 15s from a2 (t0+23s), steady ping emits via interval
    a3 = {**a2, "ts_utc": t0 + timedelta(seconds=23)}
    assert thinner.should_emit("adsb", a3) == (True, False)
