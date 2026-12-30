"""Unit tests for Task 8: live & historical traffic adapters and collector-worker."""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from terran.config import LicenseProfile, LicenseTier, Settings
from terran.db.repositories import TerranRepository
from terran.db.sqlite import init_sqlite_db
from terran.traffic.adapters.adsb import (
    AdsbFiAdapter,
    AdsbLolAdapter,
    LocalRtlSdrAdapter,
    coalesce_aoi_circles,
)
from terran.traffic.adapters.ais_nordic import (
    BarentsWatchAdapter,
    DigitrafficMqttAdapter,
    KystverketTcpAdapter,
    parse_nmea_aivdm_line,
)
from terran.traffic.adapters.backfills import ingest_dma_csv_zip, ingest_hais_parquet
from terran.traffic.adapters.base import DailyQuotaTracker, TokenBucket
from terran.traffic.worker import CollectorWorker


def test_nmea_digitraffic_and_250nm_circle_coalescing(tmp_settings: Settings) -> None:
    """Verify <=250 NM AOI circle coalescing, NMEA !AIVDM Msg 1/5/24 parsing, and Digitraffic MQTT quirks."""
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    narvik_aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")
    tromso_aoi = repo.create_aoi("tromso-sound", "Tromso Sound", (18.80, 69.55, 19.15, 69.75), "nordic")
    oslo_aoi = repo.create_aoi("oslo-fjord", "Oslo Fjord", (10.50, 59.75, 10.95, 59.95), "nordic")

    # Narvik & Tromso (~76 NM apart) coalesce into 1 circle <= 250 NM
    circles = coalesce_aoi_circles([narvik_aoi, tromso_aoi], max_radius_nm=250.0)
    assert len(circles) == 1
    assert circles[0][2] <= 250.0

    # Adding Oslo (~540 NM south) yields 2 circles, each <= 250 NM
    circles_split = coalesce_aoi_circles([narvik_aoi, tromso_aoi, oslo_aoi], max_radius_nm=250.0)
    assert len(circles_split) == 2
    assert all(c[2] <= 250.0 for c in circles_split)
    assert coalesce_aoi_circles([], max_radius_nm=250.0) == []

    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)

    # AIS Msg 1 position
    pos, vessel = parse_nmea_aivdm_line("!AIVDM,1,1,,B,13u?etPv2;0n:dDPwUM1U1Cb069D,0*24", t0)
    assert pos is not None and pos["mmsi"] == 265547250 and pos["ais_class"] == "A" and vessel is None

    # AIS Msg 24 Part A (name) and Part B (ship_type + dimensions) -> VesselRecord
    pos24a, vessel24a = parse_nmea_aivdm_line("!AIVDM,1,1,,A,H42O55i18tMET00000000000000,2*6D", t0)
    assert pos24a is None and vessel24a is not None
    assert vessel24a.mmsi == 271041815 and vessel24a.vessel_name == "PROGUY" and vessel24a.ais_class == "B"

    pos24b, vessel24b = parse_nmea_aivdm_line("!AIVDM,1,1,,A,H42O55lti4hhhilD3nink000?050,0*40", t0)
    assert pos24b is None and vessel24b is not None
    assert vessel24b.mmsi == 271041815 and vessel24b.ship_type_code == 60 and vessel24b.length_m == pytest.approx(15.0)

    # Multi-part Msg 5 assembled by KystverketTcpAdapter.feed_line -> VesselRecord
    tcp = KystverketTcpAdapter(tmp_settings)
    assert tcp.next_backoff_s(0) == 2.0
    assert tcp.next_backoff_s(1) == 4.0
    assert tcp.next_backoff_s(10) == 60.0  # Capped at 60s
    p5_1, v5_1 = tcp.feed_line(
        "!AIVDM,2,1,3,B,55?MbV02;H;s<HtKR20EHE:0@T4@Dn2222222216L961O5Gf0NSQEp6ClRp8,0*1C",
        t0,
    )
    assert p5_1 is None and v5_1 is None  # Waiting for fragment 2
    p5_2, v5_2 = tcp.feed_line("!AIVDM,2,2,3,B,88888888880,2*25", t0)
    assert p5_2 is None and v5_2 is not None
    assert v5_2.mmsi == 351759000 and v5_2.imo == 9134270 and v5_2.vessel_name == "EVER DIADEM"
    assert v5_2.ship_type_code == 70 and v5_2.length_m == pytest.approx(295.0) and v5_2.draught_m == pytest.approx(12.2)

    # Corrupt NMEA line returns (None, None) cleanly
    assert parse_nmea_aivdm_line("!AIVDM,corrupt*00", t0) == (None, None)

    # Digitraffic MQTT adapter: gzip + Digitraffic-User + vessels-v2/status + s vs ms timestamps
    dt = DigitrafficMqttAdapter(tmp_settings)
    headers = dt.build_headers()
    assert headers["Accept-Encoding"] == "gzip"
    assert "Digitraffic-User" in headers and headers["Digitraffic-User"]
    assert "vessels-v2/status" in dt.subscriptions
    assert dt.normalize_mqtt_payload("vessels-v2/status", {"status": "ok"}) is None

    norm_sec = dt.normalize_mqtt_payload(
        "vessels-v2/230123456/location",
        {"time": 1796904000, "lat": 60.1, "lon": 24.9, "sog": 10.0, "cog": 180.0},
    )
    assert norm_sec is not None and norm_sec["ts_utc"].year == 2026 and norm_sec["mmsi"] == 230123456
    norm_ms = dt.normalize_mqtt_payload(
        "vessels-v2/230123456/location",
        {"timestamp": 1796904000000, "lat": 60.1, "lon": 24.9},
    )
    assert norm_ms is not None and norm_ms["ts_utc"] == norm_sec["ts_utc"]


async def test_rate_limiters_adsb_adapters_and_rtl_sdr(tmp_settings: Settings, tmp_path: Path) -> None:
    """Verify TokenBucket (0.5 req/s), DailyQuotaTracker (500/1000/7200 + rollover), and ADS-B adapters."""
    # Deterministic TokenBucket test (0.5 req/s => 2.0 s between requests)
    now_clock = [100.0]
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        now_clock[0] += delay

    bucket = TokenBucket(rate_per_sec=0.5, capacity=1.0, clock=lambda: now_clock[0], sleeper=fake_sleep)
    await bucket.acquire()
    assert sleeps == []
    await bucket.acquire()
    assert sleeps == [pytest.approx(2.0)]

    # DailyQuotaTracker enforcement & UTC midnight rollover
    day1 = datetime(2026, 12, 10, 23, 59, 0, tzinfo=UTC)
    day2 = datetime(2026, 12, 11, 0, 1, 0, tzinfo=UTC)
    quota = DailyQuotaTracker(daily_limit=2)
    assert quota.consume(now_utc=day1) is True
    assert quota.consume(now_utc=day1) is True
    assert quota.consume(now_utc=day1) is False
    assert quota.consume(now_utc=day2) is True  # Resets on new UTC day

    # AdsbFiAdapter license, rate limit, and mocked HTTP poll
    def _adsb_fi_handler(request: httpx.Request) -> httpx.Response:
        assert "/api/v3/lat/" in str(request.url)
        return httpx.Response(
            200,
            json={"now": 1796904000.0, "aircraft": [{"hex": "478abc", "lat": 68.44, "lon": 17.43, "alt_baro": 1000}]},
        )

    fi_client = httpx.AsyncClient(transport=httpx.MockTransport(_adsb_fi_handler))
    try:
        fi = AdsbFiAdapter(tmp_settings, http_client=fi_client)
        assert fi.license_tier == LicenseTier.NON_COMMERCIAL
        assert fi.rate_limiter.rate_per_sec == pytest.approx(0.5)
        rows = await fi.poll_circle(68.44, 17.43, 50.0)
        assert len(rows) == 1 and rows[0]["hex"] == "478abc"
    finally:
        await fi_client.aclose()

    # AdsbLolAdapter quota tiers (500 keyless / 1000 adhoc / 7200 feeder) + ODbL tier
    lol_keyless = AdsbLolAdapter(tmp_settings)
    assert lol_keyless.license_tier == LicenseTier.SHARE_ALIKE_ODBL
    assert lol_keyless.quota_tracker.daily_limit == 500
    lol_adhoc = AdsbLolAdapter(tmp_settings.model_copy(update={"adsb_lol_api_key": "test-key"}))
    assert lol_adhoc.quota_tracker.daily_limit == 1000
    lol_feeder = AdsbLolAdapter(tmp_settings, quota_tier="feeder")
    assert lol_feeder.quota_tracker.daily_limit == 7200

    # LocalRtlSdrAdapter (SELF_OWNED_RF) reading local readsb aircraft.json
    ac_json = tmp_path / "aircraft.json"
    ac_json.write_text(
        json.dumps(
            {
                "now": 1796904000.0,
                "aircraft": [{"hex": "478999", "lat": 68.44, "lon": 17.43, "alt_baro": "ground", "category": "A7"}],
            }
        ),
        encoding="utf-8",
    )
    rtl = LocalRtlSdrAdapter(tmp_settings, aircraft_json_path=ac_json)
    assert rtl.license_tier == LicenseTier.SELF_OWNED_RF
    local_rows = rtl.read_aircraft_json()
    assert len(local_rows) == 1 and local_rows[0]["hex"] == "478999"


def test_license_gating_and_hais_dma_backfills(tmp_settings: Settings, tmp_path: Path) -> None:
    """Verify commercial_permissive_only gating in collector_state and HAIS/DMA backfill ingestion."""
    commercial = tmp_settings.model_copy(update={"license_profile": LicenseProfile.commercial_permissive_only})
    repo = TerranRepository(init_sqlite_db(commercial.sqlite_path))
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")

    worker = CollectorWorker(commercial, repo)
    enabled = worker.select_enabled_adapters()
    enabled_names = {a.adapter_name for a in enabled}
    assert "kystverket_tcp" in enabled_names
    assert "rtl_sdr" in enabled_names
    assert "adsb_fi" not in enabled_names and "adsb_lol" not in enabled_names

    states = {s.adapter_name: s for s in repo.list_collector_states()}
    assert states["adsb_fi"].status == "disabled_by_license"
    assert states["adsb_lol"].status == "disabled_by_license"
    assert states["kystverket_tcp"].status == "running"

    # DMA CSV zip: 1 Class B Pleasure (type 37 -> GDPR drop) + 1 out-of-AOI row + 2 duplicate multi-station Cargo rows
    dma_csv = "\n".join(
        [
            "# Timestamp,Type of mobile,MMSI,Latitude,Longitude,Navigational status,"
            "ROT,SOG,COG,Heading,IMO,Name,Ship type,Length,Draught",
            "10/12/2026 12:00:00,Class B,257111001,68.44,17.43,Under way,0,6.0,90.0,90,Unknown,YACHT 1,37,11.0,1.5",
            "10/12/2026 12:00:00,Class A,257111002,68.44,17.43,0,,10.0,180.0,,,Unknown,,70,,",
            "10/12/2026 12:00:00,Class A,257111002,68.44,17.43,0,0.0,10.0,180.0,179,9123456,CARGO 1,70,120.0,6.5",
            "10/12/2026 12:00:00,Class A,257111003,59.91,10.75,0,0.0,10.0,180.0,180,9999999,OSLO SHIP,70,90.0,5.0",
        ]
    )
    dma_zip = tmp_path / "aisdk-2026-12-10.zip"
    with zipfile.ZipFile(dma_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("aisdk-2026-12-10.csv", dma_csv)

    dma_out = ingest_dma_csv_zip(dma_zip, aoi, commercial)
    dma_tbl = pq.read_table(dma_out)
    assert dma_tbl.num_rows == 1
    dma_row = dma_tbl.to_pylist()[0]
    assert dma_row["mmsi"] == 257111002
    assert dma_row["vessel_name"] == "CARGO 1"  # Richest multi-station row preserved
    assert dma_row["imo"] == 9123456 and dma_row["ship_type_code"] == 70

    # HAIS Parquet: 1 row inside Narvik AOI + 1 row outside AOI -> outputs 1 row
    hais_pq = tmp_path / "hais_sample.parquet"
    pq.write_table(
        pa.table(
            {
                "date_time_utc": ["2026-12-10T12:05:00Z", "2026-12-10T12:05:00Z"],
                "mmsi": [257222001, 257222002],
                "lat": [68.44, 59.91],
                "lon": [17.43, 10.75],
                "sog": [8.5, 11.0],
                "cog": [45.0, 180.0],
            }
        ),
        hais_pq,
    )
    hais_out = ingest_hais_parquet(hais_pq, aoi, commercial)
    hais_tbl = pq.read_table(hais_out)
    assert hais_tbl.num_rows == 1
    assert hais_tbl.to_pylist()[0]["mmsi"] == 257222001
    assert hais_tbl.to_pylist()[0]["source_adapter"] == "hais"


async def test_worker_process_position_tcp_gap_backfill_alert_and_health_ws(tmp_settings: Settings) -> None:
    """Verify CollectorWorker processing, TCP gap backfill (>300s) + alert (>600s), and /health + /ws endpoints."""
    repo = TerranRepository(init_sqlite_db(tmp_settings.sqlite_path))
    aoi = repo.create_aoi("narvik-fjord", "Narvik Fjord", (17.20, 68.35, 17.65, 68.55), "nordic")
    worker = CollectorWorker(tmp_settings, repo)
    worker.select_enabled_adapters()

    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    tcp = next(a for a in worker.adapters if a.adapter_name == "kystverket_tcp")
    adsb_lol = next(a for a in worker.adapters if a.adapter_name == "adsb_lol")

    # Process valid AIS + throttled duplicate + valid ADS-B (upserting registries)
    assert (
        worker.process_position(
            "ais",
            {
                "ts_utc": t0,
                "mmsi": 257333001,
                "lat": 68.44,
                "lon": 17.43,
                "ais_class": "A",
                "sog_kn": 8.0,
                "cog_deg": 90.0,
                "vessel_name": "KV HARSTAD",
                "ship_type_code": 52,
            },
            tcp,
        )
        is True
    )
    # 5s later steady -> throttled
    assert (
        worker.process_position(
            "ais",
            {
                "ts_utc": t0 + timedelta(seconds=5),
                "mmsi": 257333001,
                "lat": 68.4401,
                "lon": 17.4302,
                "ais_class": "A",
                "sog_kn": 8.0,
                "cog_deg": 91.0,
            },
            tcp,
        )
        is False
    )
    assert (
        worker.process_position(
            "adsb",
            {
                "ts_utc": t0,
                "hex": "478abc",
                "lat": 68.44,
                "lon": 17.43,
                "alt_baro": "ground",
                "r": "LN-OHE",
                "t": "S92",
                "category": "A7",
            },
            adsb_lol,
        )
        is True
    )

    # TCP reconnect gap handling: <=300s noop, >300s BarentsWatch backfill, >600s backfill + system_health warning alert
    bw_rows = [
        {"ts_utc": t0 + timedelta(minutes=2), "mmsi": 257444001, "lat": 68.44, "lon": 17.43, "ais_class": "A"},
        {"ts_utc": t0 + timedelta(minutes=3), "mmsi": 257444002, "lat": 68.45, "lon": 17.44, "ais_class": "A"},
    ]
    worker.barentswatch_adapter.backfill_gap = AsyncMock(return_value=bw_rows)  # type: ignore[method-assign]

    assert await worker.handle_tcp_reconnect_gap(120.0, aoi) == 0
    assert worker.barentswatch_adapter.backfill_gap.await_count == 0
    assert repo.list_alerts(unacked_only=True, category="system_health") == []

    count_400 = await worker.handle_tcp_reconnect_gap(400.0, aoi)
    assert count_400 == 2
    assert worker.barentswatch_adapter.backfill_gap.await_count == 1
    assert repo.list_alerts(unacked_only=True, category="system_health") == []

    # Advance backfill timestamps past 30s throttle so gap >600s ingests and also emits warning alert
    worker.barentswatch_adapter.backfill_gap = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            {"ts_utc": t0 + timedelta(minutes=10), "mmsi": 257444003, "lat": 68.44, "lon": 17.43, "ais_class": "A"}
        ]
    )
    count_700 = await worker.handle_tcp_reconnect_gap(700.0, aoi)
    assert count_700 == 1
    alerts = repo.list_alerts(unacked_only=True, category="system_health")
    assert len(alerts) == 1 and alerts[0].severity == "warning"

    # BarentsWatchAdapter HTTP backfill_gap OAuth2 + JSON parsing test (via mocked httpx transport)
    def _bw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/connect/token"):
            return httpx.Response(200, json={"access_token": "bw-tok-123", "expires_in": 3600})
        assert request.headers["Authorization"] == "Bearer bw-tok-123"
        return httpx.Response(
            200,
            json=[
                {
                    "mmsi": 257555001,
                    "msgtime": "2026-12-10T12:15:00Z",
                    "latitude": 68.44,
                    "longitude": 17.43,
                    "speedOverGround": 7.5,
                    "courseOverGround": 120.0,
                }
            ],
        )

    bw_settings = tmp_settings.model_copy(
        update={"barentswatch_client_id": "cid", "barentswatch_client_secret": "csec"}
    )
    bw_client = httpx.AsyncClient(transport=httpx.MockTransport(_bw_handler))
    try:
        bw = BarentsWatchAdapter(bw_settings, http_client=bw_client)
        fetched = await bw.backfill_gap(aoi.bbox, "2026-12-10T12:00:00Z", "2026-12-10T12:30:00Z")
        assert len(fetched) == 1 and fetched[0]["mmsi"] == 257555001
    finally:
        await bw_client.aclose()

    # /health and /ws ring-buffer smoke check
    app = worker.create_health_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ring_buffer_size"] >= 2

        with client.websocket_connect("/ws") as ws:
            first_msg = ws.receive_json()
            assert first_msg["domain"] in ("ais", "adsb")
