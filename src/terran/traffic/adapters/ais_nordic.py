"""Nordic maritime AIS adapters: Kystverket TCP, BarentsWatch API, and Digitraffic MQTT (Spec §6.2 & §6.6)."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
import pyais
from pyais.messages import NMEAMessage

from terran.config import LicenseTier, Settings
from terran.db.repositories import VesselRecord
from terran.traffic.normalize import normalize_ais_record

logger = logging.getLogger(__name__)

__all__ = [
    "BarentsWatchAdapter",
    "DigitrafficMqttAdapter",
    "KystverketTcpAdapter",
    "parse_nmea_aivdm_line",
]

_POSITION_MSG_TYPES = frozenset({1, 2, 3, 18, 27})
_STATIC_MSG_TYPES = frozenset({5, 24})


def _utc_dt(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _clean_ais_text(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).replace("@", "").strip()
    return cleaned if cleaned else None


def _decode_ais_parts(
    parts: list[str],
    now_utc: datetime,
) -> tuple[dict[str, Any] | None, VesselRecord | None]:
    try:
        decoded = pyais.decode(*parts)
    except Exception:
        return (None, None)

    data = decoded.asdict()
    msg_type = int(data.get("msg_type", -1))
    mmsi_raw = data.get("mmsi")
    if mmsi_raw is None:
        return (None, None)
    try:
        mmsi = int(mmsi_raw)
    except (TypeError, ValueError):
        return (None, None)
    if mmsi <= 0:
        return (None, None)

    ts = _utc_dt(now_utc)
    if msg_type in _POSITION_MSG_TYPES:
        ais_class = "A" if msg_type in (1, 2, 3) else ("B" if msg_type == 18 else "SAT")
        status_raw = data.get("status")
        nav_status = int(status_raw) if status_raw is not None else None
        pos: dict[str, Any] = {
            "ts_utc": ts,
            "mmsi": mmsi,
            "lat": data.get("lat"),
            "lon": data.get("lon"),
            "ais_class": ais_class,
            "sog_kn": data.get("speed"),
            "cog_deg": data.get("course"),
            "heading_deg": data.get("heading"),
            "rot_deg_min": data.get("turn"),
            "nav_status": nav_status,
        }
        return (pos, None)

    if msg_type in _STATIC_MSG_TYPES:
        ais_class_lit: Literal["A", "B"] = "A" if msg_type == 5 else "B"
        imo_raw = data.get("imo")
        imo = int(imo_raw) if imo_raw is not None and int(imo_raw) > 0 else None

        ship_type_raw = data.get("ship_type")
        ship_type = int(ship_type_raw) if ship_type_raw is not None and int(ship_type_raw) > 0 else None

        vessel_name = _clean_ais_text(data.get("shipname"))

        to_bow = data.get("to_bow")
        to_stern = data.get("to_stern")
        length_m: float | None = None
        if to_bow is not None and to_stern is not None:
            total_len = float(to_bow) + float(to_stern)
            if total_len > 0.0:
                length_m = total_len

        draught_raw = data.get("draught")
        draught_m: float | None = None
        if draught_raw is not None:
            d_val = float(draught_raw)
            if d_val > 0.0:
                draught_m = d_val

        vessel = VesselRecord(
            mmsi=mmsi,
            imo=imo,
            vessel_name=vessel_name,
            ship_type_code=ship_type,
            ais_class=ais_class_lit,
            length_m=length_m,
            draught_m=draught_m,
            source_adapter="kystverket_msg5" if msg_type == 5 else "kystverket_msg24",
            updated_at=ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        return (None, vessel)

    return (None, None)


def parse_nmea_aivdm_line(
    line: str,
    now_utc: datetime,
) -> tuple[dict[str, Any] | None, VesselRecord | None]:
    """Decode an IEC 62320-1 / NMEA !AIVDM sentence (Msg 1/2/3/18/27 -> position, Msg 5/24 -> VesselRecord)."""
    if not line or ("!AIVDM" not in line and "!AIVDO" not in line):
        return (None, None)

    parts = [segment.strip() for segment in line.splitlines() if segment.strip()]
    if not parts:
        return (None, None)

    return _decode_ais_parts(parts, now_utc)


class KystverketTcpAdapter:
    """Live Kystverket open AIS TCP feed adapter (153.44.253.27:5631, NLOD 2.0 PERMISSIVE)."""

    DEFAULT_HOST: str = "153.44.253.27"
    DEFAULT_PORT: int = 5631

    adapter_name: str = "kystverket_tcp"
    domain: Literal["ais", "adsb"] = "ais"
    license_tier: LicenseTier = LicenseTier.PERMISSIVE
    privacy_filtered_source: bool = True

    def __init__(
        self,
        settings: Settings,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        min_backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
    ) -> None:
        self.settings = settings
        self.host = host
        self.port = int(port)
        self.min_backoff_s = float(min_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self._multipart_buffer: dict[tuple[str, int | None, int], dict[int, str]] = {}

    def next_backoff_s(self, attempt: int) -> float:
        """Compute exponential reconnect backoff capped at max_backoff_s (2 s -> 60 s)."""
        return min(self.max_backoff_s, self.min_backoff_s * (2 ** max(0, int(attempt))))

    def feed_line(
        self,
        line: str,
        now_utc: datetime,
    ) -> tuple[dict[str, Any] | None, VesselRecord | None]:
        """Process one incoming TCP NMEA line, buffering multi-part Msg 5 fragments until complete."""
        stripped = line.strip()
        if not stripped or ("!AIVDM" not in stripped and "!AIVDO" not in stripped):
            return (None, None)
        try:
            nmea = NMEAMessage.from_string(stripped)
        except Exception:
            return (None, None)

        if nmea.frag_cnt <= 1:
            return parse_nmea_aivdm_line(stripped, now_utc)

        key = (str(nmea.channel), nmea.seq_id, int(nmea.frag_cnt))
        bucket = self._multipart_buffer.setdefault(key, {})
        bucket[int(nmea.frag_num)] = stripped
        if len(bucket) < nmea.frag_cnt:
            if len(self._multipart_buffer) > 4096:
                self._multipart_buffer.clear()
            return (None, None)

        ordered_parts = [bucket[idx] for idx in range(1, nmea.frag_cnt + 1) if idx in bucket]
        self._multipart_buffer.pop(key, None)
        if len(ordered_parts) != nmea.frag_cnt:
            return (None, None)
        return _decode_ais_parts(ordered_parts, now_utc)


class BarentsWatchAdapter:
    """BarentsWatch OAuth2 AIS adapter for TCP outage gap backfill (NLOD 2.0 PERMISSIVE)."""

    TOKEN_URL: str = "https://id.barentswatch.no/connect/token"
    HISTORIC_AREA_URL: str = "https://historic.ais.barentswatch.no/v1/historic/tracks"

    adapter_name: str = "barentswatch"
    domain: Literal["ais", "adsb"] = "ais"
    license_tier: LicenseTier = LicenseTier.PERMISSIVE
    privacy_filtered_source: bool = True

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._http_client = http_client
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    async def get_access_token(self, client: httpx.AsyncClient) -> str:
        """Obtain or reuse an OAuth2 client_credentials bearer token with scope=ais."""
        now = time.monotonic()
        if self._access_token and now < self._token_expires_at:
            return self._access_token

        if not self.settings.barentswatch_client_id or not self.settings.barentswatch_client_secret:
            raise RuntimeError(
                "BarentsWatch credentials (TERRAN_BARENTSWATCH_CLIENT_ID / SECRET) are not configured."
            )

        resp = await client.post(
            self.TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "scope": "ais",
                "client_id": self.settings.barentswatch_client_id,
                "client_secret": self.settings.barentswatch_client_secret,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        resp.raise_for_status()
        payload = resp.json()
        token = str(payload["access_token"])
        expires_in = float(payload.get("expires_in", 3600))
        self._access_token = token
        self._token_expires_at = now + max(60.0, expires_in - 60.0)
        return token

    async def backfill_gap(
        self,
        bbox: tuple[float, float, float, float],
        start_utc: str,
        end_utc: str,
    ) -> list[dict[str, Any]]:
        """Backfill AIS positions inside bbox over [start_utc, end_utc] from BarentsWatch 14-day history."""
        min_lon, min_lat, max_lon, max_lat = bbox
        geometry_geojson = {
            "type": "Polygon",
            "coordinates": [
                [
                    [min_lon, min_lat],
                    [max_lon, min_lat],
                    [max_lon, max_lat],
                    [min_lon, max_lat],
                    [min_lon, min_lat],
                ]
            ],
        }

        owns_client = self._http_client is None
        client = self._http_client if self._http_client is not None else httpx.AsyncClient(timeout=30.0)
        try:
            token = await self.get_access_token(client)
            resp = await client.post(
                self.HISTORIC_AREA_URL,
                json={
                    "fromDate": start_utc,
                    "toDate": end_utc,
                    "geometry": geometry_geojson,
                },
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
            )
            resp.raise_for_status()
            raw_items = resp.json()
        finally:
            if owns_client:
                await client.aclose()

        if not isinstance(raw_items, list):
            return []

        results: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            results.append(
                {
                    "ts_utc": item.get("msgtime") or item.get("dateTimeUtc") or item.get("ts_utc"),
                    "mmsi": item.get("mmsi"),
                    "imo": item.get("imo"),
                    "vessel_name": item.get("name") or item.get("vessel_name"),
                    "ship_type_code": item.get("shipType") if "shipType" in item else item.get("ship_type_code"),
                    "ais_class": item.get("aisClass") or item.get("ais_class") or "A",
                    "lat": item.get("latitude") if "latitude" in item else item.get("lat"),
                    "lon": item.get("longitude") if "longitude" in item else item.get("lon"),
                    "sog_kn": item.get("speedOverGround") if "speedOverGround" in item else item.get("sog"),
                    "cog_deg": item.get("courseOverGround") if "courseOverGround" in item else item.get("cog"),
                    "heading_deg": item.get("trueHeading") if "trueHeading" in item else item.get("heading"),
                    "rot_deg_min": item.get("rateOfTurn") if "rateOfTurn" in item else item.get("rot"),
                    "nav_status": item.get("navigationalStatus")
                    if "navigationalStatus" in item
                    else item.get("nav_status"),
                    "length_m": item.get("length") if "length" in item else item.get("length_m"),
                    "draught_m": item.get("draught") if "draught" in item else item.get("draught_m"),
                }
            )
        return results


class DigitrafficMqttAdapter:
    """Finnish Digitraffic Maritime MQTT/REST adapter (CC BY 4.0 PERMISSIVE, Class A only)."""

    MQTT_HOST: str = "meri.digitraffic.fi"
    MQTT_PORT: int = 443
    MQTT_WS_PATH: str = "/mqtt"

    adapter_name: str = "digitraffic"
    domain: Literal["ais", "adsb"] = "ais"
    license_tier: LicenseTier = LicenseTier.PERMISSIVE
    privacy_filtered_source: bool = True
    subscriptions: tuple[str, ...] = (
        "vessels-v2/+/location",
        "vessels-v2/+/metadata",
        "vessels-v2/status",
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_headers(self) -> dict[str, str]:
        """Return mandatory Digitraffic headers (`Accept-Encoding: gzip` + `Digitraffic-User`)."""
        return {
            "Accept-Encoding": "gzip",
            "Digitraffic-User": self.settings.digitraffic_user,
        }

    def normalize_mqtt_payload(
        self,
        topic: str,
        payload: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Normalize a Digitraffic MQTT location payload, auto-detecting ms vs s epoch timestamps."""
        if not topic or topic == "vessels-v2/status" or not isinstance(payload, dict):
            return None

        segments = topic.strip("/").split("/")
        if len(segments) < 3 or segments[-1] != "location":
            return None

        mmsi: Any = payload.get("mmsi")
        if mmsi is None:
            mmsi = segments[1]

        ts_raw = payload.get("time")
        if ts_raw is None:
            ts_raw = payload.get("timestamp")
        if ts_raw is None:
            ts_raw = payload.get("timestampExternal")
        if ts_raw is None:
            return None

        if isinstance(ts_raw, (int, float)) and not isinstance(ts_raw, bool):
            epoch_s = float(ts_raw) / 1000.0 if abs(float(ts_raw)) > 1e12 else float(ts_raw)
            ts_val: Any = datetime.fromtimestamp(epoch_s, tz=UTC)
        else:
            ts_val = ts_raw

        raw_pos = {
            "ts_utc": ts_val,
            "mmsi": mmsi,
            "lat": payload.get("lat"),
            "lon": payload.get("lon"),
            "ais_class": "A",
            "sog_kn": payload.get("sog"),
            "cog_deg": payload.get("cog"),
            "heading_deg": payload.get("heading"),
            "rot_deg_min": payload.get("rot"),
            "nav_status": payload.get("navStat"),
        }
        return normalize_ais_record(
            raw_pos,
            source_adapter=self.adapter_name,
            license_tier=self.license_tier,
            privacy_filtered_source=self.privacy_filtered_source,
            strip_private_class_b=self.settings.strip_private_class_b,
        )
