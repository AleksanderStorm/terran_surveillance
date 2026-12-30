"""Live traffic collector-worker orchestrating license-gated adapters, thinning, staging, and /health + /ws."""

from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from terran.config import Settings, is_tier_allowed
from terran.db.repositories import (
    AircraftRecord,
    AoiRecord,
    CollectorStateRecord,
    TerranRepository,
    VesselRecord,
)
from terran.traffic.adapters.adsb import AdsbFiAdapter, AdsbLolAdapter, LocalRtlSdrAdapter
from terran.traffic.adapters.ais_nordic import (
    BarentsWatchAdapter,
    DigitrafficMqttAdapter,
    KystverketTcpAdapter,
)
from terran.traffic.adapters.base import TrafficAdapter
from terran.traffic.normalize import normalize_adsb_record, normalize_ais_record
from terran.traffic.staging import StagingBuffer
from terran.traffic.thinner import StatefulTrackThinner

logger = logging.getLogger(__name__)

__all__ = ["CollectorWorker"]

_TCP_BACKFILL_THRESHOLD_S: float = 300.0
_TCP_ALERT_THRESHOLD_S: float = 600.0


def _utc_now_iso(now_utc: datetime | None = None) -> str:
    dt = datetime.now(UTC) if now_utc is None else (now_utc.replace(tzinfo=UTC) if now_utc.tzinfo is None else now_utc)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class CollectorWorker:
    """24/7 traffic collector orchestrator enforcing license policy, thinning, staging, and TCP gap backfill."""

    def __init__(
        self,
        settings: Settings,
        repo: TerranRepository,
        *,
        adapters: list[TrafficAdapter] | None = None,
        ring_buffer_size: int = 500,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.thinner = StatefulTrackThinner()
        self.live_ring_buffer: deque[dict[str, Any]] = deque(maxlen=max(1, int(ring_buffer_size)))
        self._buffers: dict[tuple[str, str], StagingBuffer] = {}
        self._flushed_totals: dict[str, int] = {}

        if adapters is not None:
            self.adapters: list[TrafficAdapter] = list(adapters)
            bw = next((a for a in self.adapters if isinstance(a, BarentsWatchAdapter)), None)
            self.barentswatch_adapter = bw if bw is not None else BarentsWatchAdapter(settings)
            tcp = next((a for a in self.adapters if isinstance(a, KystverketTcpAdapter)), None)
            self.kystverket_adapter = tcp if tcp is not None else KystverketTcpAdapter(settings)
        else:
            self.kystverket_adapter = KystverketTcpAdapter(settings)
            self.barentswatch_adapter = BarentsWatchAdapter(settings)
            self.adapters = [
                self.kystverket_adapter,
                self.barentswatch_adapter,
                DigitrafficMqttAdapter(settings),
                AdsbLolAdapter(settings),
                AdsbFiAdapter(settings),
                LocalRtlSdrAdapter(settings),
            ]

    def _buffer_for(self, domain: Literal["ais", "adsb"], adapter_name: str) -> StagingBuffer:
        key = (domain, adapter_name)
        buf = self._buffers.get(key)
        if buf is None:
            buf = StagingBuffer(self.settings, domain, adapter_name)
            self._buffers[key] = buf
        return buf

    def select_enabled_adapters(self) -> list[TrafficAdapter]:
        """Filter configured adapters by TERRAN_LICENSE_PROFILE and record status in SQLite `collector_state`."""
        now_iso = _utc_now_iso()
        enabled: list[TrafficAdapter] = []

        for adapter in self.adapters:
            allowed = is_tier_allowed(adapter.license_tier, self.settings.license_profile)
            buf = self._buffers.get((adapter.domain, adapter.adapter_name))
            buffered = buf.buffered_count if buf is not None else 0
            flushed_total = self._flushed_totals.get(adapter.adapter_name, 0)

            if allowed:
                enabled.append(adapter)
                status: Literal["running", "disabled_by_license"] = "running"
            else:
                status = "disabled_by_license"

            self.repo.upsert_collector_state(
                CollectorStateRecord(
                    adapter_name=adapter.adapter_name,
                    license_tier=adapter.license_tier,
                    status=status,
                    last_heartbeat_at=now_iso,
                    rows_buffered=buffered,
                    rows_flushed_total=flushed_total,
                    last_error=None,
                )
            )
        return enabled

    def record_static_vessel(self, vessel: VesselRecord) -> None:
        """Persist a decoded AIS Msg 5/24 static metadata record into SQLite `vessel_registry`."""
        self.repo.upsert_vessel(vessel)

    def process_position(
        self,
        domain: Literal["ais", "adsb"],
        raw: dict[str, Any],
        adapter: TrafficAdapter,
    ) -> bool:
        """Normalize, thin, stage, update registries, and publish one live position event.

        Returns True iff the position was accepted and staged.
        """
        if not is_tier_allowed(adapter.license_tier, self.settings.license_profile):
            return False

        if domain == "ais":
            norm = normalize_ais_record(
                raw,
                source_adapter=adapter.adapter_name,
                license_tier=adapter.license_tier,
                privacy_filtered_source=adapter.privacy_filtered_source,
                strip_private_class_b=self.settings.strip_private_class_b,
            )
        elif domain == "adsb":
            norm = normalize_adsb_record(
                raw,
                source_adapter=adapter.adapter_name,
                license_tier=adapter.license_tier,
            )
        else:
            raise ValueError(f"Unsupported domain: {domain!r}")

        if norm is None:
            return False

        emit, anomaly = self.thinner.should_emit(domain, norm)
        if not emit:
            return False

        if anomaly:
            norm["gnss_anomaly_flag"] = True

        buf = self._buffer_for(domain, adapter.adapter_name)
        buf.append(norm)

        ts_iso = _utc_now_iso(norm["ts_utc"])
        if domain == "ais":
            if any(
                norm.get(f) is not None
                for f in ("imo", "vessel_name", "ship_type_code", "length_m", "draught_m")
            ):
                self.repo.upsert_vessel(
                    VesselRecord(
                        mmsi=int(norm["mmsi"]),
                        imo=norm.get("imo"),
                        vessel_name=norm.get("vessel_name"),
                        ship_type_code=norm.get("ship_type_code"),
                        ais_class=norm["ais_class"],
                        length_m=norm.get("length_m"),
                        draught_m=norm.get("draught_m"),
                        source_adapter=adapter.adapter_name,
                        updated_at=ts_iso,
                    )
                )
            live_event: dict[str, Any] = {
                "domain": "ais",
                "entity_id": str(norm["mmsi"]),
                "mmsi": int(norm["mmsi"]),
                "ts_utc": ts_iso,
                "lon": float(norm["lon"]),
                "lat": float(norm["lat"]),
                "sog_mps": norm.get("sog_mps"),
                "cog_deg": norm.get("cog_deg"),
                "source_adapter": adapter.adapter_name,
                "license_tier": norm["license_tier"],
            }
        else:
            if (
                any(norm.get(f) is not None for f in ("registration", "aircraft_type", "category"))
                or norm.get("is_military_hint")
            ):
                self.repo.upsert_aircraft(
                    AircraftRecord(
                        icao24=str(norm["icao24"]),
                        registration=norm.get("registration"),
                        aircraft_type=norm.get("aircraft_type"),
                        category=norm.get("category"),
                        is_military_hint=int(bool(norm.get("is_military_hint", False))),
                        source_adapter=adapter.adapter_name,
                        updated_at=ts_iso,
                    )
                )
            live_event = {
                "domain": "adsb",
                "entity_id": str(norm["icao24"]),
                "icao24": str(norm["icao24"]),
                "ts_utc": ts_iso,
                "lon": float(norm["lon"]),
                "lat": float(norm["lat"]),
                "on_ground": bool(norm["on_ground"]),
                "alt_baro_m": norm.get("alt_baro_m"),
                "source_adapter": adapter.adapter_name,
                "license_tier": norm["license_tier"],
            }

        self.live_ring_buffer.append(live_event)
        return True

    def flush_all(self, now_utc: datetime | None = None) -> dict[str, Path | None]:
        """Flush all staging buffers to disk and update SQLite `collector_state` counters."""
        now_dt = datetime.now(UTC) if now_utc is None else now_utc
        now_iso = _utc_now_iso(now_dt)
        flushed: dict[str, Path | None] = {}
        adapters_by_name = {a.adapter_name: a for a in self.adapters}

        for (_domain, adapter_name), buf in self._buffers.items():
            pending = buf.buffered_count
            out_path = buf.flush(now_utc=now_dt)
            flushed[adapter_name] = out_path
            if out_path is not None and out_path.suffix == ".parquet":
                self._flushed_totals[adapter_name] = self._flushed_totals.get(adapter_name, 0) + pending
            adapter = adapters_by_name.get(adapter_name)
            if adapter is not None:
                self.repo.upsert_collector_state(
                    CollectorStateRecord(
                        adapter_name=adapter_name,
                        license_tier=adapter.license_tier,
                        status="running",
                        last_heartbeat_at=now_iso,
                        last_flush_at=now_iso if out_path is not None else None,
                        rows_buffered=buf.buffered_count,
                        rows_flushed_total=self._flushed_totals.get(adapter_name, 0),
                        last_error=None,
                    )
                )
        return flushed

    async def handle_tcp_reconnect_gap(
        self,
        down_seconds: float,
        aoi: AoiRecord,
        *,
        now_utc: datetime | None = None,
    ) -> int:
        """Handle Kystverket TCP outage: backfill via BarentsWatch if >300 s and alert if >600 s (Spec §11.2)."""
        end_dt = datetime.now(UTC) if now_utc is None else now_utc.astimezone(UTC)
        now_iso = _utc_now_iso(end_dt)

        if down_seconds > _TCP_ALERT_THRESHOLD_S:
            self.repo.create_alert(
                "system_health",
                "warning",
                f"Kystverket AIS TCP feed disconnected for {down_seconds:.0f}s (>600s threshold).",
                aoi_id=aoi.aoi_id,
                details={
                    "adapter_name": self.kystverket_adapter.adapter_name,
                    "down_seconds": round(float(down_seconds), 1),
                    "aoi_slug": aoi.slug,
                },
            )
            self.repo.upsert_collector_state(
                CollectorStateRecord(
                    adapter_name=self.kystverket_adapter.adapter_name,
                    license_tier=self.kystverket_adapter.license_tier,
                    status="degraded",
                    last_heartbeat_at=now_iso,
                    rows_buffered=self._buffer_for("ais", self.kystverket_adapter.adapter_name).buffered_count,
                    rows_flushed_total=self._flushed_totals.get(self.kystverket_adapter.adapter_name, 0),
                    last_error=f"TCP outage {down_seconds:.0f}s",
                )
            )

        if down_seconds <= _TCP_BACKFILL_THRESHOLD_S:
            return 0

        if not is_tier_allowed(self.barentswatch_adapter.license_tier, self.settings.license_profile):
            return 0

        start_dt = end_dt - timedelta(seconds=down_seconds)
        rows = await self.barentswatch_adapter.backfill_gap(
            aoi.bbox,
            _utc_now_iso(start_dt),
            now_iso,
        )
        ingested = 0
        for raw_row in rows:
            if self.process_position("ais", raw_row, self.barentswatch_adapter):
                ingested += 1
        return ingested

    def create_health_app(self) -> FastAPI:
        """Create the internal `:8090` FastAPI service exposing `/health` and ring-buffer `/ws`."""
        app = FastAPI(title="Terran Collector Worker", version="0.1.0")
        worker = self

        @app.get("/health")
        def get_health() -> dict[str, Any]:
            states = [s.model_dump() for s in worker.repo.list_collector_states()]
            return {
                "status": "ok",
                "license_profile": worker.settings.license_profile.value,
                "ring_buffer_size": len(worker.live_ring_buffer),
                "adapters": states,
            }

        @app.websocket("/ws")
        async def live_traffic_ws(websocket: WebSocket) -> None:
            await websocket.accept()
            try:
                snapshot = list(worker.live_ring_buffer)
                if snapshot:
                    for item in snapshot:
                        await websocket.send_json(item)
                else:
                    await websocket.send_json({"type": "heartbeat", "ring_buffer_size": 0})
                while True:
                    await websocket.receive_text()
            except WebSocketDisconnect:
                return

        return app


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    from terran.db.sqlite import init_sqlite_db

    runtime_settings = Settings()
    runtime_settings.ensure_data_dirs()
    runtime_repo = TerranRepository(init_sqlite_db(runtime_settings.sqlite_path))
    runtime_worker = CollectorWorker(runtime_settings, runtime_repo)
    runtime_worker.select_enabled_adapters()
    uvicorn.run(runtime_worker.create_health_app(), host="0.0.0.0", port=8090)
