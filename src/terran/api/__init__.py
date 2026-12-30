"""FastAPI backend, GeoArrow IPC track serializer, APScheduler jobs, and disk watchdog."""

from __future__ import annotations

from terran.api.app import create_app
from terran.api.arrow_tracks import build_tracks_arrow_ipc
from terran.api.scheduler import (
    DiskWatchdogResult,
    build_scheduler,
    dispatch_alert_webhook,
    hydrate_evicted_slice,
    run_disk_watchdog,
)

__all__ = [
    "DiskWatchdogResult",
    "build_scheduler",
    "build_tracks_arrow_ipc",
    "create_app",
    "dispatch_alert_webhook",
    "hydrate_evicted_slice",
    "run_disk_watchdog",
]
