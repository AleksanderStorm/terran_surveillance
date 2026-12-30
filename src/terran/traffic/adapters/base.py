"""Base TrafficAdapter protocol and client-side rate/quota limiters (Spec §6.2–§6.3, §11.2)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime
from typing import Literal, Protocol, runtime_checkable

from terran.config import LicenseTier

__all__ = [
    "DailyQuotaTracker",
    "TokenBucket",
    "TrafficAdapter",
]


class TokenBucket:
    """Async token-bucket rate limiter protecting upstream feeds (e.g., adsb.fi <= 0.5 req/s)."""

    def __init__(
        self,
        rate_per_sec: float,
        capacity: float,
        *,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if rate_per_sec <= 0.0:
            raise ValueError(f"rate_per_sec must be > 0, got {rate_per_sec}")
        if capacity <= 0.0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self._clock = clock if clock is not None else time.monotonic
        self._sleeper = sleeper if sleeper is not None else asyncio.sleep
        self._tokens = float(capacity)
        self._last_refill = self._clock()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
            self._last_refill = now

    @property
    def available_tokens(self) -> float:
        self._refill()
        return self._tokens

    async def acquire(self, tokens: float = 1.0) -> None:
        """Wait until `tokens` are available and consume them."""
        if tokens <= 0.0:
            raise ValueError(f"tokens must be > 0, got {tokens}")
        if tokens > self.capacity:
            raise ValueError(f"Requested {tokens} tokens exceeds capacity {self.capacity}")

        async with self._lock:
            while True:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                wait_s = (tokens - self._tokens) / self.rate_per_sec
                await self._sleeper(wait_s)


class DailyQuotaTracker:
    """UTC-day request budget tracker (e.g., adsb.lol 500 keyless / 1000 adhoc / 7200 feeder)."""

    def __init__(
        self,
        daily_limit: int,
        *,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if daily_limit < 0:
            raise ValueError(f"daily_limit must be >= 0, got {daily_limit}")
        self.daily_limit = int(daily_limit)
        self._now_fn = now_fn if now_fn is not None else (lambda: datetime.now(UTC))
        self._day: date = self._utc_date(self._now_fn())
        self._used: int = 0

    @staticmethod
    def _utc_date(dt: datetime) -> date:
        aware = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return aware.date()

    def _rollover_if_needed(self, now_utc: datetime | None = None) -> None:
        today = self._utc_date(now_utc if now_utc is not None else self._now_fn())
        if today != self._day:
            self._day = today
            self._used = 0

    @property
    def used_today(self) -> int:
        self._rollover_if_needed()
        return self._used

    @property
    def remaining_today(self) -> int:
        self._rollover_if_needed()
        return max(0, self.daily_limit - self._used)

    def consume(self, count: int = 1, *, now_utc: datetime | None = None) -> bool:
        """Attempt to consume `count` daily quota units; returns False if budget would be exceeded."""
        if count <= 0:
            raise ValueError(f"count must be > 0, got {count}")
        self._rollover_if_needed(now_utc)
        if self._used + count > self.daily_limit:
            return False
        self._used += count
        return True


@runtime_checkable
class TrafficAdapter(Protocol):
    """Canonical metadata contract implemented by every live/polling traffic adapter."""

    adapter_name: str
    domain: Literal["ais", "adsb"]
    license_tier: LicenseTier
    privacy_filtered_source: bool
