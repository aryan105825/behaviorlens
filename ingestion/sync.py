"""
ingestion/sync.py
─────────────────
ADR-004: Timestamp Synchronisation — SyncManager

Responsibilities:
  Phase 1 — Store per-session clock calibration offset after handshake.
  Phase 3 — Process heartbeats, track cumulative drift, update SyncState.

Prototype storage: Redis (key-value, TTL-bounded per session).
Production: same interface, Redis Cluster.

Sync state transitions:
  VERIFIED    drift ≤ 50 ms
  ACCEPTABLE  51–200 ms
  DEGRADED    201–500 ms
  FAILED      > 500 ms  → bundles quarantined at assembler
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import structlog

from validator.schemas import SyncHeartbeat, SyncState

logger = structlog.get_logger(__name__)

# Drift thresholds in ms (ADR-004 §4)
_VERIFIED_MS = 50
_ACCEPTABLE_MS = 200
_DEGRADED_MS = 500

# Redis TTL — sessions expire after 2 hours of inactivity
_SESSION_TTL_S = 7200


def _classify_drift(drift_ms: float) -> SyncState:
    abs_drift = abs(drift_ms)
    if abs_drift <= _VERIFIED_MS:
        return SyncState.VERIFIED
    if abs_drift <= _ACCEPTABLE_MS:
        return SyncState.ACCEPTABLE
    if abs_drift <= _DEGRADED_MS:
        return SyncState.DEGRADED
    return SyncState.FAILED


class SyncManager:
    """
    Manages per-session clock offsets and drift state.
    Uses Redis as the backing store so all pipeline services
    share the same calibration data.
    """

    def __init__(self) -> None:
        self._redis = None
        self._fallback: dict[str, dict] = {}  # in-memory if Redis unavailable

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        try:
            import redis  # type: ignore
            url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
            self._redis = redis.from_url(url, decode_responses=True)
            self._redis.ping()
            logger.info("SyncManager connected to Redis", url=url)
        except Exception as exc:
            logger.warning(
                "Redis unavailable — SyncManager using in-memory fallback",
                error=str(exc),
            )
            self._redis = None
        return self._redis

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _key_offset(self, session_id: str) -> str:
        return f"sync:offset:{session_id}"

    def _key_heartbeat(self, session_id: str) -> str:
        return f"sync:hb:{session_id}"

    def _store(self, key: str, data: dict, ttl: int = _SESSION_TTL_S) -> None:
        r = self._get_redis()
        payload = json.dumps(data)
        if r:
            try:
                r.setex(key, ttl, payload)
                return
            except Exception as exc:
                logger.warning("Redis write failed, using fallback", error=str(exc))
        self._fallback[key] = data

    def _load(self, key: str) -> Optional[dict]:
        r = self._get_redis()
        if r:
            try:
                raw = r.get(key)
                return json.loads(raw) if raw else None
            except Exception as exc:
                logger.warning("Redis read failed, trying fallback", error=str(exc))
        return self._fallback.get(key)

    # ── Public API ────────────────────────────────────────────────────────────

    async def store_session_offset(
        self,
        session_id: str,
        offset_ms: int,
        server_ts: int,
    ) -> None:
        """Persist the clock offset after Phase 1 handshake."""
        data = {
            "offset_ms": offset_ms,
            "calibrated_at_ms": server_ts,
            "sync_state": SyncState.VERIFIED.value,
            "cumulative_drift_ms": 0.0,
        }
        self._store(self._key_offset(session_id), data)
        logger.debug(
            "Session offset stored",
            session_id=session_id,
            offset_ms=offset_ms,
        )

    async def get_session_offset(self, session_id: str) -> Optional[int]:
        """Return stored offset_ms for a session, or None if uncalibrated."""
        data = self._load(self._key_offset(session_id))
        return data["offset_ms"] if data else None

    async def get_sync_state(self, session_id: str) -> SyncState:
        """Return current sync state for a session."""
        data = self._load(self._key_offset(session_id))
        if not data:
            return SyncState.VERIFIED  # No drift data yet — assume ok
        return SyncState(data.get("sync_state", SyncState.VERIFIED.value))

    async def process_heartbeat(self, hb: SyncHeartbeat) -> SyncHeartbeat:
        """
        ADR-004 Phase 3 — update cumulative drift, reclassify sync state.
        Returns updated heartbeat with current sync_state.
        """
        server_now = int(time.time() * 1000)
        expected_ts = server_now  # ideal: client corrected ts == server now

        drift_ms = float(hb.corrected_timestamp_ms - expected_ts)

        # Load existing drift and smooth (exponential moving average, α=0.3)
        data = self._load(self._key_offset(hb.session_id)) or {}
        prev_drift = float(data.get("cumulative_drift_ms", 0.0))
        smoothed_drift = 0.7 * prev_drift + 0.3 * drift_ms

        new_state = _classify_drift(smoothed_drift)

        # Persist updated values
        data.update(
            {
                "cumulative_drift_ms": smoothed_drift,
                "sync_state": new_state.value,
                "last_heartbeat_ms": server_now,
            }
        )
        self._store(self._key_offset(hb.session_id), data)

        if new_state in (SyncState.DEGRADED, SyncState.FAILED):
            logger.warning(
                "Sync degraded",
                session_id=hb.session_id,
                drift_ms=round(smoothed_drift, 2),
                state=new_state.value,
            )

        # Return updated heartbeat
        return SyncHeartbeat(
            session_id=hb.session_id,
            corrected_timestamp_ms=hb.corrected_timestamp_ms,
            monotonic_counter=hb.monotonic_counter,
            cumulative_drift_ms=smoothed_drift,
            sync_state=new_state,
        )
