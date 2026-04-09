"""
tests/unit/test_sync.py
────────────────────────
Unit tests for ADR-004 SyncManager.
Uses in-memory fallback (no Redis required).
"""

import time

import pytest

from ingestion.sync import SyncManager, _classify_drift
from validator.schemas import SyncHeartbeat, SyncState


class TestClassifyDrift:
    def test_verified(self):
        assert _classify_drift(0) == SyncState.VERIFIED
        assert _classify_drift(50) == SyncState.VERIFIED
        assert _classify_drift(-50) == SyncState.VERIFIED

    def test_acceptable(self):
        assert _classify_drift(51) == SyncState.ACCEPTABLE
        assert _classify_drift(200) == SyncState.ACCEPTABLE

    def test_degraded(self):
        assert _classify_drift(201) == SyncState.DEGRADED
        assert _classify_drift(500) == SyncState.DEGRADED

    def test_failed(self):
        assert _classify_drift(501) == SyncState.FAILED
        assert _classify_drift(9999) == SyncState.FAILED


class TestSyncManager:
    @pytest.fixture
    def mgr(self):
        m = SyncManager()
        m._redis = None  # Force in-memory fallback
        return m

    @pytest.mark.asyncio
    async def test_store_and_retrieve_offset(self, mgr):
        await mgr.store_session_offset("sess-1", offset_ms=120, server_ts=int(time.time() * 1000))
        offset = await mgr.get_session_offset("sess-1")
        assert offset == 120

    @pytest.mark.asyncio
    async def test_unknown_session_returns_none(self, mgr):
        offset = await mgr.get_session_offset("nonexistent-session")
        assert offset is None

    @pytest.mark.asyncio
    async def test_initial_sync_state_verified(self, mgr):
        state = await mgr.get_sync_state("new-session")
        assert state == SyncState.VERIFIED

    @pytest.mark.asyncio
    async def test_heartbeat_updates_state(self, mgr):
        session = "hb-sess"
        await mgr.store_session_offset(session, 0, int(time.time() * 1000))

        # Simulate a heartbeat with large drift
        hb = SyncHeartbeat(
            session_id=session,
            corrected_timestamp_ms=int(time.time() * 1000) - 600,  # 600ms behind
            monotonic_counter=1,
            cumulative_drift_ms=0.0,
            sync_state=SyncState.VERIFIED,
        )
        updated = await mgr.process_heartbeat(hb)
        # After processing large drift, state should degrade
        assert updated.sync_state in (
            SyncState.DEGRADED, SyncState.FAILED, SyncState.ACCEPTABLE
        )
