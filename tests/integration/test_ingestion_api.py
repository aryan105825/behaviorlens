"""
tests/integration/test_ingestion_api.py
────────────────────────────────────────
Integration tests for the FastAPI ingestion service.
Uses httpx AsyncClient with the app directly — no running server needed.
Mocks Kafka producer and Redis to run without infrastructure.
"""
"""
tests/integration/test_ingestion_api.py
────────────────────────────────────────
Integration tests for the FastAPI ingestion service.
"""

import time
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from ingestion.api import app, get_sync_manager, get_redis_producer

@pytest.fixture
def mock_redis():
    """Patch Redis producer so tests don't need a broker."""
    producer = MagicMock()
    producer.xadd = MagicMock()
    return producer

@pytest.fixture
def mock_sync():
    """Patch SyncManager with async no-ops."""
    sync = MagicMock()
    sync.store_session_offset = AsyncMock()
    sync.get_session_offset = AsyncMock(return_value=10)
    sync.process_heartbeat = AsyncMock(side_effect=lambda hb: hb)
    return sync

@pytest.fixture(autouse=True)
def override_dependencies(mock_redis, mock_sync):
    """Override FastAPI dependencies to use our mocks."""
    app.dependency_overrides[get_redis_producer] = lambda: mock_redis
    app.dependency_overrides[get_sync_manager] = lambda: mock_sync
    yield
    app.dependency_overrides.clear()

@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c

class TestCalibration:
    @pytest.mark.asyncio
    async def test_calibrate_returns_offset(self, client, mock_sync):
        r = await client.post("/calibrate", json={
            "session_id": "sess-001",
            "client_timestamp_ms": int(time.time() * 1000),
            "sdk_version": "1.0.0",
        })
        assert r.status_code == 200
        mock_sync.store_session_offset.assert_awaited_once()

class TestEventIngestion:
    @pytest.mark.asyncio
    async def test_ingest_single_event(self, client, mock_redis):
        r = await client.post("/ingest/events", json=[{
            "event_id": str(uuid.uuid4()),
            "session_id": "sess-001",
            "event_type": "on_click",
            "client_timestamp_ms": int(time.time() * 1000),
            "url": "https://example.com/checkout",
            "metadata": {},
        }])
        assert r.status_code == 202
        assert r.json()["accepted"] == 1
        mock_redis.xadd.assert_called_once()

    @pytest.mark.asyncio
    async def test_ingest_empty_batch_rejected(self, client):
        r = await client.post("/ingest/events", json=[])
        assert r.status_code == 400

class TestHeartbeat:
    @pytest.mark.asyncio
    async def test_heartbeat_ok(self, client, mock_sync):
        r = await client.post("/heartbeat", json={
            "session_id": "sess-001",
            "corrected_timestamp_ms": int(time.time() * 1000),
            "monotonic_counter": 1,
            "cumulative_drift_ms": 0.0,
            "sync_state": "sync_verified",
        })
        assert r.status_code == 200
        mock_sync.process_heartbeat.assert_awaited_once()