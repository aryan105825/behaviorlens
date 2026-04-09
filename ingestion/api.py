from __future__ import annotations
"""
ingestion/api.py
────────────────
FastAPI ingestion service — the pipeline entry point.

Responsibilities:
  1. Receive SDK event batches from browser clients
  2. Apply clock calibration offset (ADR-004 Phase 1)
  3. Publish corrected events to Redis Streams (sdk-events stream)
  4. Accept video chunk uploads and store locally (prototype) or S3 (production)
  5. Handle sync heartbeats and drift detection (ADR-004 Phase 3)
"""

import json
import os
import time
from pathlib import Path
from contextlib import asynccontextmanager

import structlog
from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Depends,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from ingestion.sync import SyncManager
from validator.schemas import (
    SDKEvent,
    ClockCalibrationRequest,
    ClockCalibrationResponse,
    SyncHeartbeat,
)

logger = structlog.get_logger(__name__)

# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
EVENTS_INGESTED    = Counter("bl_events_ingested_total", "Total SDK events ingested", ["event_type"])
EVENTS_REJECTED    = Counter("bl_events_rejected_total", "Events rejected at ingestion", ["reason"])
INGESTION_LATENCY  = Histogram("bl_ingestion_latency_ms", "Event ingestion latency in ms")
VIDEO_CHUNKS_UPLOADED = Counter("bl_video_chunks_total", "Video chunks received")

# ─────────────────────────────────────────────
# Dependencies
# ─────────────────────────────────────────────

_sync_manager: SyncManager | None = None
_redis_client = None


def get_sync_manager() -> SyncManager:
    global _sync_manager
    if _sync_manager is None:
        _sync_manager = SyncManager()
    return _sync_manager


def get_redis_client():
    """Return a shared synchronous Redis client (used for xadd in the event loop)."""
    global _redis_client
    if _redis_client is None:
        import redis
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        _redis_client = redis.from_url(redis_url, decode_responses=True)
        logger.info("Redis producer connected", redis_url=redis_url)
    return _redis_client


# ─────────────────────────────────────────────
# Startup / Shutdown (Lifespan)
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    video_dir  = os.getenv("LOCAL_VIDEO_DIR",  "./session_data/videos")
    frames_dir = os.getenv("LOCAL_FRAMES_DIR", "./session_data/frames")
    Path(video_dir).mkdir(parents=True, exist_ok=True)
    Path(frames_dir).mkdir(parents=True, exist_ok=True)
    logger.info("Ingestion service started", video_dir=video_dir)

    yield

    # Shutdown
    if _redis_client:
        _redis_client.close()
        logger.info("Redis producer closed")


# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────

app = FastAPI(
    title="BehaviorLens — Ingestion Service",
    description="Pipeline entry point: SDK events + video chunk ingestion",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.get("/health", tags=["ops"])
async def health():
    return {"status": "ok", "service": "ingestion", "timestamp_ms": int(time.time() * 1000)}


@app.get("/metrics", tags=["ops"])
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/calibrate", response_model=ClockCalibrationResponse, tags=["sync"])
async def calibrate_clock(
    req: ClockCalibrationRequest,
    sync: SyncManager = Depends(get_sync_manager),
):
    server_ts = int(time.time() * 1000)
    offset = server_ts - req.client_timestamp_ms

    await sync.store_session_offset(req.session_id, offset, server_ts)
    tolerance_ms = int(os.getenv("SYNC_TOLERANCE_MS", "50"))

    return ClockCalibrationResponse(
        session_id=req.session_id,
        server_timestamp_ms=server_ts,
        client_clock_offset_ms=offset,
        sync_tolerance_ms=tolerance_ms,
    )


@app.post("/heartbeat", response_model=SyncHeartbeat, tags=["sync"])
async def sync_heartbeat(
    hb: SyncHeartbeat,
    sync: SyncManager = Depends(get_sync_manager),
):
    return await sync.process_heartbeat(hb)


# ─────────────────────────────────────────────
# Core: Video Chunk Upload
# ─────────────────────────────────────────────

@app.post(
    "/ingest/video/{session_id}",
    status_code=status.HTTP_202_ACCEPTED,
    tags=["ingestion"],
)
async def ingest_video_chunk(
    session_id: str,
    chunk_index: int,
    file: UploadFile = File(...),
):
    """Receive video session replay chunks."""
    video_dir   = Path(os.getenv("LOCAL_VIDEO_DIR", "./session_data/videos"))
    session_dir = video_dir / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    filename = f"chunk_{chunk_index:05d}.webm"
    dest     = session_dir / filename

    content = await file.read()
    dest.write_bytes(content)

    VIDEO_CHUNKS_UPLOADED.inc()
    return {"stored": str(dest), "size_bytes": len(content), "session_id": session_id}


# ─────────────────────────────────────────────
# Query: Session Insights
# ─────────────────────────────────────────────

@app.get("/session/{session_id}/insights", tags=["query"])
async def get_session_insights(session_id: str):
    """Retrieve all processed insights for a session from PostgreSQL."""
    import asyncpg  # type: ignore

    db_url = (
        f"postgresql://{os.getenv('POSTGRES_USER', 'bl_user')}:"
        f"{os.getenv('POSTGRES_PASSWORD', 'bl_pass_local')}@"
        f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
        f"{os.getenv('POSTGRES_PORT', '5432')}/"
        f"{os.getenv('POSTGRES_DB', 'behaviorlens')}"
    )

    try:
        conn = await asyncpg.connect(db_url)
        try:
            rows = await conn.fetch(
                "SELECT * FROM session_insights WHERE session_id = $1 ORDER BY generated_at_ms DESC",
                session_id,
            )
        except asyncpg.exceptions.UndefinedTableError:
            rows = []
        await conn.close()

        insights = []
        for r in rows:
            row_dict = dict(r)
            if isinstance(row_dict.get("payload"), str):
                row_dict["payload"] = json.loads(row_dict["payload"])
            insights.append(row_dict)

        return {"session_id": session_id, "insights": insights}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ─────────────────────────────────────────────
# Core: Event Ingestion
# ─────────────────────────────────────────────

@app.post("/ingest/events", status_code=status.HTTP_202_ACCEPTED, tags=["ingestion"])
async def ingest_events(
    events: list[SDKEvent],
    sync: SyncManager = Depends(get_sync_manager),
    r=Depends(get_redis_client),
):
    if not events:
        raise HTTPException(status_code=400, detail="Empty event batch")

    events_stream = os.getenv("REDIS_STREAM_EVENTS", "sdk-events")
    accepted, rejected = [], []
    t0 = time.monotonic()

    for event in events:
        try:
            event.server_timestamp_ms = int(time.time() * 1000)
            offset = await sync.get_session_offset(event.session_id)

            if offset is not None:
                event.corrected_timestamp_ms = event.client_timestamp_ms + offset
            else:
                event.corrected_timestamp_ms = event.client_timestamp_ms

            # Publish to Redis Stream — sampler/consumer.py reads from here
            r.xadd(events_stream, {"data": json.dumps(event.model_dump())})

            accepted.append(event.event_id)
            EVENTS_INGESTED.labels(event_type=event.event_type.value).inc()

        except Exception as exc:
            rejected.append({"event_id": getattr(event, "event_id", "?"), "reason": str(exc)})
            EVENTS_REJECTED.labels(reason=type(exc).__name__).inc()

    INGESTION_LATENCY.observe(int((time.monotonic() - t0) * 1000))
    return {"accepted": len(accepted), "rejected": len(rejected), "rejected_details": rejected}