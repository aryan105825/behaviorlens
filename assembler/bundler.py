"""
assembler/bundler.py
─────────────────────
Context Bundle Builder

Consumes extracted-frames messages from Redis Streams.
For each extraction result, pairs the frame list with the original SDK event
from the Redis event cache, validates sync state, and publishes a ContextBundle
to the context-bundles stream for the inference engine to consume.

Bundles with FAILED sync state are quarantined (not forwarded) per ADR-001.

Run: python -m assembler.bundler
"""

from __future__ import annotations

import json
import os
import time
import uuid

import redis
import structlog

from validator.schemas import (
    ContextBundle,
    SDKEvent,
    SyncState,
    TriggerEvent,
    VideoFrame,
)

logger = structlog.get_logger(__name__)


# ─────────────────────────────────────────────
# Event cache — look up original SDK events
# ─────────────────────────────────────────────

class EventCache:
    """
    Caches recent SDK events in Redis so the bundler can pair them
    with their extracted frames.

    consumer.py publishes extraction requests but doesn't re-publish the
    full SDK event, so the bundler fetches from this cache.
    """

    def __init__(self) -> None:
        self._redis = None
        self._local: dict[str, dict] = {}

    def _r(self):
        if self._redis is not None:
            return self._redis
        try:
            url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
            self._redis = redis.from_url(url, decode_responses=True)
            self._redis.ping()
        except Exception as exc:
            logger.warning("EventCache Redis unavailable, using local dict", error=str(exc))
            self._redis = None
        return self._redis

    def store(self, event: dict) -> None:
        key = f"event:{event['session_id']}:{event['event_id']}"
        r = self._r()
        if r:
            try:
                r.setex(key, 3600, json.dumps(event))
                return
            except Exception:
                pass
        self._local[key] = event

    def get(self, session_id: str, event_id: str) -> dict | None:
        key = f"event:{session_id}:{event_id}"
        r = self._r()
        if r:
            try:
                raw = r.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        return self._local.get(key)

    def get_sync_state(self, session_id: str) -> SyncState:
        key = f"sync:offset:{session_id}"
        r = self._r()
        if r:
            try:
                raw = r.get(key)
                if raw:
                    data = json.loads(raw)
                    return SyncState(data.get("sync_state", SyncState.VERIFIED.value))
            except Exception:
                pass
        return SyncState.VERIFIED


# ─────────────────────────────────────────────
# Redis Streams helpers
# ─────────────────────────────────────────────

def _ensure_group(r: redis.Redis, stream: str, group: str) -> None:
    """Create consumer group if it doesn't already exist."""
    try:
        r.xgroup_create(stream, group, id="0", mkstream=True)
    except redis.exceptions.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


# ─────────────────────────────────────────────
# Bundler main loop
# ─────────────────────────────────────────────

def run_bundler() -> None:
    redis_url      = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    frames_stream  = os.getenv("REDIS_STREAM_FRAMES",   "extracted-frames")
    bundles_stream = os.getenv("REDIS_STREAM_BUNDLES",  "context-bundles")
    group_id       = os.getenv("REDIS_GROUP_ID_ASSEMBLER", "assembler")
    consumer_name  = f"bundler-{os.getpid()}"
    block_ms       = int(os.getenv("REDIS_BLOCK_MS", "5000"))
    batch_size     = int(os.getenv("REDIS_BATCH_SIZE", "10"))

    r = redis.from_url(redis_url, decode_responses=True)

    _ensure_group(r, frames_stream,  group_id)
    _ensure_group(r, bundles_stream, group_id)

    cache = EventCache()

    logger.info(
        "Bundler started",
        redis_url=redis_url,
        frames_stream=frames_stream,
        bundles_stream=bundles_stream,
    )

    while True:
        results = r.xreadgroup(
            groupname=group_id,
            consumername=consumer_name,
            streams={frames_stream: ">"},
            count=batch_size,
            block=block_ms,
        )

        if not results:
            continue

        for _stream, messages in results:
            for msg_id, fields in messages:
                try:
                    extraction = json.loads(fields["data"])
                except Exception as exc:
                    logger.error("Failed to parse extraction message", msg_id=msg_id, error=str(exc))
                    r.xack(frames_stream, group_id, msg_id)
                    continue

                session_id        = extraction.get("session_id", "")
                trigger_event_id  = extraction.get("trigger_event_id", "")
                trigger_event_type = extraction.get("trigger_event_type", "")
                trigger_ts        = extraction.get("trigger_timestamp_ms", int(time.time() * 1000))
                frames_raw        = extraction.get("frames", [])

                # Retrieve original SDK event from cache
                sdk_event_dict = cache.get(session_id, trigger_event_id)
                if sdk_event_dict is None:
                    # Synthesise a minimal event from extraction metadata (best-effort)
                    sdk_event_dict = {
                        "event_id":              trigger_event_id,
                        "session_id":            session_id,
                        "event_type":            trigger_event_type,
                        "client_timestamp_ms":   trigger_ts,
                        "server_timestamp_ms":   trigger_ts,
                        "corrected_timestamp_ms": trigger_ts,
                    }
                    logger.warning(
                        "SDK event not in cache — using extraction metadata",
                        session_id=session_id,
                        event_id=trigger_event_id,
                    )

                sync_state = cache.get_sync_state(session_id)

                if sync_state == SyncState.FAILED:
                    logger.warning(
                        "Bundle quarantined — FAILED sync state",
                        session_id=session_id,
                        event_id=trigger_event_id,
                    )
                    r.xack(frames_stream, group_id, msg_id)
                    continue

                try:
                    sdk_event = SDKEvent(**sdk_event_dict)
                except Exception as exc:
                    logger.error("SDKEvent validation failed", error=str(exc))
                    r.xack(frames_stream, group_id, msg_id)
                    continue

                try:
                    video_frames = [
                        VideoFrame(
                            frame_path=f["frame_path"],
                            frame_timestamp_ms=f["frame_timestamp_ms"],
                            offset_from_event_ms=f["offset_from_event_ms"],
                        )
                        for f in frames_raw
                    ]
                except Exception as exc:
                    logger.error("VideoFrame construction failed", error=str(exc))
                    r.xack(frames_stream, group_id, msg_id)
                    continue

                try:
                    bundle = ContextBundle(
                        bundle_id=str(uuid.uuid4()),
                        session_id=session_id,
                        trigger_event=sdk_event,
                        frames=video_frames,
                        sync_state=sync_state,
                        created_at_ms=int(time.time() * 1000),
                    )
                except Exception as exc:
                    logger.error("ContextBundle validation failed", error=str(exc))
                    r.xack(frames_stream, group_id, msg_id)
                    continue

                try:
                    # payload key matches what router.py expects: raw["payload"]
                    r.xadd(bundles_stream, {"payload": json.dumps(bundle.model_dump())})
                    r.xack(frames_stream, group_id, msg_id)
                    logger.info(
                        "Bundle published",
                        bundle_id=bundle.bundle_id,
                        session_id=session_id,
                        frames=len(video_frames),
                        sync_state=sync_state.value,
                    )
                except Exception as exc:
                    logger.error("Failed to publish bundle", error=str(exc))
                    # Do NOT ack — stays pending for retry


if __name__ == "__main__":
    run_bundler()