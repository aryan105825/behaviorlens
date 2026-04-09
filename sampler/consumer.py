"""
sampler/consumer.py
───────────────────
ADR-002: Event-Driven Frame Sampling

Consumes SDK events from Redis Streams (replaces Kafka — prototype swap).
On receiving a trigger event, dispatches frame extraction to ffmpeg_extractor
with the appropriate window config defined in the ADR-002 trigger taxonomy.

Redis Streams gives the same ordered, consumer-group semantics as Kafka
with zero extra services (Zookeeper removed). Switch back to Kafka for
production by swapping this file with the Kafka variant and updating
REDIS_URL / KAFKA_BROKER in .env.

Run: python -m sampler.consumer
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass

import redis
import structlog

from sampler.ffmpeg_extractor import FFmpegExtractor, ExtractionRequest
from validator.schemas import TriggerEvent, SDKEvent

logger = structlog.get_logger(__name__)


# ─────────────────────────────────────────────
# ADR-002 Trigger Taxonomy
# ─────────────────────────────────────────────

@dataclass
class TriggerConfig:
    priority: str
    window_before_ms: int   # ms before event
    window_after_ms: int    # ms after event
    frame_count: int


TRIGGER_TAXONOMY: dict[TriggerEvent, TriggerConfig] = {
    TriggerEvent.ON_ERROR: TriggerConfig(
        priority="critical",
        window_before_ms=500,
        window_after_ms=500,
        frame_count=5,
    ),
    TriggerEvent.ON_RAGE_CLICK: TriggerConfig(
        priority="critical",
        window_before_ms=300,
        window_after_ms=300,
        frame_count=4,
    ),
    TriggerEvent.ON_FORM_SUBMIT: TriggerConfig(
        priority="high",
        window_before_ms=400,
        window_after_ms=400,
        frame_count=4,
    ),
    TriggerEvent.ON_PAGE_LOAD: TriggerConfig(
        priority="high",
        window_before_ms=0,
        window_after_ms=1000,
        frame_count=3,
    ),
    TriggerEvent.ON_CLICK: TriggerConfig(
        priority="medium",
        window_before_ms=200,
        window_after_ms=200,
        frame_count=3,
    ),
    TriggerEvent.ON_SCROLL_STOP: TriggerConfig(
        priority="medium",
        window_before_ms=150,
        window_after_ms=150,
        frame_count=2,
    ),
    TriggerEvent.ON_INPUT_BLUR: TriggerConfig(
        priority="low",
        window_before_ms=100,
        window_after_ms=100,
        frame_count=2,
    ),
    TriggerEvent.HEARTBEAT: TriggerConfig(
        priority="fallback",
        window_before_ms=0,
        window_after_ms=0,
        frame_count=1,
    ),
}


# ─────────────────────────────────────────────
# Deduplication Cache (in-memory, per consumer)
# Prevents burst event redundancy per ADR-002.
# ─────────────────────────────────────────────

class DeduplicationCache:
    def __init__(self, window_ms: int = 500):
        self._seen: dict[str, int] = {}
        self._window_ms = window_ms

    def is_duplicate(self, session_id: str, event_type: str, ts_ms: int) -> bool:
        key = f"{session_id}:{event_type}"
        last_ts = self._seen.get(key)
        if last_ts is not None and abs(ts_ms - last_ts) < self._window_ms:
            return True
        self._seen[key] = ts_ms
        return False

    def cleanup(self, now_ms: int) -> None:
        """Remove entries older than 10s to prevent unbounded growth."""
        stale = [k for k, ts in self._seen.items() if now_ms - ts > 10_000]
        for k in stale:
            del self._seen[k]


# ─────────────────────────────────────────────
# Redis Streams helpers
# ─────────────────────────────────────────────

def _ensure_group(r: redis.Redis, stream: str, group: str) -> None:
    """Create consumer group if it doesn't already exist."""
    try:
        r.xgroup_create(stream, group, id="$", mkstream=True)
    except redis.exceptions.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def _publish(r: redis.Redis, stream: str, payload: dict) -> None:
    """Publish a dict payload to a Redis Stream."""
    r.xadd(stream, {"data": json.dumps(payload)})


# ─────────────────────────────────────────────
# Main Consumer Loop
# ─────────────────────────────────────────────

def run_consumer() -> None:
    redis_url    = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    events_stream = os.getenv("REDIS_STREAM_EVENTS", "sdk-events")
    frames_stream = os.getenv("REDIS_STREAM_FRAMES", "extracted-frames")
    group_id      = os.getenv("REDIS_GROUP_ID", "behaviorlens")
    # Unique consumer name per process — allows horizontal scaling
    consumer_name = os.getenv("REDIS_CONSUMER_NAME", f"sampler-{uuid.uuid4().hex[:8]}")
    # How long to block waiting for new messages (ms); 0 = indefinite
    block_ms      = int(os.getenv("REDIS_BLOCK_MS", "5000"))
    batch_size    = int(os.getenv("REDIS_BATCH_SIZE", "10"))

    r = redis.from_url(redis_url, decode_responses=True)

    # Ensure consumer group exists (idempotent)
    _ensure_group(r, events_stream, group_id)
    _ensure_group(r, frames_stream, group_id)

    extractor = FFmpegExtractor()
    dedup     = DeduplicationCache(window_ms=500)

    logger.info(
        "Sampler consumer started (Redis Streams)",
        redis_url=redis_url,
        stream=events_stream,
        group=group_id,
        consumer=consumer_name,
    )

    while True:
        now_ms = int(time.time() * 1000)
        dedup.cleanup(now_ms)

        # XREADGROUP — blocks until messages arrive or block_ms elapses.
        # ">" means: give me only new, undelivered messages.
        results = r.xreadgroup(
            groupname=group_id,
            consumername=consumer_name,
            streams={events_stream: ">"},
            count=batch_size,
            block=block_ms,
        )

        if not results:
            # Timeout — loop back and check for pending/new messages
            continue

        for _stream_name, messages in results:
            for msg_id, fields in messages:
                try:
                    raw = json.loads(fields["data"])
                    event = SDKEvent(**raw)
                except Exception as exc:
                    logger.error(
                        "Failed to parse SDK event",
                        error=str(exc),
                        msg_id=msg_id,
                    )
                    # ACK malformed messages so they don't block the group
                    r.xack(events_stream, group_id, msg_id)
                    continue

                try:
                    event_type = TriggerEvent(event.event_type)
                except ValueError:
                    logger.debug(
                        "Skipping non-trigger event",
                        event_type=str(event.event_type),
                    )
                    r.xack(events_stream, group_id, msg_id)
                    continue

                trigger_ts = event.corrected_timestamp_ms or event.client_timestamp_ms

                if dedup.is_duplicate(event.session_id, event.event_type, trigger_ts):
                    logger.debug(
                        "Duplicate trigger suppressed",
                        session_id=event.session_id,
                        event_type=event.event_type,
                    )
                    r.xack(events_stream, group_id, msg_id)
                    continue

                config = TRIGGER_TAXONOMY.get(event_type)
                if config is None:
                    r.xack(events_stream, group_id, msg_id)
                    continue

                logger.info(
                    "Trigger received — queuing frame extraction",
                    session_id=event.session_id,
                    event_id=event.event_id,
                    event_type=event.event_type,
                    priority=config.priority,
                )

                req = ExtractionRequest(
                    extraction_id=str(uuid.uuid4()),
                    session_id=event.session_id,
                    trigger_event_id=event.event_id,
                    trigger_event_type=event.event_type,
                    trigger_timestamp_ms=trigger_ts,
                    window_before_ms=config.window_before_ms,
                    window_after_ms=config.window_after_ms,
                    frame_count=config.frame_count,
                    priority=config.priority,
                )

                try:
                    result = extractor.extract(req)

                    # Publish extraction result to frames stream
                    _publish(r, frames_stream, result)

                    logger.info(
                        "Frames extracted and published",
                        extraction_id=req.extraction_id,
                        frames_extracted=len(result.get("frames", [])),
                    )

                except Exception as exc:
                    logger.error(
                        "Frame extraction failed",
                        extraction_id=req.extraction_id,
                        error=str(exc),
                    )
                    # Do NOT ack on extraction failure — message stays pending
                    # and will be reclaimed by another consumer or on restart.
                    continue

                # ACK only after successful extraction + publish
                r.xack(events_stream, group_id, msg_id)


if __name__ == "__main__":
    run_consumer()