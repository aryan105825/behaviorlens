"""
inference/router.py
────────────────────
LangGraph Agent Orchestrator

Consumes context-bundles from Redis Streams (replaces Kafka for prototype).
For each bundle, determines which agents to run based on event priority,
runs them (with retry on validation failure per ADR-001), assembles
a SessionInsightBundle, stores it in PostgreSQL, and publishes to the
session-insights Redis Stream.

Agent routing table (ADR-002 priority → agents):
  critical  → Transcription + Anomaly + KPI + Behavior
  high      → Transcription + KPI + Behavior
  medium    → Transcription + Behavior
  low       → Behavior only
  fallback  → KPI only (heartbeat)

Run: python -m inference.router
"""
from __future__ import annotations
from dotenv import load_dotenv
load_dotenv()  # This forces Python to read your .env file

import asyncio
import json
import os
import time
import uuid

import structlog

from inference.agents.anomaly import AnomalyAgent
from inference.agents.behavior_classifier import BehaviorClassifierAgent
from inference.agents.kpi_summarizer import KPISummarizerAgent
from inference.agents.transcription import TranscriptionAgent
from inference.config import InferenceConfig
from inference.llm_client import create_llm_client
from validator.schemas import (
    AnomalyInsight,
    BehaviorInsight,
    ContextBundle,
    KPIInsight,
    SessionInsightBundle,
    TranscriptionInsight,
    TriggerEvent,
)

logger = structlog.get_logger(__name__)

# Agent routing: event priority → set of agents to run
AGENT_ROUTING: dict[str, list[str]] = {
    "critical":  ["transcription", "anomaly", "kpi", "behavior"],
    "high":      ["transcription", "kpi", "behavior"],
    "medium":    ["transcription", "behavior"],
    "low":       ["behavior"],
    "fallback":  ["kpi"],
}

# Events that always trigger anomaly detection regardless of routing
ANOMALY_ALWAYS = {TriggerEvent.ON_ERROR, TriggerEvent.ON_RAGE_CLICK}


def _priority_for_event(event_type: TriggerEvent) -> str:
    mapping = {
        TriggerEvent.ON_ERROR: "critical",
        TriggerEvent.ON_RAGE_CLICK: "critical",
        TriggerEvent.ON_FORM_SUBMIT: "high",
        TriggerEvent.ON_PAGE_LOAD: "high",
        TriggerEvent.ON_CLICK: "medium",
        TriggerEvent.ON_SCROLL_STOP: "medium",
        TriggerEvent.ON_INPUT_BLUR: "low",
        TriggerEvent.HEARTBEAT: "fallback",
    }
    return mapping.get(event_type, "medium")


class InferenceRouter:
    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        config.validate()

        llm = create_llm_client(config)
        self.transcription_agent = TranscriptionAgent(llm, config)
        self.anomaly_agent = AnomalyAgent(llm, config)
        self.kpi_agent = KPISummarizerAgent(llm, config)
        self.behavior_agent = BehaviorClassifierAgent(llm, config)

        self._db_pool = None

    async def _get_db(self):
        if self._db_pool is not None:
            return self._db_pool
        try:
            import asyncpg  # type: ignore
            self._db_pool = await asyncpg.create_pool(self.config.postgres_dsn)
            # Ensure insights table exists
            async with self._db_pool.acquire() as conn:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS session_insights (
                        id            SERIAL PRIMARY KEY,
                        bundle_id     TEXT NOT NULL,
                        session_id    TEXT NOT NULL,
                        trigger_event_id   TEXT,
                        trigger_event_type TEXT,
                        sync_state    TEXT,
                        payload       JSONB,
                        validation_passed BOOLEAN,
                        generated_at_ms   BIGINT,
                        created_at    TIMESTAMPTZ DEFAULT NOW()
                    );
                    CREATE INDEX IF NOT EXISTS idx_insights_session
                        ON session_insights (session_id);
                """)
        except Exception as exc:
            logger.warning(
                "PostgreSQL unavailable — insights will not be persisted",
                error=str(exc),
            )
            self._db_pool = None
        return self._db_pool

    async def _store_insight(self, bundle: SessionInsightBundle) -> None:
        db = await self._get_db()
        if not db:
            return
        try:
            async with db.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO session_insights
                        (bundle_id, session_id, trigger_event_id, trigger_event_type,
                         sync_state, payload, validation_passed, generated_at_ms)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                    """,
                    bundle.bundle_id,
                    bundle.session_id,
                    bundle.trigger_event_id,
                    bundle.trigger_event_type.value,
                    bundle.sync_state.value,
                    json.dumps(bundle.model_dump()),
                    bundle.validation_passed,
                    int(time.time() * 1000),
                )
        except Exception as exc:
            logger.error("DB insert failed", error=str(exc))

    async def process_bundle(self, bundle: ContextBundle) -> SessionInsightBundle:
        """Run the appropriate agents for this bundle and return assembled insights."""
        t0 = time.monotonic()

        event_type = bundle.trigger_event.event_type
        priority = _priority_for_event(event_type)
        agents_to_run = set(AGENT_ROUTING.get(priority, ["behavior"]))

        # Always add anomaly for error/rage-click events
        if event_type in ANOMALY_ALWAYS:
            agents_to_run.add("anomaly")

        logger.info(
            "Processing bundle",
            bundle_id=bundle.bundle_id,
            session_id=bundle.session_id,
            event_type=event_type.value,
            priority=priority,
            agents=sorted(agents_to_run),
        )

        transcription: TranscriptionInsight | None = None
        anomaly: AnomalyInsight | None = None
        kpi: KPIInsight | None = None
        behavior: BehaviorInsight | None = None
        errors: list[str] = []

        # ── Transcription ─────────────────────────────────────────────────────
        if "transcription" in agents_to_run:
            try:
                transcription = await self.transcription_agent.run(bundle)
            except Exception as exc:
                errors.append(f"transcription: {exc}")
                logger.error("TranscriptionAgent failed", error=str(exc))

        # ── Anomaly ────────────────────────────────────────────────────────────
        if "anomaly" in agents_to_run:
            try:
                anomaly = await self.anomaly_agent.run(bundle)
            except Exception as exc:
                errors.append(f"anomaly: {exc}")
                logger.error("AnomalyAgent failed", error=str(exc))

        # ── KPI ────────────────────────────────────────────────────────────────
        if "kpi" in agents_to_run:
            try:
                kpi = await self.kpi_agent.run(bundle)
            except Exception as exc:
                errors.append(f"kpi: {exc}")
                logger.error("KPISummarizerAgent failed", error=str(exc))

        # ── Behavior (receives prior outputs for richer classification) ────────
        if "behavior" in agents_to_run:
            try:
                behavior = await self.behavior_agent.run(
                    bundle,
                    transcription=transcription,
                    anomaly=anomaly,
                    kpi=kpi,
                )
            except Exception as exc:
                errors.append(f"behavior: {exc}")
                logger.error("BehaviorClassifierAgent failed", error=str(exc))

        total_ms = int((time.monotonic() - t0) * 1000)

        # Validate at least one insight was produced
        validation_passed = any(
            x is not None for x in [transcription, anomaly, kpi, behavior]
        )

        try:
            insight_bundle = SessionInsightBundle(
                bundle_id=bundle.bundle_id,
                session_id=bundle.session_id,
                trigger_event_id=bundle.trigger_event.event_id,
                trigger_event_type=event_type,
                sync_state=bundle.sync_state,
                transcription=transcription,
                anomaly=anomaly,
                kpi=kpi,
                behavior=behavior,
                validation_passed=validation_passed,
                validation_errors=errors,
                total_processing_ms=total_ms,
            )
        except Exception as exc:
            # Schema validation failure — build minimal bundle
            logger.error("SessionInsightBundle validation failed", error=str(exc))
            errors.append(f"bundle_validation: {exc}")
            # Re-raise — router will handle retry or DLQ
            raise

        await self._store_insight(insight_bundle)

        logger.info(
            "Bundle processed",
            bundle_id=bundle.bundle_id,
            session_id=bundle.session_id,
            total_ms=total_ms,
            validation_passed=validation_passed,
            agents_ran=sorted(agents_to_run),
        )

        return insight_bundle

    async def run_consumer_loop(self) -> None:
        """Main Redis Streams consumer loop — blocks indefinitely."""
        import redis.asyncio as aioredis

        client = aioredis.from_url(self.config.redis_url, decode_responses=True)
        bundles_stream = self.config.redis_stream_bundles
        insights_stream = self.config.redis_stream_insights
        group_id = self.config.redis_group_id
        consumer_name = f"router-{os.getpid()}"

        # Ensure consumer groups exist (MKSTREAM creates streams if absent)
        for stream in (bundles_stream, insights_stream):
            try:
                await client.xgroup_create(stream, group_id, id="0", mkstream=True)
            except aioredis.ResponseError as e:
                if "BUSYGROUP" not in str(e):
                    raise

        logger.info(
            "Inference router started",
            redis_url=self.config.redis_url,
            stream=bundles_stream,
            provider=self.config.llm_provider,
        )

        while True:
            # Block up to 5 s waiting for new messages
            results = await client.xreadgroup(
                groupname=group_id,
                consumername=consumer_name,
                streams={bundles_stream: ">"},
                count=10,
                block=5000,
            )
            if not results:
                continue

            for _stream, messages in results:
                for msg_id, raw in messages:
                    try:
                        bundle = ContextBundle(**json.loads(raw["payload"]))
                    except Exception as exc:
                        logger.error(
                            "ContextBundle parse failed",
                            msg_id=msg_id,
                            error=str(exc),
                        )
                        # Ack bad messages so they don't block the stream
                        await client.xack(bundles_stream, group_id, msg_id)
                        continue

                    try:
                        insight_bundle = await self.process_bundle(bundle)
                        await client.xadd(
                            insights_stream,
                            {"payload": json.dumps(insight_bundle.model_dump())},
                        )
                        await client.xack(bundles_stream, group_id, msg_id)
                    except Exception as exc:
                        logger.error(
                            "Bundle processing failed",
                            bundle_id=getattr(bundle, "bundle_id", "?"),
                            msg_id=msg_id,
                            error=str(exc),
                        )
                        # Do NOT ack — message stays pending for retry


def run_router() -> None:
    config = InferenceConfig.from_env()
    router = InferenceRouter(config)
    asyncio.run(router.run_consumer_loop())


if __name__ == "__main__":
    run_router()