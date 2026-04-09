"""
inference/agents/kpi_summarizer.py
────────────────────────────────────
KPI Summarizer Agent

Extracts quantitative session metrics from context bundles:
  - Scroll depth, click count, form submissions
  - Session duration estimate
  - Engagement score (0–1)
  - Funnel stage classification
  - Rage click count in session

Primarily triggered on ON_PAGE_LOAD and ON_FORM_SUBMIT events,
or any time the router needs a session-level KPI snapshot.
"""

from __future__ import annotations

import time
import uuid

import structlog

from inference.config import InferenceConfig
from inference.llm_client import BaseLLMClient
from validator.schemas import (
    AgentType,
    ContextBundle,
    KPIInsight,
    TimestampCitation,
)

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are the KPI Summarizer Agent in a behavioral analytics pipeline.

Extract quantitative session metrics from browser session frames and SDK event data.

Respond in this exact JSON (no markdown, no preamble):
{
  "session_duration_s": float or null,
  "pages_visited": integer or null,
  "total_clicks": integer or null,
  "form_submissions": integer or null,
  "errors_encountered": integer or null,
  "rage_click_count": integer,
  "scroll_depth_pct": float 0-100 or null,
  "engagement_score": float 0.0-1.0 or null,
  "funnel_stage": "awareness|consideration|intent|purchase|retention" or null,
  "kpi_summary": "string (min 10 chars, one sentence summary of session quality)"
}

Use null for any metric you cannot determine from the available data.
rage_click_count defaults to 0 if not applicable.
engagement_score: 0.0 = completely disengaged, 1.0 = highly engaged."""


class KPISummarizerAgent:
    def __init__(self, llm: BaseLLMClient, config: InferenceConfig) -> None:
        self.llm = llm
        self.config = config

    async def run(self, bundle: ContextBundle) -> KPIInsight:
        import json

        t0 = time.monotonic()
        event = bundle.trigger_event

        user_prompt = f"""SDK Event:
- event_id: {event.event_id}
- event_type: {event.event_type.value}
- corrected_timestamp_ms: {event.corrected_timestamp_ms}
- url: {event.url or 'unknown'}
- element_selector: {event.element_selector or 'none'}
- element_text: {event.element_text or 'none'}
- metadata: {event.metadata}

{len(bundle.frames)} frame(s) attached.
Extract KPI metrics for this session moment and return the JSON."""

        image_paths = [f.frame_path for f in bundle.frames]

        raw = await self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            image_paths=image_paths,
        )

        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError:
            logger.warning("KPISummarizerAgent: JSON parse failed, using defaults")
            data = {
                "session_duration_s": None,
                "pages_visited": None,
                "total_clicks": None,
                "form_submissions": None,
                "errors_encountered": None,
                "rage_click_count": 0,
                "scroll_depth_pct": None,
                "engagement_score": None,
                "funnel_stage": None,
                "kpi_summary": f"Session KPI at {event.event_type.value} event on {event.url or 'unknown page'}",
            }

        latency_ms = int((time.monotonic() - t0) * 1000)

        citation = TimestampCitation(
            sdk_event_id=event.event_id,
            session_id=bundle.session_id,
            event_type=event.event_type,
            event_timestamp_ms=event.corrected_timestamp_ms or event.client_timestamp_ms,
            sync_state=bundle.sync_state,
        )

        return KPIInsight(
            insight_id=str(uuid.uuid4()),
            session_id=bundle.session_id,
            agent_type=AgentType.KPI_SUMMARIZER,
            timestamp_citation=citation,
            generated_at_ms=int(time.time() * 1000),
            inference_model=self.config.gemini_model
            if self.config.llm_provider == "gemini"
            else self.config.anthropic_model,
            sync_confidence=bundle.sync_state,
            processing_latency_ms=latency_ms,
            session_duration_s=data.get("session_duration_s"),
            pages_visited=data.get("pages_visited"),
            total_clicks=data.get("total_clicks"),
            form_submissions=data.get("form_submissions"),
            errors_encountered=data.get("errors_encountered"),
            rage_click_count=int(data.get("rage_click_count") or 0),
            scroll_depth_pct=data.get("scroll_depth_pct"),
            engagement_score=data.get("engagement_score"),
            funnel_stage=data.get("funnel_stage"),
            kpi_summary=data.get("kpi_summary", "Session KPI captured"),
        )
