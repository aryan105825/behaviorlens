"""
inference/agents/transcription.py
───────────────────────────────────
Transcription Agent

Given a ContextBundle, asks the LLM to identify:
  - Visible text in the video frames
  - UI elements present on screen
  - A brief summary of the page state at the time of the trigger event

All output is grounded in the SDK event (ADR-001 citation requirement).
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
    TimestampCitation,
    TranscriptionInsight,
)

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are the Transcription Agent in a multimodal behavioral analytics pipeline.

Your job is to analyse video frames from a browser session recording alongside structured SDK event data.

You MUST:
1. List any text visible in the provided frames (button labels, headings, form fields, error messages).
2. Identify specific UI elements visible (buttons, forms, modals, navigation bars, etc.).
3. Write a 1-2 sentence summary of the page state at the time of the event.
4. Be precise — only report what you can see. Do not hallucinate UI elements.
5. Ground every observation in the provided SDK event data.

Respond in this exact JSON format (no markdown, no preamble):
{
  "visible_text": ["string", ...],
  "ui_elements_identified": ["string", ...],
  "page_context_summary": "string"
}"""


class TranscriptionAgent:
    def __init__(self, llm: BaseLLMClient, config: InferenceConfig) -> None:
        self.llm = llm
        self.config = config

    async def run(self, bundle: ContextBundle) -> TranscriptionInsight:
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
- coordinates: x={event.x}, y={event.y}

{len(bundle.frames)} video frame(s) attached. Analyse them and return the JSON."""

        image_paths = [f.frame_path for f in bundle.frames]

        raw = await self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            image_paths=image_paths,
        )

        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError:
            logger.warning("TranscriptionAgent: JSON parse failed, using defaults")
            data = {
                "visible_text": [],
                "ui_elements_identified": [],
                "page_context_summary": f"Page state at {event.event_type.value} event",
            }

        latency_ms = int((time.monotonic() - t0) * 1000)

        citation = TimestampCitation(
            sdk_event_id=event.event_id,
            session_id=bundle.session_id,
            event_type=event.event_type,
            event_timestamp_ms=event.corrected_timestamp_ms or event.client_timestamp_ms,
            sync_state=bundle.sync_state,
        )

        return TranscriptionInsight(
            insight_id=str(uuid.uuid4()),
            session_id=bundle.session_id,
            agent_type=AgentType.TRANSCRIPTION,
            timestamp_citation=citation,
            generated_at_ms=int(time.time() * 1000),
            inference_model=self.config.gemini_model
            if self.config.llm_provider == "gemini"
            else self.config.anthropic_model,
            sync_confidence=bundle.sync_state,
            processing_latency_ms=latency_ms,
            visible_text=data.get("visible_text", []),
            ui_elements_identified=data.get("ui_elements_identified", []),
            page_context_summary=data.get(
                "page_context_summary",
                f"Page state at {event.event_type.value} event",
            ),
        )
