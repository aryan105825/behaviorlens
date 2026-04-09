"""
inference/agents/behavior_classifier.py
─────────────────────────────────────────
Behavior Classifier Agent

The highest-level agent. Synthesises all available signals to produce:
  - Primary user intent in this session segment
  - Frustration / engagement signals
  - Hesitation and confusion indicators
  - User journey stage
  - Confidence score (0–1)
  - Explicit reasoning chain referencing the citation event

This agent receives the outputs of Transcription + Anomaly + KPI
agents (if available) as additional context, making it the final
synthesis step in the inference pipeline.
"""

from __future__ import annotations

import time
import uuid

import structlog

from inference.config import InferenceConfig
from inference.llm_client import BaseLLMClient
from validator.schemas import (
    AgentType,
    AnomalyInsight,
    BehaviorInsight,
    ContextBundle,
    KPIInsight,
    TimestampCitation,
    TranscriptionInsight,
)

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are the Behavior Classifier Agent in a multimodal behavioral analytics pipeline.

Your job: synthesise all available signals to classify user behavior at the moment of a specific SDK event.

You receive:
1. The raw SDK event (ground truth)
2. Video frame analysis from the Transcription Agent (if available)
3. Anomaly data from the Anomaly Detector (if available)
4. Session KPIs from the KPI Summarizer (if available)
5. Video frames for your own observation

You MUST:
- Ground your classification in the specific SDK event_id (cite it in reasoning)
- Express genuine uncertainty with a lower confidence_score (0.0–1.0)
- Not fabricate signals not present in the data
- Provide reasoning of at least 20 characters

Respond in this exact JSON (no markdown, no preamble):
{
  "primary_intent": "string (user's inferred goal)",
  "frustration_signals": ["string", ...],
  "engagement_signals": ["string", ...],
  "hesitation_detected": true|false,
  "confusion_indicators": ["string", ...],
  "user_journey_stage": "discovery|onboarding|activation|retention|support|conversion|churn_risk" or null,
  "behavioral_segment": "power_user|casual_browser|frustrated_user|confused_user|high_intent|price_sensitive" or null,
  "confidence_score": float 0.0-1.0,
  "reasoning": "string (min 20 chars, must reference the SDK event_id)"
}"""


class BehaviorClassifierAgent:
    def __init__(self, llm: BaseLLMClient, config: InferenceConfig) -> None:
        self.llm = llm
        self.config = config

    async def run(
        self,
        bundle: ContextBundle,
        transcription: TranscriptionInsight | None = None,
        anomaly: AnomalyInsight | None = None,
        kpi: KPIInsight | None = None,
    ) -> BehaviorInsight:
        import json

        t0 = time.monotonic()
        event = bundle.trigger_event

        # Build rich context string from prior agents
        prior_context_parts = []
        if transcription:
            prior_context_parts.append(
                f"Transcription Agent output:\n"
                f"  visible_text: {transcription.visible_text}\n"
                f"  ui_elements: {transcription.ui_elements_identified}\n"
                f"  page_summary: {transcription.page_context_summary}"
            )
        if anomaly:
            prior_context_parts.append(
                f"Anomaly Agent output:\n"
                f"  anomaly_type: {anomaly.anomaly_type}\n"
                f"  severity: {anomaly.severity.value}\n"
                f"  description: {anomaly.description}\n"
                f"  is_rage_click: {anomaly.is_rage_click}"
            )
        if kpi:
            prior_context_parts.append(
                f"KPI Agent output:\n"
                f"  engagement_score: {kpi.engagement_score}\n"
                f"  funnel_stage: {kpi.funnel_stage}\n"
                f"  rage_clicks: {kpi.rage_click_count}\n"
                f"  kpi_summary: {kpi.kpi_summary}"
            )

        prior_context = (
            "\n\n".join(prior_context_parts) if prior_context_parts
            else "No prior agent outputs available."
        )

        user_prompt = f"""SDK Event (ground truth):
- event_id: {event.event_id}   ← cite this in your reasoning
- event_type: {event.event_type.value}
- corrected_timestamp_ms: {event.corrected_timestamp_ms}
- url: {event.url or 'unknown'}
- element_selector: {event.element_selector or 'none'}
- element_text: {event.element_text or 'none'}
- coordinates: x={event.x}, y={event.y}
- metadata: {event.metadata}

Prior agent outputs:
{prior_context}

{len(bundle.frames)} frame(s) attached.
Classify user behavior and return the JSON."""

        image_paths = [f.frame_path for f in bundle.frames]

        raw = await self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            image_paths=image_paths,
        )

        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError:
            logger.warning("BehaviorClassifierAgent: JSON parse failed, using defaults")
            data = {
                "primary_intent": f"User interaction at {event.event_type.value}",
                "frustration_signals": [],
                "engagement_signals": [],
                "hesitation_detected": False,
                "confusion_indicators": [],
                "user_journey_stage": None,
                "behavioral_segment": None,
                "confidence_score": 0.5,
                "reasoning": (
                    f"Classification based on {event.event_type.value} event "
                    f"(event_id: {event.event_id}) on {event.url or 'unknown page'}. "
                    f"Insufficient structured data for high-confidence classification."
                ),
            }

        latency_ms = int((time.monotonic() - t0) * 1000)

        citation = TimestampCitation(
            sdk_event_id=event.event_id,
            session_id=bundle.session_id,
            event_type=event.event_type,
            event_timestamp_ms=event.corrected_timestamp_ms or event.client_timestamp_ms,
            sync_state=bundle.sync_state,
        )

        # Clamp confidence
        confidence = max(0.0, min(1.0, float(data.get("confidence_score", 0.5))))

        return BehaviorInsight(
            insight_id=str(uuid.uuid4()),
            session_id=bundle.session_id,
            agent_type=AgentType.BEHAVIOR_CLASSIFIER,
            timestamp_citation=citation,
            generated_at_ms=int(time.time() * 1000),
            inference_model=self.config.gemini_model
            if self.config.llm_provider == "gemini"
            else self.config.anthropic_model,
            sync_confidence=bundle.sync_state,
            processing_latency_ms=latency_ms,
            primary_intent=data.get("primary_intent", "unknown"),
            frustration_signals=data.get("frustration_signals", []),
            engagement_signals=data.get("engagement_signals", []),
            hesitation_detected=bool(data.get("hesitation_detected", False)),
            confusion_indicators=data.get("confusion_indicators", []),
            user_journey_stage=data.get("user_journey_stage"),
            behavioral_segment=data.get("behavioral_segment"),
            confidence_score=confidence,
            reasoning=data.get(
                "reasoning",
                f"Behavior classified from event {event.event_id}",
            ),
        )
