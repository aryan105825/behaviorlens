"""
inference/agents/anomaly.py
────────────────────────────
Anomaly Detector Agent

Identifies user frustration signals and technical errors:
  - Rage clicks (≥3 rapid clicks on same element)
  - JS errors / console errors visible in frames or metadata
  - Form validation failures
  - UI elements that are unresponsive or visually broken
  - Network errors surfaced to the user

Only triggered for ON_ERROR and ON_RAGE_CLICK events by default.
Router also calls it for any critical-priority trigger.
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
    AnomalySeverity,
    ContextBundle,
    TimestampCitation,
    TriggerEvent,
)

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are the Anomaly Detection Agent in a behavioral analytics pipeline.

Your job: identify errors, frustration signals, and broken UI from browser session frames and SDK event data.

Detection categories:
- rage_click: 3+ rapid clicks on same element (SDK event_type = on_rage_click)
- js_error: JavaScript error visible or inferred from error event
- form_error: Form validation failure, inline error message visible
- network_error: Network failure toast/banner visible in frames
- broken_ui: Element visually broken, missing, or unresponsive
- navigation_confusion: User appears lost (rapid back-clicks, repeated same action)

Severity levels: critical, high, medium, low, info

Respond in this exact JSON (no markdown, no preamble):
{
  "anomaly_type": "string",
  "severity": "critical|high|medium|low|info",
  "description": "string (minimum 10 chars)",
  "affected_element": "string or null",
  "error_message": "string or null",
  "recommended_action": "string or null",
  "is_rage_click": true|false,
  "click_count": integer or null
}

If no anomaly is detected, still return the JSON with anomaly_type="none" and severity="info"."""


class AnomalyAgent:
    def __init__(self, llm: BaseLLMClient, config: InferenceConfig) -> None:
        self.llm = llm
        self.config = config

    async def run(self, bundle: ContextBundle) -> AnomalyInsight:
        import json

        t0 = time.monotonic()
        event = bundle.trigger_event

        is_rage = event.event_type == TriggerEvent.ON_RAGE_CLICK
        is_error = event.event_type == TriggerEvent.ON_ERROR

        user_prompt = f"""SDK Event:
- event_id: {event.event_id}
- event_type: {event.event_type.value}
- corrected_timestamp_ms: {event.corrected_timestamp_ms}
- url: {event.url or 'unknown'}
- element_selector: {event.element_selector or 'none'}
- element_text: {event.element_text or 'none'}
- metadata: {event.metadata}

Context: {"RAGE CLICK detected by SDK" if is_rage else ""}{"ERROR event detected by SDK" if is_error else ""}

{len(bundle.frames)} frame(s) attached. Identify any anomaly and return the JSON."""

        image_paths = [f.frame_path for f in bundle.frames]

        raw = await self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            image_paths=image_paths,
        )

        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError:
            logger.warning("AnomalyAgent: JSON parse failed, using defaults")
            data = {
                "anomaly_type": event.event_type.value,
                "severity": "high" if is_error or is_rage else "medium",
                "description": f"Anomaly detected at {event.event_type.value} event on {event.url or 'unknown page'}",
                "affected_element": event.element_selector,
                "error_message": None,
                "recommended_action": None,
                "is_rage_click": is_rage,
                "click_count": 3 if is_rage else None,
            }

        # Enforce rage-click minimum
        if data.get("is_rage_click") and not data.get("click_count"):
            data["click_count"] = 3

        latency_ms = int((time.monotonic() - t0) * 1000)

        citation = TimestampCitation(
            sdk_event_id=event.event_id,
            session_id=bundle.session_id,
            event_type=event.event_type,
            event_timestamp_ms=event.corrected_timestamp_ms or event.client_timestamp_ms,
            sync_state=bundle.sync_state,
        )

        try:
            severity = AnomalySeverity(data.get("severity", "medium"))
        except ValueError:
            severity = AnomalySeverity.MEDIUM

        return AnomalyInsight(
            insight_id=str(uuid.uuid4()),
            session_id=bundle.session_id,
            agent_type=AgentType.ANOMALY,
            timestamp_citation=citation,
            generated_at_ms=int(time.time() * 1000),
            inference_model=self.config.gemini_model
            if self.config.llm_provider == "gemini"
            else self.config.anthropic_model,
            sync_confidence=bundle.sync_state,
            processing_latency_ms=latency_ms,
            anomaly_type=data.get("anomaly_type", "unknown"),
            severity=severity,
            description=data.get("description", "Anomaly detected"),
            affected_element=data.get("affected_element"),
            error_message=data.get("error_message"),
            recommended_action=data.get("recommended_action"),
            is_rage_click=bool(data.get("is_rage_click", False)),
            click_count=data.get("click_count"),
        )
