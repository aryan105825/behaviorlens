"""
tests/unit/test_schemas.py
──────────────────────────
Unit tests for Pydantic v2 output schemas.
Tests the core ADR-001 guarantees:
  - Every insight requires a valid TimestampCitation
  - session_id must match between insight and citation
  - Rage-click anomaly requires click_count >= 3
  - FAILED sync bundles are rejected
  - SessionInsightBundle requires at least one insight
"""

import time
import uuid

import pytest
from pydantic import ValidationError

from validator.schemas import (
    AgentType,
    AnomalyInsight,
    AnomalySeverity,
    BehaviorInsight,
    ContextBundle,
    KPIInsight,
    SDKEvent,
    SessionInsightBundle,
    SyncState,
    TimestampCitation,
    TranscriptionInsight,
    TriggerEvent,
    VideoFrame,
)


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

SESSION_ID = "test-session-001"
EVENT_ID = "evt-001"
NOW_MS = int(time.time() * 1000)


def make_citation(session_id: str = SESSION_ID) -> TimestampCitation:
    return TimestampCitation(
        sdk_event_id=EVENT_ID,
        session_id=session_id,
        event_type=TriggerEvent.ON_CLICK,
        event_timestamp_ms=NOW_MS,
        sync_state=SyncState.VERIFIED,
    )


def make_transcription(session_id: str = SESSION_ID) -> TranscriptionInsight:
    return TranscriptionInsight(
        insight_id=str(uuid.uuid4()),
        session_id=session_id,
        agent_type=AgentType.TRANSCRIPTION,
        timestamp_citation=make_citation(session_id),
        generated_at_ms=NOW_MS,
        inference_model="gemini-1.5-flash",
        sync_confidence=SyncState.VERIFIED,
        visible_text=["Submit", "Cancel"],
        ui_elements_identified=["button.submit", "form#checkout"],
        page_context_summary="Checkout form visible with payment fields.",
    )


def make_sdk_event(session_id: str = SESSION_ID) -> SDKEvent:
    return SDKEvent(
        event_id=EVENT_ID,
        session_id=session_id,
        event_type=TriggerEvent.ON_CLICK,
        client_timestamp_ms=NOW_MS,
    )


def make_video_frame() -> VideoFrame:
    return VideoFrame(
        frame_path="/tmp/frame_0001.jpg",
        frame_timestamp_ms=NOW_MS,
        offset_from_event_ms=-200,
    )


# ─────────────────────────────────────────────
# TimestampCitation
# ─────────────────────────────────────────────

class TestTimestampCitation:
    def test_valid_citation(self):
        c = make_citation()
        assert c.sdk_event_id == EVENT_ID
        assert c.session_id == SESSION_ID

    def test_citation_is_frozen(self):
        c = make_citation()
        with pytest.raises(ValidationError):
            c.sdk_event_id = "changed"  # type: ignore

    def test_event_timestamp_must_be_positive(self):
        with pytest.raises(ValidationError):
            TimestampCitation(
                sdk_event_id=EVENT_ID,
                session_id=SESSION_ID,
                event_type=TriggerEvent.ON_CLICK,
                event_timestamp_ms=0,
                sync_state=SyncState.VERIFIED,
            )


# ─────────────────────────────────────────────
# TranscriptionInsight
# ─────────────────────────────────────────────

class TestTranscriptionInsight:
    def test_valid(self):
        t = make_transcription()
        assert t.agent_type == AgentType.TRANSCRIPTION

    def test_session_id_mismatch_raises(self):
        with pytest.raises(ValidationError, match="session_id"):
            TranscriptionInsight(
                insight_id=str(uuid.uuid4()),
                session_id="session-A",
                agent_type=AgentType.TRANSCRIPTION,
                timestamp_citation=make_citation("session-B"),  # mismatch
                generated_at_ms=NOW_MS,
                inference_model="gemini-1.5-flash",
                sync_confidence=SyncState.VERIFIED,
                page_context_summary="Test",
            )

    def test_no_extra_fields(self):
        with pytest.raises(ValidationError):
            TranscriptionInsight(
                insight_id=str(uuid.uuid4()),
                session_id=SESSION_ID,
                agent_type=AgentType.TRANSCRIPTION,
                timestamp_citation=make_citation(),
                generated_at_ms=NOW_MS,
                inference_model="gemini-1.5-flash",
                sync_confidence=SyncState.VERIFIED,
                page_context_summary="Test",
                undeclared_field="bad",  # type: ignore
            )


# ─────────────────────────────────────────────
# AnomalyInsight
# ─────────────────────────────────────────────

class TestAnomalyInsight:
    def test_valid_anomaly(self):
        a = AnomalyInsight(
            insight_id=str(uuid.uuid4()),
            session_id=SESSION_ID,
            agent_type=AgentType.ANOMALY,
            timestamp_citation=make_citation(),
            generated_at_ms=NOW_MS,
            inference_model="gemini-1.5-flash",
            sync_confidence=SyncState.VERIFIED,
            anomaly_type="js_error",
            severity=AnomalySeverity.HIGH,
            description="JavaScript TypeError in checkout flow",
        )
        assert a.severity == AnomalySeverity.HIGH

    def test_rage_click_requires_count(self):
        with pytest.raises(ValidationError, match="click_count"):
            AnomalyInsight(
                insight_id=str(uuid.uuid4()),
                session_id=SESSION_ID,
                agent_type=AgentType.ANOMALY,
                timestamp_citation=make_citation(),
                generated_at_ms=NOW_MS,
                inference_model="gemini-1.5-flash",
                sync_confidence=SyncState.VERIFIED,
                anomaly_type="rage_click",
                severity=AnomalySeverity.CRITICAL,
                description="Rage click detected on submit button",
                is_rage_click=True,
                click_count=2,  # < 3 — should fail
            )

    def test_rage_click_valid_with_count(self):
        a = AnomalyInsight(
            insight_id=str(uuid.uuid4()),
            session_id=SESSION_ID,
            agent_type=AgentType.ANOMALY,
            timestamp_citation=make_citation(),
            generated_at_ms=NOW_MS,
            inference_model="gemini-1.5-flash",
            sync_confidence=SyncState.VERIFIED,
            anomaly_type="rage_click",
            severity=AnomalySeverity.CRITICAL,
            description="Rage click detected on submit button",
            is_rage_click=True,
            click_count=5,
        )
        assert a.click_count == 5


# ─────────────────────────────────────────────
# BehaviorInsight
# ─────────────────────────────────────────────

class TestBehaviorInsight:
    def test_confidence_clamped(self):
        with pytest.raises(ValidationError):
            BehaviorInsight(
                insight_id=str(uuid.uuid4()),
                session_id=SESSION_ID,
                agent_type=AgentType.BEHAVIOR_CLASSIFIER,
                timestamp_citation=make_citation(),
                generated_at_ms=NOW_MS,
                inference_model="gemini-1.5-flash",
                sync_confidence=SyncState.VERIFIED,
                primary_intent="checkout",
                confidence_score=1.5,  # > 1.0 — invalid
                reasoning="User clicked submit button on checkout page (event_id: evt-001)",
            )

    def test_reasoning_min_length(self):
        with pytest.raises(ValidationError):
            BehaviorInsight(
                insight_id=str(uuid.uuid4()),
                session_id=SESSION_ID,
                agent_type=AgentType.BEHAVIOR_CLASSIFIER,
                timestamp_citation=make_citation(),
                generated_at_ms=NOW_MS,
                inference_model="gemini-1.5-flash",
                sync_confidence=SyncState.VERIFIED,
                primary_intent="checkout",
                confidence_score=0.8,
                reasoning="Short",  # < 20 chars — invalid
            )


# ─────────────────────────────────────────────
# ContextBundle
# ─────────────────────────────────────────────

class TestContextBundle:
    def test_valid_bundle(self):
        b = ContextBundle(
            bundle_id=str(uuid.uuid4()),
            session_id=SESSION_ID,
            trigger_event=make_sdk_event(),
            frames=[make_video_frame()],
            sync_state=SyncState.VERIFIED,
            created_at_ms=NOW_MS,
        )
        assert len(b.frames) == 1

    def test_failed_sync_rejected(self):
        with pytest.raises(ValidationError, match="FAILED"):
            ContextBundle(
                bundle_id=str(uuid.uuid4()),
                session_id=SESSION_ID,
                trigger_event=make_sdk_event(),
                frames=[make_video_frame()],
                sync_state=SyncState.FAILED,
                created_at_ms=NOW_MS,
            )

    def test_empty_frames_rejected(self):
        with pytest.raises(ValidationError):
            ContextBundle(
                bundle_id=str(uuid.uuid4()),
                session_id=SESSION_ID,
                trigger_event=make_sdk_event(),
                frames=[],  # min_length=1
                sync_state=SyncState.VERIFIED,
                created_at_ms=NOW_MS,
            )


# ─────────────────────────────────────────────
# SessionInsightBundle
# ─────────────────────────────────────────────

class TestSessionInsightBundle:
    def test_at_least_one_insight_required(self):
        with pytest.raises(ValidationError, match="at least one insight"):
            SessionInsightBundle(
                bundle_id=str(uuid.uuid4()),
                session_id=SESSION_ID,
                trigger_event_id=EVENT_ID,
                trigger_event_type=TriggerEvent.ON_CLICK,
                sync_state=SyncState.VERIFIED,
                # All insights None — should fail
            )

    def test_valid_bundle_with_transcription(self):
        b = SessionInsightBundle(
            bundle_id=str(uuid.uuid4()),
            session_id=SESSION_ID,
            trigger_event_id=EVENT_ID,
            trigger_event_type=TriggerEvent.ON_CLICK,
            sync_state=SyncState.VERIFIED,
            transcription=make_transcription(),
            validation_passed=True,
        )
        assert b.validation_passed is True