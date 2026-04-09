"""
validator/schemas.py
────────────────────
Pydantic v2 strict output schemas for all pipeline insight types.
Every insight MUST carry timestamp_citation tracing back to a specific
SDK event ID — this is the core quality guarantee from ADR-001.

Schema validation is the final gate before any insight enters the store.
Outputs failing validation are rejected and retried with reduced context.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any
from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
    ConfigDict,
)


# ─────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────

class SyncState(str, Enum):
    VERIFIED = "sync_verified"
    ACCEPTABLE = "sync_acceptable"
    DEGRADED = "sync_degraded"
    FAILED = "sync_failed"


class EventPriority(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    FALLBACK = "fallback"


class TriggerEvent(str, Enum):
    ON_ERROR = "on_error"
    ON_RAGE_CLICK = "on_rage_click"
    ON_FORM_SUBMIT = "on_form_submit"
    ON_PAGE_LOAD = "on_page_load"
    ON_CLICK = "on_click"
    ON_SCROLL_STOP = "on_scroll_stop"
    ON_INPUT_BLUR = "on_input_blur"
    HEARTBEAT = "heartbeat"


class AgentType(str, Enum):
    TRANSCRIPTION = "transcription"
    ANOMALY = "anomaly"
    KPI_SUMMARIZER = "kpi_summarizer"
    BEHAVIOR_CLASSIFIER = "behavior_classifier"


class AnomalySeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


# ─────────────────────────────────────────────
# Base — every insight requires a citation
# ─────────────────────────────────────────────

class TimestampCitation(BaseModel):
    """Mandatory citation linking insight to a specific SDK event."""
    model_config = ConfigDict(frozen=True)

    sdk_event_id: str = Field(
        ...,
        description="Unique SDK event ID this insight is grounded in",
        min_length=1,
    )
    session_id: str = Field(..., min_length=1)
    event_type: TriggerEvent
    event_timestamp_ms: int = Field(
        ...,
        description="Server-corrected UTC timestamp of the SDK event (ms)",
        gt=0,
    )
    sync_state: SyncState


class BaseInsight(BaseModel):
    """All insight types extend this. Citation is non-negotiable."""
    model_config = ConfigDict(
        extra="forbid",  # No undeclared fields pass schema
        validate_assignment=True,
    )

    insight_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    agent_type: AgentType
    timestamp_citation: TimestampCitation  # REQUIRED — ADR-001 mandate
    generated_at_ms: int = Field(..., gt=0)
    inference_model: str = Field(
        ...,
        description="LLM model identifier that produced this insight",
    )
    sync_confidence: SyncState
    processing_latency_ms: int | None = Field(
        default=None,
        description="End-to-end ms from event trigger to insight stored",
    )

    @field_validator("timestamp_citation")
    @classmethod
    def citation_session_matches(
        cls, v: TimestampCitation, info: Any
    ) -> TimestampCitation:
        """Citation session_id must match the top-level session_id."""
        if info.data.get("session_id") and v.session_id != info.data["session_id"]:
            raise ValueError(
                f"Citation session_id {v.session_id!r} does not match "
                f"insight session_id {info.data['session_id']!r}"
            )
        return v


# ─────────────────────────────────────────────
# SDK Event (inbound from browser SDK)
# ─────────────────────────────────────────────

class SDKEvent(BaseModel):
    """Raw event as received from browser SDK. Validated at ingestion."""
    model_config = ConfigDict(extra="allow")  # SDK may add custom fields

    event_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    event_type: TriggerEvent
    client_timestamp_ms: int = Field(..., gt=0)
    server_timestamp_ms: int | None = None  # Set by ingestion service
    corrected_timestamp_ms: int | None = None  # Set after clock calibration
    url: str | None = None
    element_selector: str | None = None
    element_text: str | None = None
    x: float | None = None
    y: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────
# Context Bundle (sampler → assembler → inference)
# ─────────────────────────────────────────────

class VideoFrame(BaseModel):
    model_config = ConfigDict(frozen=True)

    frame_path: str
    frame_timestamp_ms: int
    offset_from_event_ms: int  # Negative = before event, positive = after


class ContextBundle(BaseModel):
    """Assembled multimodal context: SDK event + video frames."""

    bundle_id: str
    session_id: str
    trigger_event: SDKEvent
    frames: list[VideoFrame] = Field(
        ..., min_length=1,
        description="Video frames surrounding the trigger event",
    )
    sync_state: SyncState
    created_at_ms: int

    @model_validator(mode="after")
    def bundle_requires_verified_or_acceptable_sync(self) -> "ContextBundle":
        if self.sync_state == SyncState.FAILED:
            raise ValueError(
                "FAILED sync state bundles must be quarantined, not assembled"
            )
        return self


# ─────────────────────────────────────────────
# Transcription Agent Output
# ─────────────────────────────────────────────

class TranscriptionInsight(BaseInsight):
    agent_type: AgentType = AgentType.TRANSCRIPTION

    visible_text: list[str] = Field(
        default_factory=list,
        description="Text visible in video frames, extracted by VLM",
    )
    ui_elements_identified: list[str] = Field(
        default_factory=list,
        description="Specific UI components identified (buttons, forms, etc.)",
    )
    page_context_summary: str = Field(
        ...,
        min_length=1,
        description="Brief summary of the visible page state",
    )


# ─────────────────────────────────────────────
# Anomaly Detector Output
# ─────────────────────────────────────────────

class AnomalyInsight(BaseInsight):
    agent_type: AgentType = AgentType.ANOMALY

    anomaly_type: str = Field(..., min_length=1)
    severity: AnomalySeverity
    description: str = Field(..., min_length=10)
    affected_element: str | None = None
    error_message: str | None = None
    recommended_action: str | None = None
    is_rage_click: bool = False
    click_count: int | None = Field(
        default=None,
        ge=0,
        description="Number of clicks detected (for rage-click classification)",
    )

    @model_validator(mode="after")
    def rage_click_needs_count(self) -> "AnomalyInsight":
        if self.is_rage_click and (self.click_count is None or self.click_count < 3):
            raise ValueError(
                "Rage-click anomaly requires click_count >= 3"
            )
        return self


# ─────────────────────────────────────────────
# KPI Summarizer Output
# ─────────────────────────────────────────────

class KPIInsight(BaseInsight):
    agent_type: AgentType = AgentType.KPI_SUMMARIZER

    session_duration_s: float | None = Field(default=None, ge=0)
    pages_visited: int | None = Field(default=None, ge=0)
    total_clicks: int | None = Field(default=None, ge=0)
    form_submissions: int | None = Field(default=None, ge=0)
    errors_encountered: int | None = Field(default=None, ge=0)
    rage_click_count: int = Field(default=0, ge=0)
    scroll_depth_pct: float | None = Field(default=None, ge=0, le=100)
    engagement_score: float | None = Field(default=None, ge=0, le=1)
    funnel_stage: str | None = None
    kpi_summary: str = Field(..., min_length=10)


# ─────────────────────────────────────────────
# Behavior Classifier Output
# ─────────────────────────────────────────────

class BehaviorInsight(BaseInsight):
    agent_type: AgentType = AgentType.BEHAVIOR_CLASSIFIER

    primary_intent: str = Field(
        ...,
        min_length=1,
        description="Inferred primary user goal in this session segment",
    )
    frustration_signals: list[str] = Field(default_factory=list)
    engagement_signals: list[str] = Field(default_factory=list)
    hesitation_detected: bool = False
    confusion_indicators: list[str] = Field(default_factory=list)
    user_journey_stage: str | None = None
    behavioral_segment: str | None = Field(
        default=None,
        description="ML cohort label if clustering is active",
    )
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(
        ...,
        min_length=20,
        description="Agent's reasoning chain — must reference the citation event",
    )


# ─────────────────────────────────────────────
# Pipeline-level Output (final store unit)
# ─────────────────────────────────────────────

class SessionInsightBundle(BaseModel):
    """Complete output for a single context bundle — all agents' outputs."""
    model_config = ConfigDict(extra="forbid")

    bundle_id: str
    session_id: str
    trigger_event_id: str
    trigger_event_type: TriggerEvent
    sync_state: SyncState
    transcription: TranscriptionInsight | None = None
    anomaly: AnomalyInsight | None = None
    kpi: KPIInsight | None = None
    behavior: BehaviorInsight | None = None
    validation_passed: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    total_processing_ms: int | None = None

    @model_validator(mode="after")
    def at_least_one_insight(self) -> "SessionInsightBundle":
        insights = [self.transcription, self.anomaly, self.kpi, self.behavior]
        if not any(i is not None for i in insights):
            raise ValueError("SessionInsightBundle must contain at least one insight")
        return self


# ─────────────────────────────────────────────
# Clock Calibration (ADR-004)
# ─────────────────────────────────────────────

class ClockCalibrationRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    client_timestamp_ms: int = Field(..., gt=0)
    sdk_version: str = Field(default="unknown")


class ClockCalibrationResponse(BaseModel):
    session_id: str
    server_timestamp_ms: int
    client_clock_offset_ms: int  # server_time - client_time
    sync_tolerance_ms: int


class SyncHeartbeat(BaseModel):
    session_id: str
    corrected_timestamp_ms: int
    monotonic_counter: int
    cumulative_drift_ms: float = 0.0
    sync_state: SyncState = SyncState.VERIFIED
