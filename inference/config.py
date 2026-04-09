"""
inference/config.py
───────────────────
Centralised configuration for the inference engine.
Loaded from environment variables with sensible prototype defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class InferenceConfig:
    # ── LLM provider ──────────────────────────────────────────────────────────
    # "gemini"    → GeminiFlashClient  (prototype, free tier)
    # "anthropic" → AnthropicClaudeClient (production)
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini")
    )

    # ── Gemini (prototype) ────────────────────────────────────────────────────
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    # Pinned to 2.5-flash — higher reasoning quality at same free-tier price.
    # Free tier: 500 req/day (vs 1,500 for 1.5-flash) — monitor quota in
    # Google AI Studio. Switch back to gemini-1.5-flash-latest if you hit limits.
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash-preview-04-17")
    )

    # ── Anthropic (production) ────────────────────────────────────────────────
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    anthropic_model: str = field(
        default_factory=lambda: os.getenv(
            "ANTHROPIC_MODEL", "claude-sonnet-4-20250514"
        )
    )

    # ── Generation settings ───────────────────────────────────────────────────
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "8192"))
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )

    # ── Redis Streams (replaces Kafka for prototype) ──────────────────────────
    redis_url: str = field(
        default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0")
    )
    redis_stream_bundles: str = field(
        default_factory=lambda: os.getenv("REDIS_STREAM_BUNDLES", "context-bundles")
    )
    redis_stream_insights: str = field(
        default_factory=lambda: os.getenv("REDIS_STREAM_INSIGHTS", "session-insights")
    )
    redis_group_id: str = field(
        default_factory=lambda: os.getenv("REDIS_GROUP_ID", "behaviorlens")
    )

    # ── Vector DB (ChromaDB for prototype) ────────────────────────────────────
    chroma_host: str = field(
        default_factory=lambda: os.getenv("CHROMA_HOST", "localhost")
    )
    chroma_port: int = field(
        default_factory=lambda: int(os.getenv("CHROMA_PORT", "8001"))
    )
    chroma_collection: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION", "session_embeddings")
    )

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    postgres_dsn: str = field(
        default_factory=lambda: (
            f"postgresql://"
            f"{os.getenv('POSTGRES_USER', 'bl_user')}:"
            f"{os.getenv('POSTGRES_PASSWORD', 'bl_pass_local')}@"
            f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
            f"{os.getenv('POSTGRES_PORT', '5432')}/"
            f"{os.getenv('POSTGRES_DB', 'behaviorlens')}"
        )
    )

    # ── Retry / resilience ────────────────────────────────────────────────────
    max_retries: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3"))
    )
    retry_reduced_context: bool = field(
        default_factory=lambda: os.getenv("RETRY_REDUCED_CONTEXT", "true").lower() == "true"
    )

    @classmethod
    def from_env(cls) -> "InferenceConfig":
        """Factory — creates config fully from environment variables."""
        return cls()

    def validate(self) -> None:
        """Raise ValueError if required keys are missing for the chosen provider."""
        if self.llm_provider == "gemini" and not self.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Get a free key at https://aistudio.google.com/app/apikey"
            )
            )
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set for production provider.")