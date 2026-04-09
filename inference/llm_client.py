"""
inference/llm_client.py
───────────────────────
Unified LLM client that abstracts over:
  - Google Gemini 2.5 Flash  (prototype — free tier, no credit card)
  - Anthropic Claude Sonnet 4 (production — 1-line config switch)

Both backends expose the same interface: `generate(prompt, images) → str`
Switching is controlled entirely by LLM_PROVIDER env var.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import structlog
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from inference.config import InferenceConfig

logger = structlog.get_logger(__name__)


# ─────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────

class LLMError(Exception):
    """Base LLM client error."""

class LLMRateLimitError(LLMError):
    """Rate limit hit — caller should back off and retry."""

class LLMValidationError(LLMError):
    """Model output failed schema validation."""


# ─────────────────────────────────────────────
# Base Interface
# ─────────────────────────────────────────────

class BaseLLMClient:
    def __init__(self, config: InferenceConfig):
        self.config = config

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        raise NotImplementedError

    def _load_image_as_b64(self, path: str) -> tuple[str, str]:
        """Returns (base64_data, mime_type)."""
        p = Path(path)
        mime_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }
        mime = mime_map.get(p.suffix.lower(), "image/jpeg")
        with open(p, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8"), mime

    def _is_placeholder(self, path: str) -> bool:
        """
        Placeholder frames are ~324 bytes. Real frames are always >1 KB.
        Skip placeholders to avoid API rejections on empty images.
        """
        try:
            return Path(path).stat().st_size < 1024
        except OSError:
            return True


# ─────────────────────────────────────────────
# Gemini Flash Client (Prototype)
# ─────────────────────────────────────────────

class GeminiFlashClient(BaseLLMClient):
    """
    Prototype LLM client — Google Gemini 2.5 Flash.
    Fully multimodal: accepts SDK event text + video frame images.

    Free tier: ~250 req/day. No credit card required.
    Get a key: https://aistudio.google.com/app/apikey

    Config:
        LLM_PROVIDER=gemini
        GEMINI_API_KEY=your_key
        GEMINI_MODEL=gemini-2.5-flash   (default)
    """

    def __init__(self, config: InferenceConfig):
        super().__init__(config)
        try:
            import google.generativeai as genai  # type: ignore
        except ImportError:
            raise ImportError(
                "google-generativeai not installed. Run: pip install google-generativeai"
            )

        genai.configure(api_key=config.gemini_api_key)
        self._model = genai.GenerativeModel(
            model_name=config.gemini_model,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=config.max_tokens,
                temperature=config.temperature,
            ),
        )
        self._genai = genai
        logger.info("Gemini Flash client initialized",
                    model=config.gemini_model, provider="gemini")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(LLMRateLimitError),
    )
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        parts: list[Any] = [f"{system_prompt}\n\n---\n\n{user_prompt}"]

        if image_paths:
            for path in image_paths:
                if self._is_placeholder(path):
                    logger.debug("Skipping placeholder image", path=path)
                    continue
                b64_data, mime = self._load_image_as_b64(path)
                parts.append({"mime_type": mime, "data": base64.b64decode(b64_data)})

        t0 = time.monotonic()
        try:
            response = self._model.generate_content(parts)
            logger.debug("Gemini Flash response",
                         latency_ms=int((time.monotonic() - t0) * 1000),
                         finish_reason=str(response.candidates[0].finish_reason)
                         if response.candidates else "unknown")
            return response.text

        except Exception as exc:
            err_str = str(exc).lower()
            if "quota" in err_str or "rate" in err_str or "429" in err_str:
                logger.warning("Gemini rate limit hit, retrying", error=str(exc))
                raise LLMRateLimitError(str(exc)) from exc
            logger.error("Gemini generation error", error=str(exc))
            raise LLMError(f"Gemini error: {exc}") from exc


# ─────────────────────────────────────────────
# Anthropic Claude Client (Production)
# ─────────────────────────────────────────────

class AnthropicClaudeClient(BaseLLMClient):
    """
    Production LLM client — Anthropic Claude Sonnet 4.
    Superior structured output compliance and vision quality per ADR-003.
    Fully multimodal.

    Config:
        LLM_PROVIDER=anthropic
        ANTHROPIC_API_KEY=your_key
        ANTHROPIC_MODEL=claude-sonnet-4-20250514   (default)
    """

    def __init__(self, config: InferenceConfig):
        super().__init__(config)
        try:
            import anthropic  # type: ignore
        except ImportError:
            raise ImportError("anthropic not installed. Run: pip install anthropic")

        self._client = anthropic.AsyncAnthropic(api_key=config.anthropic_api_key)
        self._model = config.anthropic_model
        logger.info("Anthropic Claude client initialized",
                    model=self._model, provider="anthropic")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        retry=retry_if_exception_type(LLMRateLimitError),
    )
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        import anthropic  # type: ignore

        # Images prepended before text so the model sees visual context first
        content: list[dict[str, Any]] = []

        if image_paths:
            for path in image_paths:
                if self._is_placeholder(path):
                    logger.debug("Skipping placeholder image", path=path)
                    continue
                b64_data, mime = self._load_image_as_b64(path)
                content.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64_data},
                })

        content.append({"type": "text", "text": user_prompt})

        t0 = time.monotonic()
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=max_tokens or self.config.max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": content}],
            )
            logger.debug("Anthropic response",
                         latency_ms=int((time.monotonic() - t0) * 1000),
                         stop_reason=response.stop_reason,
                         input_tokens=response.usage.input_tokens,
                         output_tokens=response.usage.output_tokens)
            return response.content[0].text

        except Exception as exc:
            err_str = str(exc).lower()
            if "rate_limit" in err_str or "overloaded" in err_str or "529" in err_str:
                raise LLMRateLimitError(str(exc)) from exc
            raise LLMError(f"Anthropic error: {exc}") from exc


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def create_llm_client(config: InferenceConfig) -> BaseLLMClient:
    """
    Returns the appropriate LLM client based on LLM_PROVIDER env var.

    Prototype:   LLM_PROVIDER=gemini    → GeminiFlashClient
    Production:  LLM_PROVIDER=anthropic → AnthropicClaudeClient

    One-line switch: change LLM_PROVIDER in .env and restart inference.router.
    All agent code and Pydantic schemas are identical across both providers.
    """
    provider = config.llm_provider.lower()

    if provider == "gemini":
        if not config.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY not set. "
                "Get a free key at: https://aistudio.google.com/app/apikey"
            )
        return GeminiFlashClient(config)

    elif provider == "anthropic":
        if not config.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY not set for production provider.")
        return AnthropicClaudeClient(config)

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER={provider!r}. Valid options: 'gemini', 'anthropic'"
        )
