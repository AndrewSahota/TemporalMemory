from __future__ import annotations

import asyncio
from typing import Any, Protocol

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from temporal_memory.config import Settings


class LLMNotConfigured(RuntimeError):
    """Raised when answer generation has no usable provider configuration."""


class ChatClient(Protocol):
    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> str: ...


class CloudChatClient:
    """OpenAI-compatible chat client for answer generation."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.model = settings.llm_answer_model or settings.llm_model
        self.token_param = settings.llm_token_param
        self.thinking = settings.llm_answer_thinking
        api_key = settings.llm_api_key.get_secret_value()
        self._configured = client is not None or (bool(api_key) and bool(self.model))
        if client is not None:
            self._client = client
        elif self._configured:
            self._client = AsyncOpenAI(
                api_key=api_key,
                base_url=settings.llm_base_url or None,
                timeout=120,
            )
        else:
            self._client = None

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> str:
        if not self._configured:
            raise LLMNotConfigured(
                "answer model is not configured "
                "(set TM_LLM_API_KEY and TM_LLM_MODEL or TM_LLM_ANSWER_MODEL)"
            )
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    self.token_param: max_tokens,
                }
                if self.thinking != "default":
                    kwargs["extra_body"] = {"thinking": {"type": self.thinking}}
                response = await self._client.chat.completions.create(**kwargs)
                return response.choices[0].message.content or ""
            except (
                httpx.HTTPError,
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
            ) as error:
                last_error = error
                if attempt == 2:
                    break
                await asyncio.sleep(2**attempt)
            except APIStatusError as error:
                if error.status_code < 500:
                    raise
                last_error = error
                if attempt == 2:
                    break
                await asyncio.sleep(2**attempt)
        assert last_error is not None
        raise last_error
