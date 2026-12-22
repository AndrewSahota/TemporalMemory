from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types
from google.genai.errors import APIError
from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.config import LLMConfig, ModelSize
from graphiti_core.prompts.models import Message
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

_SCHEMA_ECHO_MARKER = "Respond with a JSON object in the following format:"


def _strip_schema_echo(messages: list[Message], response_model: type[BaseModel]) -> None:
    """Drop the schema text the base client appends to the prompt.

    The native response_schema already enforces the same shape, so the
    pasted copy is pure per-call token overhead.
    """
    expected = json.dumps(response_model.model_json_schema())
    for message in reversed(messages):
        marker_at = message.content.rfind(_SCHEMA_ECHO_MARKER)
        if marker_at == -1:
            continue
        echoed = message.content[marker_at + len(_SCHEMA_ECHO_MARKER) :].strip()
        if echoed == expected:
            message.content = message.content[:marker_at].rstrip()
        return


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from a model response, tolerating fences and prose."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("response is not valid JSON")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError("response is not valid JSON") from error
    if not isinstance(data, dict):
        raise ValueError("response is not valid JSON")  # noqa: TRY004 - response validation
    return data


class ChatCompletionsLLMClient(LLMClient):
    """Graphiti LLM client for any OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        config: LLMConfig,
        client: Any | None = None,
        json_mode: bool = True,
        token_param: str = "max_tokens",
        thinking: str = "default",
    ) -> None:
        super().__init__(config=config, cache=False)
        self.client = client or AsyncOpenAI(
            api_key=config.api_key, base_url=config.base_url or None, timeout=120
        )
        self.json_mode = json_mode
        self.token_param = token_param
        self.thinking = thinking
        self.usage = TokenUsage()

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 8192,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        payload = [{"role": message.role, "content": message.content} for message in messages]
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": payload,
            "temperature": self.temperature,
            self.token_param: max_tokens,
        }
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.thinking != "default":
            kwargs["extra_body"] = {"thinking": {"type": self.thinking}}

        response = await self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        data = parse_json_object(content)
        if response_model is not None:
            data = response_model.model_validate(data).model_dump()

        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage.input_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.usage.output_tokens += getattr(usage, "completion_tokens", 0) or 0
        return data


def _vertex_contents(messages: list[Message]) -> tuple[str | None, list[types.Content]]:
    """Split Graphiti messages into a system instruction and Gemini contents."""
    system_parts: list[str] = []
    contents: list[types.Content] = []
    for message in messages:
        text = message.content or ""
        if message.role == "system":
            system_parts.append(text)
            continue
        role = "model" if message.role == "assistant" else "user"
        if contents and contents[-1].role == role:
            contents[-1].parts.append(types.Part.from_text(text=text))
        else:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    return "\n\n".join(system_parts) or None, contents


class VertexGeminiLLMClient(LLMClient):
    """Graphiti LLM client for Gemini models on Vertex AI via ADC."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        project: str,
        location: str = "global",
        thinking_level: str = "minimal",
        max_output_tokens: int | None = None,
        client: Any | None = None,
        request_timeout: float = 300.0,
    ) -> None:
        super().__init__(config=config, cache=False)
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self.request_timeout = request_timeout
        self.client = client or genai.Client(
            vertexai=True,
            project=project,
            location=location,
        )
        self.usage = TokenUsage()
        # Token counts only (no prompt/response content) for cost diagnostics.
        self.calls: list[tuple[int, int]] = []

    async def _call(self, *, model: str, contents: list[types.Content], config: types.GenerateContentConfig):
        for attempt in range(4):
            try:
                # Vertex occasionally leaves a request hanging instead of
                # erroring; without a deadline one wedged call stalls the
                # whole extraction run.
                return await asyncio.wait_for(
                    self.client.aio.models.generate_content(
                        model=model, contents=contents, config=config
                    ),
                    timeout=self.request_timeout,
                )
            except (APIError, TimeoutError) as error:
                retryable = isinstance(error, TimeoutError) or (
                    error.code in _RETRYABLE_STATUS
                )
                if not retryable or attempt == 3:
                    raise
                await asyncio.sleep(min(60, 5 * (2**attempt)))

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 8192,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        if response_model is not None:
            _strip_schema_echo(messages, response_model)
        system_instruction, contents = _vertex_contents(messages)
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens or max_tokens,
            "response_mime_type": "application/json",
        }
        # Graphiti also appends the JSON schema to the prompt, but Gemini follows
        # a native response_schema more reliably than schema-shaped prose.
        if response_model is not None:
            config_kwargs["response_schema"] = response_model
        if self.thinking_level != "default":
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level.upper()
            )
        config = types.GenerateContentConfig(**config_kwargs)

        try:
            response = await self._call(
                model=model or self.model, contents=contents, config=config
            )
        except APIError as error:
            # Pre-3.x Gemini models reject thinking_level outright; degrade to
            # a plain request rather than failing every extraction call.
            if error.code == 400 and "thinking_level is not supported" in str(error):
                config_kwargs.pop("thinking_config", None)
                response = await self._call(
                    model=model or self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
            else:
                raise
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            input_tokens = getattr(usage, "prompt_token_count", 0) or 0
            output_tokens = (
                (getattr(usage, "candidates_token_count", 0) or 0)
                + (getattr(usage, "thoughts_token_count", 0) or 0)
            )
            self.usage.input_tokens += input_tokens
            self.usage.output_tokens += output_tokens
            self.calls.append(
                (
                    input_tokens,
                    output_tokens,
                    getattr(usage, "cached_content_token_count", 0) or 0,
                )
            )

        text = response.text
        if not text:
            raise ValueError("Gemini returned no text")
        data = parse_json_object(text)
        if response_model is not None:
            data = _validate_response(data, response_model)
        return data


def _validate_response(
    data: dict[str, Any], response_model: type[BaseModel]
) -> dict[str, Any]:
    """Validate a response, unwrapping Gemini's occasional schema echo.

    Some Gemini versions answer with ``{"properties": {...}, "type": "object"}``
    instead of the object the schema describes. Try the inner object before
    failing so a schema echo does not abort a whole episode.
    """
    try:
        return response_model.model_validate(data).model_dump()
    except ValidationError as error:
        inner = data.get("properties")
        if isinstance(inner, dict):
            try:
                return response_model.model_validate(inner).model_dump()
            except ValidationError:
                raise error from None
        raise
