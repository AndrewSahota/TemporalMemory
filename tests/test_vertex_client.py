import asyncio
import json
from types import SimpleNamespace

import pytest
from google.genai.errors import APIError
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

from temporal_memory.graph.llm_client import VertexGeminiLLMClient


class _Response:
    def __init__(self, text, *, prompt=120, candidates=30, thoughts=0):
        self.text = text
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=prompt,
            candidates_token_count=candidates,
            thoughts_token_count=thoughts,
        )


class _Models:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class _Aio:
    def __init__(self, models):
        self.models = models


class _Client:
    def __init__(self, responses):
        self.aio = _Aio(_Models(responses))

    @property
    def calls(self):
        return self.aio.models.calls


def _client(responses, thinking_level="minimal"):
    fake = _Client(responses)
    client = VertexGeminiLLMClient(
        LLMConfig(model="gemini-3.5-flash-lite", temperature=0.0, max_tokens=256),
        project="test-project",
        thinking_level=thinking_level,
        client=fake,
    )
    return client, fake


async def test_max_output_tokens_override_replaces_per_call_cap():
    fake = _Client([_Response('{"ok": true}')])
    client = VertexGeminiLLMClient(
        LLMConfig(model="gemini-3.5-flash-lite", temperature=0.0, max_tokens=256),
        project="test-project",
        max_output_tokens=65_535,
        client=fake,
    )
    await client._generate_response(
        [Message(role="user", content="hi")], max_tokens=64
    )
    assert fake.calls[0]["config"].max_output_tokens == 65_535


async def test_system_message_becomes_system_instruction():
    client, fake = _client([_Response('{"ok": true}')])
    await client._generate_response(
        [
            Message(role="system", content="be terse"),
            Message(role="user", content="hello"),
        ],
        max_tokens=64,
    )
    config = fake.calls[0]["config"]
    assert config.system_instruction == "be terse"
    assert fake.calls[0]["contents"][0].role == "user"
    assert config.response_mime_type == "application/json"
    assert config.max_output_tokens == 64


async def test_consecutive_same_role_messages_are_merged():
    client, fake = _client([_Response('{"ok": true}')])
    await client._generate_response(
        [
            Message(role="user", content="one"),
            Message(role="user", content="two"),
            Message(role="assistant", content="three"),
        ]
    )
    contents = fake.calls[0]["contents"]
    assert [content.role for content in contents] == ["user", "model"]
    assert len(contents[0].parts) == 2


async def test_response_model_is_validated():
    class Output(BaseModel):
        ok: bool

    client, fake = _client([_Response('{"ok": true}')])
    result = await client._generate_response(
        [Message(role="user", content="hi")], response_model=Output
    )
    assert result == {"ok": True}
    assert fake.calls[0]["config"].response_schema is Output


async def test_schema_echo_is_unwrapped():
    class Output(BaseModel):
        ok: bool

    client, _ = _client([_Response('{"type": "object", "properties": {"ok": true}}')])
    result = await client._generate_response(
        [Message(role="user", content="hi")], response_model=Output
    )
    assert result == {"ok": True}


async def test_thinking_tokens_count_as_output():
    client, _ = _client([_Response('{"ok": true}', prompt=100, candidates=20, thoughts=5)])
    await client._generate_response([Message(role="user", content="hi")])
    assert client.usage.input_tokens == 100
    assert client.usage.output_tokens == 25


async def test_minimal_thinking_is_configured():
    client, fake = _client([_Response('{"ok": true}')], thinking_level="minimal")
    await client._generate_response([Message(role="user", content="hi")])
    thinking = fake.calls[0]["config"].thinking_config
    assert thinking is not None
    assert "minimal" in str(thinking.thinking_level).lower()

    client, fake = _client([_Response('{"ok": true}')], thinking_level="default")
    await client._generate_response([Message(role="user", content="hi")])
    assert fake.calls[0]["config"].thinking_config is None


async def test_retryable_api_error_is_retried(monkeypatch):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr("temporal_memory.graph.llm_client.asyncio.sleep", no_sleep)
    error = APIError(429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota"}})
    client, fake = _client([error, _Response('{"ok": true}')])
    result = await client._generate_response([Message(role="user", content="hi")])
    assert result == {"ok": True}
    assert len(fake.calls) == 2


async def test_non_retryable_api_error_propagates():
    error = APIError(400, {"error": {"status": "INVALID_ARGUMENT", "message": "bad"}})
    client, _ = _client([error])
    with pytest.raises(APIError):
        await client._generate_response([Message(role="user", content="hi")])


async def test_thinking_rejection_falls_back_to_plain_request():
    error = APIError(
        400,
        {
            "error": {
                "status": "INVALID_ARGUMENT",
                "message": "thinking_level is not supported by this model.",
            }
        },
    )
    client, fake = _client([error, _Response('{"ok": true}')])

    result = await client._generate_response([Message(role="user", content="hi")])

    assert result == {"ok": True}
    assert fake.calls[0]["config"].thinking_config is not None
    assert fake.calls[1]["config"].thinking_config is None


def _schema_echo_content(schema_json):
    marker = "Respond with a JSON object in the following format:"
    return f"Extract facts.\n\n{marker}\n\n{schema_json}"


async def test_matching_schema_echo_is_stripped():
    class Output(BaseModel):
        ok: bool

    schema_json = json.dumps(Output.model_json_schema())
    client, fake = _client([_Response('{"ok": true}')])

    await client._generate_response(
        [Message(role="user", content=_schema_echo_content(schema_json))],
        response_model=Output,
    )

    sent = fake.calls[0]["contents"][0].parts[0].text
    assert "Respond with a JSON object" not in sent
    assert sent == "Extract facts."
    assert fake.calls[0]["config"].response_schema is Output


async def test_mismatched_schema_echo_is_kept():
    class Output(BaseModel):
        ok: bool

    client, fake = _client([_Response('{"ok": true}')])

    await client._generate_response(
        [Message(role="user", content=_schema_echo_content('{"unexpected": 1}'))],
        response_model=Output,
    )

    sent = fake.calls[0]["contents"][0].parts[0].text
    assert "Respond with a JSON object" in sent


async def test_schema_echo_untouched_without_response_model():
    class Output(BaseModel):
        ok: bool

    schema_json = json.dumps(Output.model_json_schema())
    client, fake = _client([_Response('{"ok": true}')])

    await client._generate_response(
        [Message(role="user", content=_schema_echo_content(schema_json))]
    )

    sent = fake.calls[0]["contents"][0].parts[0].text
    assert "Respond with a JSON object" in sent


class _HangingModels:
    async def generate_content(self, **kwargs):
        # Never completes; must not rely on asyncio.sleep, which the test
        # monkeypatches to a no-op for the retry backoff.
        await asyncio.Event().wait()


class _HangingClient:
    def __init__(self):
        self.aio = SimpleNamespace(models=_HangingModels())


async def test_hung_call_times_out_instead_of_stalling(monkeypatch):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr("temporal_memory.graph.llm_client.asyncio.sleep", no_sleep)
    client = VertexGeminiLLMClient(
        LLMConfig(model="gemini-3.5-flash-lite", temperature=0.0, max_tokens=256),
        project="test-project",
        client=_HangingClient(),
        request_timeout=0.05,
    )
    with pytest.raises(asyncio.TimeoutError):
        await client._generate_response([Message(role="user", content="hi")])
