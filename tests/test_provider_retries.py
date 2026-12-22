from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError, APITimeoutError, InternalServerError

from temporal_memory.config import Settings
from temporal_memory.embeddings import CloudEmbeddingClient
from temporal_memory.llm import CloudChatClient


async def no_sleep(_seconds):
    return None


def timeout_error():
    return APITimeoutError(httpx.Request("POST", "http://test"))


def status_error(status_code):
    request = httpx.Request("POST", "http://test")
    response = httpx.Response(status_code, request=request)
    if status_code >= 500:
        return InternalServerError("server error", response=response, body=None)
    return APIStatusError("bad request", response=response, body=None)


class ChatCompletions:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
        )


class FakeChatClient:
    def __init__(self, errors):
        self.chat = SimpleNamespace(completions=ChatCompletions(errors))


class Embeddings:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(
            data=[
                SimpleNamespace(embedding=[1.0, 0.0]) for _ in kwargs["input"]
            ]
        )


class FakeEmbeddingClient:
    def __init__(self, errors):
        self.embeddings = Embeddings(errors)


def chat_settings():
    return Settings(
        _env_file=None,
        allow_cloud_llm=True,
        llm_api_key="key",
        llm_model="model",
        llm_base_url="http://test",
    )


async def test_chat_retries_timeout(monkeypatch):
    monkeypatch.setattr("temporal_memory.llm.asyncio.sleep", no_sleep)
    fake = FakeChatClient([timeout_error()])
    client = CloudChatClient(chat_settings(), client=fake)
    assert await client.complete([{"role": "user", "content": "hi"}]) == "answer"
    assert fake.chat.completions.calls == 2


async def test_chat_retries_server_error(monkeypatch):
    monkeypatch.setattr("temporal_memory.llm.asyncio.sleep", no_sleep)
    fake = FakeChatClient([status_error(503)])
    client = CloudChatClient(chat_settings(), client=fake)
    assert await client.complete([{"role": "user", "content": "hi"}]) == "answer"
    assert fake.chat.completions.calls == 2


async def test_chat_does_not_retry_client_error(monkeypatch):
    monkeypatch.setattr("temporal_memory.llm.asyncio.sleep", no_sleep)
    fake = FakeChatClient([status_error(400)])
    client = CloudChatClient(chat_settings(), client=fake)
    with pytest.raises(APIStatusError):
        await client.complete([{"role": "user", "content": "hi"}])
    assert fake.chat.completions.calls == 1


async def test_embedding_retries_timeout(monkeypatch):
    monkeypatch.setattr("temporal_memory.embeddings.asyncio.sleep", no_sleep)
    fake = FakeEmbeddingClient([timeout_error()])
    client = CloudEmbeddingClient(
        "http://test", "key", "model", dim=2, client=fake, send_dimensions=False
    )
    assert await client.embed(["hi"]) == [[1.0, 0.0]]
    assert fake.embeddings.calls == 2


async def test_embedding_retries_server_error(monkeypatch):
    monkeypatch.setattr("temporal_memory.embeddings.asyncio.sleep", no_sleep)
    fake = FakeEmbeddingClient([status_error(502)])
    client = CloudEmbeddingClient(
        "http://test", "key", "model", dim=2, client=fake, send_dimensions=False
    )
    assert await client.embed(["hi"]) == [[1.0, 0.0]]
    assert fake.embeddings.calls == 2
