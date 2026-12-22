from types import SimpleNamespace

import pytest

from temporal_memory.answer import (
    INSUFFICIENT_EVIDENCE,
    CitationError,
    answer_question,
    build_answer_prompt,
    parse_citation_indices,
)
from temporal_memory.config import Settings
from temporal_memory.llm import CloudChatClient
from temporal_memory.models import Passage


def p(i=1):
    return Passage(
        f"p{i}", "fts", f"quote {i}", 1.0, (f"m{i}",), "d1",
        "2023-10-04T09:16:00+05:30", "Bob", f"quote {i}",
    )


class FakeChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def complete(self, messages, *, max_tokens=1200, temperature=0.0):
        self.calls.append(messages)
        return self.replies.pop(0)


async def test_citation_includes_the_source_file_name():
    passage = Passage(
        "p1", "fts", "quote", 1.0, ("m1",), "d1", None, None, "quote",
        file_name="chat.txt",
    )
    result = await answer_question(
        "How did Alice feel?", [passage], FakeChat(["Alice was anxious [1]."])
    )
    assert result.citations[0].file_name == "chat.txt"


async def test_unconfigured_chat_client_fails_fast():
    # graphiti_core calls load_dotenv() at import time, so a real .env leaks
    # into os.environ; pin empty values instead of relying on ambient state.
    client = CloudChatClient(
        Settings(_env_file=None, llm_api_key="", llm_model="")
    )
    with pytest.raises(RuntimeError, match="not configured"):
        await client.complete([{"role": "user", "content": "hi"}])


def test_parse_citations_valid():
    assert parse_citation_indices("Yes [1] and [2].", 2) == [1, 2]


def test_parse_citations_deduplicates_in_appearance_order():
    assert parse_citation_indices("A [2] B [1] C [2]", 2) == [2, 1]


def test_parse_citations_rejects_out_of_range():
    with pytest.raises(CitationError):
        parse_citation_indices("Yes [3].", 2)


async def test_answer_retries_when_citation_is_missing():
    chat = FakeChat(["Alice was anxious.", "Alice was anxious [1]."])
    result = await answer_question("How did Alice feel?", [p(1)], chat)
    assert result.answer == "Alice was anxious [1]."
    assert len(result.citations) == 1
    assert result.citations[0].message_id == "m1"
    assert len(chat.calls) == 2


async def test_unanswerable_without_passages_does_not_call_model():
    chat = FakeChat([])
    result = await answer_question("Unknown?", [], chat)
    assert result.answer == INSUFFICIENT_EVIDENCE
    assert result.citations == ()
    assert chat.calls == []


async def test_exact_insufficient_answer_is_allowed():
    chat = FakeChat([INSUFFICIENT_EVIDENCE])
    result = await answer_question("Unknown?", [p(1)], chat)
    assert result.answer == INSUFFICIENT_EVIDENCE
    assert result.citations == ()


async def test_answer_raises_when_retry_also_has_no_citation():
    chat = FakeChat(["No citation.", "Still no citation."])
    with pytest.raises(CitationError):
        await answer_question("Question?", [p(1)], chat)
    assert len(chat.calls) == 2


def test_prompt_contains_rules_and_numbered_evidence():
    messages = build_answer_prompt("How did Alice feel?", [p(1), p(2)])
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "Use only the evidence passages" in system
    assert "Every factual sentence needs a [n] citation" in system
    assert "Do not use outside knowledge" in system
    assert "Do not invent dates, feelings, or events" in system
    assert INSUFFICIENT_EVIDENCE in system
    assert "Keep names and original Hinglish phrases" in system
    assert "How did Alice feel?" in user
    assert "[1] (2023-10-04T09:16:00+05:30, Bob, d1) quote 1" in user
    assert "[2] (2023-10-04T09:16:00+05:30, Bob, d1) quote 2" in user


async def test_cloud_chat_client_uses_answer_model():
    calls = {}

    class Completions:
        async def create(self, **kwargs):
            calls.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer text"))]
            )

    class Client:
        chat = SimpleNamespace(completions=Completions())

    settings = Settings(
        _env_file=None,
        llm_model="base-model",
        llm_answer_model="answer-model",
        llm_api_key="key",
        llm_base_url="http://llm.test",
    )
    client = CloudChatClient(settings, client=Client())
    answer = await client.complete([{"role": "user", "content": "hi"}])
    assert answer == "answer text"
    assert calls["model"] == "answer-model"
