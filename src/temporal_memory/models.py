from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    file_name: str
    source_type: str
    sha256: str
    raw_path: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedMessage:
    id: str
    source_order: int
    sender: str | None
    sent_at: datetime | None
    text: str
    is_system: bool = False


@dataclass(frozen=True)
class ParsedDocument:
    id: str
    file_name: str
    source_type: str
    conversation_id: str
    messages: tuple[ParsedMessage, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkDraft:
    id: str
    document_id: str
    conversation_id: str
    start_message_id: str
    end_message_id: str
    start_at: datetime | None
    end_at: datetime | None
    text: str
    token_count: int


@dataclass(frozen=True)
class Passage:
    id: str
    source: str
    text: str
    score: float
    message_ids: tuple[str, ...]
    document_id: str | None
    timestamp: str | None
    sender: str | None
    quote: str
    file_name: str | None = None
    valid_at: str | None = None
    invalid_at: str | None = None


@dataclass(frozen=True)
class Citation:
    index: int
    passage_id: str
    message_id: str | None
    document_id: str | None
    timestamp: str | None
    sender: str | None
    quote: str
    file_name: str | None = None


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    citations: tuple[Citation, ...]
    passages: tuple[Passage, ...]
