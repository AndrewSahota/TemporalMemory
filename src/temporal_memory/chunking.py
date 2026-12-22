from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache

import tiktoken

from temporal_memory.ids import stable_id
from temporal_memory.models import ChunkDraft, ParsedDocument, ParsedMessage


@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text, disallowed_special=()))


def format_message_line(message: ParsedMessage) -> str:
    stamp = message.sent_at.strftime("%Y-%m-%d %H:%M") if message.sent_at else "unknown-time"
    return f"[{stamp}] {message.sender or 'system'}: {message.text}"


def _chunk(
    doc: ParsedDocument,
    messages: tuple[ParsedMessage, ...],
    text: str,
    token_count: int,
    part: int | None = None,
) -> ChunkDraft:
    first, last = messages[0], messages[-1]
    id_parts = ["chk", doc.id, first.id, last.id, text]
    if part is not None:
        # Oversized messages can repeat identical text across pieces; the part
        # index keeps their IDs distinct without changing whole-message IDs.
        id_parts.append(str(part))
    return ChunkDraft(
        id=stable_id(*id_parts),
        document_id=doc.id,
        conversation_id=doc.conversation_id,
        start_message_id=first.id,
        end_message_id=last.id,
        start_at=first.sent_at,
        end_at=last.sent_at,
        text=text,
        token_count=token_count,
    )


def _split_oversized(
    doc: ParsedDocument,
    message: ParsedMessage,
    max_tokens: int,
    overlap_tokens: int,
    token_counter: Callable[[str], int],
) -> list[ChunkDraft]:
    words = message.text.split()
    if not words:
        return [_chunk(doc, (message,), format_message_line(message), 0)]

    def piece_text(piece_words: list[str]) -> str:
        return format_message_line(replace(message, text=" ".join(piece_words)))

    total = max(token_counter(message.text), 1)
    words_per_piece = max(1, min(len(words), int(max_tokens * len(words) / total)))
    while words_per_piece > 1:
        too_big = any(
            token_counter(piece_text(words[pos : pos + words_per_piece])) > max_tokens
            for pos in range(0, len(words), words_per_piece)
        )
        if not too_big:
            break
        words_per_piece = max(1, int(words_per_piece * 0.75))

    overlap_words = 0
    if words_per_piece > 1:
        overlap_words = min(
            words_per_piece - 1, int(overlap_tokens * len(words) / total)
        )

    chunks: list[ChunkDraft] = []
    position = 0
    while position < len(words):
        text = piece_text(words[position : position + words_per_piece])
        chunks.append(
            _chunk(doc, (message,), text, token_counter(text), part=len(chunks))
        )
        if position + words_per_piece >= len(words):
            break
        position += max(1, words_per_piece - overlap_words)
    return chunks


def chunk_document(
    doc: ParsedDocument,
    max_tokens: int = 1200,
    overlap_tokens: int = 100,
    token_counter: Callable[[str], int] = count_tokens,
    session_gap_minutes: int | None = 45,
) -> list[ChunkDraft]:
    if not doc.messages:
        return []

    def starts_new_session(previous: ParsedMessage, current: ParsedMessage) -> bool:
        if session_gap_minutes is None or session_gap_minutes <= 0:
            return False
        if previous.sent_at is None or current.sent_at is None:
            return False
        return (
            current.sent_at - previous.sent_at
        ).total_seconds() > session_gap_minutes * 60

    counts = [
        max(0, token_counter(format_message_line(message))) for message in doc.messages
    ]
    chunks: list[ChunkDraft] = []
    index = 0
    while index < len(doc.messages):
        if counts[index] > max_tokens:
            chunks.extend(
                _split_oversized(
                    doc, doc.messages[index], max_tokens, overlap_tokens, token_counter
                )
            )
            index += 1
            continue

        end = index
        packed_tokens = 0
        while (
            end < len(doc.messages)
            and not (
                end > index
                and starts_new_session(doc.messages[end - 1], doc.messages[end])
            )
            and counts[end] <= max_tokens
            and packed_tokens + counts[end] <= max_tokens
        ):
            packed_tokens += counts[end]
            end += 1

        text = "\n".join(format_message_line(m) for m in doc.messages[index:end])
        packed_tokens = token_counter(text)
        # Joined newlines add tokens; drop trailing messages until the real text fits.
        while packed_tokens > max_tokens and end - index > 1:
            end -= 1
            text = "\n".join(format_message_line(m) for m in doc.messages[index:end])
            packed_tokens = token_counter(text)

        chunks.append(_chunk(doc, doc.messages[index:end], text, packed_tokens))

        if end >= len(doc.messages):
            break

        # A session boundary never carries overlap into the next session.
        if starts_new_session(doc.messages[end - 1], doc.messages[end]):
            index = end
            continue

        start = end
        overlap = 0
        cursor = end - 1
        while cursor > index and overlap + counts[cursor] <= overlap_tokens:
            overlap += counts[cursor]
            start = cursor
            cursor -= 1
        index = start

    return chunks
