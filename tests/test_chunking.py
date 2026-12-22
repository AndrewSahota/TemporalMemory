import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from temporal_memory.chunking import chunk_document, format_message_line
from temporal_memory.models import ParsedDocument, ParsedMessage
from temporal_memory.parsers.whatsapp import parse_whatsapp


def word_count(text: str) -> int:
    return len(text.split())


def make_doc():
    messages = tuple(
        ParsedMessage(
            id=f"m{i}", source_order=i, sender="A",
            sent_at=datetime(2023, 10, 4, 9, 16 + i, tzinfo=UTC), text=text,
        )
        for i, text in enumerate(["one two three", "four five six", "seven eight nine"])
    )
    return ParsedDocument("doc-1", "chat.txt", "whatsapp", "chat", messages, {})


def test_chunk_budget_and_deterministic_ids():
    # Each formatted line is 6 whitespace tokens, so two lines fill a 12-token chunk.
    chunks = chunk_document(make_doc(), max_tokens=12, overlap_tokens=2, token_counter=word_count)
    assert len(chunks) == 2
    assert all(c.token_count <= 12 for c in chunks)
    assert chunks[0].start_message_id == "m0"
    assert chunks[-1].end_message_id == "m2"
    again = chunk_document(make_doc(), max_tokens=12, overlap_tokens=2, token_counter=word_count)
    assert [c.id for c in chunks] == [c.id for c in again]


def test_line_format():
    msg = make_doc().messages[0]
    assert format_message_line(msg) == "[2023-10-04 09:16] A: one two three"


def test_oversized_repeated_text_gets_unique_ids():
    message = ParsedMessage(
        "m0", 0, "A", datetime(2023, 10, 4, 9, 16, tzinfo=UTC), "word " * 20
    )
    doc = ParsedDocument("doc-1", "chat.txt", "whatsapp", "chat", (message,), {})
    chunks = chunk_document(doc, max_tokens=5, overlap_tokens=0, token_counter=word_count)
    assert len(chunks) > 1
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def make_doc_at(times):
    messages = tuple(
        ParsedMessage(
            id=f"m{i}", source_order=i, sender="A", sent_at=sent_at,
            text=f"message {i}",
        )
        for i, sent_at in enumerate(times)
    )
    return ParsedDocument("doc-1", "chat.txt", "whatsapp", "chat", messages, {})


def test_session_gap_forces_a_boundary_and_drops_overlap():
    doc = make_doc_at(
        [
            datetime(2023, 10, 4, 9, 0, tzinfo=UTC),
            datetime(2023, 10, 4, 9, 10, tzinfo=UTC),
            datetime(2023, 10, 4, 11, 0, tzinfo=UTC),
            datetime(2023, 10, 4, 11, 10, tzinfo=UTC),
        ]
    )

    chunks = chunk_document(
        doc, max_tokens=100, overlap_tokens=100, token_counter=word_count,
        session_gap_minutes=45,
    )

    assert [(c.start_message_id, c.end_message_id) for c in chunks] == [
        ("m0", "m1"),
        ("m2", "m3"),
    ]


def test_session_gap_is_strictly_greater_than_the_limit():
    doc = make_doc_at(
        [
            datetime(2023, 10, 4, 9, 0, tzinfo=UTC),
            datetime(2023, 10, 4, 9, 45, tzinfo=UTC),
            datetime(2023, 10, 4, 10, 31, tzinfo=UTC),
        ]
    )

    chunks = chunk_document(
        doc, max_tokens=100, overlap_tokens=0, token_counter=word_count,
        session_gap_minutes=45,
    )

    assert [(c.start_message_id, c.end_message_id) for c in chunks] == [
        ("m0", "m1"),
        ("m2", "m2"),
    ]


def test_unknown_timestamp_keeps_neighbours_in_the_same_session():
    doc = make_doc_at(
        [
            datetime(2023, 10, 4, 9, 0, tzinfo=UTC),
            None,
            datetime(2023, 10, 4, 11, 0, tzinfo=UTC),
            datetime(2023, 10, 4, 11, 10, tzinfo=UTC),
        ]
    )

    chunks = chunk_document(
        doc, max_tokens=100, overlap_tokens=100, token_counter=word_count,
        session_gap_minutes=45,
    )

    assert len(chunks) == 1
    assert chunks[0].start_message_id == "m0"
    assert chunks[0].end_message_id == "m3"


def test_zero_or_none_session_gap_disables_the_feature():
    doc = make_doc_at(
        [
            datetime(2023, 10, 4, 9, 0, tzinfo=UTC),
            datetime(2023, 10, 4, 11, 0, tzinfo=UTC),
            datetime(2023, 10, 4, 13, 0, tzinfo=UTC),
        ]
    )

    for gap in (0, None):
        chunks = chunk_document(
            doc, max_tokens=100, overlap_tokens=100, token_counter=word_count,
            session_gap_minutes=gap,
        )
        assert len(chunks) == 1


def test_overlap_within_a_session_is_unchanged_by_the_gap_option():
    doc = make_doc_at(
        [
            datetime(2023, 10, 4, 9, 0, tzinfo=UTC),
            datetime(2023, 10, 4, 9, 10, tzinfo=UTC),
            datetime(2023, 10, 4, 9, 20, tzinfo=UTC),
            datetime(2023, 10, 4, 9, 30, tzinfo=UTC),
        ]
    )

    without = chunk_document(
        doc, max_tokens=12, overlap_tokens=6, token_counter=word_count,
        session_gap_minutes=None,
    )
    with_gap = chunk_document(
        doc, max_tokens=12, overlap_tokens=6, token_counter=word_count,
        session_gap_minutes=45,
    )

    assert len(without) > 1
    assert [c.id for c in without] == [c.id for c in with_gap]


REAL_PROTOTYPE = Path(__file__).parent.parent / "data" / "inbox" / "sample_chat.txt"


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_PARSER_INTEGRATION") != "1" or not REAL_PROTOTYPE.exists(),
    reason="set RUN_PARSER_INTEGRATION=1 and place the real exports in data/inbox",
)
def test_prototype_chunk_count():
    doc = parse_whatsapp(REAL_PROTOTYPE, "doc-real")
    chunks = chunk_document(doc, max_tokens=1200, overlap_tokens=100)
    assert 35 <= len(chunks) <= 55
