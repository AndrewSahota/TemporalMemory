import sqlite3
from datetime import UTC, datetime

import pytest

from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.ingest import persist_document
from temporal_memory.models import ChunkDraft, ParsedDocument, ParsedMessage
from temporal_memory.search.fts import (
    MAX_QUERY_TOKENS,
    build_fts_queries,
    build_fts_query,
    optimize_fts,
    search_fts,
)


def fixture(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x','chat.txt','now','{}')")
    messages = (
        ParsedMessage("m1", 0, "Bob", datetime(2023, 10, 4, 9, 16, tzinfo=UTC),
                      "There was a physics test????"),
        ParsedMessage("m2", 1, "Alice", datetime(2023, 10, 4, 9, 17, tzinfo=UTC),
                      "Haa I gave that"),
    )
    doc = ParsedDocument("d1", "chat.txt", "whatsapp", "chat", messages, {})
    chunks = [ChunkDraft("c1", "d1", "chat", "m1", "m2",
                         messages[0].sent_at, messages[1].sent_at,
                         "[2023-10-04 09:16] Bob: There was a physics test????\n"
                         "[2023-10-04 09:17] Alice: Haa I gave that", 20)]
    return conn, doc, chunks


def test_reimport_is_idempotent(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    persist_document(conn, doc, chunks)
    expected = {"messages": 2, "chunks": 1, "messages_fts": 2}
    for table, count in expected.items():
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == count


def test_reimport_preserves_extraction_checkpoints(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    conn.execute(
        "INSERT INTO graph_episodes VALUES "
        "('ep1','c1','personal_chats','now','processed',NULL)"
    )
    conn.commit()
    persist_document(conn, doc, chunks)
    assert conn.execute("SELECT count(*) FROM graph_episodes").fetchone()[0] == 1


def test_changed_chunk_settings_keep_existing_chunks_without_rechunk(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    conn.execute(
        "INSERT INTO graph_episodes VALUES "
        "('ep1','c1','personal_chats','now','processed',NULL)"
    )
    conn.commit()
    replacement = [
        ChunkDraft(
            "c9", "d1", "chat", "m1", "m2",
            chunks[0].start_at, chunks[0].end_at, "rechunked text", 20,
        )
    ]

    assert persist_document(conn, doc, replacement) is False
    assert [row[0] for row in conn.execute("SELECT id FROM chunks")] == ["c1"]
    assert conn.execute("SELECT count(*) FROM graph_episodes").fetchone()[0] == 1


def test_rechunk_applies_new_chunks_and_drops_checkpoints(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    conn.execute(
        "INSERT INTO graph_episodes VALUES "
        "('ep1','c1','personal_chats','now','processed',NULL)"
    )
    conn.commit()
    replacement = [
        ChunkDraft(
            "c9", "d1", "chat", "m1", "m2",
            chunks[0].start_at, chunks[0].end_at, "rechunked text", 20,
        )
    ]

    assert persist_document(conn, doc, replacement, rechunk=True) is True
    assert [row[0] for row in conn.execute("SELECT id FROM chunks")] == ["c9"]
    assert conn.execute("SELECT count(*) FROM graph_episodes").fetchone()[0] == 0


def test_changed_document_removes_old_checkpoints(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    assert persist_document(conn, doc, chunks) is True
    conn.execute(
        "INSERT INTO graph_episodes VALUES "
        "('ep1','c1','personal_chats','now','processed',NULL)"
    )
    conn.commit()

    changed_messages = (
        ParsedMessage(
            "m1", 0, "Bob", datetime(2023, 10, 4, 9, 16, tzinfo=UTC),
            "We studied chemistry instead",
        ),
    )
    changed_doc = ParsedDocument(
        "d1", "chat.txt", "whatsapp", "chat", changed_messages, {}
    )
    changed_chunks = [
        ChunkDraft(
            "c2",
            "d1",
            "chat",
            "m1",
            "m1",
            changed_messages[0].sent_at,
            changed_messages[0].sent_at,
            "[2023-10-04 09:16] Bob: We studied chemistry instead",
            10,
        )
    ]

    assert persist_document(conn, changed_doc, changed_chunks) is True
    assert conn.execute("SELECT count(*) FROM graph_episodes").fetchone()[0] == 0
    assert search_fts(conn, "physics") == []
    assert len(search_fts(conn, "chemistry")) == 1


def test_fts_exact_quote(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    hits = search_fts(conn, "physics")
    assert len(hits) == 1
    assert hits[0].quote == "There was a physics test????"
    assert hits[0].sender == "Bob"
    assert hits[0].document_id == "d1"
    assert hits[0].file_name == "chat.txt"


def test_fts_punctuation_is_safe(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    assert search_fts(conn, "what's the plan?") == []
    assert build_fts_query("what's the plan?") != ""


def test_fts_empty_query(tmp_path):
    conn, _, _ = fixture(tmp_path)
    assert search_fts(conn, "") == []
    assert search_fts(conn, "   ") == []


def test_build_fts_queries_prefers_phrase_then_all_terms(tmp_path):
    assert build_fts_queries("physics test") == [
        '"physics test"',
        '"physics" AND "test"',
        '"physics" OR "test"',
    ]
    assert build_fts_queries("physics") == ['"physics"']
    assert build_fts_queries("   ") == []


def test_fts_prefers_the_phrase_over_scattered_terms(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m3','d1','chat','Alice','2023-10-05T09:16:00+00:00',"
        "'physics homework is hard','',2,0,'{}')"
    )
    conn.commit()
    assert [hit.message_ids for hit in search_fts(conn, "physics test")] == [("m1",)]
    assert [hit.message_ids for hit in search_fts(conn, "physics homework")] == [("m3",)]


def test_fts_falls_back_to_any_term_when_no_phrase_matches(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    hits = search_fts(conn, "physics gave")
    assert {hit.message_ids for hit in hits} == {("m1",), ("m2",)}


def test_optimize_fts_keeps_search_working(tmp_path):
    conn, doc, chunks = fixture(tmp_path)
    persist_document(conn, doc, chunks)
    optimize_fts(conn)
    hits = search_fts(conn, "physics")
    assert len(hits) == 1
    assert hits[0].quote == "There was a physics test????"


def test_fts_query_terms_are_capped():
    query = " ".join(f"w{index}" for index in range(MAX_QUERY_TOKENS * 3))

    assert build_fts_query(query).count(" OR ") == MAX_QUERY_TOKENS - 1
    for variant in build_fts_queries(query):
        assert variant.count('"w') <= MAX_QUERY_TOKENS


class _RaisingConnection:
    def __init__(self, message: str):
        self.message = message

    def execute(self, *args, **kwargs):
        raise sqlite3.OperationalError(self.message)


def test_fts_syntax_error_is_treated_as_no_results():
    conn = _RaisingConnection('fts5: syntax error near "physics"')

    assert search_fts(conn, "physics") == []


def test_fts_index_failure_is_not_swallowed():
    conn = _RaisingConnection("database is locked")

    with pytest.raises(sqlite3.OperationalError):
        search_fts(conn, "physics")
