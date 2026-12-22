from __future__ import annotations

import pytest

from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.graph.extract import mark_chunk_status, select_chunks


def seed(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "selection.db"))
    init_db(conn)
    for document_id, file_name in (
        ("d1", "chat-a.txt"),
        ("d2", "chat-b.txt"),
    ):
        conn.execute(
            "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES (?,?,?,?,?,?,?)",
            (document_id, file_name, "whatsapp", "hash", file_name, "now", "{}"),
        )
    chunks = (
        # a1 is late on the 21st in IST, b2 is already the 22nd in UTC.
        ("a1", "d1", "2024-03-21T23:30:00+05:30", 100),
        ("a2", "d1", "2024-03-22T09:00:00+05:30", 300),
        ("b1", "d2", "2023-12-31T23:00:00+05:30", 200),
        ("b2", "d2", "2024-03-21T20:00:00-05:00", 250),
    )
    for chunk_id, document_id, start_at, token_count in chunks:
        message_id = f"m-{chunk_id}"
        conn.execute(
            "INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                message_id,
                document_id,
                "chat",
                "A",
                start_at,
                f"text {chunk_id}",
                "",
                0,
                0,
                "{}",
            ),
        )
        conn.execute(
            "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                chunk_id,
                document_id,
                "chat",
                message_id,
                message_id,
                start_at,
                start_at,
                f"text {chunk_id}",
                token_count,
                "now",
            ),
        )
    conn.commit()
    return conn


def ids(selection) -> list[str]:
    return [chunk.id for chunk in selection.chunks]


def test_selection_defaults_to_oldest_first(tmp_path):
    selection = select_chunks(seed(tmp_path), "personal_chats")

    assert ids(selection) == ["b1", "a1", "b2", "a2"]
    assert selection.matching == 4
    assert selection.matching_tokens == 850
    assert selection.corpus_chunks == 4
    assert selection.corpus_tokens == 850


def test_selection_filters_since_by_absolute_time(tmp_path):
    selection = select_chunks(seed(tmp_path), "personal_chats", since="2024-03-22")

    # a1 is still the 21st in UTC; b2 is already the 22nd even though its
    # stored local date is the 21st.
    assert ids(selection) == ["b2", "a2"]


def test_selection_filters_until_by_absolute_time(tmp_path):
    selection = select_chunks(seed(tmp_path), "personal_chats", until="2024-03-21")

    assert ids(selection) == ["b1", "a1"]


def test_selection_filters_by_export_and_size(tmp_path):
    conn = seed(tmp_path)

    assert ids(select_chunks(conn, "personal_chats", file_name="chat-a.txt")) == [
        "a1",
        "a2",
    ]
    assert ids(select_chunks(conn, "personal_chats", min_tokens=200)) == [
        "b1",
        "b2",
        "a2",
    ]


def test_selection_sorts_recent_and_largest(tmp_path):
    conn = seed(tmp_path)

    assert ids(select_chunks(conn, "personal_chats", order="recent")) == [
        "a2",
        "b2",
        "a1",
        "b1",
    ]
    assert ids(select_chunks(conn, "personal_chats", order="largest")) == [
        "a2",
        "b2",
        "b1",
        "a1",
    ]


def test_selection_applies_limit_after_filters(tmp_path):
    selection = select_chunks(
        seed(tmp_path), "personal_chats", min_tokens=150, limit=2
    )

    assert ids(selection) == ["b1", "b2"]
    assert selection.matching == 3
    assert selection.matching_tokens == 750


def test_selection_skips_processed_chunks_only_for_the_requested_group(tmp_path):
    conn = seed(tmp_path)
    mark_chunk_status(conn, "a1", "processed", group_id="personal_chats")
    mark_chunk_status(conn, "b1", "processed", group_id="other-group")

    assert ids(select_chunks(conn, "personal_chats")) == ["b1", "b2", "a2"]
    assert ids(select_chunks(conn, "other-group")) == ["a1", "b2", "a2"]


def test_selection_rejects_unknown_export(tmp_path):
    with pytest.raises(ValueError, match="unknown export"):
        select_chunks(seed(tmp_path), "personal_chats", file_name="missing.txt")


def test_selection_rejects_bad_arguments(tmp_path):
    conn = seed(tmp_path)
    with pytest.raises(ValueError, match="invalid order"):
        select_chunks(conn, "personal_chats", order="newest")
    with pytest.raises(ValueError, match="--limit"):
        select_chunks(conn, "personal_chats", limit=0)
    with pytest.raises(ValueError, match="--min-tokens"):
        select_chunks(conn, "personal_chats", min_tokens=-1)
    with pytest.raises(ValueError, match="invalid date"):
        select_chunks(conn, "personal_chats", since="2024-13-45")


def test_selection_honors_document_extraction_cutoff(tmp_path):
    conn = seed(tmp_path)
    # chat-b is compressed history before 2024: only its 2023 chunk drops out
    # of extraction; the corpus counts still see every chunk.
    conn.execute(
        "UPDATE documents SET extraction_cutoff = '2024-01-01' "
        "WHERE file_name = 'chat-b.txt'"
    )
    conn.commit()

    selection = select_chunks(conn, "personal_chats")
    assert ids(selection) == ["a1", "b2", "a2"]
    assert selection.matching == 3
    assert selection.corpus_chunks == 4


def test_selection_cutoff_can_exclude_a_whole_document(tmp_path):
    conn = seed(tmp_path)
    conn.execute(
        "UPDATE documents SET extraction_cutoff = '9999-12-31' "
        "WHERE file_name = 'chat-a.txt'"
    )
    conn.commit()

    assert ids(select_chunks(conn, "personal_chats")) == ["b1", "b2"]


def test_selection_cutoff_keeps_undated_chunks(tmp_path):
    conn = seed(tmp_path)
    conn.execute(
        "UPDATE documents SET extraction_cutoff = '2024-01-01' "
        "WHERE file_name = 'chat-b.txt'"
    )
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m-n','d2','chat','A',NULL,'undated','',9,0,'{}')"
    )
    conn.execute(
        "INSERT INTO chunks VALUES "
        "('n1','d2','chat','m-n','m-n',NULL,NULL,'undated',50,'now')"
    )
    conn.commit()

    selection = select_chunks(conn, "personal_chats")
    assert "n1" in ids(selection)
    assert "b1" not in ids(selection)
