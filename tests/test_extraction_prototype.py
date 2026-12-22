import os
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from temporal_memory.graph.extract import (
    clear_group,
    extract_chunks,
    format_episode,
    gate_failures,
)
from temporal_memory.ingest import prepare_documents
from temporal_memory.models import ChunkDraft


def make_chunk(i=0):
    return ChunkDraft(
        f"c{i}", "d1", "chat", f"m{i}", f"m{i}",
        datetime(2023, 10, 4, 9, 16, tzinfo=UTC),
        datetime(2023, 10, 4, 9, 17, tzinfo=UTC),
        f"[2023-10-04 09:16] A: message {i}", 10,
    )


class FakeGraphiti:
    def __init__(self):
        self.calls = []

    async def add_episode(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(episode=SimpleNamespace(uuid=f"ep-{kwargs['name']}"))


def seed_db(tmp_path):
    from temporal_memory.config import Settings
    from temporal_memory.db import connect, init_db

    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x','chat.txt','now','{}')")
    conn.execute("INSERT INTO messages VALUES ('m0','d1','chat','A','2023-10-04T09:16:00+00:00','message 0','',0,0,'{}')")
    conn.execute("INSERT INTO chunks VALUES ('c0','d1','chat','m0','m0','2023-10-04T09:16:00+00:00','2023-10-04T09:17:00+00:00','[2023-10-04 09:16] A: message 0',10,'now')")
    return conn


def test_format_episode_is_stable():
    assert format_episode(make_chunk()) == "[2023-10-04 09:16] A: message 0"


def test_prototype_gate_names_every_unmet_requirement():
    assert gate_failures(43, 0, 100, 80) == []

    failures = gate_failures(43, 3, 99, 79)
    assert any("95%" in failure for failure in failures)
    assert any("entities" in failure for failure in failures)
    assert any("facts" in failure for failure in failures)
    assert any("no chunks" in failure for failure in gate_failures(0, 0, 0, 0))


async def test_extract_records_statuses(tmp_path):
    conn = seed_db(tmp_path)
    graphiti = FakeGraphiti()
    report = await extract_chunks(graphiti, conn, [make_chunk(0)], "prototype", {"d1": "chat.txt"})
    assert report.processed == 1
    assert report.failed == 0
    assert conn.execute("SELECT status FROM graph_episodes").fetchone()[0] == "processed"
    assert graphiti.calls[0]["group_id"] == "prototype"
    assert graphiti.calls[0]["name"] == "chat.txt:c0"


async def test_failure_is_recorded(tmp_path):
    conn = seed_db(tmp_path)

    class BrokenGraphiti:
        async def add_episode(self, **kwargs):
            raise RuntimeError("provider unavailable")

    report = await extract_chunks(BrokenGraphiti(), conn, [make_chunk(0)], "prototype",
                                  {"d1": "chat.txt"}, retries=1)
    assert report.failed == 1
    assert conn.execute("SELECT status FROM graph_episodes").fetchone()[0] == "failed"


async def test_transient_failure_retries_then_succeeds(tmp_path, monkeypatch):
    conn = seed_db(tmp_path)
    sleeps = []

    async def fast_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("temporal_memory.graph.extract.asyncio.sleep", fast_sleep)

    class FlakyGraphiti:
        def __init__(self):
            self.calls = 0

        async def add_episode(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("rate limited")
            return SimpleNamespace(episode=SimpleNamespace(uuid=f"ep-{kwargs['name']}"))

    graphiti = FlakyGraphiti()
    report = await extract_chunks(graphiti, conn, [make_chunk(0)], "prototype",
                                  {"d1": "chat.txt"}, retries=3)
    assert report.processed == 1
    assert report.failed == 0
    assert graphiti.calls == 2
    assert sleeps == [1]


async def test_clear_group_deletes_only_that_group():
    class FakeDriver:
        def __init__(self):
            self.calls = []

        async def execute_query(self, query, **kwargs):
            self.calls.append((query, kwargs))
            return SimpleNamespace(records=[])

    graphiti = SimpleNamespace(driver=FakeDriver())
    await clear_group(graphiti, "prototype")
    query, kwargs = graphiti.driver.calls[0]
    assert "DETACH DELETE" in query
    assert kwargs == {"group_id": "prototype"}


def test_prepare_documents_chunks_and_is_idempotent(tmp_path):
    from temporal_memory.config import Settings
    from temporal_memory.db import connect, init_db

    raw = tmp_path / "inbox"
    raw.mkdir()
    export = raw / "chat.txt"
    export.write_text(
        "4/10/23, 9:16 AM - Bob: Hello\n"
        "4/10/23, 9:17 AM - Alice: Hi\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, db_path=tmp_path / "m.db", raw_dir=raw)
    conn = connect(settings)
    init_db(conn)
    conn.execute(
        "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x',?,'now','{}')",
        (str(export),),
    )
    conn.commit()

    first = prepare_documents(conn, settings)
    assert first.documents == 1
    assert first.messages == 2
    assert first.chunks == 1
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1

    chunk_id = conn.execute("SELECT id FROM chunks").fetchone()[0]
    conn.execute(
        "INSERT INTO graph_episodes VALUES ('ep1',?,'personal_chats','now','processed',NULL)",
        (chunk_id,),
    )
    conn.commit()
    second = prepare_documents(conn, settings)
    assert (second.documents, second.messages, second.chunks) == (1, 2, 1)
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 2


def test_prepare_documents_uses_configured_session_gap(tmp_path):
    from temporal_memory.config import Settings
    from temporal_memory.db import connect, init_db

    raw = tmp_path / "inbox"
    raw.mkdir()
    export = raw / "chat.txt"
    export.write_text(
        "4/10/23, 9:16 AM - Bob: Hello\n"
        "4/10/23, 11:16 AM - Alice: Still here\n",
        encoding="utf-8",
    )
    base = {"_env_file": None, "db_path": tmp_path / "m.db", "raw_dir": raw}
    conn = connect(Settings(**base))
    init_db(conn)
    conn.execute(
        "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x',?,'now','{}')",
        (str(export),),
    )
    conn.commit()

    narrow = Settings(**base, chunk_session_gap_minutes=45)
    assert prepare_documents(conn, narrow).chunks == 2
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2

    # Changing chunk settings alone does not rewrite an unchanged export, so
    # extraction checkpoints survive; --rechunk applies the new settings.
    wider = Settings(**base, chunk_session_gap_minutes=240)
    kept = prepare_documents(conn, wider)
    assert kept.changed == 0
    assert kept.chunks == 2
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2

    report = prepare_documents(conn, wider, rechunk=True)
    assert report.chunks == 1
    assert report.changed == 1
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_GRAPHITI_INTEGRATION") != "1",
    reason="set RUN_GRAPHITI_INTEGRATION=1",
)
async def test_real_prototype_gate():
    from temporal_memory.config import get_settings
    from temporal_memory.db import connect
    from temporal_memory.graph.client import build_graphiti, close_graphiti

    settings = get_settings()
    if not settings.llm_api_key.get_secret_value():
        pytest.skip("TM_LLM_API_KEY is not configured")
    if not settings.embedding_api_key.get_secret_value():
        pytest.skip("TM_EMBEDDING_API_KEY is not configured")

    conn = connect(settings)
    rows = conn.execute(
        "SELECT c.* FROM chunks c JOIN documents d ON c.document_id = d.id "
        "WHERE d.file_name = 'sample_chat.txt' ORDER BY c.start_at LIMIT 43"
    ).fetchall()
    if not rows:
        pytest.skip("prepared prototype chunks not found; run prepare-documents")

    chunks = [
        ChunkDraft(
            id=row["id"],
            document_id=row["document_id"],
            conversation_id=row["conversation_id"],
            start_message_id=row["start_message_id"],
            end_message_id=row["end_message_id"],
            start_at=datetime.fromisoformat(row["start_at"]) if row["start_at"] else None,
            end_at=datetime.fromisoformat(row["end_at"]) if row["end_at"] else None,
            text=row["text"],
            token_count=row["token_count"],
        )
        for row in rows
    ]
    graphiti = build_graphiti(settings)
    try:
        conn.execute("DELETE FROM graph_episodes WHERE graph_group_id = ?", (settings.prototype_group_id,))
        conn.commit()
        await clear_group(graphiti, settings.prototype_group_id)
        report = await extract_chunks(
            graphiti,
            conn,
            chunks,
            settings.prototype_group_id,
            {"d1": "chat.txt"},
        )
    finally:
        await close_graphiti(graphiti)

    assert report.total == len(chunks)
    assert report.processed / report.total >= 0.95
