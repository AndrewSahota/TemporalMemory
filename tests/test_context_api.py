from __future__ import annotations

import sqlite3
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from temporal_memory.api.app import AppDeps, create_app
from temporal_memory.cli import app as cli_app
from temporal_memory.config import Settings, get_settings
from temporal_memory.db import connect, init_db
from temporal_memory.models import Passage
from temporal_memory.search.context import (
    expand_passages_with_context,
    get_message_context,
)

runner = CliRunner()


def _build_test_db(tmp_path) -> sqlite3.Connection:
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "test.db"))
    init_db(conn)
    conn.execute(
        "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','convo.txt','whatsapp','hash','convo.txt','now','{}')"
    )
    # Insert 10 ordered messages in convo
    for i in range(10):
        sender = "Alice" if i % 2 == 0 else "Bob"
        sent_at = f"2023-10-01T10:{i:02d}:00+00:00"
        text = f"Hello message {i}"
        conn.execute(
            "INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)",
            (f"m{i}", "d1", "conv1", sender, sent_at, text, "", i, 0, "{}"),
        )
    conn.commit()
    return conn


def _app_deps(tmp_path, conn=None, graphiti=None):
    return AppDeps(
        settings=Settings(_env_file=None, db_path=tmp_path / "test.db", graph_group_id="test_group"),
        conn=conn,
        graphiti=graphiti,
        embedder=None,
        reranker=None,
        chat_client=None,
        vector_index=None,
    )


# ---------------------------------------------------------------------------
# 1. Unit tests for get_message_context & expand_passages_with_context
# ---------------------------------------------------------------------------


def test_get_message_context_returns_none_if_missing(tmp_path):
    conn = _build_test_db(tmp_path)
    res = get_message_context(conn, "nonexistent")
    assert res is None
    conn.close()


def test_get_message_context_returns_none_if_conn_none():
    assert get_message_context(None, "m1") is None


def test_get_message_context_schema_and_window(tmp_path):
    conn = _build_test_db(tmp_path)
    # Focal is m5 with window=2 -> should return m3, m4, m5, m6, m7
    ctx = get_message_context(conn, "m5", window=2)
    assert ctx is not None
    assert ctx["focal_id"] == "m5"
    assert ctx["document_id"] == "d1"
    assert ctx["file_name"] == "convo.txt"
    assert ctx["conversation_id"] == "conv1"
    assert ctx["window"] == 2
    assert ctx["total_conversation_messages"] == 10

    messages = ctx["messages"]
    assert len(messages) == 5
    assert [m["id"] for m in messages] == ["m3", "m4", "m5", "m6", "m7"]

    # Check focal flag
    focal_msgs = [m for m in messages if m["is_focal"]]
    assert len(focal_msgs) == 1
    assert focal_msgs[0]["id"] == "m5"
    assert focal_msgs[0]["text"] == "Hello message 5"
    assert focal_msgs[0]["sender"] == "Bob"

    non_focal = [m for m in messages if not m["is_focal"]]
    assert len(non_focal) == 4

    # Boundary check: focal is m0 with window=2 -> should return m0, m1, m2
    ctx0 = get_message_context(conn, "m0", window=2)
    assert [m["id"] for m in ctx0["messages"]] == ["m0", "m1", "m2"]
    conn.close()


def test_expand_passages_with_context(tmp_path):
    conn = _build_test_db(tmp_path)

    passage = Passage(
        id="p1",
        source="hybrid",
        text="Hello message 4",
        score=0.9,
        message_ids=("m4",),
        document_id="d1",
        timestamp="2023-10-01T10:04:00+00:00",
        sender="Alice",
        quote="Hello message 4",
        file_name="convo.txt",
    )

    expanded = expand_passages_with_context(conn, [passage], window=1)
    assert len(expanded) == 1
    assert expanded[0].message_ids == ("m3", "m4", "m5")
    assert "Hello message 3" in expanded[0].text
    assert "Hello message 4" in expanded[0].text
    assert "Hello message 5" in expanded[0].text
    conn.close()


def test_expand_passages_with_no_message_ids():
    passage = Passage(
        id="p1",
        source="hybrid",
        text="text",
        score=0.9,
        message_ids=(),
        document_id="d1",
        timestamp=None,
        sender=None,
        quote="quote",
    )
    expanded = expand_passages_with_context(None, [passage])
    assert expanded == [passage]


# ---------------------------------------------------------------------------
# 2. Unit tests for API routes
# ---------------------------------------------------------------------------


def test_api_message_context_success(tmp_path):
    conn = _build_test_db(tmp_path)
    client = TestClient(create_app(_app_deps(tmp_path, conn=conn)))

    res = client.get("/api/messages/m5/context?window=3")
    assert res.status_code == 200
    data = res.json()
    assert data["focal_id"] == "m5"
    assert data["window"] == 3
    assert len(data["messages"]) == 7  # m2 through m8
    assert data["file_name"] == "convo.txt"
    conn.close()


def test_api_message_context_404(tmp_path):
    conn = _build_test_db(tmp_path)
    client = TestClient(create_app(_app_deps(tmp_path, conn=conn)))

    res = client.get("/api/messages/m999/context")
    assert res.status_code == 404
    assert res.json()["detail"] == "message not found"
    conn.close()


def test_api_message_context_503_without_sqlite(tmp_path):
    client = TestClient(create_app(_app_deps(tmp_path, conn=None)))
    res = client.get("/api/messages/m1/context")
    assert res.status_code == 503
    assert res.json()["detail"] == "sqlite unavailable"


def test_api_message_context_validation_window(tmp_path):
    conn = _build_test_db(tmp_path)
    client = TestClient(create_app(_app_deps(tmp_path, conn=conn)))

    # window < 1
    res = client.get("/api/messages/m1/context?window=0")
    assert res.status_code == 422

    # window > 25
    res = client.get("/api/messages/m1/context?window=26")
    assert res.status_code == 422
    conn.close()


def test_api_merge_entities_and_conflicts(tmp_path):
    mock_graphiti = AsyncMock()
    with patch("temporal_memory.api.routes.bolt_reachable", return_value=True), \
         patch("temporal_memory.api.routes.merge_entities") as mock_merge, \
         patch("temporal_memory.api.routes.find_merge_conflicts") as mock_conflicts:

        mock_merge.return_value = {
            "canonical": {"uuid": "u1", "name": "Canon", "aliases": ["Alias"]},
            "alias": {"uuid": "u2", "name": "Alias"},
            "rewired_incoming": 2,
            "rewired_outgoing": 1,
            "deleted_alias": True,
            "journal": "data/merge_journal/j.json",
        }
        mock_conflicts.return_value = [
            {
                "kind": "alias",
                "subject": "Charles",
                "other": "Charlie",
                "alias": "Charlie",
                "degrees": (44, 10),
                "shared_neighbors": 2,
                "score": None,
                "action": "drop_alias",
            }
        ]

        client = TestClient(create_app(_app_deps(tmp_path, graphiti=mock_graphiti)))

        # Test POST /api/entities/merge
        resp = client.post(
            "/api/entities/merge",
            json={"canonical": "Canon", "alias": "Alias"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["canonical"]["name"] == "Canon"
        assert data["rewired_incoming"] == 2
        assert data["journal"].endswith("j.json")

        # Test validation error
        resp_err = client.post("/api/entities/merge", json={"canonical": "", "alias": "A"})
        assert resp_err.status_code == 422

        # Test GET /api/entities/conflicts
        resp_conf = client.get("/api/entities/conflicts?threshold=0.8")
        assert resp_conf.status_code == 200
        conflicts = resp_conf.json()
        assert len(conflicts) == 1
        assert conflicts[0]["kind"] == "alias"
        assert conflicts[0]["subject"] == "Charles"
        assert conflicts[0]["action"] == "drop_alias"


def test_api_merge_entities_handles_value_error(tmp_path):
    mock_graphiti = AsyncMock()
    with patch("temporal_memory.api.routes.bolt_reachable", return_value=True), \
         patch("temporal_memory.api.routes.merge_entities", side_effect=ValueError("cannot merge entity with itself")):

        client = TestClient(create_app(_app_deps(tmp_path, graphiti=mock_graphiti)))
        resp = client.post(
            "/api/entities/merge",
            json={"canonical": "Same", "alias": "Same"},
        )
        assert resp.status_code == 400
        assert "cannot merge entity with itself" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# 3. CLI merge-entities, graph-conflicts and merge-undo commands
# ---------------------------------------------------------------------------


def test_cli_merge_entities_command():
    with patch("temporal_memory.cli.build_graphiti") as mock_build, \
         patch("temporal_memory.cli.close_graphiti") as mock_close, \
         patch("temporal_memory.cli.merge_entities") as mock_merge:

        mock_build.return_value = AsyncMock()
        mock_close.return_value = None
        mock_merge.return_value = {
            "canonical": {"uuid": "u1", "name": "Dana Example", "aliases": ["Dana678@"]},
            "alias": {"uuid": "u2", "name": "Dana678@"},
            "synthesized": False,
            "synthesis_reason": "below_threshold",
            "embedding_refreshed": False,
            "rewired_incoming": 3,
            "consolidated_incoming": 1,
            "rewired_outgoing": 1,
            "consolidated_outgoing": 0,
            "deleted_alias": True,
            "journal": "data/merge_journal/j.json",
        }

        result = runner.invoke(
            cli_app,
            ["merge-entities", "--canonical", "Dana Example", "--alias", "Dana678@"],
        )
        assert result.exit_code == 0
        assert "Successfully merged 'Dana678@' into canonical 'Dana Example'." in result.output
        assert "Rewired 3 incoming and 1 outgoing relationships." in result.output
        assert "Dana678@" in result.output
        assert "Undo journal: data/merge_journal/j.json" in result.output

        kwargs = mock_merge.call_args.kwargs
        assert kwargs["journal_dir"] == get_settings().merge_journal_dir
        assert (
            kwargs["summary_char_threshold"]
            == get_settings().merge_summary_llm_threshold_chars
        )


def test_cli_merge_entities_error_handling():
    with patch("temporal_memory.cli.build_graphiti"), \
         patch("temporal_memory.cli.close_graphiti"), \
         patch("temporal_memory.cli.merge_entities", side_effect=ValueError("Entity not found: 'missing'")):

        result = runner.invoke(
            cli_app,
            ["merge-entities", "--canonical", "missing", "--alias", "other"],
        )
        assert result.exit_code == 1
        assert "Entity not found" in result.output


def test_cli_graph_conflicts_command():
    with patch("temporal_memory.cli.build_graphiti"), \
         patch("temporal_memory.cli.close_graphiti"), \
         patch("temporal_memory.cli.find_merge_conflicts") as mock_find:

        mock_find.return_value = [
            {
                "kind": "alias",
                "subject": "Charles",
                "other": "Charlie",
                "alias": "Charlie",
                "degrees": (44, 10),
                "shared_neighbors": 2,
                "score": None,
                "action": "drop_alias",
            },
            {
                "kind": "name",
                "subject": "Shrey",
                "other": "Shreya",
                "alias": None,
                "degrees": (127, 4),
                "shared_neighbors": 2,
                "score": 0.912,
                "action": "review",
            },
        ]

        result = runner.invoke(cli_app, ["graph-conflicts", "--threshold", "0.8"])
        assert result.exit_code == 0
        assert "SUBJECT" in result.output
        assert "Charles" in result.output
        assert "drop alias from Charles" in result.output
        assert "Shrey" in result.output
        assert "0.91" in result.output


def test_cli_graph_conflicts_empty():
    with patch("temporal_memory.cli.build_graphiti"), \
         patch("temporal_memory.cli.close_graphiti"), \
         patch("temporal_memory.cli.find_merge_conflicts", return_value=[]):

        result = runner.invoke(cli_app, ["graph-conflicts"])
        assert result.exit_code == 0
        assert "No identity conflicts found above threshold." in result.output


def test_cli_merge_undo_command(tmp_path):
    journal = tmp_path / "j.json"
    journal.write_text("{}", encoding="utf-8")
    with patch("temporal_memory.cli.build_graphiti"), \
         patch("temporal_memory.cli.close_graphiti"), \
         patch("temporal_memory.cli.undo_merge") as mock_undo:

        mock_undo.return_value = {
            "journal": str(journal),
            "deleted_edges": 5,
            "restored_nodes": 2,
            "restored_edges": 7,
        }

        result = runner.invoke(cli_app, ["merge-undo", str(journal)])
        assert result.exit_code == 0
        assert "Restored 2 entities and 7 edges." in result.output
        assert mock_undo.call_args.args[1] == journal

