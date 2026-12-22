import sqlite3

from fastapi.testclient import TestClient

from temporal_memory.answer import CitationError
from temporal_memory.api.app import AppDeps, create_app
from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.llm import LLMNotConfigured
from temporal_memory.models import AnswerResult, Citation, Passage


def deps(tmp_path, conn=None):
    return AppDeps(
        settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
        conn=conn, graphiti=None, embedder=None, reranker=None,
        chat_client=None, vector_index=None,
    )


def test_health_reports_degraded_without_graph(tmp_path, monkeypatch):
    async def no_graph(*args, **kwargs):
        return False

    monkeypatch.setattr("temporal_memory.api.routes.check_neo4j", no_graph)
    client = TestClient(create_app(deps(tmp_path)))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"


def test_health_ready_requires_sqlite(tmp_path, monkeypatch):
    async def no_graph(*args, **kwargs):
        return False

    monkeypatch.setattr("temporal_memory.api.routes.check_neo4j", no_graph)
    client = TestClient(create_app(deps(tmp_path)))
    assert client.get("/health/ready").status_code == 503

    conn = connect(Settings(_env_file=None, db_path=tmp_path / "ready.db"))
    init_db(conn)
    ready = TestClient(create_app(deps(tmp_path, conn=conn)))
    assert ready.get("/health/ready").status_code == 200
    assert ready.get("/health").json()["sqlite"] is True


def test_api_search_returns_passages(tmp_path, monkeypatch):
    async def fake_search(*args, **kwargs):
        return [Passage("p1", "fts", "quote", 1.0, ("m1",), "d1",
                        "2023-10-04T09:16:00+05:30", "Bob", "quote")]

    monkeypatch.setattr("temporal_memory.api.routes.hybrid_search", fake_search)
    client = TestClient(create_app(deps(tmp_path)))
    response = client.get("/api/search?q=anxious")
    assert response.status_code == 200
    assert response.json()["passages"][0]["quote"] == "quote"


def test_api_search_exact_mode_uses_fts(tmp_path, monkeypatch):
    async def unexpected_hybrid(*args, **kwargs):
        raise AssertionError("exact mode must not run hybrid retrieval")

    def fake_fts(conn, query, limit=30):
        return [Passage("fts:m1", "fts", "line", 9.0, ("m1",), "d1",
                        "2023-10-04T09:16:00+05:30", "Bob", "quote",
                        file_name="chat.txt")]

    monkeypatch.setattr("temporal_memory.api.routes.hybrid_search", unexpected_hybrid)
    monkeypatch.setattr("temporal_memory.api.routes.search_fts", fake_fts)
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "exact.db"))
    init_db(conn)
    client = TestClient(create_app(deps(tmp_path, conn=conn)))
    response = client.get("/api/search?q=physics&mode=exact")
    assert response.status_code == 200
    assert response.json()["passages"][0]["file_name"] == "chat.txt"


def test_api_message_lookup_returns_the_source_file(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute(
        "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x','chat.txt','now','{}')"
    )
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m1','d1','chat','Bob','2023-10-04T09:16:00+00:00','physics test','',0,0,'{}')"
    )
    conn.commit()
    client = TestClient(create_app(deps(tmp_path, conn=conn)))
    response = client.get("/api/messages/m1")
    assert response.status_code == 200
    assert response.json()["text"] == "physics test"
    assert response.json()["file_name"] == "chat.txt"
    assert client.get("/api/messages/missing").status_code == 404


def test_ui_search_renders_exact_quote(tmp_path, monkeypatch):
    def fake_fts(conn, query, limit=30):
        return [Passage("fts:m1", "fts", "line", 9.0, ("m1",), "d1",
                        "2023-10-04T09:16:00+05:30", "Bob",
                        "There was a physics test????", file_name="chat.txt")]

    monkeypatch.setattr("temporal_memory.api.routes.search_fts", fake_fts)
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "ui.db"))
    init_db(conn)
    client = TestClient(create_app(deps(tmp_path, conn=conn)))
    response = client.get("/ui/search?q=physics")
    assert response.status_code == 200
    assert "There was a physics test????" in response.text
    assert "chat.txt" in response.text
    assert "m1" in response.text


def test_exact_search_reports_an_unavailable_index(tmp_path, monkeypatch):
    def broken_fts(conn, query, limit=30):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("temporal_memory.api.routes.search_fts", broken_fts)
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "fts.db"))
    init_db(conn)
    client = TestClient(create_app(deps(tmp_path, conn=conn)))

    api = client.get("/api/search?q=physics&mode=exact")
    assert api.status_code == 503
    assert api.json()["detail"] == "search unavailable"

    page = client.get("/ui/search?q=physics")
    assert page.status_code == 200
    assert "Search is unavailable" in page.text


def test_api_stats_reports_empty_store(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "stats.db"))
    init_db(conn)
    client = TestClient(create_app(deps(tmp_path, conn=conn)))
    response = client.get("/api/stats")
    assert response.status_code == 200
    assert response.json()["chunks"] == 0
    assert response.json()["embeddings"] == 0
    assert response.json()["episodes_failed"] == 0


def test_api_profile_and_timeline_require_a_graph(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "graph.db"))
    init_db(conn)
    client = TestClient(create_app(deps(tmp_path, conn=conn)))
    assert client.get("/api/profile?name=Alice").status_code == 503
    assert client.get("/api/timeline").status_code == 503


async def test_api_profile_returns_evidence(tmp_path, monkeypatch):
    profile = {
        "found": True,
        "entity": {
            "uuid": "e1", "name": "Alice", "labels": ["Person"],
            "summary": "A close friend.",
        },
        "facts": [
            {
                "uuid": "r1", "fact": "Alice felt anxious.",
                "name": "FELT", "valid_at": "2023-10-01T00:00:00+00:00",
                "invalid_at": None,
                "source": {"uuid": "e1", "name": "Alice"},
                "target": {"uuid": "e2", "name": "Exam"},
                "evidence": [],
            }
        ],
    }

    async def fake_profile(graphiti, conn, group_id, name, limit=50):
        assert group_id == "personal_chats"
        assert name == "Alice"
        return profile

    async def fake_timeline(graphiti, conn, group_id, name=None, **kwargs):
        return profile["facts"]

    async def reachable(uri, timeout=0.5):
        return True

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr("temporal_memory.api.routes.entity_profile", fake_profile)
    monkeypatch.setattr("temporal_memory.api.routes.entity_timeline", fake_timeline)
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "p.db"))
    init_db(conn)
    client = TestClient(
        create_app(
            AppDeps(
                settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
                conn=conn,
                graphiti=object(),
                embedder=None,
                reranker=None,
                chat_client=None,
                vector_index=None,
            )
        )
    )

    response = client.get("/api/profile?name=Alice")
    assert response.status_code == 200
    assert response.json()["entity"]["labels"] == ["Person"]
    timeline = client.get("/api/timeline?name=Alice")
    assert timeline.json()["facts"][0]["fact"] == "Alice felt anxious."


async def test_api_timeline_rejects_invalid_dates(tmp_path, monkeypatch):
    async def reachable(uri, timeout=0.5):
        return True

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "dates.db"))
    init_db(conn)
    client = TestClient(
        create_app(
            AppDeps(
                settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
                conn=conn,
                graphiti=object(),
                embedder=None,
                reranker=None,
                chat_client=None,
                vector_index=None,
            )
        )
    )
    response = client.get("/api/timeline?since=2023-13-45")
    assert response.status_code == 422
    assert "invalid date" in response.json()["detail"]


async def test_api_timeline_reports_truncation(tmp_path, monkeypatch):
    async def reachable(uri, timeout=0.5):
        return True

    async def fake_timeline(graphiti, conn, group_id, name=None, limit=100, **kwargs):
        assert limit == 2
        return [{"uuid": "r1"}, {"uuid": "r2"}]

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr(
        "temporal_memory.api.routes.entity_timeline", fake_timeline
    )
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "trunc.db"))
    init_db(conn)
    client = TestClient(
        create_app(
            AppDeps(
                settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
                conn=conn,
                graphiti=object(),
                embedder=None,
                reranker=None,
                chat_client=None,
                vector_index=None,
            )
        )
    )
    response = client.get("/api/timeline?limit=1")
    assert response.status_code == 200
    assert response.json()["truncated"] is True
    assert len(response.json()["facts"]) == 1


async def test_graph_endpoints_degrade_when_the_driver_fails(tmp_path, monkeypatch):
    async def reachable(uri, timeout=0.5):
        return True

    async def broken(*args, **kwargs):
        raise RuntimeError("neo4j down")

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr("temporal_memory.api.routes.entity_profile", broken)
    monkeypatch.setattr("temporal_memory.api.routes.entity_timeline", broken)
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "down.db"))
    init_db(conn)
    client = TestClient(
        create_app(
            AppDeps(
                settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
                conn=conn,
                graphiti=object(),
                embedder=None,
                reranker=None,
                chat_client=None,
                vector_index=None,
            )
        )
    )

    assert client.get("/api/profile?name=Alice").status_code == 503
    assert client.get("/api/timeline").status_code == 503
    page = client.get("/ui/profile?name=Alice")
    assert page.status_code == 200
    assert "graph is unavailable" in page.text.lower()


async def test_ui_profile_renders_citations(tmp_path, monkeypatch):
    profile = {
        "found": True,
        "entity": {
            "uuid": "e1", "name": "Alice", "labels": ["Person"],
            "summary": "A close friend.",
        },
        "facts": [],
    }
    facts = [
        {
            "uuid": "r1", "fact": "Alice felt anxious before the exam.",
            "name": "FELT", "valid_at": "2023-10-01T00:00:00+00:00",
            "invalid_at": None,
            "source": {"uuid": "e1", "name": "Alice"},
            "target": {"uuid": "e2", "name": "Exam"},
            "evidence": [
                {
                    "quote": "Alice: worried",
                    "file_name": "chat.txt",
                    "message_ids": ["m1"],
                }
            ],
        }
    ]

    async def fake_profile(graphiti, conn, group_id, name, limit=50):
        return profile

    async def fake_timeline(graphiti, conn, group_id, name=None, **kwargs):
        return facts

    async def reachable(uri, timeout=0.5):
        return True

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr("temporal_memory.api.routes.entity_profile", fake_profile)
    monkeypatch.setattr("temporal_memory.api.routes.entity_timeline", fake_timeline)
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "ui.db"))
    init_db(conn)
    client = TestClient(
        create_app(
            AppDeps(
                settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
                conn=conn,
                graphiti=object(),
                embedder=None,
                reranker=None,
                chat_client=None,
                vector_index=None,
            )
        )
    )

    response = client.get("/ui/profile?name=Alice")
    assert response.status_code == 200
    assert "Alice felt anxious before the exam." in response.text
    assert "chat.txt" in response.text
    assert "/api/messages/m1" in response.text
    timeline = client.get("/ui/timeline")
    assert "Alice felt anxious before the exam." in timeline.text


def test_ui_profile_and_timeline_show_partial_graph_coverage(tmp_path, monkeypatch):
    async def fake_profile(graphiti, conn, group_id, name, limit=50):
        return {"found": False, "entity": None, "facts": []}

    async def fake_timeline(graphiti, conn, group_id, name=None, **kwargs):
        return []

    async def reachable(uri, timeout=0.5):
        return True

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr("temporal_memory.api.routes.entity_profile", fake_profile)
    monkeypatch.setattr("temporal_memory.api.routes.entity_timeline", fake_timeline)
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "coverage.db"))
    init_db(conn)
    conn.execute(
        "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x','chat.txt','now','{}')"
    )
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m1','d1','chat','Alice','2023-10-04T09:16:00+00:00','worried','',0,0,'{}')"
    )
    conn.execute(
        "INSERT INTO chunks VALUES ('c1','d1','chat','m1','m1',"
        "'2023-10-04T09:16:00+00:00','2023-10-04T09:17:00+00:00',"
        "'[2023-10-04 09:16] Alice: worried',10,'now')"
    )
    conn.commit()
    client = TestClient(
        create_app(
            AppDeps(
                settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
                conn=conn,
                graphiti=object(),
                embedder=None,
                reranker=None,
                chat_client=None,
                vector_index=None,
            )
        )
    )

    profile_page = client.get("/ui/profile?name=Alice")
    assert "Graph coverage: 0 of 1 chunks" in profile_page.text
    assert "search and Ask use the whole archive" in profile_page.text
    timeline_page = client.get("/ui/timeline")
    assert "Graph coverage: 0 of 1 chunks" in timeline_page.text


def test_api_rejects_blank_queries_and_bad_limits(tmp_path):
    client = TestClient(create_app(deps(tmp_path)))
    assert client.get("/api/search?q=").status_code == 422
    assert client.get("/api/search?q=anxious&limit=0").status_code == 422
    assert client.get("/api/search?q=anxious&limit=21").status_code == 422
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "   "}).status_code == 422
    assert (
        client.post("/api/ask", json={"question": "hello", "limit": 0}).status_code
        == 422
    )


def test_api_ask_returns_citation(tmp_path, monkeypatch):
    async def fake_search(*args, **kwargs):
        return [Passage("p1", "fts", "quote", 1.0, ("m1",), "d1",
                        "2023-10-04T09:16:00+05:30", "Bob", "quote")]

    async def fake_answer(*args, **kwargs):
        return AnswerResult("Alice was anxious [1].", (Citation(1, "p1", "m1", "d1",
                            "2023-10-04T09:16:00+05:30", "Bob", "quote"),), ())

    monkeypatch.setattr("temporal_memory.api.routes.hybrid_search", fake_search)
    monkeypatch.setattr("temporal_memory.api.routes.answer_question", fake_answer)
    client = TestClient(create_app(deps(tmp_path)))
    response = client.post("/api/ask", json={"question": "How did Alice feel?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["citations"][0]["quote"] == "quote"
    assert payload["citations"][0]["message_id"] == "m1"


def test_api_merge_passes_llm_and_embedder_to_graph_logic(tmp_path, monkeypatch):
    captured = {}

    async def fake_merge(
        graph,
        group_id,
        canonical_name,
        alias_name,
        llm=None,
        embedder=None,
        journal_dir=None,
        summary_char_threshold=None,
    ):
        captured.update(
            canonical=canonical_name,
            alias=alias_name,
            llm=llm,
            embedder=embedder,
        )
        return {
            "canonical": {"uuid": "u1", "name": canonical_name, "aliases": [], "summary": "", "role": None, "attributes": {}},
            "alias": {"uuid": "u2", "name": alias_name},
            "synthesized": True,
            "embedding_refreshed": True,
            "rewired_incoming": 1,
            "consolidated_incoming": 0,
            "rewired_outgoing": 0,
            "consolidated_outgoing": 0,
            "deleted_alias": True,
        }

    async def reachable(*args, **kwargs):
        return True

    class Chat:
        async def complete(self, *args, **kwargs):
            return "{}"

    class Embedder:
        async def embed(self, texts, *, input_type="document"):
            return [[0.0]]

    monkeypatch.setattr("temporal_memory.api.routes.merge_entities", fake_merge)
    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    deps_with_clients = deps(tmp_path)
    deps_with_clients.graphiti = object()
    deps_with_clients.chat_client = Chat()
    deps_with_clients.embedder = Embedder()
    client = TestClient(create_app(deps_with_clients))

    response = client.post(
        "/api/entities/merge",
        json={"canonical": "Virat Kohli", "alias": "Virat"},
    )

    assert response.status_code == 200
    assert captured["canonical"] == "Virat Kohli"
    assert captured["alias"] == "Virat"
    assert isinstance(captured["llm"], Chat)
    assert isinstance(captured["embedder"], Embedder)
    assert response.json()["synthesized"] is True


def test_api_ask_reports_a_citation_failure(tmp_path, monkeypatch):
    async def fake_search(*args, **kwargs):
        return [Passage("p1", "fts", "quote", 1.0, ("m1",), "d1", None, None, "quote")]

    async def broken_answer(*args, **kwargs):
        raise CitationError("bad answer")

    monkeypatch.setattr("temporal_memory.api.routes.hybrid_search", fake_search)
    monkeypatch.setattr("temporal_memory.api.routes.answer_question", broken_answer)
    client = TestClient(create_app(deps(tmp_path)))
    response = client.post("/api/ask", json={"question": "Anything?"})
    assert response.status_code == 502
    assert response.json()["detail"] == "answer failed citation validation"


def test_api_ask_reports_an_unconfigured_provider(tmp_path, monkeypatch):
    async def fake_search(*args, **kwargs):
        return [Passage("p1", "fts", "quote", 1.0, ("m1",), "d1", None, None, "quote")]

    class UnconfiguredChat:
        async def complete(self, *args, **kwargs):
            raise LLMNotConfigured("answer model is not configured")

    monkeypatch.setattr("temporal_memory.api.routes.hybrid_search", fake_search)
    deps_with_chat = deps(tmp_path)
    deps_with_chat.chat_client = UnconfiguredChat()
    client = TestClient(create_app(deps_with_chat))
    response = client.post("/api/ask", json={"question": "Anything?"})
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


def test_ui_form_renders(tmp_path):
    client = TestClient(create_app(deps(tmp_path)))
    response = client.get("/")
    assert response.status_code == 200
    assert "<form" in response.text
    assert "localhost-only" in response.text


def test_ui_ask_renders_answer_and_citations(tmp_path, monkeypatch):
    passage = Passage("p1", "fts", "quote", 1.0, ("m1",), "d1",
                      "2023-10-04T09:16:00+05:30", "Bob", "quote")

    async def fake_search(*args, **kwargs):
        return [passage]

    async def fake_answer(*args, **kwargs):
        return AnswerResult(
            "Alice was anxious [1].",
            (Citation(1, "p1", "m1", "d1", "2023-10-04T09:16:00+05:30",
                      "Bob", "quote"),),
            (passage,),
        )

    monkeypatch.setattr("temporal_memory.api.routes.hybrid_search", fake_search)
    monkeypatch.setattr("temporal_memory.api.routes.answer_question", fake_answer)
    client = TestClient(create_app(deps(tmp_path)))
    response = client.post("/ui/ask", data={"question": "How did Alice feel?"})
    assert response.status_code == 200
    assert "Alice was anxious [1]." in response.text
    assert "m1" in response.text
    assert "quote" in response.text
