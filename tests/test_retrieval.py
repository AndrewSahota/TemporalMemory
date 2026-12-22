from datetime import UTC, datetime
from types import SimpleNamespace

import httpx

from temporal_memory.graph.query import edge_to_passage, load_episode_evidence, search_graph
from temporal_memory.models import Passage
from temporal_memory.rerank import JinaReranker, NoOpReranker
from temporal_memory.search.hybrid import embed_chunks, rrf_fuse


def p(id, text, score=0.0):
    return Passage(
        id, "fts", text, score, ("m1",), "d1",
        "2023-10-04T09:16:00+00:00", "A", text,
    )


def seed_evidence(tmp_path):
    from temporal_memory.config import Settings
    from temporal_memory.db import connect, init_db

    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute(
        "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x','chat.txt','now','{}')"
    )
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m1','d1','chat','Alice','2023-10-04T09:16:00+00:00','I am anxious','',0,0,'{}')"
    )
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m2','d1','chat','Bob','2023-10-04T09:17:00+00:00','Tell me more','',1,0,'{}')"
    )
    conn.execute(
        "INSERT INTO chunks VALUES "
        "('c1','d1','chat','m1','m2','2023-10-04T09:16:00+00:00',"
        "'2023-10-04T09:17:00+00:00','[2023-10-04 09:16] Alice: I am anxious',10,'now')"
    )
    conn.execute(
        "INSERT INTO graph_episodes VALUES "
        "('ep1','c1','personal_chats','now','processed',NULL)"
    )
    conn.commit()
    return conn


def test_rrf_deduplicates_and_rewards_consensus():
    a, b = p("a", "same"), p("b", "other")
    fused = rrf_fuse([[a, b], [a]])
    assert fused[0].quote == "same"
    assert fused[0].score > fused[1].score
    assert all(item.source == "hybrid" for item in fused)


def test_edge_to_passage_uses_evidence():
    edge = SimpleNamespace(
        uuid="e1", fact="Alice felt anxious", episodes=["ep1"],
        valid_at=datetime(2023, 10, 4, tzinfo=UTC),
    )
    evidence = SimpleNamespace(
        chunk_id="c1", document_id="d1", start_message_id="m1",
        end_message_id="m2", start_at="2023-10-04T09:16:00+00:00",
        text="[2023-10-04 09:16] Alice: I am anxious", file_name="chat.txt",
    )
    passage = edge_to_passage(edge, evidence)
    assert passage.source == "graph"
    assert passage.message_ids == ("m1", "m2")
    assert "I am anxious" in passage.quote
    assert "Alice felt anxious" in passage.text


def test_edge_to_passage_without_evidence_uses_fact():
    edge = SimpleNamespace(
        uuid="e2", fact="A standalone fact", episodes=[],
        valid_at=datetime(2023, 10, 4, tzinfo=UTC),
    )
    passage = edge_to_passage(edge, None)
    assert passage.message_ids == ()
    assert passage.quote == "A standalone fact"
    assert passage.timestamp == "2023-10-04T00:00:00+00:00"


def test_load_episode_evidence_joins_chunks_and_documents(tmp_path):
    conn = seed_evidence(tmp_path)
    evidence = load_episode_evidence(conn, ["ep1", "missing"])
    assert set(evidence) == {"ep1"}
    item = evidence["ep1"]
    assert item.chunk_id == "c1"
    assert item.document_id == "d1"
    assert item.file_name == "chat.txt"
    assert item.start_message_id == "m1"
    assert item.end_message_id == "m2"
    assert item.message_ids == ("m1", "m2")


def test_load_episode_evidence_includes_middle_messages(tmp_path):
    conn = seed_evidence(tmp_path)
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m3','d1','chat','Bob','2023-10-04T09:18:00+00:00','Me too','',2,0,'{}')"
    )
    conn.execute("UPDATE chunks SET end_message_id='m3' WHERE id='c1'")
    conn.commit()
    item = load_episode_evidence(conn, ["ep1"])["ep1"]
    assert item.message_ids == ("m1", "m2", "m3")


async def test_search_graph_embeds_the_query_in_query_mode():
    from contextlib import contextmanager

    class Embedder:
        def __init__(self):
            self.in_query_mode = False

        @contextmanager
        def query_mode(self):
            self.in_query_mode = True
            try:
                yield
            finally:
                self.in_query_mode = False

    embedder = Embedder()
    seen = {}

    class Graphiti:
        clients = SimpleNamespace(embedder=embedder)

        async def search(self, *args, **kwargs):
            seen["query_mode"] = embedder.in_query_mode
            return []

    await search_graph(Graphiti(), None, "anxious", "personal_chats")
    assert seen["query_mode"] is True


async def test_search_graph_returns_empty_when_neo4j_fails():
    class BrokenGraphiti:
        async def search(self, *args, **kwargs):
            raise RuntimeError("neo4j unavailable")

    assert await search_graph(BrokenGraphiti(), None, "anxious", "personal_chats") == []


async def test_search_graph_skips_an_unreachable_neo4j_without_waiting():
    import time

    class LoudGraphiti:
        async def search(self, *args, **kwargs):
            raise AssertionError("graph search must not run when Neo4j is down")

    started = time.monotonic()
    hits = await search_graph(
        LoudGraphiti(),
        None,
        "anxious",
        "personal_chats",
        neo4j_uri="bolt://127.0.0.1:1",
    )
    assert hits == []
    assert time.monotonic() - started < 1.0


async def test_hybrid_search_passes_the_neo4j_uri_to_graph_search(monkeypatch):
    from temporal_memory.search import hybrid

    captured = {}

    async def fake_graph(*args, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(hybrid, "search_graph", fake_graph)
    monkeypatch.setattr(hybrid, "search_fts", lambda *a, **k: [])

    class Embedder:
        async def embed(self, texts, **kwargs):
            return [[1.0]]

    class EmptyIndex:
        def search(self, *args, **kwargs):
            return []

    await hybrid.hybrid_search(
        "anxious",
        conn=None,
        graphiti=object(),
        embedder=Embedder(),
        reranker=NoOpReranker(),
        vector_index=EmptyIndex(),
        neo4j_uri="bolt://127.0.0.1:1",
    )
    assert captured["neo4j_uri"] == "bolt://127.0.0.1:1"


async def test_hybrid_search_merges_and_reranks(monkeypatch):
    from temporal_memory.search import hybrid

    async def fake_graph(*args, **kwargs):
        return [p("g", "graph hit")]

    monkeypatch.setattr(hybrid, "search_graph", fake_graph)
    monkeypatch.setattr(hybrid, "search_fts", lambda *a, **k: [p("f", "fts hit")])

    class VI:
        def search(self, *args, **kwargs):
            return [p("v", "vector hit")]

    class Embedder:
        async def embed(self, texts, **kwargs):
            return [[1.0, 0.0]]

    class Reranker:
        async def rerank(self, query, passages, top_n):
            return passages[:top_n]

    hits = await hybrid.hybrid_search(
        "anxious", conn=None, graphiti=object(), embedder=Embedder(),
        reranker=Reranker(), vector_index=VI(), limit=3,
    )
    assert len(hits) == 3
    assert {h.quote for h in hits} == {"graph hit", "fts hit", "vector hit"}


async def test_hybrid_search_embeds_the_query_in_query_mode(monkeypatch):
    from temporal_memory.search import hybrid

    monkeypatch.setattr(hybrid, "search_fts", lambda *a, **k: [])
    monkeypatch.setattr(hybrid, "search_graph", lambda *a, **k: _empty())

    seen = {}

    class Embedder:
        async def embed(self, texts, *, input_type="document"):
            seen["input_type"] = input_type
            return [[1.0]]

    class VI:
        def search(self, *args, **kwargs):
            return []

    await hybrid.hybrid_search(
        "anxious", conn=None, graphiti=object(), embedder=Embedder(),
        reranker=NoOpReranker(), vector_index=VI(), limit=3,
    )
    assert seen["input_type"] == "query"


async def _empty():
    return []


async def test_hybrid_search_survives_one_failing_source(monkeypatch):
    from temporal_memory.search import hybrid

    async def broken_graph(*args, **kwargs):
        raise RuntimeError("graph down")

    monkeypatch.setattr(hybrid, "search_graph", broken_graph)
    monkeypatch.setattr(hybrid, "search_fts", lambda *a, **k: [p("f", "fts hit")])

    class BrokenEmbedder:
        async def embed(self, texts, **kwargs):
            raise RuntimeError("embedding down")

    class VI:
        def search(self, *args, **kwargs):
            raise AssertionError("vector search should not run")

    hits = await hybrid.hybrid_search(
        "anxious", conn=None, graphiti=object(), embedder=BrokenEmbedder(),
        reranker=NoOpReranker(), vector_index=VI(), limit=3,
    )
    assert [hit.quote for hit in hits] == ["fts hit"]


async def test_jina_reranker_maps_scores():
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.4},
                ]
            }

    class Client:
        async def post(self, url, **kwargs):
            self.url = url
            self.kwargs = kwargs
            return Response()

    client = Client()
    reranker = JinaReranker("https://rerank.test", "key", "model", client=client)
    passages = [p("a", "first"), p("b", "second")]
    hits = await reranker.rerank("query", passages, top_n=2)
    assert [hit.quote for hit in hits] == ["second", "first"]
    assert [hit.score for hit in hits] == [0.9, 0.4]
    assert client.kwargs["json"]["top_n"] == 2


async def test_jina_reranker_falls_back_on_failure():
    class Client:
        async def post(self, url, **kwargs):
            raise httpx.ConnectError("network down")

    passages = [p("a", "first"), p("b", "second")]
    hits = await JinaReranker(
        "https://rerank.test", "key", "model", client=Client()
    ).rerank("query", passages, top_n=2)
    assert hits == passages


async def test_embed_chunks_only_embeds_missing_rows(tmp_path):
    from temporal_memory.config import Settings
    from temporal_memory.db import connect, init_db

    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute(
        "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x','chat.txt','now','{}')"
    )
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m1','d1','chat','A','2023-10-04T09:16:00+00:00','one','',0,0,'{}')"
    )
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m2','d1','chat','A','2023-10-04T09:17:00+00:00','two','',1,0,'{}')"
    )
    conn.execute(
        "INSERT INTO chunks VALUES "
        "('c1','d1','chat','m1','m1','2023-10-04T09:16:00+00:00',"
        "'2023-10-04T09:16:00+00:00','[2023-10-04 09:16] A: one',5,'now')"
    )
    conn.execute(
        "INSERT INTO chunks VALUES "
        "('c2','d1','chat','m2','m2','2023-10-04T09:17:00+00:00',"
        "'2023-10-04T09:17:00+00:00','[2023-10-04 09:17] A: two',5,'now')"
    )
    conn.commit()

    class Embedder:
        def __init__(self):
            self.calls = []

        async def embed(self, texts, **kwargs):
            self.calls.append((list(texts), kwargs["input_type"]))
            return [[1.0, 0.0] for _ in texts]

    class Index:
        def __init__(self):
            self.refreshed = 0

        def refresh(self):
            self.refreshed += 1

    embedder = Embedder()
    index = Index()
    settings = Settings(_env_file=None, embedding_dim=2)
    count = await embed_chunks(conn, settings, embedder, index)
    assert count == 2
    assert embedder.calls == [
        (
            ["[2023-10-04 09:16] A: one", "[2023-10-04 09:17] A: two"],
            "document",
        )
    ]
    assert conn.execute("SELECT count(*) FROM chunk_embeddings").fetchone()[0] == 2
    assert index.refreshed == 1
    assert await embed_chunks(conn, settings, embedder, index) == 0
    assert len(embedder.calls) == 1
