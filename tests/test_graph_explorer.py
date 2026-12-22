from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from temporal_memory.api.app import AppDeps, create_app
from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.graph.explorer import graph_explorer

GRAPH_STATIC = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "temporal_memory"
    / "api"
    / "static"
    / "graph"
)

# ---------------------------------------------------------------------------
# Minimal FakeDriver for explorer tests
# ---------------------------------------------------------------------------

class ExplorerFakeDriver:
    """Simulates the Neo4j Async driver for graph_explorer queries.

    Entity lookups answer from ``entity`` (exact, alias, or substring when the
    query asks for CONTAINS); graph queries answer from ``rows``. Every query
    and parameter map is recorded so tests can pin what was sent.
    """

    def __init__(self, rows=(), entity=None):
        self.rows = list(rows)
        self.entity = entity
        self.queries: list[str] = []
        self.params: list[dict] = []

    async def execute_query(self, query, **kwargs):
        self.queries.append(query)
        self.params.append(kwargs)
        if "RETURN n.uuid AS uuid" in query:
            if self.entity is None:
                return [], None, None
            wanted = str(kwargs.get("name", "")).casefold()
            properties = self.entity.get("properties") or {}
            names = [str(self.entity.get("name", ""))]
            names.extend(str(alias) for alias in properties.get("aliases", []))
            if "CONTAINS" in query:
                matched = any(wanted in name.casefold() for name in names)
            else:
                matched = any(wanted == name.casefold() for name in names)
            return ([self.entity] if matched else []), None, None
        if "s.uuid AS s_uuid" in query:
            limit = kwargs.get("limit", len(self.rows))
            return self.rows[:limit], None, None
        return [], None, None


def _make_row(
    s_uuid="e1", s_name="Alice", t_uuid="e2", t_name="Bob",
    r_uuid="r1", fact="Alice knows Bob",
    valid_at=None, invalid_at=None, episodes=("ep1",),
):
    return {
        "s_uuid": s_uuid, "s_name": s_name,
        "s_labels": ["Entity", "Person"], "s_summary": "Summary A",
        "s_props": {"uuid": s_uuid, "name": s_name, "group_id": "g",
                    "summary": "Summary A", "aliases": ["Al"]},
        "t_uuid": t_uuid, "t_name": t_name,
        "t_labels": ["Entity", "Person"], "t_summary": "Summary B",
        "t_props": {"uuid": t_uuid, "name": t_name, "group_id": "g",
                    "summary": "Summary B", "aliases": []},
        "r_uuid": r_uuid, "r_fact": fact,
        "r_valid_at": valid_at or datetime(2023, 10, 1, tzinfo=UTC),
        "r_invalid_at": invalid_at,
        "r_props": {"uuid": r_uuid, "fact": fact, "group_id": "g",
                    "episodes": list(episodes),
                    "valid_at": valid_at or datetime(2023, 10, 1, tzinfo=UTC),
                    "invalid_at": invalid_at},
    }


def _make_entity(uuid="e1", name="Alice"):
    return {
        "uuid": uuid, "name": name,
        "labels": ["Entity", "Person"], "summary": "Summary",
        "properties": {"uuid": uuid, "name": name, "group_id": "g",
                       "summary": "Summary", "aliases": ["Al"]},
    }


def _make_conn(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "g.db"))
    init_db(conn)
    return conn


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

async def test_empty_graph_returns_empty_result(tmp_path):
    conn = _make_conn(tmp_path)
    graphiti = SimpleNamespace(driver=ExplorerFakeDriver(rows=[]))

    result = await graph_explorer(graphiti, conn, "g")

    assert result == {
        "nodes": [], "edges": [], "truncated": False, "found": True,
    }


async def test_nodes_and_edges_are_serialised(tmp_path):
    conn = _make_conn(tmp_path)
    row = _make_row()
    graphiti = SimpleNamespace(driver=ExplorerFakeDriver(rows=[row]))

    result = await graph_explorer(graphiti, conn, "g")

    assert len(result["nodes"]) == 2
    assert len(result["edges"]) == 1
    assert result["truncated"] is False
    assert result["found"] is True
    edge = result["edges"][0]
    assert edge["id"] == "r1"
    assert edge["source"] == "e1"
    assert edge["target"] == "e2"
    assert edge["fact"] == "Alice knows Bob"
    assert edge["valid_at"] is not None
    assert edge["invalid_at"] is None


async def test_truncation_requires_more_unique_edges_than_limit(tmp_path):
    conn = _make_conn(tmp_path)
    rows = [
        _make_row(r_uuid=f"r{i}", s_uuid="e1", t_uuid="e2")
        for i in range(5)
    ]
    graphiti = SimpleNamespace(driver=ExplorerFakeDriver(rows=rows))

    result = await graph_explorer(graphiti, conn, "g", limit=3)

    assert result["truncated"] is True
    assert len(result["edges"]) == 3


async def test_exact_limit_is_not_reported_as_truncated(tmp_path):
    conn = _make_conn(tmp_path)
    rows = [
        _make_row(r_uuid=f"r{i}", s_uuid="e1", t_uuid="e2")
        for i in range(3)
    ]
    graphiti = SimpleNamespace(driver=ExplorerFakeDriver(rows=rows))

    result = await graph_explorer(graphiti, conn, "g", limit=3)

    assert result["truncated"] is False
    assert len(result["edges"]) == 3


async def test_duplicate_rows_do_not_fake_truncation(tmp_path):
    conn = _make_conn(tmp_path)
    row = _make_row()
    graphiti = SimpleNamespace(driver=ExplorerFakeDriver(rows=[row, row, row]))

    result = await graph_explorer(graphiti, conn, "g", limit=1)

    assert result["truncated"] is False
    assert len(result["edges"]) == 1


async def test_missing_evidence_gives_empty_evidence_list(tmp_path):
    """When there is no SQLite checkpoint for an episode, evidence should be []."""
    conn = _make_conn(tmp_path)
    row = _make_row(episodes=("no_such_episode",))
    graphiti = SimpleNamespace(driver=ExplorerFakeDriver(rows=[row]))

    result = await graph_explorer(graphiti, conn, "g")

    assert len(result["edges"]) == 1
    assert result["edges"][0]["evidence"] == []


async def test_neo4j_driver_none_returns_empty(tmp_path):
    """When graphiti has no driver attribute, return empty result."""
    conn = _make_conn(tmp_path)
    graphiti = SimpleNamespace()  # no driver

    result = await graph_explorer(graphiti, conn, "g")

    assert result == {
        "nodes": [], "edges": [], "truncated": False, "found": True,
    }


async def test_neo4j_query_failure_propagates(tmp_path):
    """The route must be able to turn a Cypher/auth failure into HTTP 503."""
    conn = _make_conn(tmp_path)

    class BrokenDriver:
        async def execute_query(self, *args, **kwargs):
            raise RuntimeError("neo4j down")

    graphiti = SimpleNamespace(driver=BrokenDriver())

    with pytest.raises(RuntimeError):
        await graph_explorer(graphiti, conn, "g")


async def test_expired_edges_include_invalid_at(tmp_path):
    conn = _make_conn(tmp_path)
    expired_at = datetime(2023, 12, 1, tzinfo=UTC)
    row = _make_row(invalid_at=expired_at)
    graphiti = SimpleNamespace(driver=ExplorerFakeDriver(rows=[row]))

    result = await graph_explorer(graphiti, conn, "g")

    edge = result["edges"][0]
    assert edge["invalid_at"] is not None
    assert "2023-12-01" in edge["invalid_at"]


async def test_evidence_loaded_from_sqlite_checkpoint(tmp_path):
    conn = _make_conn(tmp_path)
    # Seed the DB with a checkpoint
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x','chat.txt','now','{}')")
    conn.execute(
        "INSERT INTO messages VALUES "
        "('m1','d1','chat','Alice','2023-10-04T09:16:00+00:00','worried','',0,0,'{}')"
    )
    conn.execute(
        "INSERT INTO chunks VALUES ('c1','d1','chat','m1','m1',"
        "'2023-10-04T09:16:00+00:00','2023-10-04T09:17:00+00:00',"
        "'Alice: worried',10,'now')"
    )
    conn.execute("INSERT INTO graph_episodes VALUES ('ep1','c1','g','now','processed',NULL)")
    conn.commit()

    row = _make_row(episodes=("ep1",))
    graphiti = SimpleNamespace(driver=ExplorerFakeDriver(rows=[row]))

    result = await graph_explorer(graphiti, conn, "g")

    evidence = result["edges"][0]["evidence"]
    assert len(evidence) == 1
    assert evidence[0]["file_name"] == "chat.txt"
    assert "m1" in evidence[0]["message_ids"]
    assert "Alice: worried" in evidence[0]["quote"]


async def test_focal_query_uses_a_literal_depth(tmp_path):
    """Neo4j rejects `*1..$depth`; the hop bound must be a literal int."""
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[_make_row()], entity=_make_entity("e1", "Alice"))
    graphiti = SimpleNamespace(driver=driver)

    await graph_explorer(graphiti, conn, "g", name="Alice", depth=2)

    focal_indexes = [
        index for index, query in enumerate(driver.queries) if "focal" in query
    ]
    assert focal_indexes, "expected a focal entity query"
    focal = driver.queries[focal_indexes[0]]
    assert "*1..2" in focal
    assert "$depth" not in focal
    assert driver.params[focal_indexes[0]]["uuid"] == "e1"


async def test_focal_depth_is_clamped_to_three(tmp_path):
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[_make_row()], entity=_make_entity("e1", "Alice"))
    graphiti = SimpleNamespace(driver=driver)

    await graph_explorer(graphiti, conn, "g", name="Alice", depth=99)

    focal = [query for query in driver.queries if "focal" in query]
    assert focal and "*1..3" in focal[0]


async def test_overview_query_has_no_hop_bound(tmp_path):
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[_make_row()])
    graphiti = SimpleNamespace(driver=driver)

    await graph_explorer(graphiti, conn, "g")

    assert driver.queries
    assert "*1.." not in driver.queries[0]
    assert "$depth" not in driver.queries[0]


async def test_overview_samples_edges_across_the_graph(tmp_path):
    """The overview must not return one chronological hub hairball.

    Edges are sampled by relationship uuid (stable but graph-wide) instead of
    valid_at, and the candidate pool covers at least 200 entities.
    """
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[_make_row()])
    graphiti = SimpleNamespace(driver=driver)

    await graph_explorer(graphiti, conn, "g", limit=300)

    overview = driver.queries[0]
    assert "ORDER BY r.uuid" in overview
    assert driver.params[0]["entity_limit"] >= 200


async def test_explorer_clamps_limit_to_five_hundred(tmp_path):
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[])
    graphiti = SimpleNamespace(driver=driver)

    await graph_explorer(graphiti, conn, "g", limit=10_000)

    # limit+1 is requested so truncation can be detected without a second query.
    assert driver.params[0]["limit"] == 501


async def test_overview_ranking_is_filtered_by_the_requested_window(tmp_path):
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[_make_row()])
    graphiti = SimpleNamespace(driver=driver)

    await graph_explorer(
        graphiti, conn, "g", since="2023-01-01", until="2023-12-31"
    )

    overview = driver.queries[0]
    assert "OPTIONAL MATCH" in overview
    assert "rel.group_id = $group_id" in overview
    assert "rel.valid_at" in overview
    params = driver.params[0]
    assert params["since"] == datetime(2023, 1, 1, tzinfo=UTC)
    assert params["until"] == datetime(2023, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)


async def test_focal_entity_without_edges_is_still_returned(tmp_path):
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[], entity=_make_entity("e1", "Alice"))
    graphiti = SimpleNamespace(driver=driver)

    result = await graph_explorer(graphiti, conn, "g", name="Alice")

    assert result["found"] is True
    assert [node["id"] for node in result["nodes"]] == ["e1"]
    assert result["edges"] == []


async def test_focal_name_resolves_through_partial_match(tmp_path):
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[], entity=_make_entity("e1", "Alice"))
    graphiti = SimpleNamespace(driver=driver)

    result = await graph_explorer(graphiti, conn, "g", name="Ali")

    assert result["found"] is True
    assert [node["id"] for node in result["nodes"]] == ["e1"]


async def test_unknown_entity_reports_not_found(tmp_path):
    conn = _make_conn(tmp_path)
    driver = ExplorerFakeDriver(rows=[_make_row()], entity=None)
    graphiti = SimpleNamespace(driver=driver)

    result = await graph_explorer(graphiti, conn, "g", name="Nobody")

    assert result == {
        "nodes": [], "edges": [], "truncated": False, "found": False,
    }


# ---------------------------------------------------------------------------
# API-level tests
# ---------------------------------------------------------------------------

def _app_with_graphiti(tmp_path, graphiti):
    conn = _make_conn(tmp_path)
    return create_app(
        AppDeps(
            settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
            conn=conn,
            graphiti=graphiti,
            embedder=None, reranker=None, chat_client=None, vector_index=None,
        )
    )


def test_api_graph_returns_503_when_bolt_unreachable(tmp_path, monkeypatch):
    async def not_reachable(uri, timeout=0.5):
        return False

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", not_reachable)
    client = TestClient(create_app(
        AppDeps(
            settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
            conn=_make_conn(tmp_path),
            graphiti=object(),
            embedder=None, reranker=None, chat_client=None, vector_index=None,
        )
    ))

    resp = client.get("/api/graph")
    assert resp.status_code == 503
    body = resp.json()
    assert body["nodes"] == []
    assert body["edges"] == []
    assert body["truncated"] is False


def test_api_graph_returns_503_when_graphiti_none(tmp_path, monkeypatch):
    async def not_reachable(uri, timeout=0.5):
        return False

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", not_reachable)
    client = TestClient(create_app(
        AppDeps(
            settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
            conn=_make_conn(tmp_path),
            graphiti=None,
            embedder=None, reranker=None, chat_client=None, vector_index=None,
        )
    ))

    resp = client.get("/api/graph")
    assert resp.status_code == 503


def test_api_graph_returns_503_when_sqlite_none(tmp_path, monkeypatch):
    async def reachable(uri, timeout=0.5):
        return True

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    client = TestClient(create_app(
        AppDeps(
            settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
            conn=None,
            graphiti=object(),
            embedder=None, reranker=None, chat_client=None, vector_index=None,
        )
    ))

    resp = client.get("/api/graph")
    assert resp.status_code == 503
    assert resp.json()["detail"] == "sqlite unavailable"


def test_api_graph_returns_503_when_the_explorer_raises(tmp_path, monkeypatch):
    async def reachable(uri, timeout=0.5):
        return True

    async def failing_explorer(*args, **kwargs):
        raise RuntimeError("cypher failed")

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr("temporal_memory.api.routes.graph_explorer", failing_explorer)
    client = TestClient(_app_with_graphiti(tmp_path, object()))

    resp = client.get("/api/graph")

    assert resp.status_code == 503
    assert resp.json()["detail"] == "graph unavailable"


def test_api_graph_returns_graph_data(tmp_path, monkeypatch):
    async def reachable(uri, timeout=0.5):
        return True

    fake_result = {
        "nodes": [
            {"id": "e1", "name": "Alice", "labels": ["Person"], "summary": "", "aliases": []},
            {"id": "e2", "name": "Bob", "labels": ["Person"], "summary": "", "aliases": []},
        ],
        "edges": [
            {"id": "r1", "source": "e1", "target": "e2", "fact": "Alice knows Bob",
             "valid_at": "2023-10-01T00:00:00+00:00", "invalid_at": None, "evidence": []},
        ],
        "truncated": False,
        "found": True,
    }

    async def fake_explorer(graphiti, conn, group_id, **kwargs):
        return fake_result

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr("temporal_memory.api.routes.graph_explorer", fake_explorer)

    client = TestClient(_app_with_graphiti(tmp_path, object()))

    resp = client.get("/api/graph")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["nodes"]) == 2
    assert body["edges"][0]["fact"] == "Alice knows Bob"
    assert body["truncated"] is False


def test_api_graph_rejects_invalid_depth(tmp_path, monkeypatch):
    async def reachable(uri, timeout=0.5):
        return True
    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    client = TestClient(_app_with_graphiti(tmp_path, object()))
    # depth > 3 should be rejected by query validation
    resp = client.get("/api/graph?depth=5")
    assert resp.status_code == 422


def test_api_graph_rejects_invalid_dates(tmp_path, monkeypatch):
    async def reachable(uri, timeout=0.5):
        return True
    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    client = TestClient(_app_with_graphiti(tmp_path, object()))
    resp = client.get("/api/graph?since=not-a-date")
    assert resp.status_code == 422


def test_api_graph_passes_filters_to_explorer(tmp_path, monkeypatch):
    captured: dict = {}

    async def reachable(uri, timeout=0.5):
        return True

    async def fake_explorer(graphiti, conn, group_id, **kwargs):
        captured["group_id"] = group_id
        captured.update(kwargs)
        return {"nodes": [], "edges": [], "truncated": False, "found": True}

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr("temporal_memory.api.routes.graph_explorer", fake_explorer)
    client = TestClient(_app_with_graphiti(tmp_path, object()))

    resp = client.get(
        "/api/graph?name=Alice&depth=3&limit=50"
        "&since=2023-01-01&until=2023-12-31"
    )

    assert resp.status_code == 200
    assert captured["name"] == "Alice"
    assert captured["depth"] == 3
    assert captured["limit"] == 50
    assert captured["since"] == "2023-01-01"
    assert captured["until"] == "2023-12-31"


def test_api_graph_defaults_cover_most_of_the_graph(tmp_path, monkeypatch):
    captured: dict = {}

    async def reachable(uri, timeout=0.5):
        return True

    async def fake_explorer(graphiti, conn, group_id, **kwargs):
        captured["group_id"] = group_id
        captured.update(kwargs)
        return {"nodes": [], "edges": [], "truncated": False, "found": True}

    monkeypatch.setattr("temporal_memory.api.routes.bolt_reachable", reachable)
    monkeypatch.setattr("temporal_memory.api.routes.graph_explorer", fake_explorer)
    client = TestClient(_app_with_graphiti(tmp_path, object()))

    resp = client.get("/api/graph")

    assert resp.status_code == 200
    assert captured["depth"] == 2
    assert captured["limit"] == 300


def test_ui_graph_renders_page(tmp_path):
    client = TestClient(create_app(
        AppDeps(
            settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
            conn=_make_conn(tmp_path),
            graphiti=None,
            embedder=None, reranker=None, chat_client=None, vector_index=None,
        )
    ))
    resp = client.get("/ui/graph")
    assert resp.status_code == 200
    # The reworked explorer is a full-bleed canvas app with a custom shell.
    assert "graph-page" in resp.text
    assert 'id="net"' in resp.text
    assert 'id="rail"' in resp.text
    assert 'id="dossier"' in resp.text
    assert 'id="graph-bottom"' in resp.text
    assert "/static/graph/style.css" in resp.text
    assert "/static/graph/engine.js" in resp.text
    assert "/static/graph/app.js" in resp.text
    assert "/static/graph/fonts/fonts.css" in resp.text
    assert "window.TM_CONFIG" in resp.text
    for mode in ("network", "orbit", "clusters", "timeline"):
        assert f'data-mode="{mode}"' in resp.text
    # Nav link present
    assert "/ui/graph" in resp.text


def test_graph_static_assets_exist():
    """The explorer's JS/CSS/font assets ship with the package."""
    for name in (
        "engine.js",
        "app.js",
        "style.css",
        "fonts/fonts.css",
        "fonts/ibm-plex-mono-latin-400.woff2",
        "fonts/hanken-grotesk-latin-400.woff2",
    ):
        path = GRAPH_STATIC / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name


def test_ui_graph_embeds_filters_as_json_strings(tmp_path):
    """A quote in the entity name must not break out of the JS string."""
    client = TestClient(create_app(
        AppDeps(
            settings=Settings(_env_file=None, db_path=tmp_path / "m.db"),
            conn=_make_conn(tmp_path),
            graphiti=None,
            embedder=None, reranker=None, chat_client=None, vector_index=None,
        )
    ))

    resp = client.get("/ui/graph", params={"name": 'O"Brien'})

    assert resp.status_code == 200
    assert 'O\\"Brien' in resp.text


@pytest.mark.integration
async def test_api_graph_integration_real_neo4j(tmp_path):
    """Skips when Neo4j is not running."""
    from temporal_memory.config import Settings
    from temporal_memory.graph.query import bolt_reachable as br

    settings = Settings()
    if not await br(settings.neo4j_uri):
        pytest.skip("Neo4j not reachable")

    from temporal_memory.graph.client import build_graphiti
    graphiti = build_graphiti(settings)
    conn = _make_conn(tmp_path)

    result = await graph_explorer(
        graphiti, conn, settings.graph_group_id, limit=10
    )
    assert "nodes" in result
    assert "edges" in result
    assert "truncated" in result
    assert "found" in result
