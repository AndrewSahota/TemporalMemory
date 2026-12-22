import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from temporal_memory.graph.merge import (
    _compute_string_similarity,
    find_merge_conflicts,
    merge_entities,
)
from temporal_memory.graph.merge_journal import (
    build_undo_plan,
    read_journal,
    undo_merge,
)


class MockDriver:
    def __init__(self, entities=None, neighbors_records=None):
        self.entities = entities or {}  # name/alias lower -> record dict
        self.neighbors_records = neighbors_records or []
        self.executed_queries = []
        self.incoming_alias = []
        self.incoming_canon_by_other = {}
        self.outgoing_alias = []
        self.outgoing_canon_by_other = {}
        self.capture_nodes = []
        self.capture_edges = []

    async def execute_query(self, query, **kwargs):
        self.executed_queries.append((query, kwargs))

        # Journal capture: nodes and incident edges of the two merge endpoints.
        if "RETURN a.uuid AS source_uuid" in query:
            return self.capture_edges, None, None
        if "labels(n) AS labels, properties(n) AS properties" in query:
            return self.capture_nodes, None, None

        # Undo: drop every edge incident to the restored nodes.
        if "a.uuid IN $uuids OR b.uuid IN $uuids" in query:
            return [{"count": 0}], None, None

        # Undo: restore a node's exact property map.
        if "SET n = $properties" in query:
            return [{"uuid": kwargs.get("uuid")}], None, None

        # Undo: recreate one journalled edge.
        if "CREATE (a)-[r:RELATES_TO]->(b)" in query:
            return [{"count": 1}], None, None

        # Undo: add back a type label.
        if "SET n:" in query:
            return [{"uuid": kwargs.get("uuid")}], None, None

        # Lookup query
        if "MATCH (n:Entity)" in query and "LIMIT 1" in query:
            name = kwargs.get("name", "").casefold()
            name_only = (
                "toLower(n.name) = toLower($name)" in query
                and "properties(n)['aliases']" not in query
            )
            # check if name matches any entity name or alias
            for rec in self.entities.values():
                rec_name = rec.get("name", "").casefold()
                rec_aliases = [
                    a.casefold()
                    for a in (rec.get("properties", {}).get("aliases") or [])
                ]
                if name_only and name == rec_name:
                    return [rec], None, None
                if "=" in query and not name_only and (
                    name == rec_name or name in rec_aliases
                ):
                    return [rec], None, None
                if "CONTAINS" in query and (
                    name in rec_name or any(name in a for a in rec_aliases)
                ):
                    return [rec], None, None
            return [], None, None

        # Fetch incoming edges to alias
        if "MATCH (x:Entity)-[r:RELATES_TO]->(alias:Entity {uuid: $alias_uuid})" in query and "RETURN" in query and "x.uuid AS other_uuid" in query:
            return self.incoming_alias, None, None

        # Fetch outgoing edges from alias
        if "MATCH (alias:Entity {uuid: $alias_uuid})-[r:RELATES_TO]->(y:Entity)" in query and "RETURN" in query and "y.uuid AS other_uuid" in query:
            return self.outgoing_alias, None, None

        # Existing incoming edges to canon from other_uuid (list, may be several)
        if "MATCH (x:Entity {uuid: $other_uuid})-[r:RELATES_TO]->(canon:Entity {uuid: $canon_uuid})" in query and "RETURN" in query:
            other_uuid = kwargs.get("other_uuid")
            return list(self.incoming_canon_by_other.get(other_uuid, [])), None, None

        # Existing outgoing edges from canon to other_uuid (list, may be several)
        if "MATCH (canon:Entity {uuid: $canon_uuid})-[r:RELATES_TO]->(y:Entity {uuid: $other_uuid})" in query and "RETURN" in query:
            other_uuid = kwargs.get("other_uuid")
            return list(self.outgoing_canon_by_other.get(other_uuid, [])), None, None

        # Consolidate edge update
        if "SET r.episodes = $episodes" in query:
            return [{"count": 1}], None, None

        # Rewire single edge by rel_uuid
        if "{uuid: $rel_uuid}" in query and "CREATE" in query:
            return [{"count": 1}], None, None

        # Delete single edge by rel_uuid
        if "{uuid: $rel_uuid}" in query and "DELETE r" in query:
            return [{"count": 1}], None, None

        # All entities with neighbors
        if "neighbor_uuids" in query:
            return self.neighbors_records, None, None

        # Rewire incoming (legacy batch fallback if any)
        if "CREATE (x)-[r2:RELATES_TO]->(canon)" in query:
            return [{"count": 3}], None, None

        # Rewire outgoing (legacy batch fallback if any)
        if "CREATE (canon)-[r2:RELATES_TO]->(y)" in query:
            return [{"count": 2}], None, None

        # Delete inter edges
        if "DELETE r" in query and "canon:Entity" in query:
            return [{"count": 1}], None, None

        # Update canonical aliases
        if "canon.aliases = $aliases" in query:
            return [{"canon": kwargs}], None, None

        # Update canonical summary/role/attributes
        if "SET canon.summary = $summary" in query:
            return [{"canon": kwargs}], None, None

        # Update canonical name embedding
        if "canon.name_embedding = $embedding" in query:
            return [{"canon": kwargs}], None, None

        # Detach delete alias
        if "DETACH DELETE alias" in query:
            return [{"count": 1}], None, None

        return [], None, None


@pytest.mark.asyncio
async def test_merge_entities_success():
    canon_record = {
        "uuid": "u-canon",
        "name": "Dana Example",
        "labels": ["Entity", "Person"],
        "summary": "Main profile",
        "properties": {"aliases": ["Dana E."]},
    }
    alias_record = {
        "uuid": "u-alias",
        "name": "Dana678@",
        "labels": ["Entity", "Person"],
        "summary": "Duplicate handle",
        "properties": {"aliases": ["dana_old"]},
    }
    driver = MockDriver(entities={"dana example": canon_record, "dana678@": alias_record})
    driver.incoming_alias = [
        {"other_uuid": "u-in-1", "alias_rel_uuid": "r-in-1"},
        {"other_uuid": "u-in-2", "alias_rel_uuid": "r-in-2"},
        {"other_uuid": "u-in-3", "alias_rel_uuid": "r-in-3"},
    ]
    driver.outgoing_alias = [
        {"other_uuid": "u-out-1", "alias_rel_uuid": "r-out-1"},
        {"other_uuid": "u-out-2", "alias_rel_uuid": "r-out-2"},
    ]

    res = await merge_entities(
        driver,
        group_id="group_1",
        canonical_name="Dana Example",
        alias_name="Dana678@",
    )

    assert res["canonical"]["uuid"] == "u-canon"
    assert res["canonical"]["name"] == "Dana Example"
    # Deduplicated, canon name excluded
    assert "Dana E." in res["canonical"]["aliases"]
    assert "Dana678@" in res["canonical"]["aliases"]
    assert "dana_old" in res["canonical"]["aliases"]
    assert "Dana Example" not in res["canonical"]["aliases"]

    assert res["alias"]["uuid"] == "u-alias"
    assert res["alias"]["name"] == "Dana678@"
    assert res["rewired_incoming"] == 3
    assert res["rewired_outgoing"] == 2
    assert res["deleted_alias"] is True

    # Check queries executed
    query_texts = [q[0] for q in driver.executed_queries]
    assert any("CREATE (x)-[r2:RELATES_TO]->(canon)" in q for q in query_texts)
    assert any("CREATE (canon)-[r2:RELATES_TO]->(y)" in q for q in query_texts)
    assert any("canon.aliases = $aliases" in q for q in query_texts)
    assert any("DETACH DELETE alias" in q for q in query_texts)


@pytest.mark.asyncio
async def test_merge_entities_with_graphiti_wrapper():
    canon_record = {
        "uuid": "u1",
        "name": "Alice Smith",
        "labels": ["Entity"],
        "summary": "",
        "properties": {},
    }
    alias_record = {
        "uuid": "u2",
        "name": "Alice",
        "labels": ["Entity"],
        "summary": "",
        "properties": {},
    }
    mock_driver = MockDriver(entities={"alice smith": canon_record, "alice": alias_record})
    graphiti_obj = AsyncMock()
    graphiti_obj.driver = mock_driver

    res = await merge_entities(
        graphiti_obj,
        group_id="group_1",
        canonical_name="Alice Smith",
        alias_name="Alice",
    )
    assert res["canonical"]["uuid"] == "u1"
    assert res["alias"]["uuid"] == "u2"


@pytest.mark.asyncio
async def test_merge_entities_missing_canonical_raises():
    driver = MockDriver(entities={})
    with pytest.raises(ValueError, match="Canonical entity not found"):
        await merge_entities(driver, "grp", "NonExistent", "Alias")


@pytest.mark.asyncio
async def test_merge_entities_missing_alias_raises():
    canon = {
        "uuid": "u1",
        "name": "Canon",
        "labels": ["Entity"],
        "summary": "",
        "properties": {},
    }
    driver = MockDriver(entities={"canon": canon})
    with pytest.raises(ValueError, match="Alias entity not found"):
        await merge_entities(driver, "grp", "Canon", "NonExistentAlias")


@pytest.mark.asyncio
async def test_merge_entities_same_entity_raises():
    same = {
        "uuid": "u1",
        "name": "Same",
        "labels": ["Entity"],
        "summary": "",
        "properties": {},
    }
    driver = MockDriver(entities={"same": same})
    with pytest.raises(ValueError, match="cannot merge entity with itself"):
        await merge_entities(driver, "grp", "Same", "Same")


def test_string_similarity():
    assert _compute_string_similarity("Dana Example", "dana example") == 1.0
    assert _compute_string_similarity("Dana", "Dana678") > 0.6
    assert _compute_string_similarity("Bob Jones", "Jones Bob") > 0.8
    assert _compute_string_similarity("Alice", "Zoe") < 0.3


@pytest.mark.asyncio
async def test_edge_consolidation():
    # Canon and Alias both have incoming edge from x
    # Alias also has incoming edge from z (not on Canon)
    canon_record = {
        "uuid": "u-canon",
        "name": "Virat Kohli",
        "labels": ["Entity", "Person"],
        "summary": "Cricket captain",
        "properties": {"aliases": []},
    }
    alias_record = {
        "uuid": "u-alias",
        "name": "Virat",
        "labels": ["Entity", "Person"],
        "summary": "King Kohli",
        "properties": {"aliases": []},
    }
    driver = MockDriver(entities={"virat kohli": canon_record, "virat": alias_record})
    driver.incoming_alias = [
        {
            "other_uuid": "u-x",
            "alias_rel_uuid": "r-alias-x",
            "name": "PLAYS_WITH",
            "episodes": ["ep1", "ep2"],
            "valid_at": "2023-01-01T00:00:00Z",
            "invalid_at": "2023-06-01T00:00:00Z",
            "fact": "plays with x",
            "properties": {},
        },
        {
            "other_uuid": "u-z",
            "alias_rel_uuid": "r-alias-z",
            "name": "PLAYS_WITH",
            "episodes": ["ep3"],
            "valid_at": "2023-03-01T00:00:00Z",
            "invalid_at": None,
            "fact": "mentions z",
            "properties": {},
        },
    ]
    driver.incoming_canon_by_other = {
        "u-x": [
            {
                "canon_rel_uuid": "r-canon-x",
                "name": "PLAYS_WITH",
                "episodes": ["ep2", "ep4"],
                "valid_at": "2023-02-01T00:00:00Z",
                "invalid_at": "2023-08-01T00:00:00Z",
                "fact": "plays with x",
                "properties": {},
            }
        ]
    }

    res = await merge_entities(
        driver,
        group_id="group_1",
        canonical_name="Virat Kohli",
        alias_name="Virat",
    )

    assert res["consolidated_incoming"] == 1
    assert res["rewired_incoming"] == 1
    assert res["deleted_alias"] is True

    # Verify query parameters for consolidated edge
    consolidate_calls = [
        q for q in driver.executed_queries if "SET r.episodes = $episodes" in q[0]
    ]
    assert len(consolidate_calls) == 1
    _, params = consolidate_calls[0]
    assert params["rel_uuid"] == "r-canon-x"
    assert set(params["episodes"]) == {"ep1", "ep2", "ep4"}
    assert params["valid_at"] == "2023-01-01T00:00:00Z"
    assert params["invalid_at"] == "2023-08-01T00:00:00Z"
    assert params["fact"] == "plays with x"

    # The non-overlapping alias edge is rewired by its own uuid.
    rewires = [
        q for q in driver.executed_queries
        if "{uuid: $rel_uuid}" in q[0] and "CREATE" in q[0]
    ]
    assert len(rewires) == 1
    assert rewires[0][1]["rel_uuid"] == "r-alias-z"
    assert rewires[0][1]["canon_uuid"] == "u-canon"

    # The consolidated alias edge is deleted.
    deletes = [
        q for q in driver.executed_queries
        if "{uuid: $rel_uuid}" in q[0] and "DELETE" in q[0]
    ]
    assert any(q[1]["rel_uuid"] == "r-alias-x" for q in deletes)


@pytest.mark.asyncio
async def test_consolidation_requires_same_relation_name():
    canon = {"uuid": "u-canon", "name": "Virat Kohli", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    alias = {"uuid": "u-alias", "name": "Virat", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    driver = MockDriver(entities={"virat kohli": canon, "virat": alias})
    driver.incoming_alias = [{
        "other_uuid": "u-x",
        "alias_rel_uuid": "r-alias-x",
        "name": "PLAYS_WITH",
        "episodes": ["ep1"],
        "valid_at": None,
        "invalid_at": None,
        "fact": "plays with x",
        "properties": {},
    }]
    driver.incoming_canon_by_other = {
        "u-x": [{
            "canon_rel_uuid": "r-canon-x",
            "name": "LIVES_IN",
            "episodes": ["ep2"],
            "valid_at": None,
            "invalid_at": None,
            "fact": "lives with x",
            "properties": {},
        }]
    }

    res = await merge_entities(driver, "grp", "Virat Kohli", "Virat")

    assert res["consolidated_incoming"] == 0
    assert res["rewired_incoming"] == 1


@pytest.mark.asyncio
async def test_consolidation_folds_extra_canonical_duplicates():
    canon = {"uuid": "u-canon", "name": "Virat Kohli", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    alias = {"uuid": "u-alias", "name": "Virat", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    driver = MockDriver(entities={"virat kohli": canon, "virat": alias})
    driver.incoming_alias = [{
        "other_uuid": "u-x",
        "alias_rel_uuid": "r-alias-x",
        "name": "PLAYS_WITH",
        "episodes": ["ep-alias"],
        "valid_at": None,
        "invalid_at": None,
        "fact": "alias fact",
        "properties": {},
    }]
    driver.incoming_canon_by_other = {
        "u-x": [
            {
                "canon_rel_uuid": "r-canon-1",
                "name": "PLAYS_WITH",
                "episodes": ["ep-1"],
                "valid_at": None,
                "invalid_at": None,
                "fact": "fact one",
                "properties": {},
            },
            {
                "canon_rel_uuid": "r-canon-2",
                "name": "PLAYS_WITH",
                "episodes": ["ep-2"],
                "valid_at": None,
                "invalid_at": None,
                "fact": "fact two",
                "properties": {},
            },
        ]
    }

    res = await merge_entities(driver, "grp", "Virat Kohli", "Virat")

    assert res["consolidated_incoming"] == 1
    consolidate_calls = [
        q for q in driver.executed_queries if "SET r.episodes = $episodes" in q[0]
    ]
    assert len(consolidate_calls) == 1
    params = consolidate_calls[0][1]
    assert params["rel_uuid"] == "r-canon-1"
    assert set(params["episodes"]) == {"ep-1", "ep-2", "ep-alias"}
    deletes = [
        q[1]["rel_uuid"] for q in driver.executed_queries
        if "{uuid: $rel_uuid}" in q[0] and "DELETE" in q[0]
    ]
    assert "r-canon-2" in deletes
    assert "r-alias-x" in deletes


@pytest.mark.asyncio
async def test_outgoing_edge_consolidation_merges_metadata():
    canon = {"uuid": "u-canon", "name": "Virat Kohli", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    alias = {"uuid": "u-alias", "name": "Virat", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    driver = MockDriver(entities={"virat kohli": canon, "virat": alias})
    driver.outgoing_alias = [{
        "other_uuid": "u-y",
        "alias_rel_uuid": "r-alias-y",
        "name": "FRIENDS_WITH",
        "episodes": ["ep-a"],
        "valid_at": "2023-01-01T00:00:00Z",
        "invalid_at": None,
        "fact": "alias side fact",
        "properties": {"source": "alias"},
    }]
    driver.outgoing_canon_by_other = {
        "u-y": [{
            "canon_rel_uuid": "r-canon-y",
            "name": "FRIENDS_WITH",
            "episodes": ["ep-c"],
            "valid_at": "2023-02-01T00:00:00Z",
            "invalid_at": "2023-03-01T00:00:00Z",
            "fact": "canon side fact",
            "properties": {"source": "canon", "confidence": 0.9},
        }]
    }

    class FakeEmbedder:
        async def create(self, text):
            assert "alias side fact" in text and "canon side fact" in text
            return [0.5, 0.5]

    res = await merge_entities(
        driver, "grp", "Virat Kohli", "Virat", embedder=FakeEmbedder()
    )

    assert res["consolidated_outgoing"] == 1
    call = next(q for q in driver.executed_queries if "SET r.episodes = $episodes" in q[0])
    params = call[1]
    assert params["rel_uuid"] == "r-canon-y"
    assert set(params["episodes"]) == {"ep-a", "ep-c"}
    assert params["valid_at"] == "2023-01-01T00:00:00Z"
    assert params["invalid_at"] is None
    assert params["fact"] == "canon side fact; alias side fact"
    assert params["attributes"] == {"source": "alias", "confidence": 0.9}
    assert params["fact_embedding"] == [0.5, 0.5]


def test_rewire_queries_keep_r2_in_scope():
    from temporal_memory.graph.merge import (
        _GET_INCOMING_EDGES_QUERY,
        _GET_OUTGOING_EDGES_QUERY,
        _REWIRE_SINGLE_INCOMING_QUERY,
        _REWIRE_SINGLE_OUTGOING_QUERY,
    )

    for query in (_REWIRE_SINGLE_INCOMING_QUERY, _REWIRE_SINGLE_OUTGOING_QUERY):
        assert "WITH r, r2" in query
        assert "RETURN count(r2)" in query

    # Relation name and timestamps are required to match edges for consolidation.
    for query in (_GET_INCOMING_EDGES_QUERY, _GET_OUTGOING_EDGES_QUERY):
        assert "r.name AS name" in query
        assert "r.created_at AS created_at" in query
        assert "r.expired_at AS expired_at" in query
        assert "r.reference_time AS reference_time" in query


@pytest.mark.asyncio
async def test_llm_role_omitted_keeps_canonical_role():
    canon = {"uuid": "u-canon", "name": "Virat Kohli", "labels": ["Entity"], "summary": "old", "properties": {"aliases": [], "role": "captain"}}
    alias = {"uuid": "u-alias", "name": "Virat", "labels": ["Entity"], "summary": "dup", "properties": {"aliases": []}}
    driver = MockDriver(entities={"virat kohli": canon, "virat": alias})

    class NoRoleLLM:
        async def complete(self, messages, **kwargs):
            return '{"summary": "merged summary", "attributes": {}}'

    res = await merge_entities(driver, "grp", "Virat Kohli", "Virat", llm=NoRoleLLM())

    assert res["synthesized"] is True
    assert res["canonical"]["role"] == "captain"
    update = next(q for q in driver.executed_queries if "SET canon.summary = $summary" in q[0])
    assert update[1]["role"] == "captain"


@pytest.mark.asyncio
async def test_malformed_synthesis_json_falls_back():
    canon = {"uuid": "u-canon", "name": "Virat Kohli", "labels": ["Entity"], "summary": "old", "properties": {"aliases": []}}
    alias = {"uuid": "u-alias", "name": "Virat", "labels": ["Entity"], "summary": "dup", "properties": {"aliases": []}}
    driver = MockDriver(entities={"virat kohli": canon, "virat": alias})

    class BadJSONLLM:
        async def complete(self, messages, **kwargs):
            return "not json at all"

    res = await merge_entities(driver, "grp", "Virat Kohli", "Virat", llm=BadJSONLLM())

    assert res["synthesized"] is False
    assert "old" in res["canonical"]["summary"]
    assert "dup" in res["canonical"]["summary"]


@pytest.mark.asyncio
async def test_synthesis_stringifies_unstorable_attribute_values():
    canon = {"uuid": "u-canon", "name": "Virat Kohli", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    alias = {"uuid": "u-alias", "name": "Virat", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    driver = MockDriver(entities={"virat kohli": canon, "virat": alias})

    class NestedLLM:
        async def complete(self, messages, **kwargs):
            return '{"summary": "s", "role": null, "attributes": {"nested": {"a": 1}, "ok": "yes", "n": 3}}'

    res = await merge_entities(driver, "grp", "Virat Kohli", "Virat", llm=NestedLLM())

    attrs = res["canonical"]["attributes"]
    assert attrs["ok"] == "yes"
    assert attrs["n"] == 3
    assert attrs["nested"] == '{"a": 1}'


@pytest.mark.asyncio
async def test_resolution_prefers_the_node_named_exactly():
    """A node whose *alias* matches must never win over the node actually named so."""
    big = {
        "uuid": "u-big",
        "name": "Bob Example",
        "labels": ["Entity", "Person"],
        "summary": "the hub",
        "properties": {"aliases": ["bob alt", "twin"]},
    }
    small = {
        "uuid": "u-small",
        "name": "Bob",
        "labels": ["Entity", "Person"],
        "summary": "the duplicate",
        "properties": {"aliases": ["Bob Example"]},
    }
    twin = {
        "uuid": "u-twin",
        "name": "twin",
        "labels": ["Entity", "Person"],
        "summary": "greeting",
        "properties": {"aliases": ["twin"]},
    }
    driver = MockDriver(
        entities={"bob": small, "bob example": big, "twin": twin}
    )

    res = await merge_entities(driver, "grp", "Bob Example", "twin")

    assert res["canonical"]["uuid"] == "u-big"
    assert res["alias"]["uuid"] == "u-twin"


@pytest.mark.asyncio
async def test_merge_refuses_an_alias_only_name():
    node = {
        "uuid": "u-robert",
        "name": "Robert",
        "labels": ["Entity", "Person"],
        "summary": "",
        "properties": {"aliases": ["Bob"]},
    }
    driver = MockDriver(entities={"robert": node})

    with pytest.raises(ValueError, match="Alias entity not found"):
        await merge_entities(driver, "grp", "Robert", "Bob")


@pytest.mark.asyncio
async def test_merge_requires_exact_alias_name():
    canon = {"uuid": "u-canon", "name": "Bob Jones", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    other = {"uuid": "u-other", "name": "Bob Smith", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    driver = MockDriver(entities={"bob jones": canon, "bob smith": other})

    with pytest.raises(ValueError, match="Alias entity not found"):
        await merge_entities(driver, "grp", "Bob Jones", "Bob")


@pytest.mark.asyncio
async def test_embedder_failure_does_not_abort_merge():
    canon = {"uuid": "u-canon", "name": "Virat Kohli", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    alias = {"uuid": "u-alias", "name": "Virat", "labels": ["Entity"], "summary": "", "properties": {"aliases": []}}
    driver = MockDriver(entities={"virat kohli": canon, "virat": alias})

    class BrokenEmbedder:
        async def create(self, text):
            raise RuntimeError("embedding provider down")

    res = await merge_entities(driver, "grp", "Virat Kohli", "Virat", embedder=BrokenEmbedder())

    assert res["embedding_refreshed"] is False
    assert res["deleted_alias"] is True


@pytest.mark.asyncio
async def test_llm_synthesis_updates_canonical_properties():
    canon_record = {
        "uuid": "u-canon",
        "name": "Virat Kohli",
        "labels": ["Entity", "Person"],
        "summary": "Cricket captain",
        "properties": {"aliases": [], "role": "captain"},
    }
    alias_record = {
        "uuid": "u-alias",
        "name": "Virat",
        "labels": ["Entity", "Person"],
        "summary": "King Kohli",
        "properties": {"aliases": [], "role": "batter"},
    }
    driver = MockDriver(entities={"virat kohli": canon_record, "virat": alias_record})

    class FakeLLM:
        async def complete(self, messages, **kwargs):
            return (
                '{"summary": "Indian cricketer and former captain.", '
                '"role": "cricketer", "attributes": {"sport": "cricket"}}'
            )

    res = await merge_entities(
        driver,
        group_id="group_1",
        canonical_name="Virat Kohli",
        alias_name="Virat",
        llm=FakeLLM(),
    )

    assert res["synthesized"] is True
    assert res["canonical"]["summary"] == "Indian cricketer and former captain."
    assert res["canonical"]["role"] == "cricketer"

    updates = [q for q in driver.executed_queries if "SET canon.summary = $summary" in q[0]]
    assert len(updates) == 1
    _, params = updates[0]
    assert params["summary"] == "Indian cricketer and former captain."
    assert params["role"] == "cricketer"
    assert params["attributes"]["sport"] == "cricket"


@pytest.mark.asyncio
async def test_llm_synthesis_falls_back_when_llm_fails():
    canon_record = {
        "uuid": "u-canon",
        "name": "Virat Kohli",
        "labels": ["Entity", "Person"],
        "summary": "Cricket captain",
        "properties": {"aliases": [], "role": "captain"},
    }
    alias_record = {
        "uuid": "u-alias",
        "name": "Virat",
        "labels": ["Entity", "Person"],
        "summary": "King Kohli",
        "properties": {"aliases": [], "role": "batter"},
    }
    driver = MockDriver(entities={"virat kohli": canon_record, "virat": alias_record})

    class BrokenLLM:
        async def complete(self, messages, **kwargs):
            raise RuntimeError("provider down")

    res = await merge_entities(
        driver,
        group_id="group_1",
        canonical_name="Virat Kohli",
        alias_name="Virat",
        llm=BrokenLLM(),
    )

    assert res["synthesized"] is False
    assert "Cricket captain" in res["canonical"]["summary"]
    assert "King Kohli" in res["canonical"]["summary"]
    assert res["canonical"]["role"] == "captain"


@pytest.mark.asyncio
async def test_embedder_refreshes_canonical_name_embedding():
    canon_record = {
        "uuid": "u-canon",
        "name": "Virat Kohli",
        "labels": ["Entity", "Person"],
        "summary": "",
        "properties": {"aliases": []},
    }
    alias_record = {
        "uuid": "u-alias",
        "name": "Virat",
        "labels": ["Entity", "Person"],
        "summary": "",
        "properties": {"aliases": []},
    }
    driver = MockDriver(entities={"virat kohli": canon_record, "virat": alias_record})

    class FakeEmbedder:
        async def create(self, text):
            assert text == "Virat Kohli"
            return [0.25, 0.5, 0.75]

    res = await merge_entities(
        driver,
        group_id="group_1",
        canonical_name="Virat Kohli",
        alias_name="Virat",
        embedder=FakeEmbedder(),
    )

    assert res["embedding_refreshed"] is True
    embeds = [q for q in driver.executed_queries if "canon.name_embedding = $embedding" in q[0]]
    assert len(embeds) == 1
    assert embeds[0][1]["embedding"] == [0.25, 0.5, 0.75]


@pytest.mark.asyncio
async def test_embedder_accepts_embedding_client_interface():
    canon_record = {
        "uuid": "u-canon",
        "name": "Virat Kohli",
        "labels": ["Entity"],
        "summary": "",
        "properties": {"aliases": []},
    }
    alias_record = {
        "uuid": "u-alias",
        "name": "Virat",
        "labels": ["Entity"],
        "summary": "",
        "properties": {"aliases": []},
    }
    driver = MockDriver(entities={"virat kohli": canon_record, "virat": alias_record})

    class EmbeddingClient:
        async def embed(self, texts, *, input_type="document"):
            assert texts == ["Virat Kohli"]
            assert input_type == "document"
            return [[0.1, 0.2]]

    res = await merge_entities(
        driver,
        group_id="group_1",
        canonical_name="Virat Kohli",
        alias_name="Virat",
        embedder=EmbeddingClient(),
    )

    assert res["embedding_refreshed"] is True


def test_merge_timestamps_and_episodes_helpers():
    from temporal_memory.graph.merge import _merge_episodes, _merge_timestamps

    assert _merge_episodes(["a", "b"], ["b", "c"]) == ["a", "b", "c"]
    assert _merge_timestamps("2023-01-01", "2023-02-01", "2023-06-01", "2023-08-01") == (
        "2023-01-01",
        "2023-08-01",
    )
    assert _merge_timestamps("2023-02-01", "2023-01-01", None, "2023-08-01") == (
        "2023-01-01",
        None,
    )


def _records(*rows):
    return [
        {
            "uuid": row[0],
            "name": row[1],
            "aliases": row[2],
            "neighbor_uuids": row[3],
            "degree": row[4],
        }
        for row in rows
    ]


@pytest.mark.asyncio
async def test_conflicts_reports_an_alias_that_names_another_node():
    driver = MockDriver(
        neighbors_records=_records(
            ("u-charles", "Charles", ["Charlie"], ["n1", "n2"], 44),
            ("u-charlie", "Charlie", [], ["n1"], 10),
        )
    )

    rows = await find_merge_conflicts(driver, "group_1")

    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "alias"
    assert row["subject"] == "Charles"
    assert row["other"] == "Charlie"
    assert row["alias"] == "Charlie"
    assert row["action"] == "drop_alias"
    assert row["degrees"] == (44, 10)


@pytest.mark.asyncio
async def test_conflicts_ignore_an_alias_without_a_live_node():
    driver = MockDriver(
        neighbors_records=_records(
            ("u-y", "Yashasvi", ["Yashu"], [], 27),
            ("u-a", "Dana", [], [], 5),
        )
    )

    assert await find_merge_conflicts(driver, "group_1") == []


@pytest.mark.asyncio
async def test_conflicts_surface_a_shared_alias_without_proposing_a_merge():
    """Raj and Rashtratej are different people: the alias claim is the defect."""
    driver = MockDriver(
        neighbors_records=_records(
            ("u-raj", "Raj", ["Charles"], ["n1"], 42),
            ("u-rt", "Rashtratej", ["raj", "hitler"], ["n1"], 15),
        )
    )

    rows = await find_merge_conflicts(driver, "group_1")

    assert [r["kind"] for r in rows] == ["alias"]
    assert (rows[0]["subject"], rows[0]["alias"], rows[0]["other"]) == (
        "Rashtratej",
        "raj",
        "Raj",
    )
    assert rows[0]["action"] == "drop_alias"


@pytest.mark.asyncio
async def test_conflicts_skip_relational_names():
    driver = MockDriver(
        neighbors_records=_records(
            ("u-bob", "Bob Example", [], ["n1"], 1453),
            ("u-dad", "Bob Example's dad", [], ["n1"], 9),
        )
    )

    assert await find_merge_conflicts(driver, "group_1", similarity_threshold=0.5) == []


@pytest.mark.asyncio
async def test_conflicts_list_alias_conflicts_before_name_pairs():
    driver = MockDriver(
        neighbors_records=_records(
            ("u-charles", "Charles", ["Charlie"], [], 44),
            ("u-charlie", "Charlie", [], [], 10),
            ("u-shrey", "Shrey", [], [], 127),
            ("u-shreya", "Shreya", [], [], 4),
        )
    )

    rows = await find_merge_conflicts(driver, "group_1")

    assert [r["kind"] for r in rows] == ["alias", "name"]
    assert rows[1]["subject"] == "Shrey"
    assert rows[1]["other"] == "Shreya"
    assert rows[1]["action"] == "review"


@pytest.mark.asyncio
async def test_conflicts_respect_the_name_threshold():
    driver = MockDriver(
        neighbors_records=_records(
            ("u-shrey", "Shrey", [], [], 127),
            ("u-shreya", "Shreya", [], [], 4),
        )
    )

    assert await find_merge_conflicts(driver, "group_1", similarity_threshold=0.95) == []
    rows = await find_merge_conflicts(driver, "group_1", similarity_threshold=0.85)
    assert len(rows) == 1
    assert rows[0]["kind"] == "name"


def _merge_driver():
    canon = {
        "uuid": "u-canon",
        "name": "Charles",
        "labels": ["Entity", "Person"],
        "summary": "Main profile",
        "properties": {"aliases": [], "role": "friend"},
    }
    alias = {
        "uuid": "u-alias",
        "name": "Charlie",
        "labels": ["Entity", "Person"],
        "summary": "Duplicate",
        "properties": {"aliases": []},
    }
    driver = MockDriver(entities={"charles": canon, "charlie": alias})
    driver.capture_nodes = [
        {
            "uuid": "u-canon",
            "labels": ["Entity", "Person"],
            "properties": {
                "uuid": "u-canon",
                "name": "Charles",
                "group_id": "group_1",
                "summary": "Main profile",
                "aliases": [],
                "role": "friend",
            },
        },
        {
            "uuid": "u-alias",
            "labels": ["Entity", "Person"],
            "properties": {
                "uuid": "u-alias",
                "name": "Charlie",
                "group_id": "group_1",
                "summary": "Duplicate",
                "aliases": [],
            },
        },
    ]
    driver.capture_edges = [
        {
            "source_uuid": "u-canon",
            "target_uuid": "u-neighbour",
            "properties": {"uuid": "r-1", "name": "KNOWS", "group_id": "group_1"},
        },
        {
            "source_uuid": "u-neighbour",
            "target_uuid": "u-alias",
            "properties": {"uuid": "r-2", "name": "KNOWS", "group_id": "group_1"},
        },
    ]
    return driver


@pytest.mark.asyncio
async def test_merge_writes_a_reversible_journal(tmp_path):
    driver = _merge_driver()

    res = await merge_entities(
        driver,
        group_id="group_1",
        canonical_name="Charles",
        alias_name="Charlie",
        journal_dir=tmp_path,
    )

    journal_path = Path(res["journal"])
    assert journal_path.parent == tmp_path
    journal = read_journal(journal_path)
    assert journal["canonical"]["uuid"] == "u-canon"
    assert journal["canonical"]["properties"]["summary"] == "Main profile"
    assert journal["alias"]["uuid"] == "u-alias"
    assert len(journal["edges"]) == 2

    queried = [q for q, _ in driver.executed_queries]
    captured_at = next(
        i for i, q in enumerate(queried) if "RETURN a.uuid AS source_uuid" in q
    )
    first_mutation = next(i for i, q in enumerate(queried) if "DETACH DELETE alias" in q)
    assert captured_at < first_mutation


@pytest.mark.asyncio
async def test_merge_aborts_before_mutating_when_the_journal_cannot_be_written(tmp_path):
    not_a_dir = tmp_path / "journal"
    not_a_dir.write_text("occupied", encoding="utf-8")
    driver = _merge_driver()

    with pytest.raises(OSError):
        await merge_entities(
            driver,
            group_id="group_1",
            canonical_name="Charles",
            alias_name="Charlie",
            journal_dir=not_a_dir,
        )

    assert not any(
        "DETACH DELETE" in q or "DELETE r" in q for q, _ in driver.executed_queries
    )


def test_undo_plan_restores_both_nodes_and_every_edge():
    journal = {
        "group_id": "group_1",
        "canonical": {
            "uuid": "u-canon",
            "labels": ["Entity", "Person"],
            "properties": {"uuid": "u-canon"},
        },
        "alias": {
            "uuid": "u-alias",
            "labels": ["Entity", "Person"],
            "properties": {"uuid": "u-alias"},
        },
        "edges": [
            {
                "source_uuid": "u-canon",
                "target_uuid": "u-n",
                "properties": {"uuid": "r-1"},
            },
            {
                "source_uuid": "u-n",
                "target_uuid": "u-alias",
                "properties": {"uuid": "r-2"},
            },
        ],
    }

    plan = build_undo_plan(journal)

    assert plan[0]["op"] == "delete_incident_edges"
    assert sorted(plan[0]["uuids"]) == ["u-alias", "u-canon"]
    restored = [op for op in plan if op["op"] == "restore_node"]
    assert {op["uuid"] for op in restored} == {"u-alias", "u-canon"}
    created = [op for op in plan if op["op"] == "create_edge"]
    assert [(op["source_uuid"], op["target_uuid"]) for op in created] == [
        ("u-canon", "u-n"),
        ("u-n", "u-alias"),
    ]


@pytest.mark.asyncio
async def test_undo_merge_reapplies_the_journal(tmp_path):
    journal_path = tmp_path / "journal.json"
    journal_path.write_text(
        json.dumps(
            {
                "group_id": "group_1",
                "canonical": {
                    "uuid": "u-canon",
                    "labels": ["Entity", "Person"],
                    "properties": {"uuid": "u-canon", "name": "Charles"},
                },
                "alias": {
                    "uuid": "u-alias",
                    "labels": ["Entity", "Person"],
                    "properties": {"uuid": "u-alias", "name": "Charlie"},
                },
                "edges": [
                    {
                        "source_uuid": "u-canon",
                        "target_uuid": "u-n",
                        "properties": {"uuid": "r-1"},
                    },
                    {
                        "source_uuid": "u-n",
                        "target_uuid": "u-alias",
                        "properties": {"uuid": "r-2"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    driver = MockDriver()

    res = await undo_merge(driver, journal_path)

    assert res["restored_nodes"] == 2
    assert res["restored_edges"] == 2
    created = [
        q for q, _ in driver.executed_queries if "CREATE (a)-[r:RELATES_TO]->(b)" in q
    ]
    assert len(created) == 2


@pytest.mark.asyncio
async def test_synthesis_is_skipped_below_the_threshold():
    canon = {
        "uuid": "u-canon",
        "name": "Charles",
        "labels": ["Entity"],
        "summary": "A",
        "properties": {"aliases": []},
    }
    alias = {
        "uuid": "u-alias",
        "name": "Charlie",
        "labels": ["Entity"],
        "summary": "B",
        "properties": {"aliases": []},
    }
    driver = MockDriver(entities={"charles": canon, "charlie": alias})

    class RecordingLLM:
        def __init__(self):
            self.calls = 0

        async def complete(self, *args, **kwargs):
            self.calls += 1
            return '{"summary": "merged", "role": null, "attributes": {}}'

    llm = RecordingLLM()
    res = await merge_entities(
        driver,
        "group_1",
        "Charles",
        "Charlie",
        llm=llm,
        summary_char_threshold=10_000,
    )

    assert llm.calls == 0
    assert res["synthesized"] is False
    assert res["synthesis_reason"] == "below_threshold"
    assert "A" in res["canonical"]["summary"]
    assert "B" in res["canonical"]["summary"]


@pytest.mark.asyncio
async def test_synthesis_runs_above_the_threshold():
    canon = {
        "uuid": "u-canon",
        "name": "Charles",
        "labels": ["Entity"],
        "summary": "x" * 80,
        "properties": {"aliases": []},
    }
    alias = {
        "uuid": "u-alias",
        "name": "Charlie",
        "labels": ["Entity"],
        "summary": "y" * 80,
        "properties": {"aliases": []},
    }
    driver = MockDriver(entities={"charles": canon, "charlie": alias})

    class RecordingLLM:
        def __init__(self):
            self.calls = 0

        async def complete(self, *args, **kwargs):
            self.calls += 1
            return '{"summary": "merged", "role": null, "attributes": {}}'

    llm = RecordingLLM()
    res = await merge_entities(
        driver,
        "group_1",
        "Charles",
        "Charlie",
        llm=llm,
        summary_char_threshold=100,
    )

    assert llm.calls == 1
    assert res["synthesized"] is True
    assert res["synthesis_reason"] == "llm"
    assert res["canonical"]["summary"] == "merged"

