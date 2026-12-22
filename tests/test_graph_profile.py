from datetime import UTC, datetime
from types import SimpleNamespace

from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.graph.profile import entity_profile, entity_timeline, find_entity
from temporal_memory.stats import failed_chunks, store_stats


class FakeDriver:
    def __init__(self, entity=None, facts=(), episodes=()):
        self.entity = entity
        self.facts = list(facts)
        self.episodes = list(episodes)
        self.queries = []

    def _entity_matches(self, condition, name):
        if not self.entity:
            return False
        properties = self.entity.get("properties") or {}
        values = [self.entity.get("name", "")]
        values.extend(str(alias) for alias in properties.get("aliases", []))
        target = name.casefold()
        if "CONTAINS" in condition:
            return any(target in value.casefold() for value in values)
        return any(target == value.casefold() for value in values)

    async def execute_query(self, query, **kwargs):
        self.queries.append((query, kwargs))
        if "RETURN n.uuid AS uuid" in query:
            name = kwargs.get("name", "")
            condition = "CONTAINS" if "CONTAINS" in query else "="
            found = (
                [self.entity]
                if self.entity and self._entity_matches(condition, name)
                else []
            )
            return found, None, None
        if "MATCH (e:Episodic)" in query:
            wanted = kwargs.get("uuids") or []
            by_uuid = {episode["uuid"]: episode for episode in self.episodes}
            return (
                [by_uuid[uuid] for uuid in wanted if uuid in by_uuid],
                None,
                None,
            )
        if "RELATES_TO" in query:
            facts = list(self.facts)
            if "$uuid" in query:
                uuid = kwargs.get("uuid")
                facts = [
                    fact
                    for fact in facts
                    if uuid in (fact["source_uuid"], fact["target_uuid"])
                ]
            since = kwargs.get("since")
            until = kwargs.get("until")
            if since is not None:
                facts = [
                    fact
                    for fact in facts
                    if fact["valid_at"] is not None and fact["valid_at"] >= since
                ]
            if until is not None:
                facts = [
                    fact
                    for fact in facts
                    if fact["valid_at"] is not None and fact["valid_at"] <= until
                ]
            dated = [fact for fact in facts if fact["valid_at"] is not None]
            undated = [fact for fact in facts if fact["valid_at"] is None]
            dated.sort(
                key=lambda fact: fact["valid_at"], reverse="DESC" in query
            )
            facts = dated + undated
            limit = kwargs.get("limit")
            if limit is not None:
                facts = facts[:limit]
            return facts, None, None
        return [], None, None


def seed_db(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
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
    conn.execute(
        "INSERT INTO graph_episodes VALUES "
        "('ep1','c1','personal_chats','now','processed',NULL)"
    )
    conn.commit()
    return conn


def entity_record(name="Alice"):
    return {
        "uuid": "e1",
        "name": name,
        "labels": ["Entity", "Person"],
        "summary": "A close friend.",
        "properties": {
            "uuid": "e1",
            "name": name,
            "group_id": "personal_chats",
            "summary": "A close friend.",
            "created_at": "2023-10-01T00:00:00+00:00",
            "role": "close friend",
            "aliases": ["Alice"],
        },
    }


def fact_record(
    uuid="r1",
    fact="Alice felt anxious before the exam.",
    valid_at=datetime(2023, 10, 1, tzinfo=UTC),
    episodes=("ep1",),
    source_name="Alice",
    source_uuid="e1",
    target_uuid="e2",
):
    return {
        "uuid": uuid,
        "fact": fact,
        "name": "FELT",
        "valid_at": valid_at,
        "invalid_at": None,
        "properties": {"episodes": list(episodes)},
        "source_uuid": source_uuid,
        "source_name": source_name,
        "target_uuid": target_uuid,
        "target_name": "Exam",
    }


async def test_entity_profile_returns_roles_relationships_and_evidence(tmp_path):
    conn = seed_db(tmp_path)
    graphiti = SimpleNamespace(driver=FakeDriver(entity_record(), [fact_record()]))

    profile = await entity_profile(graphiti, conn, "personal_chats", "alice")

    assert profile["found"] is True
    assert profile["entity"]["name"] == "Alice"
    assert profile["entity"]["labels"] == ["Person"]
    assert profile["entity"]["role"] == "close friend"
    assert profile["entity"]["aliases"] == ["Alice"]
    assert profile["entity"]["summary"] == "A close friend."
    assert profile["truncated"] is False
    fact = profile["facts"][0]
    assert fact["fact"] == "Alice felt anxious before the exam."
    assert fact["source"]["name"] == "Alice"
    assert fact["target"]["name"] == "Exam"
    assert fact["valid_at"] == "2023-10-01T00:00:00+00:00"
    evidence = fact["evidence"][0]
    assert evidence["file_name"] == "chat.txt"
    assert evidence["message_ids"] == ["m1"]
    assert evidence["source"] == "chunk"
    assert evidence["quote"] == "[2023-10-04 09:16] Alice: worried"


async def test_entity_profile_returns_recent_facts_first(tmp_path):
    conn = seed_db(tmp_path)
    graphiti = SimpleNamespace(
        driver=FakeDriver(
            entity_record(),
            [
                fact_record("old", "Old fact", datetime(2023, 10, 1, tzinfo=UTC)),
                fact_record("new", "New fact", datetime(2023, 10, 5, tzinfo=UTC)),
            ],
        )
    )

    profile = await entity_profile(
        graphiti, conn, "personal_chats", "Alice", limit=1
    )

    assert [fact["uuid"] for fact in profile["facts"]] == ["new"]
    assert profile["truncated"] is True


async def test_entity_profile_loads_all_evidence_in_one_pass(tmp_path, monkeypatch):
    conn = seed_db(tmp_path)
    facts = [
        fact_record(uuid=f"r{index}", fact=f"Fact {index}", episodes=(f"ep{index}",))
        for index in range(3)
    ]
    graphiti = SimpleNamespace(driver=FakeDriver(entity_record(), facts))
    calls: list[list[str]] = []

    async def fake_evidence(graphiti, conn, group_id, episodes):
        calls.append(list(episodes))
        return []

    monkeypatch.setattr(
        "temporal_memory.graph.profile._evidence_for_episodes", fake_evidence
    )

    profile = await entity_profile(graphiti, conn, "personal_chats", "Alice")

    assert len(profile["facts"]) == 3
    assert len(calls) == 1
    assert sorted(calls[0]) == ["ep0", "ep1", "ep2"]


async def test_find_entity_matches_a_recorded_alias(tmp_path):
    graphiti = SimpleNamespace(driver=FakeDriver(entity_record()))

    entity = await find_entity(graphiti, "personal_chats", "Alice")

    assert entity["name"] == "Alice"


async def test_entity_profile_falls_back_to_stored_episode_content(tmp_path):
    conn = seed_db(tmp_path)
    episodes = [
        {
            "uuid": "ep2",
            "name": "chat.txt:c2",
            "content": "Alice: the exam is tomorrow",
            "valid_at": "2023-10-02T00:00:00+00:00",
        }
    ]
    graphiti = SimpleNamespace(
        driver=FakeDriver(
            entity_record(),
            [fact_record("r2", "Alice was worried.", episodes=("ep2",))],
            episodes=episodes,
        )
    )

    profile = await entity_profile(graphiti, conn, "personal_chats", "Alice")
    evidence = profile["facts"][0]["evidence"][0]

    assert evidence["source"] == "episode"
    assert evidence["file_name"] == "chat.txt"
    assert evidence["quote"] == "Alice: the exam is tomorrow"
    assert evidence["message_ids"] == []


async def test_entity_profile_is_honest_when_the_person_is_unknown(tmp_path):
    conn = seed_db(tmp_path)
    graphiti = SimpleNamespace(driver=FakeDriver())

    profile = await entity_profile(graphiti, conn, "personal_chats", "Nobody")

    assert profile == {
        "found": False,
        "name": "Nobody",
        "facts": [],
        "truncated": False,
    }


async def test_entity_timeline_orders_facts_and_puts_unknown_dates_last(tmp_path):
    conn = seed_db(tmp_path)
    driver = FakeDriver(
        entity_record(),
        [
            fact_record("r2", "Later fact", datetime(2023, 10, 5, tzinfo=UTC)),
            fact_record("r1", "Earlier fact", datetime(2023, 10, 1, tzinfo=UTC)),
            fact_record("r3", "Undated fact", None, episodes=()),
        ],
    )
    graphiti = SimpleNamespace(driver=driver)

    facts = await entity_timeline(graphiti, conn, "personal_chats", "Alice")

    assert [fact["uuid"] for fact in facts] == ["r1", "r2", "r3"]
    assert facts[2]["evidence"] == []


async def test_entity_timeline_filters_before_limiting(tmp_path):
    conn = seed_db(tmp_path)
    facts = [
        fact_record(
            f"r{day}", f"Fact {day}", datetime(2023, 9, day, tzinfo=UTC)
        )
        for day in range(1, 6)
    ]
    graphiti = SimpleNamespace(driver=FakeDriver(entity_record(), facts))

    result = await entity_timeline(
        graphiti,
        conn,
        "personal_chats",
        "Alice",
        limit=2,
        since="2023-09-04",
    )

    assert [fact["uuid"] for fact in result] == ["r4", "r5"]


async def test_entity_timeline_includes_the_whole_until_day(tmp_path):
    conn = seed_db(tmp_path)
    graphiti = SimpleNamespace(
        driver=FakeDriver(
            entity_record(),
            [
                fact_record("r1", "Morning", datetime(2023, 1, 31, 10, tzinfo=UTC)),
                fact_record("r2", "Night", datetime(2023, 1, 31, 23, tzinfo=UTC)),
                fact_record("r3", "Next month", datetime(2023, 2, 1, tzinfo=UTC)),
            ],
        )
    )

    facts = await entity_timeline(
        graphiti,
        conn,
        "personal_chats",
        "Alice",
        since="2023-01-01",
        until="2023-01-31",
    )

    assert [fact["uuid"] for fact in facts] == ["r1", "r2"]


async def test_entity_timeline_rejects_an_invalid_date(tmp_path):
    conn = seed_db(tmp_path)
    graphiti = SimpleNamespace(driver=FakeDriver(entity_record()))

    try:
        await entity_timeline(
            graphiti, conn, "personal_chats", "Alice", since="2023-13-45"
        )
    except ValueError as error:
        assert "invalid date" in str(error)
    else:
        raise AssertionError("invalid date must be rejected")


async def test_entity_timeline_returns_nothing_for_an_unknown_person(tmp_path):
    conn = seed_db(tmp_path)
    graphiti = SimpleNamespace(driver=FakeDriver())

    assert await entity_timeline(graphiti, conn, "personal_chats", "Nobody") == []


def test_store_stats_counts_evidence_vectors_and_checkpoints(tmp_path):
    conn = seed_db(tmp_path)
    conn.execute(
        "INSERT INTO chunk_embeddings VALUES ('c1','test',3,X'000000000000000000000000','now')"
    )
    conn.commit()

    stats = store_stats(conn, "personal_chats")

    assert stats["documents"] == 1
    assert stats["messages"] == 1
    assert stats["chunks"] == 1
    assert stats["embeddings"] == 1
    assert stats["fts_messages"] == 1
    assert stats["episodes_processed"] == 1
    assert stats["episodes_failed"] == 0
    assert stats["chunks_without_checkpoint"] == 0
    assert stats["graph_chunks_total"] == 1
    assert stats["graph_chunks_processed"] == 1
    assert stats["graph_tokens_processed"] == 10
    assert stats["graph_coverage_percent"] == 100.0
    assert stats["graph_first_at"] == "2023-10-04T09:16:00+00:00"


def test_failed_chunks_lists_resumable_failures(tmp_path):
    conn = seed_db(tmp_path)
    conn.execute(
        "UPDATE graph_episodes SET status = 'failed', error = 'provider down' "
        "WHERE chunk_id = 'c1' AND graph_group_id = 'personal_chats'"
    )
    conn.commit()

    failures = failed_chunks(conn, "personal_chats")

    assert failures == [
        {
            "chunk_id": "c1",
            "file_name": "chat.txt",
            "status": "failed",
            "error": "provider down",
            "extracted_at": "now",
        }
    ]
