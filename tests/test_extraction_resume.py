from types import SimpleNamespace

from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodeType

from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.graph.extract import (
    build_raw_episodes,
    chunk_status_counts,
    extract_all,
    extract_chunks,
    mark_chunk_status,
)
from temporal_memory.models import ChunkDraft


def seed(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','chat.txt','whatsapp','x','chat.txt','now','{}')")
    for i in range(3):
        conn.execute(
            "INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)",
            (f"m{i}", "d1", "chat", "A", "2023-10-04T09:16:00+00:00", f"message {i}",
             "", i, 0, "{}"),
        )
        conn.execute(
            "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
            (f"c{i}", "d1", "chat", f"m{i}", f"m{i}", "2023-10-04T09:16:00+00:00",
             "2023-10-04T09:17:00+00:00", f"[2023-10-04 09:16] A: {i}", 5, "now"),
        )
    return conn


class FakeDriver:
    def __init__(self, graphiti):
        self.graphiti = graphiti

    async def execute_query(self, query, **kwargs):
        names = kwargs.get("names", [])
        records = [
            {"name": name, "uuid": self.graphiti.existing[name]}
            for name in names
            if name in self.graphiti.existing
        ]
        return records, None, None


class NodeAwareGraphiti:
    """Mimic Graphiti 0.31: a supplied episode UUID must already exist."""

    def __init__(self, fail_bulk_after_save=0, fail_single_after_save=0):
        self.existing = {}
        self.fail_bulk_after_save = fail_bulk_after_save
        self.fail_single_after_save = fail_single_after_save
        self.bulk_calls = []
        self.single_calls = []
        self._next_uuid = 0
        self.driver = FakeDriver(self)

    def _new_uuid(self, prefix):
        self._next_uuid += 1
        return f"{prefix}-{self._next_uuid}"

    def _check_uuid(self, value):
        if value is not None and value not in self.existing.values():
            raise NodeNotFoundError(value)

    def _save(self, name, value, prefix):
        if value is None:
            value = self._new_uuid(prefix)
        self.existing[name] = value
        return value

    async def add_episode_bulk(self, episodes, **kwargs):
        self.bulk_calls.append([episode.uuid for episode in episodes])
        for episode in episodes:
            self._check_uuid(episode.uuid)
        for episode in episodes:
            self._save(episode.name, episode.uuid, "bulk")
        if self.fail_bulk_after_save:
            self.fail_bulk_after_save -= 1
            raise RuntimeError("bulk failed after saving episodes")
        return SimpleNamespace(
            episodes=[
                SimpleNamespace(uuid=self.existing[episode.name], name=episode.name)
                for episode in episodes
            ]
        )

    async def add_episode(self, **kwargs):
        self.single_calls.append(kwargs.copy())
        self._check_uuid(kwargs.get("uuid"))
        value = self._save(kwargs["name"], kwargs.get("uuid"), "single")
        if self.fail_single_after_save:
            self.fail_single_after_save -= 1
            raise RuntimeError("single failed after saving episode")
        return SimpleNamespace(episode=SimpleNamespace(uuid=value, name=kwargs["name"]))


def test_build_raw_episodes_matches_prototype_format():
    chunk = ChunkDraft(
        "c1", "d1", "chat", "m1", "m2",
        None, None, "chunk text", 5,
    )
    episodes = build_raw_episodes([chunk], {"d1": "chat.txt"})
    assert len(episodes) == 1
    episode = episodes[0]
    assert episode.name == "chat.txt:c1"
    assert episode.content == "chunk text"
    assert episode.source == EpisodeType.message
    assert "chat.txt" in episode.source_description
    assert episode.reference_time is not None
    assert episode.uuid is None


def test_build_raw_episodes_reuses_uuid_only_for_an_existing_name():
    chunk = ChunkDraft("c1", "d1", "chat", "m1", "m2", None, None, "text", 5)
    episode = build_raw_episodes(
        [chunk],
        {"d1": "chat.txt"},
        {"chat.txt:c1": "existing-uuid"},
    )[0]
    assert episode.uuid == "existing-uuid"


def test_same_chunk_can_be_checkpointed_in_two_groups(tmp_path):
    conn = seed(tmp_path)
    mark_chunk_status(conn, "c0", "processed", "ep-a", group_id="group-a")
    mark_chunk_status(conn, "c0", "processed", "ep-b", group_id="group-b")

    rows = conn.execute(
        "SELECT graph_group_id, episode_uuid FROM graph_episodes WHERE chunk_id='c0' "
        "ORDER BY graph_group_id"
    ).fetchall()
    assert [(row[0], row[1]) for row in rows] == [
        ("group-a", "ep-a"),
        ("group-b", "ep-b"),
    ]
    counts = chunk_status_counts(conn, "group-a")
    assert counts["processed"] == 1
    assert counts["unstored"] == 2


def test_synthetic_checkpoint_ids_are_group_scoped(tmp_path):
    conn = seed(tmp_path)
    mark_chunk_status(conn, "c0", "processing", group_id="group-a")
    mark_chunk_status(conn, "c0", "processing", group_id="group-b")
    ids = {
        row[0]
        for row in conn.execute(
            "SELECT episode_uuid FROM graph_episodes WHERE chunk_id='c0'"
        )
    }
    assert len(ids) == 2
    assert any("group-a" in value for value in ids)
    assert any("group-b" in value for value in ids)


def test_chunk_status_counts_includes_unstored(tmp_path):
    conn = seed(tmp_path)
    conn.execute("INSERT INTO graph_episodes VALUES ('ep0','c0','personal_chats','now','processed',NULL)")
    conn.execute("INSERT INTO graph_episodes VALUES ('ep1','c1','personal_chats','now','failed','x')")
    conn.commit()
    counts = chunk_status_counts(conn)
    assert counts["processed"] == 1
    assert counts["failed"] == 1
    assert counts["unstored"] == 1


async def test_first_extraction_never_supplies_an_unknown_uuid(tmp_path):
    conn = seed(tmp_path)
    graphiti = NodeAwareGraphiti()
    report = await extract_all(
        graphiti, conn, Settings(_env_file=None, extraction_batch_size=3)
    )
    assert report.processed == 3
    assert report.failed == 0
    assert graphiti.bulk_calls == [[None, None, None]]
    assert graphiti.single_calls == []


async def test_bulk_retry_reuses_episodes_saved_by_the_failed_attempt(tmp_path):
    conn = seed(tmp_path)
    graphiti = NodeAwareGraphiti(fail_bulk_after_save=1)
    report = await extract_all(
        graphiti, conn, Settings(_env_file=None, extraction_batch_size=3)
    )
    assert report.processed == 3
    assert report.failed == 0
    assert len(graphiti.bulk_calls) == 2
    assert graphiti.bulk_calls[0] == [None, None, None]
    assert all(value is not None for value in graphiti.bulk_calls[1])
    assert graphiti.single_calls == []
    assert len(graphiti.existing) == 3


async def test_resume_skips_processed_and_falls_back_after_bulk_failures(
    tmp_path, monkeypatch
):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr("temporal_memory.graph.extract.asyncio.sleep", no_sleep)
    conn = seed(tmp_path)
    conn.execute("INSERT INTO graph_episodes VALUES ('ep-old','c0','personal_chats','now','processed',NULL)")
    graphiti = NodeAwareGraphiti(fail_bulk_after_save=3)
    report = await extract_all(
        graphiti, conn, Settings(_env_file=None, extraction_batch_size=3)
    )
    assert report.failed == 0
    assert report.processed == 2
    assert len(graphiti.bulk_calls) == 3
    assert len(graphiti.single_calls) == 2
    assert all(call["uuid"] is not None for call in graphiti.single_calls)
    assert conn.execute("SELECT count(*) FROM graph_episodes WHERE status='processed'").fetchone()[0] == 3


async def test_single_retry_reuses_episode_saved_by_the_failed_attempt(
    tmp_path, monkeypatch
):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr("temporal_memory.graph.extract.asyncio.sleep", no_sleep)
    conn = seed(tmp_path)
    graphiti = NodeAwareGraphiti(fail_single_after_save=1)
    chunk = ChunkDraft(
        "c0", "d1", "chat", "m0", "m0", None, None, "message 0", 5
    )
    report = await extract_chunks(
        graphiti, conn, [chunk], "personal_chats", {"d1": "chat.txt"}
    )
    assert report.processed == 1
    assert report.failed == 0
    assert len(graphiti.single_calls) == 2
    assert graphiti.single_calls[0].get("uuid") is None
    assert graphiti.single_calls[1]["uuid"] == graphiti.existing["chat.txt:c0"]
