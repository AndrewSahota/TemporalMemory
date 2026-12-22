import sqlite3

import pytest

from temporal_memory.config import Settings
from temporal_memory.db import SCHEMA_SQL, SCHEMA_VERSION, connect, init_db


def make_conn(tmp_path):
    return connect(Settings(_env_file=None, db_path=tmp_path / "memory.db"))


def test_init_db_creates_core_tables(tmp_path):
    conn = make_conn(tmp_path)
    init_db(conn)
    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"documents", "messages", "chunks", "chunk_embeddings",
            "graph_episodes", "ingestion_runs", "query_log"} <= names
    assert "messages_fts" in names


def test_graph_episodes_are_unique_per_chunk_and_group(tmp_path):
    conn = make_conn(tmp_path)
    init_db(conn)
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','f.txt','whatsapp','x','f.txt','now','{}')")
    conn.execute(
        "INSERT INTO messages VALUES ('m1','d1','c1','Bob',NULL,'one','',0,0,'{}')"
    )
    conn.execute(
        "INSERT INTO chunks VALUES ('c1','d1','c1','m1','m1',NULL,NULL,'one',1,'now')"
    )
    conn.execute(
        "INSERT INTO graph_episodes VALUES ('ep1','c1','group-a','now','processed',NULL)"
    )
    conn.execute(
        "INSERT INTO graph_episodes VALUES ('ep2','c1','group-b','now','processed',NULL)"
    )
    conn.commit()
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO graph_episodes VALUES ('ep3','c1','group-a','now','failed',NULL)"
        )


def test_init_db_migrates_old_graph_episode_uniqueness(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    conn.execute("DROP TABLE graph_episodes")
    conn.execute(
        """
        CREATE TABLE graph_episodes (
          episode_uuid TEXT PRIMARY KEY,
          chunk_id TEXT NOT NULL UNIQUE REFERENCES chunks(id) ON DELETE CASCADE,
          graph_group_id TEXT NOT NULL,
          extracted_at TEXT NOT NULL,
          status TEXT NOT NULL CHECK (
            status IN ('pending', 'processing', 'processed', 'failed')
          ),
          error TEXT
        )
        """
    )
    conn.execute("DELETE FROM schema_version")
    conn.execute("INSERT INTO schema_version VALUES (1)")
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','f.txt','whatsapp','x','f.txt','now','{}')")
    conn.execute(
        "INSERT INTO messages VALUES ('m1','d1','c1','Bob',NULL,'one','',0,0,'{}')"
    )
    conn.execute(
        "INSERT INTO chunks VALUES ('c1','d1','c1','m1','m1',NULL,NULL,'one',1,'now')"
    )
    conn.execute(
        "INSERT INTO graph_episodes VALUES ('ep1','c1','group-a','now','processed',NULL)"
    )
    conn.commit()

    init_db(conn)

    assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == SCHEMA_VERSION
    assert conn.execute("SELECT count(*) FROM graph_episodes").fetchone()[0] == 1
    conn.execute(
        "INSERT INTO graph_episodes VALUES ('ep2','c1','group-b','now','processed',NULL)"
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO graph_episodes VALUES ('ep3','c1','group-a','now','failed',NULL)"
        )


def test_fts_triggers_keep_content_in_sync(tmp_path):
    conn = make_conn(tmp_path)
    init_db(conn)
    conn.execute("INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES ('d1','f.txt','whatsapp','x','f.txt','now','{}')")
    conn.execute(
        "INSERT INTO messages VALUES ('m1','d1','c1','Bob','2023-10-04T09:16:00+05:30',"
        "'There was a physics test','',0,0,'{}')"
    )
    assert conn.execute("SELECT count(*) FROM messages_fts").fetchone()[0] == 1
    conn.execute("DELETE FROM messages")
    assert conn.execute("SELECT count(*) FROM messages_fts").fetchone()[0] == 0
