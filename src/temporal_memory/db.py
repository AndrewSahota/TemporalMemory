from __future__ import annotations

import sqlite3
from pathlib import Path

from temporal_memory.config import Settings

SCHEMA_VERSION = 3

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  file_name TEXT NOT NULL UNIQUE,
  source_type TEXT NOT NULL CHECK (source_type IN ('whatsapp', 'markdown')),
  sha256 TEXT NOT NULL,
  raw_path TEXT NOT NULL,
  imported_at TEXT NOT NULL,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  extraction_cutoff TEXT
);

CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  conversation_id TEXT NOT NULL,
  sender TEXT,
  sent_at TEXT,
  text TEXT NOT NULL,
  reply_to TEXT,
  source_order INTEGER NOT NULL,
  is_system INTEGER NOT NULL DEFAULT 0,
  metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  conversation_id TEXT NOT NULL,
  start_message_id TEXT NOT NULL REFERENCES messages(id),
  end_message_id TEXT NOT NULL REFERENCES messages(id),
  start_at TEXT,
  end_at TEXT,
  text TEXT NOT NULL,
  token_count INTEGER NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
  chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vector BLOB NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_episodes (
  episode_uuid TEXT PRIMARY KEY,
  chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
  graph_group_id TEXT NOT NULL,
  extracted_at TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'processed', 'failed')),
  error TEXT,
  UNIQUE (chunk_id, graph_group_id)
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
  id TEXT PRIMARY KEY,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  mode TEXT NOT NULL,
  status TEXT NOT NULL,
  documents_total INTEGER NOT NULL DEFAULT 0,
  chunks_total INTEGER NOT NULL DEFAULT 0,
  chunks_processed INTEGER NOT NULL DEFAULT 0,
  chunks_failed INTEGER NOT NULL DEFAULT 0,
  token_input INTEGER NOT NULL DEFAULT 0,
  token_output INTEGER NOT NULL DEFAULT 0,
  error TEXT
);

CREATE TABLE IF NOT EXISTS query_log (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  question TEXT NOT NULL,
  answer TEXT,
  citation_count INTEGER NOT NULL DEFAULT 0,
  latency_ms INTEGER,
  error TEXT
);

CREATE INDEX IF NOT EXISTS idx_messages_document_order
  ON messages(document_id, source_order);
CREATE INDEX IF NOT EXISTS idx_messages_conv_order
  ON messages(conversation_id, source_order);
CREATE INDEX IF NOT EXISTS idx_messages_sent_at ON messages(sent_at);
CREATE INDEX IF NOT EXISTS idx_chunks_document_start ON chunks(document_id, start_at);
CREATE INDEX IF NOT EXISTS idx_graph_episodes_chunk ON graph_episodes(chunk_id);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
  text,
  sender,
  content='messages',
  content_rowid='rowid',
  tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts(rowid, text, sender)
  VALUES (new.rowid, new.text, new.sender);
END;

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, text, sender)
  VALUES ('delete', old.rowid, old.text, old.sender);
END;

CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, text, sender)
  VALUES ('delete', old.rowid, old.text, old.sender);
  INSERT INTO messages_fts(rowid, text, sender)
  VALUES (new.rowid, new.text, new.sender);
END;
"""


def connect(settings: Settings) -> sqlite3.Connection:
    db_path = Path(settings.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA cache_size = -65536")
    conn.execute("PRAGMA mmap_size = 268435456")
    return conn


def _migrate_graph_episodes_v2(conn: sqlite3.Connection) -> None:
    """Allow one checkpoint per chunk in each graph group."""
    if conn.in_transaction:
        conn.commit()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DROP INDEX IF EXISTS idx_graph_episodes_chunk")
        conn.execute("ALTER TABLE graph_episodes RENAME TO graph_episodes_v1")
        conn.execute(
            """
            CREATE TABLE graph_episodes (
              episode_uuid TEXT PRIMARY KEY,
              chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
              graph_group_id TEXT NOT NULL,
              extracted_at TEXT NOT NULL,
              status TEXT NOT NULL CHECK (
                status IN ('pending', 'processing', 'processed', 'failed')
              ),
              error TEXT,
              UNIQUE (chunk_id, graph_group_id)
            )
            """
        )
        conn.execute(
            "INSERT INTO graph_episodes "
            "(episode_uuid, chunk_id, graph_group_id, extracted_at, status, error) "
            "SELECT episode_uuid, chunk_id, graph_group_id, extracted_at, status, error "
            "FROM graph_episodes_v1"
        )
        conn.execute("DROP TABLE graph_episodes_v1")
        conn.execute(
            "CREATE INDEX idx_graph_episodes_chunk ON graph_episodes(chunk_id)"
        )
        conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _migrate_documents_v3(conn: sqlite3.Connection) -> None:
    """Add documents.extraction_cutoff for per-document extraction policies."""
    if conn.in_transaction:
        conn.commit()
    try:
        conn.execute("BEGIN IMMEDIATE")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
        if "extraction_cutoff" not in columns:
            conn.execute("ALTER TABLE documents ADD COLUMN extraction_cutoff TEXT")
        conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    row = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
    if row is None:
        conn.execute("INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,))
    else:
        version = int(row[0])
        if version < 2:
            _migrate_graph_episodes_v2(conn)
        if version < 3:
            _migrate_documents_v3(conn)
    conn.commit()
