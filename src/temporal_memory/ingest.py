from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from temporal_memory.chunking import chunk_document
from temporal_memory.config import Settings
from temporal_memory.ids import stable_id
from temporal_memory.models import ChunkDraft, ParsedDocument
from temporal_memory.parsers import parse_document
from temporal_memory.search.fts import optimize_fts

MAX_FILE_BYTES = 20 * 1024 * 1024
SUPPORTED_SUFFIXES = {".txt", ".md"}


@dataclass(frozen=True)
class ImportReport:
    documents: int
    skipped: int
    messages: int = 0
    chunks: int = 0
    replaced: int = 0
    changed: int = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def import_raw_documents(conn: sqlite3.Connection, raw_dir: Path) -> ImportReport:
    """Register raw exports by file name. Re-running skips known files."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return ImportReport(documents=0, skipped=0)

    documents = 0
    skipped = 0
    replaced = 0
    imported_at = datetime.now(UTC).isoformat()

    for path in sorted(raw_dir.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            continue

        sha256 = _sha256(path)
        source_type = "markdown" if path.suffix.lower() == ".md" else "whatsapp"
        metadata = {"size_bytes": path.stat().st_size}
        existing = conn.execute(
            "SELECT id, source_type, sha256 FROM documents WHERE file_name = ?",
            (path.name,),
        ).fetchone()
        if existing is not None:
            if existing["sha256"] == sha256 and existing["source_type"] == source_type:
                skipped += 1
                continue
            conn.execute(
                "UPDATE documents SET source_type = ?, sha256 = ?, raw_path = ?, "
                "imported_at = ?, metadata_json = ? WHERE file_name = ?",
                (
                    source_type,
                    sha256,
                    str(path.resolve()),
                    imported_at,
                    json.dumps(metadata),
                    path.name,
                ),
            )
            replaced += 1
            continue

        conn.execute(
            "INSERT INTO documents "
            "(id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                stable_id("doc", sha256),
                path.name,
                source_type,
                sha256,
                str(path.resolve()),
                imported_at,
                json.dumps(metadata),
            ),
        )
        documents += 1

    conn.commit()
    return ImportReport(documents=documents, skipped=skipped, replaced=replaced)


def _messages_unchanged(
    conn: sqlite3.Connection, doc: ParsedDocument
) -> bool:
    message_rows = conn.execute(
        "SELECT id, sender, sent_at, text, source_order, is_system, conversation_id "
        "FROM messages WHERE document_id = ? ORDER BY source_order",
        (doc.id,),
    ).fetchall()
    expected_messages = sorted(doc.messages, key=lambda item: item.source_order)
    if len(message_rows) != len(expected_messages):
        return False
    for row, message in zip(message_rows, expected_messages, strict=True):
        if (
            row["id"] != message.id
            or row["sender"] != message.sender
            or row["sent_at"] != (message.sent_at.isoformat() if message.sent_at else None)
            or row["text"] != message.text
            or row["source_order"] != message.source_order
            or bool(row["is_system"]) != message.is_system
            or row["conversation_id"] != doc.conversation_id
        ):
            return False

    return True


def _chunks_unchanged(
    conn: sqlite3.Connection, doc: ParsedDocument, chunks: list[ChunkDraft]
) -> bool:
    chunk_rows = conn.execute(
        "SELECT id, conversation_id, start_message_id, end_message_id, start_at, end_at, "
        "text, token_count FROM chunks WHERE document_id = ? ORDER BY id",
        (doc.id,),
    ).fetchall()
    if len(chunk_rows) != len(chunks):
        return False
    for row, chunk in zip(chunk_rows, sorted(chunks, key=lambda item: item.id), strict=True):
        if (
            row["id"] != chunk.id
            or row["conversation_id"] != chunk.conversation_id
            or row["start_message_id"] != chunk.start_message_id
            or row["end_message_id"] != chunk.end_message_id
            or row["start_at"] != (chunk.start_at.isoformat() if chunk.start_at else None)
            or row["end_at"] != (chunk.end_at.isoformat() if chunk.end_at else None)
            or row["text"] != chunk.text
            or row["token_count"] != chunk.token_count
        ):
            return False
    return True


def persist_document(
    conn: sqlite3.Connection,
    doc: ParsedDocument,
    chunks: list[ChunkDraft],
    *,
    rechunk: bool = False,
) -> bool:
    """Replace one document's messages and chunks in a single transaction.

    Returns True when stored content changed. An unchanged export keeps its
    existing chunks even if the chunk settings changed, so tuning chunking never
    silently drops extraction checkpoints; pass ``rechunk=True`` to apply new
    settings (which invalidates the document's graph checkpoints).
    """
    try:
        exists = conn.execute("SELECT 1 FROM documents WHERE id = ?", (doc.id,)).fetchone()
        if not exists:
            raise ValueError(f"document is not registered: {doc.id}")
        if _messages_unchanged(conn, doc) and (
            not rechunk or _chunks_unchanged(conn, doc, chunks)
        ):
            return False

        # Chunks reference messages, so remove them before the message rows.
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc.id,))
        conn.execute("DELETE FROM messages WHERE document_id = ?", (doc.id,))

        for message in sorted(doc.messages, key=lambda item: item.source_order):
            conn.execute(
                "INSERT INTO messages "
                "(id, document_id, conversation_id, sender, sent_at, text, reply_to, "
                "source_order, is_system, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    message.id,
                    doc.id,
                    doc.conversation_id,
                    message.sender,
                    message.sent_at.isoformat() if message.sent_at else None,
                    message.text,
                    None,
                    message.source_order,
                    1 if message.is_system else 0,
                    "{}",
                ),
            )

        created_at = datetime.now(UTC).isoformat()
        for chunk in chunks:
            conn.execute(
                "INSERT OR REPLACE INTO chunks "
                "(id, document_id, conversation_id, start_message_id, end_message_id, "
                "start_at, end_at, text, token_count, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chunk.id,
                    chunk.document_id,
                    chunk.conversation_id,
                    chunk.start_message_id,
                    chunk.end_message_id,
                    chunk.start_at.isoformat() if chunk.start_at else None,
                    chunk.end_at.isoformat() if chunk.end_at else None,
                    chunk.text,
                    chunk.token_count,
                    created_at,
                ),
            )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise


def prepare_documents(
    conn: sqlite3.Connection, settings: Settings, *, rechunk: bool = False
) -> ImportReport:
    """Parse every registered export into messages and chunks.

    Idempotent: `persist_document` leaves an unchanged document untouched, so
    extraction checkpoints survive re-running this command. Changing chunk
    settings therefore affects only new or changed exports unless ``rechunk``
    is passed.
    """
    rows = conn.execute(
        "SELECT id, file_name, source_type, raw_path FROM documents ORDER BY file_name"
    ).fetchall()

    documents = 0
    skipped = 0
    messages = 0
    chunks = 0
    changed = 0
    for row in rows:
        path = Path(row["raw_path"])
        if not path.is_file():
            skipped += 1
            continue
        doc = parse_document(
            path, row["id"], row["source_type"], settings.chat_timezone
        )
        drafts = chunk_document(
            doc,
            settings.chunk_tokens,
            settings.chunk_overlap_tokens,
            session_gap_minutes=settings.chunk_session_gap_minutes,
        )
        if persist_document(conn, doc, drafts, rechunk=rechunk):
            changed += 1
            chunks += len(drafts)
        else:
            # The stored chunks win when only chunk settings changed.
            chunks += conn.execute(
                "SELECT count(*) FROM chunks WHERE document_id = ?", (doc.id,)
            ).fetchone()[0]
        documents += 1
        messages += len(doc.messages)

    if changed:
        optimize_fts(conn)

    return ImportReport(
        documents=documents,
        skipped=skipped,
        messages=messages,
        chunks=chunks,
        changed=changed,
    )
