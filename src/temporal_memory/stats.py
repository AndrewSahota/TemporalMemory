from __future__ import annotations

import sqlite3
from typing import Any


def _count(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> int:
    return int(conn.execute(sql, params).fetchone()[0])


def graph_coverage(
    conn: sqlite3.Connection, group_id: str
) -> dict[str, Any]:
    """Report how much of the corpus the graph group has actually extracted.

    Search and Ask read every chunk; Profile, Timeline, and the graph read only
    extracted chunks. This makes that partial coverage visible.
    """
    row = conn.execute(
        "SELECT count(c.id) AS chunks, "
        "coalesce(sum(c.token_count), 0) AS tokens, "
        "coalesce(sum(CASE WHEN ge.status = 'processed' THEN 1 ELSE 0 END), 0) "
        "AS processed_chunks, "
        "coalesce(sum(CASE WHEN ge.status = 'processed' THEN c.token_count "
        "ELSE 0 END), 0) AS processed_tokens, "
        "min(CASE WHEN ge.status = 'processed' THEN c.start_at END) AS first_at, "
        "max(CASE WHEN ge.status = 'processed' THEN c.end_at END) AS last_at "
        "FROM chunks c "
        "LEFT JOIN graph_episodes ge "
        "ON ge.chunk_id = c.id AND ge.graph_group_id = ?",
        (group_id,),
    ).fetchone()
    total = int(row["chunks"])
    processed = int(row["processed_chunks"])
    return {
        "graph_chunks_total": total,
        "graph_chunks_processed": processed,
        "graph_tokens_total": int(row["tokens"]),
        "graph_tokens_processed": int(row["processed_tokens"]),
        "graph_coverage_percent": round(processed / total * 100, 1) if total else 0.0,
        "graph_first_at": row["first_at"],
        "graph_last_at": row["last_at"],
    }


def store_stats(
    conn: sqlite3.Connection, group_id: str | None = None
) -> dict[str, Any]:
    """Report what evidence, vectors, and graph checkpoints exist locally."""
    chunks = _count(conn, "SELECT count(*) FROM chunks")
    if group_id is None:
        processed = _count(
            conn,
            "SELECT count(*) FROM graph_episodes WHERE status = 'processed'",
        )
        failed = _count(
            conn, "SELECT count(*) FROM graph_episodes WHERE status = 'failed'"
        )
        checkpointed = _count(
            conn, "SELECT count(DISTINCT chunk_id) FROM graph_episodes"
        )
    else:
        processed = _count(
            conn,
            "SELECT count(*) FROM graph_episodes "
            "WHERE status = 'processed' AND graph_group_id = ?",
            (group_id,),
        )
        failed = _count(
            conn,
            "SELECT count(*) FROM graph_episodes "
            "WHERE status = 'failed' AND graph_group_id = ?",
            (group_id,),
        )
        checkpointed = _count(
            conn,
            "SELECT count(DISTINCT chunk_id) FROM graph_episodes "
            "WHERE graph_group_id = ?",
            (group_id,),
        )
    stats: dict[str, Any] = {
        "documents": _count(conn, "SELECT count(*) FROM documents"),
        "messages": _count(conn, "SELECT count(*) FROM messages"),
        "chunks": chunks,
        "embeddings": _count(conn, "SELECT count(*) FROM chunk_embeddings"),
        "fts_messages": _count(conn, "SELECT count(*) FROM messages_fts"),
        "episodes_processed": processed,
        "episodes_failed": failed,
        "chunks_without_checkpoint": max(0, chunks - checkpointed),
    }
    if group_id is not None:
        stats.update(graph_coverage(conn, group_id))
    return stats


def failed_chunks(
    conn: sqlite3.Connection, group_id: str | None = None
) -> list[dict[str, Any]]:
    """Return failed chunks so they can be inspected and resumed."""
    sql = (
        "SELECT ge.chunk_id, d.file_name, ge.status, ge.error, ge.extracted_at "
        "FROM graph_episodes ge "
        "JOIN chunks c ON c.id = ge.chunk_id "
        "JOIN documents d ON d.id = c.document_id "
        "WHERE ge.status = 'failed'"
    )
    params: tuple[Any, ...] = ()
    if group_id is not None:
        sql += " AND ge.graph_group_id = ?"
        params = (group_id,)
    sql += " ORDER BY ge.extracted_at, ge.chunk_id"
    return [dict(row) for row in conn.execute(sql, params)]
