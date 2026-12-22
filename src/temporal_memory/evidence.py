from __future__ import annotations

import sqlite3


def chunk_message_ids(conn: sqlite3.Connection, chunk_id: str) -> tuple[str, ...]:
    """Return every message covered by a chunk, in source order."""
    rows = conn.execute(
        "SELECT m.id "
        "FROM chunks c "
        "JOIN messages sm ON sm.id = c.start_message_id "
        "JOIN messages em ON em.id = c.end_message_id "
        "JOIN messages m ON m.document_id = c.document_id "
        "AND m.source_order BETWEEN sm.source_order AND em.source_order "
        "WHERE c.id = ? "
        "ORDER BY m.source_order",
        (chunk_id,),
    ).fetchall()
    return tuple(str(row[0]) for row in rows)
