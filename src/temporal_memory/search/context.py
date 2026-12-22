from __future__ import annotations

import sqlite3
from dataclasses import replace
from typing import Any

from temporal_memory.models import Passage


def get_message_context(
    conn: sqlite3.Connection,
    message_id: str,
    window: int = 5,
) -> dict[str, Any] | None:
    """Retrieve surrounding messages in the same conversation as message_id.

    Returns the context dict with focal message and window surrounding messages,
    or None if the message_id is not found.
    """
    if conn is None:
        return None

    # 1. Fetch focal message and document metadata
    focal_row = conn.execute(
        """
        SELECT m.id, m.document_id, m.conversation_id, m.sender, m.sent_at,
               m.text, m.source_order, m.is_system, d.file_name
        FROM messages m
        JOIN documents d ON d.id = m.document_id
        WHERE m.id = ?
        """,
        (message_id,),
    ).fetchone()

    if focal_row is None:
        return None

    doc_id = focal_row["document_id"]
    conv_id = focal_row["conversation_id"]
    file_name = focal_row["file_name"]
    focal_order = focal_row["source_order"]

    # 2. Total messages in the conversation
    count_row = conn.execute(
        "SELECT COUNT(*) AS total FROM messages WHERE document_id = ? AND conversation_id = ?",
        (doc_id, conv_id),
    ).fetchone()
    total_messages = count_row["total"] if count_row else 0

    # 3. Fetch surrounding messages ordered by source_order ASC
    # window messages before, focal message, and window messages after
    min_order = focal_order - window
    max_order = focal_order + window

    rows = conn.execute(
        """
        SELECT id, sender, sent_at, text, source_order, is_system
        FROM messages
        WHERE document_id = ?
          AND conversation_id = ?
          AND source_order >= ?
          AND source_order <= ?
        ORDER BY source_order ASC
        """,
        (doc_id, conv_id, min_order, max_order),
    ).fetchall()

    messages = [
        {
            "id": r["id"],
            "sender": r["sender"],
            "sent_at": r["sent_at"],
            "text": r["text"],
            "source_order": r["source_order"],
            "is_system": bool(r["is_system"]),
            "is_focal": (r["id"] == message_id),
        }
        for r in rows
    ]

    return {
        "focal_id": message_id,
        "document_id": doc_id,
        "file_name": file_name,
        "conversation_id": conv_id,
        "window": window,
        "total_conversation_messages": total_messages,
        "messages": messages,
    }


def expand_passages_with_context(
    conn: sqlite3.Connection,
    passages: list[Passage],
    window: int = 2,
) -> list[Passage]:
    """Expand each passage's text with surrounding message context in the same conversation.

    For each passage with message IDs:
    Finds the surrounding messages (up to window before the earliest message and
    after the latest message in the same conversation).
    Returns passages with expanded text reflecting the conversation turn context.
    """
    if conn is None or not passages:
        return passages

    expanded_passages: list[Passage] = []

    for passage in passages:
        if not passage.message_ids:
            expanded_passages.append(passage)
            continue

        # Look up conversation_id and min/max source_order for the passage's message_ids
        placeholders = ",".join("?" for _ in passage.message_ids)
        info_rows = conn.execute(
            f"""
            SELECT conversation_id, MIN(source_order) AS min_order, MAX(source_order) AS max_order
            FROM messages
            WHERE id IN ({placeholders})
            GROUP BY conversation_id
            """,
            passage.message_ids,
        ).fetchall()

        if not info_rows:
            expanded_passages.append(passage)
            continue

        # Primary conversation
        conv_info = info_rows[0]
        conv_id = conv_info["conversation_id"]
        min_order = conv_info["min_order"] - window
        max_order = conv_info["max_order"] + window

        surrounding_rows = conn.execute(
            """
            SELECT id, sender, sent_at, text, source_order, is_system
            FROM messages
            WHERE conversation_id = ?
              AND source_order >= ?
              AND source_order <= ?
            ORDER BY source_order ASC
            """,
            (conv_id, min_order, max_order),
        ).fetchall()

        if not surrounding_rows:
            expanded_passages.append(passage)
            continue

        # Format expanded text
        expanded_lines = []
        for r in surrounding_rows:
            sender = r["sender"] or "Unknown"
            expanded_lines.append(f"{sender}: {r['text']}")

        expanded_text = "\n".join(expanded_lines)

        expanded_passages.append(
            replace(
                passage,
                text=expanded_text,
                message_ids=tuple(r["id"] for r in surrounding_rows),
            )
        )

    return expanded_passages
