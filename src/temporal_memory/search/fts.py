from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime

from temporal_memory.models import Passage

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[\w']+", re.UNICODE)

# A search box allows 4,000 characters; building an FTS MATCH from every one of
# them costs a lot for no recall gain. Long questions are capped to their first
# meaningful terms.
MAX_QUERY_TOKENS = 32


def _tokens(query: str) -> list[str]:
    tokens = []
    for token in TOKEN_RE.findall(query):
        token = token.strip("'")
        if token:
            tokens.append(token.replace('"', '""'))
        if len(tokens) >= MAX_QUERY_TOKENS:
            break
    return tokens


def build_fts_query(query: str) -> str:
    return " OR ".join(f'"{token}"' for token in _tokens(query))


def build_fts_queries(query: str) -> list[str]:
    """Return FTS5 queries from most to least precise.

    Exact recall wants the phrase first; an all-terms query next; any-term last.
    Narrow queries rank far fewer rows, which matters on large archives.
    """
    tokens = _tokens(query)
    if not tokens:
        return []
    if len(tokens) == 1:
        return [f'"{tokens[0]}"']
    phrase = '"' + " ".join(tokens) + '"'
    all_terms = " AND ".join(f'"{token}"' for token in tokens)
    any_term = " OR ".join(f'"{token}"' for token in tokens)
    return [phrase, all_terms, any_term]


def optimize_fts(conn: sqlite3.Connection) -> None:
    """Merge FTS5 segments so queries read fewer pages from disk."""
    conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('optimize')")
    conn.commit()


def _format_line(sent_at: str | None, sender: str | None, text: str) -> str:
    if sent_at:
        try:
            stamp = datetime.fromisoformat(sent_at).strftime("%Y-%m-%d %H:%M")
        except ValueError:
            stamp = sent_at
    else:
        stamp = "unknown-time"
    return f"[{stamp}] {sender or 'system'}: {text}"


def search_fts(conn: sqlite3.Connection, query: str, limit: int = 30) -> list[Passage]:
    fts_queries = build_fts_queries(query)
    if not fts_queries:
        return []

    rows = []
    for fts_query in fts_queries:
        try:
            rows = conn.execute(
                "SELECT m.id, m.document_id, m.sent_at, m.sender, m.text, "
                "d.file_name, s.rank "
                "FROM (SELECT rowid, bm25(messages_fts) AS rank "
                "      FROM messages_fts WHERE messages_fts MATCH ? "
                "      ORDER BY rank LIMIT ?) s "
                "JOIN messages m ON m.rowid = s.rowid "
                "JOIN documents d ON d.id = m.document_id "
                "ORDER BY s.rank",
                (fts_query, limit),
            ).fetchall()
        except sqlite3.OperationalError as error:
            if "syntax error" in str(error).lower() or "malformed match" in str(error).lower():
                # The query builder quotes terms, so a syntax error means the
                # index rejected this variant; try the looser fallback instead.
                logger.warning("ignoring malformed FTS query: %s", error)
                continue
            # A locked, missing, or corrupt index is a real failure. Returning
            # [] would look like "no messages matched"; surface it instead so
            # the API can report an unavailable search index.
            logger.warning("FTS query failed: %s", error)
            raise
        if rows:
            break

    return [
        Passage(
            id=f"fts:{row['id']}",
            source="fts",
            text=_format_line(row["sent_at"], row["sender"], row["text"]),
            score=-float(row["rank"]),
            message_ids=(row["id"],),
            document_id=row["document_id"],
            timestamp=row["sent_at"],
            sender=row["sender"],
            quote=row["text"],
            file_name=row["file_name"],
        )
        for row in rows
    ]
