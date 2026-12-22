from __future__ import annotations

import asyncio
import logging
import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

from temporal_memory.evidence import chunk_message_ids
from temporal_memory.models import Passage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChunkEvidence:
    chunk_id: str
    document_id: str
    start_message_id: str
    end_message_id: str
    start_at: str | None
    text: str
    file_name: str
    message_ids: tuple[str, ...] = ()


def load_episode_evidence(
    conn: sqlite3.Connection, episode_uuids: list[str]
) -> dict[str, ChunkEvidence]:
    if not episode_uuids:
        return {}
    placeholders = ",".join("?" for _ in episode_uuids)
    rows = conn.execute(
        "SELECT ge.episode_uuid, c.id AS chunk_id, c.document_id, "
        "c.start_message_id, c.end_message_id, c.start_at, c.text, d.file_name "
        "FROM graph_episodes ge "
        "JOIN chunks c ON c.id = ge.chunk_id "
        "JOIN documents d ON d.id = c.document_id "
        f"WHERE ge.episode_uuid IN ({placeholders})",
        episode_uuids,
    ).fetchall()
    return {
        row["episode_uuid"]: ChunkEvidence(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            start_message_id=row["start_message_id"],
            end_message_id=row["end_message_id"],
            start_at=row["start_at"],
            text=row["text"],
            file_name=row["file_name"],
            message_ids=chunk_message_ids(conn, row["chunk_id"]),
        )
        for row in rows
    }


def _timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def edge_to_passage(edge, evidence: ChunkEvidence | None) -> Passage:
    fact = getattr(edge, "fact", "") or ""
    if evidence is not None:
        message_ids = getattr(evidence, "message_ids", ()) or (
            evidence.start_message_id,
            evidence.end_message_id,
        )
        return Passage(
            id=f"graph:{edge.uuid}",
            source="graph",
            text=f"{fact}\n\nEvidence: {evidence.text}",
            score=0.0,
            message_ids=message_ids,
            document_id=evidence.document_id,
            timestamp=evidence.start_at,
            sender=None,
            quote=evidence.text[:1000],
            file_name=evidence.file_name,
            valid_at=_timestamp(getattr(edge, "valid_at", None)),
            invalid_at=_timestamp(getattr(edge, "invalid_at", None)),
        )
    return Passage(
        id=f"graph:{edge.uuid}",
        source="graph",
        text=fact,
        score=0.0,
        message_ids=(),
        document_id=None,
        timestamp=_timestamp(getattr(edge, "valid_at", None)),
        sender=None,
        quote=fact[:1000],
        valid_at=_timestamp(getattr(edge, "valid_at", None)),
        invalid_at=_timestamp(getattr(edge, "invalid_at", None)),
    )


async def bolt_reachable(uri: str, timeout: float = 0.5) -> bool:
    """Return whether the Neo4j Bolt port accepts a connection.

    The Neo4j driver spends roughly 30 seconds retrying before it reports an
    unreachable server. A cheap TCP probe keeps local FTS/vector retrieval fast
    when the graph is down.
    """
    parsed = urlparse(uri)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 7687
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout
        )
    except (TimeoutError, OSError):
        return False
    writer.close()
    try:
        await writer.wait_closed()
    except OSError:
        pass
    return True


def _query_mode(graphiti):
    """Ask the Graphiti embedder to treat the search text as a query."""
    embedder = getattr(getattr(graphiti, "clients", None), "embedder", None)
    enter = getattr(embedder, "query_mode", None)
    return enter() if callable(enter) else nullcontext()


async def search_graph(
    graphiti,
    conn,
    query: str,
    group_id: str,
    limit: int = 20,
    neo4j_uri: str | None = None,
) -> list[Passage]:
    if neo4j_uri is not None and not await bolt_reachable(neo4j_uri):
        logger.warning("neo4j is unreachable; skipping graph search")
        return []
    try:
        with _query_mode(graphiti):
            edges = await graphiti.search(
                query, group_ids=[group_id], num_results=limit
            )
        if not edges:
            return []
        episode_uuids = [
            uuid
            for edge in edges
            for uuid in (getattr(edge, "episodes", None) or [])
        ]
        evidence = load_episode_evidence(conn, episode_uuids)
        passages = []
        for edge in edges:
            matched = next(
                (
                    evidence[uuid]
                    for uuid in (getattr(edge, "episodes", None) or [])
                    if uuid in evidence
                ),
                None,
            )
            passages.append(edge_to_passage(edge, matched))
        return passages
    except Exception:  # noqa: BLE001 - degrade to local sources when Neo4j is down
        # Retrieval must degrade to FTS/vector results when Neo4j is unavailable.
        logger.warning("graph search failed; returning no graph passages")
        return []
