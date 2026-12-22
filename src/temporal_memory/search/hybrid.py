from __future__ import annotations

import logging
from dataclasses import replace

from temporal_memory.graph.query import search_graph
from temporal_memory.models import Passage
from temporal_memory.rerank import Reranker
from temporal_memory.search.fts import search_fts
from temporal_memory.search.vectors import VectorIndex, store_embeddings

logger = logging.getLogger(__name__)


def _quote_key(passage: Passage) -> str:
    key = " ".join(passage.quote.casefold().split())
    return key or f"id:{passage.id}"


def rrf_fuse(lists: list[list[Passage]], k: int = 60) -> list[Passage]:
    merged: dict[str, Passage] = {}
    scores: dict[str, float] = {}

    for passages in lists:
        for rank, passage in enumerate(passages, start=1):
            key = _quote_key(passage)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            current = merged.get(key)
            if current is None:
                merged[key] = passage
                continue
            message_ids = tuple(
                dict.fromkeys((*current.message_ids, *passage.message_ids))
            )
            longer_text = passage.text if len(passage.text) > len(current.text) else current.text
            longer_quote = (
                passage.quote if len(passage.quote) > len(current.quote) else current.quote
            )
            merged[key] = replace(
                current,
                text=longer_text,
                quote=longer_quote,
                message_ids=message_ids,
            )

    fused = [
        replace(passage, source="hybrid", score=scores[key])
        for key, passage in merged.items()
    ]
    fused.sort(key=lambda passage: passage.score, reverse=True)
    return fused


async def hybrid_search(
    query: str,
    *,
    conn,
    graphiti,
    embedder,
    reranker: Reranker,
    vector_index: VectorIndex,
    limit: int = 10,
    group_id: str = "personal_chats",
    neo4j_uri: str | None = None,
) -> list[Passage]:
    lists: list[list[Passage]] = []

    try:
        lists.append(search_fts(conn, query, limit=30))
    except Exception:  # noqa: BLE001 - one failed source must not abort retrieval
        logger.warning("fts search failed; continuing without it")

    try:
        vectors = await embedder.embed([query], input_type="query")
        if vectors:
            lists.append(vector_index.search(vectors[0], limit=30))
    except Exception:  # noqa: BLE001 - one failed source must not abort retrieval
        logger.warning("vector search failed; continuing without it")

    try:
        lists.append(
            await search_graph(
                graphiti,
                conn,
                query,
                group_id,
                limit=20,
                neo4j_uri=neo4j_uri,
            )
        )
    except Exception:  # noqa: BLE001 - one failed source must not abort retrieval
        logger.warning("graph search failed; continuing without it")

    fused = rrf_fuse(lists)
    candidates = fused[:30]
    try:
        reranked = await reranker.rerank(query, candidates, limit)
        return list(reranked)[:limit]
    except Exception:  # noqa: BLE001 - fall back to the fused order
        logger.warning("reranking failed; returning fused order")
        return candidates[:limit]


async def embed_chunks(conn, settings, embedder, vector_index: VectorIndex) -> int:
    rows = conn.execute(
        "SELECT c.id, c.text FROM chunks c "
        "LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id "
        "WHERE e.chunk_id IS NULL ORDER BY c.id"
    ).fetchall()

    embedded = 0
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        vectors = await embedder.embed(
            [row["text"] for row in batch], input_type="document"
        )
        store_embeddings(
            conn,
            [row["id"] for row in batch],
            vectors,
            settings.embedding_model,
            settings.embedding_dim,
        )
        embedded += len(batch)

    if embedded:
        vector_index.refresh()
    return embedded
