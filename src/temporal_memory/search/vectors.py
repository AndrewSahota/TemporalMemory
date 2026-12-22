from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import numpy as np

from temporal_memory.evidence import chunk_message_ids
from temporal_memory.models import Passage


def vector_to_blob(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def blob_to_vector(blob: bytes, dim: int) -> np.ndarray:
    vector = np.frombuffer(blob, dtype="<f4")
    if vector.size != dim:
        raise ValueError(f"embedding dimension {vector.size} does not match {dim}")
    return vector.astype(np.float32)


def store_embeddings(
    conn: sqlite3.Connection,
    chunk_ids: list[str],
    vectors: list[list[float]],
    model: str,
    dim: int | None = None,
) -> None:
    """Store vectors.

    An explicit ``dim`` is authoritative. Without it, the batch is checked for a
    consistent dimension inferred from the first vector.
    """
    if len(chunk_ids) != len(vectors):
        raise ValueError("chunk ids and vectors must have the same length")
    if not vectors:
        return

    if dim is None:
        dim = len(vectors[0])
        if any(len(vector) != dim for vector in vectors):
            raise ValueError("embedding vectors have inconsistent dimensions")

    existing = conn.execute("SELECT dim FROM chunk_embeddings LIMIT 1").fetchone()
    if existing is not None and existing["dim"] != dim:
        raise ValueError(
            f"embedding dimension {dim} does not match stored {existing['dim']}"
        )

    created_at = datetime.now(UTC).isoformat()
    for chunk_id, vector in zip(chunk_ids, vectors, strict=True):
        if len(vector) != dim:
            raise ValueError(f"embedding dimension {len(vector)} does not match {dim}")
        conn.execute(
            "INSERT OR REPLACE INTO chunk_embeddings "
            "(chunk_id, model, dim, vector, created_at) VALUES (?, ?, ?, ?, ?)",
            (chunk_id, model, dim, vector_to_blob(vector), created_at),
        )
    conn.commit()


class VectorIndex:
    """Brute-force cosine index; small enough for a personal archive."""

    def __init__(self, conn: sqlite3.Connection, model: str | None = None) -> None:
        self.conn = conn
        self.model = model
        self.rows: list[sqlite3.Row] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def refresh(self) -> None:
        query = (
            "SELECT e.chunk_id, e.dim, e.vector, c.document_id, c.start_message_id, "
            "c.end_message_id, c.start_at, c.text, d.file_name "
            "FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id "
            "JOIN documents d ON d.id = c.document_id"
        )
        params: tuple[str, ...] = ()
        if self.model is not None:
            query += " WHERE e.model = ?"
            params = (self.model,)
        rows = self.conn.execute(query, params).fetchall()
        self.rows = list(rows)
        if not rows:
            self.matrix = np.zeros((0, 0), dtype=np.float32)
            return

        matrix = np.vstack([blob_to_vector(row["vector"], row["dim"]) for row in rows])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = matrix / norms

    def search(self, query_vector: list[float], limit: int = 30) -> list[Passage]:
        if not self.rows:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.matrix.shape[1]:
            raise ValueError("query vector dimension mismatch")
        norm = float(np.linalg.norm(query)) or 1.0
        scores = self.matrix @ (query / norm)
        order = np.argsort(-scores)[:limit]

        passages = []
        for index in order:
            row = self.rows[int(index)]
            message_ids = chunk_message_ids(self.conn, row["chunk_id"]) or tuple(
                dict.fromkeys([row["start_message_id"], row["end_message_id"]])
            )
            passages.append(
                Passage(
                    id=f"vec:{row['chunk_id']}",
                    source="vector",
                    text=row["text"],
                    score=float(scores[int(index)]),
                    message_ids=message_ids,
                    document_id=row["document_id"],
                    timestamp=row["start_at"],
                    sender=None,
                    quote=row["text"][:1000],
                    file_name=row["file_name"],
                )
            )
        return passages
