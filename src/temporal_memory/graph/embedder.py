from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar

from graphiti_core.embedder import EmbedderClient

from temporal_memory.embeddings import EmbeddingClient


class CloudGraphitiEmbedder(EmbedderClient):
    """Adapt the cloud embedding client to Graphiti's embedder protocol.

    Graphiti uses the same embedder for writes and for search. Voyage needs
    ``input_type=query`` for the latter, so search wraps the call in
    :meth:`query_mode` instead of embedding queries as documents.
    """

    def __init__(self, client: EmbeddingClient) -> None:
        self.client = client
        self._query_mode: ContextVar[bool] = ContextVar(
            f"graphiti_query_mode_{id(self)}", default=False
        )

    @contextmanager
    def query_mode(self):
        token = self._query_mode.set(True)
        try:
            yield
        finally:
            self._query_mode.reset(token)

    def _input_type(self) -> str:
        return "query" if self._query_mode.get() else "document"

    async def create(
        self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
    ) -> list[float]:
        if isinstance(input_data, str):
            texts = [input_data]
        elif isinstance(input_data, list) and all(
            isinstance(item, str) for item in input_data
        ):
            texts = input_data
        else:
            raise ValueError("cloud embedder accepts text input only")
        vectors = await self.client.embed(texts, input_type=self._input_type())
        if not vectors:
            raise ValueError("embedding provider returned no vectors")
        return vectors[0]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return await self.client.embed(input_data_list, input_type="document")
