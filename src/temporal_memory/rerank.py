from __future__ import annotations

import logging
from dataclasses import replace
from typing import Protocol

import httpx
from pydantic import SecretStr

from temporal_memory.config import Settings
from temporal_memory.models import Passage

logger = logging.getLogger(__name__)

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
VOYAGE_RERANK_URL = "https://api.voyageai.com/v1/rerank"


class Reranker(Protocol):
    async def rerank(
        self, query: str, passages: list[Passage], top_n: int
    ) -> list[Passage]: ...


class NoOpReranker:
    async def rerank(
        self, query: str, passages: list[Passage], top_n: int
    ) -> list[Passage]:
        return passages[:top_n]


class JinaReranker:
    result_key = "results"
    top_key = "top_n"

    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr,
        model: str,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url
        self.api_key = (
            api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        )
        self.model = model
        self.client = client
        self.timeout = timeout

    async def rerank(
        self, query: str, passages: list[Passage], top_n: int
    ) -> list[Passage]:
        payload = {
            "model": self.model,
            "query": query,
            "documents": [passage.text for passage in passages],
            self.top_key: top_n,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            if self.client is not None:
                response = await self.client.post(
                    self.base_url, headers=headers, json=payload
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(
                        self.base_url, headers=headers, json=payload
                    )
            response.raise_for_status()
            results = response.json().get(self.result_key, [])
            ordered = sorted(
                results,
                key=lambda item: float(item["relevance_score"]),
                reverse=True,
            )
            return [
                replace(passages[int(item["index"])], score=float(item["relevance_score"]))
                for item in ordered[:top_n]
            ]
        except (httpx.HTTPError, KeyError, TypeError, ValueError, IndexError):
            logger.warning("rerank failed; returning local result order")
            return passages[:top_n]


class VoyageReranker(JinaReranker):
    """Voyage rerankers use ``top_k`` and return ``data`` instead of ``results``."""

    result_key = "data"
    top_key = "top_k"


def build_reranker(settings: Settings) -> Reranker:
    """Create the reranker selected by ``TM_RERANK_PROVIDER``."""
    if not settings.rerank_api_key.get_secret_value():
        return NoOpReranker()
    if settings.rerank_provider == "voyage":
        return VoyageReranker(
            settings.rerank_base_url or VOYAGE_RERANK_URL,
            settings.rerank_api_key,
            settings.rerank_model,
        )
    return JinaReranker(
        settings.rerank_base_url or JINA_RERANK_URL,
        settings.rerank_api_key,
        settings.rerank_model,
    )
