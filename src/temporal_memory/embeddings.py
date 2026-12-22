from __future__ import annotations

import asyncio
from typing import Any, Protocol

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import SecretStr

from temporal_memory.config import Settings

VOYAGE_EMBEDDINGS_URL = "https://api.voyageai.com/v1/embeddings"


class EmbeddingClient(Protocol):
    async def embed(
        self, texts: list[str], *, input_type: str = "document"
    ) -> list[list[float]]: ...


class CloudEmbeddingClient:
    """OpenAI-compatible embeddings with batching and retry."""

    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr,
        model: str,
        dim: int,
        client: Any | None = None,
        send_dimensions: bool = True,
        batch_size: int = 32,
    ) -> None:
        if isinstance(api_key, SecretStr):
            api_key = api_key.get_secret_value()
        self.model = model
        self.dim = dim
        self.send_dimensions = send_dimensions
        self.batch_size = batch_size
        self._configured = client is not None or (bool(api_key) and bool(base_url))
        if client is not None:
            self._client = client
        elif self._configured:
            self._client = AsyncOpenAI(
                api_key=api_key, base_url=base_url, timeout=60
            )
        else:
            self._client = None

    async def embed(
        self, texts: list[str], *, input_type: str = "document"
    ) -> list[list[float]]:
        if not self._configured:
            raise RuntimeError(
                "embedding provider is not configured "
                "(set TM_EMBEDDING_BASE_URL and TM_EMBEDDING_API_KEY)"
            )
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = await self._embed_batch(batch)
            for item in response.data:
                vector = [float(value) for value in item.embedding]
                if len(vector) != self.dim:
                    raise ValueError(
                        f"embedding dimension {len(vector)} does not match {self.dim}"
                    )
                vectors.append(vector)
        return vectors

    async def _embed_batch(self, batch: list[str]) -> Any:
        kwargs: dict[str, Any] = {"model": self.model, "input": batch}
        if self.send_dimensions:
            kwargs["dimensions"] = self.dim

        last_error: Exception | None = None
        for attempt in range(3):
            try:
                return await self._client.embeddings.create(**kwargs)
            except (
                httpx.HTTPError,
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
            ) as error:
                last_error = error
                if attempt == 2:
                    break
                await asyncio.sleep(2**attempt)
            except APIStatusError as error:
                if error.status_code < 500:
                    raise
                last_error = error
                if attempt == 2:
                    break
                await asyncio.sleep(2**attempt)
        assert last_error is not None
        raise last_error


class VoyageEmbeddingClient:
    """Voyage embeddings API, including query/document input modes."""

    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr,
        model: str,
        dim: int,
        client: Any | None = None,
        batch_size: int = 32,
        timeout: float = 120.0,
    ) -> None:
        if isinstance(api_key, SecretStr):
            api_key = api_key.get_secret_value()
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.client = client
        self.batch_size = batch_size
        self.timeout = timeout
        self._configured = client is not None or (bool(api_key) and bool(base_url))

    async def embed(
        self, texts: list[str], *, input_type: str = "document"
    ) -> list[list[float]]:
        if not self._configured:
            raise RuntimeError(
                "embedding provider is not configured "
                "(set TM_EMBEDDING_PROVIDER=voyage, TM_EMBEDDING_API_KEY, "
                "and TM_EMBEDDING_MODEL)"
            )
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            items = await self._embed_batch(batch, input_type)
            for item in sorted(items, key=lambda item: item["index"]):
                vector = [float(value) for value in item["embedding"]]
                if len(vector) != self.dim:
                    raise ValueError(
                        f"embedding dimension {len(vector)} does not match {self.dim}"
                    )
                vectors.append(vector)
        return vectors

    async def _embed_batch(self, batch: list[str], input_type: str) -> list[dict]:
        payload = {
            "model": self.model,
            "input": batch,
            "input_type": input_type,
            "output_dimension": self.dim,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_error: Exception | None = None
        for attempt in range(3):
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
                return list(response.json().get("data", []))
            except httpx.HTTPStatusError as error:
                if error.response.status_code < 500 and error.response.status_code != 429:
                    raise
                last_error = error
            except httpx.HTTPError as error:
                last_error = error
            if attempt == 2:
                break
            await asyncio.sleep(2**attempt)
        assert last_error is not None
        raise last_error


def build_embedding_client(settings: Settings) -> EmbeddingClient:
    """Create the embedding client selected by ``TM_EMBEDDING_PROVIDER``."""
    if settings.embedding_provider == "voyage":
        return VoyageEmbeddingClient(
            settings.embedding_base_url or VOYAGE_EMBEDDINGS_URL,
            settings.embedding_api_key,
            settings.embedding_model,
            settings.embedding_dim,
        )
    return CloudEmbeddingClient(
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        dim=settings.embedding_dim,
        send_dimensions=settings.embedding_send_dimensions,
    )
