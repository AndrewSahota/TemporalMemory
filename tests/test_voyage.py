import httpx
import pytest

from temporal_memory.config import Settings
from temporal_memory.embeddings import (
    VOYAGE_EMBEDDINGS_URL,
    VoyageEmbeddingClient,
    build_embedding_client,
)
from temporal_memory.models import Passage
from temporal_memory.rerank import (
    VOYAGE_RERANK_URL,
    NoOpReranker,
    VoyageReranker,
    build_reranker,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.url = None
        self.kwargs = None

    async def post(self, url, **kwargs):
        self.url = url
        self.kwargs = kwargs
        return FakeResponse(self.payload)


def voyage_client(payload):
    client = FakeClient(payload)
    embedder = VoyageEmbeddingClient(
        VOYAGE_EMBEDDINGS_URL, "pa-key", "voyage-4-large", 1024, client=client
    )
    return embedder, client


async def test_voyage_embeddings_send_query_mode_and_output_dimension():
    embedder, client = voyage_client(
        {
            "data": [
                {"index": 1, "embedding": [0.2, 0.3] * 512},
                {"index": 0, "embedding": [0.1, 0.1] * 512},
            ]
        }
    )

    vectors = await embedder.embed(["first", "second"], input_type="query")

    assert vectors == [[0.1, 0.1] * 512, [0.2, 0.3] * 512]
    assert client.url == VOYAGE_EMBEDDINGS_URL
    assert client.kwargs["json"] == {
        "model": "voyage-4-large",
        "input": ["first", "second"],
        "input_type": "query",
        "output_dimension": 1024,
    }
    assert client.kwargs["headers"]["Authorization"] == "Bearer pa-key"


async def test_voyage_embeddings_default_to_document_mode():
    embedder, client = voyage_client({"data": [{"index": 0, "embedding": [1.0] * 1024}]})

    await embedder.embed(["chunk"])

    assert client.kwargs["json"]["input_type"] == "document"


async def test_voyage_embeddings_reject_wrong_dimension():
    embedder, _ = voyage_client({"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

    with pytest.raises(ValueError, match="dimension"):
        await embedder.embed(["chunk"])


async def test_unconfigured_voyage_embedding_client_fails_fast():
    embedder = VoyageEmbeddingClient(
        VOYAGE_EMBEDDINGS_URL, "", "voyage-4-large", 1024
    )

    with pytest.raises(RuntimeError, match="TM_EMBEDDING_PROVIDER=voyage"):
        await embedder.embed(["chunk"])


def test_build_embedding_client_selects_voyage_by_default_url():
    settings = Settings(
        _env_file=None,
        embedding_provider="voyage",
        embedding_api_key="pa-key",
        embedding_model="voyage-4-large",
    )

    embedder = build_embedding_client(settings)

    assert isinstance(embedder, VoyageEmbeddingClient)
    assert embedder.base_url == VOYAGE_EMBEDDINGS_URL


def passage(identifier, text):
    return Passage(
        identifier, "fts", text, 0.0, ("m1",), "d1",
        "2023-10-04T09:16:00+00:00", "A", text,
    )


async def test_voyage_reranker_sends_top_k_and_reads_data():
    client = FakeClient(
        {
            "data": [
                {"index": 1, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.4},
            ]
        }
    )
    reranker = VoyageReranker(
        VOYAGE_RERANK_URL, "pa-key", "rerank-3", client=client
    )

    hits = await reranker.rerank(
        "query", [passage("a", "first"), passage("b", "second")], top_n=2
    )

    assert [hit.quote for hit in hits] == ["second", "first"]
    assert [hit.score for hit in hits] == [0.9, 0.4]
    assert client.kwargs["json"]["top_k"] == 2
    assert "top_n" not in client.kwargs["json"]
    assert client.kwargs["headers"]["Authorization"] == "Bearer pa-key"


async def test_voyage_reranker_falls_back_on_failure():
    class BrokenClient:
        async def post(self, url, **kwargs):
            raise httpx.ConnectError("network down")

    passages = [passage("a", "first"), passage("b", "second")]
    hits = await VoyageReranker(
        VOYAGE_RERANK_URL, "pa-key", "rerank-3", client=BrokenClient()
    ).rerank("query", passages, top_n=2)

    assert hits == passages


def test_build_reranker_selects_voyage():
    settings = Settings(
        _env_file=None,
        rerank_provider="voyage",
        rerank_api_key="pa-key",
        rerank_model="rerank-3",
    )

    reranker = build_reranker(settings)

    assert isinstance(reranker, VoyageReranker)
    assert reranker.base_url == VOYAGE_RERANK_URL


def test_build_reranker_is_noop_without_key():
    settings = Settings(_env_file=None, rerank_provider="voyage", rerank_api_key="")

    assert isinstance(build_reranker(settings), NoOpReranker)
