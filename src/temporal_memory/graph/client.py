from __future__ import annotations

from graphiti_core import Graphiti
from graphiti_core.cross_encoder import CrossEncoderClient
from graphiti_core.llm_client.config import LLMConfig

from temporal_memory.config import Settings
from temporal_memory.embeddings import build_embedding_client
from temporal_memory.graph.embedder import CloudGraphitiEmbedder
from temporal_memory.graph.llm_client import (
    ChatCompletionsLLMClient,
    VertexGeminiLLMClient,
)


class NoOpCrossEncoder(CrossEncoderClient):
    """Keep Graphiti on our own reranker instead of creating an OpenAI one."""

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        return [(passage, 0.0) for passage in passages]


def build_graphiti(settings: Settings) -> Graphiti:
    config = LLMConfig(
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    if settings.llm_provider == "vertex":
        llm = VertexGeminiLLMClient(
            config,
            project=settings.vertex_project,
            location=settings.vertex_location,
            thinking_level=settings.vertex_thinking_level,
            max_output_tokens=settings.vertex_max_output_tokens or None,
        )
    else:
        llm = ChatCompletionsLLMClient(
            config,
            json_mode=settings.llm_json_mode,
            token_param=settings.llm_token_param,
            thinking=settings.llm_thinking,
        )
    embedder = CloudGraphitiEmbedder(build_embedding_client(settings))
    return Graphiti(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password.get_secret_value(),
        llm_client=llm,
        embedder=embedder,
        cross_encoder=NoOpCrossEncoder(),
        store_raw_episode_content=True,
        max_coroutines=settings.extraction_concurrency,
    )


async def close_graphiti(graphiti: Graphiti) -> None:
    await graphiti.close()


async def graph_counts(graphiti: Graphiti, group_id: str) -> tuple[int, int]:
    node_result = await graphiti.driver.execute_query(
        "MATCH (n:Entity) WHERE n.group_id = $group_id "
        "RETURN count(n) AS count",
        group_id=group_id,
    )
    edge_result = await graphiti.driver.execute_query(
        "MATCH (:Entity)-[r:RELATES_TO]->(:Entity) "
        "WHERE r.group_id = $group_id RETURN count(r) AS count",
        group_id=group_id,
    )
    nodes = node_result.records[0]["count"] if node_result.records else 0
    edges = edge_result.records[0]["count"] if edge_result.records else 0
    return int(nodes), int(edges)
