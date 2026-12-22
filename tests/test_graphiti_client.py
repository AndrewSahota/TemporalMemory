import os
from types import SimpleNamespace

import pytest
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.prompts.models import Message

from temporal_memory.config import Settings
from temporal_memory.embeddings import VoyageEmbeddingClient
from temporal_memory.graph.client import build_graphiti, close_graphiti, graph_counts
from temporal_memory.graph.embedder import CloudGraphitiEmbedder
from temporal_memory.graph.llm_client import ChatCompletionsLLMClient, parse_json_object
from temporal_memory.graph.ontology import ENTITY_TYPES, ONTOLOGY_INSTRUCTIONS


def test_parse_json_object_handles_code_fences():
    assert parse_json_object('```json\n{"name": "Alice"}\n```') == {"name": "Alice"}


def test_parse_json_object_handles_prose():
    assert parse_json_object('Here is the result: {"name": "Alice"} done') == {"name": "Alice"}


def test_parse_json_object_rejects_non_json():
    with pytest.raises(ValueError, match="JSON"):
        parse_json_object("not json")


async def test_graphiti_embedder_uses_query_mode_for_search():
    class Client:
        def __init__(self):
            self.modes = []

        async def embed(self, texts, *, input_type="document"):
            self.modes.append(input_type)
            return [[0.0]]

    client = Client()
    embedder = CloudGraphitiEmbedder(client)

    await embedder.create("document text")
    with embedder.query_mode():
        await embedder.create("query text")
    await embedder.create_batch(["more documents"])

    assert client.modes == ["document", "query", "document"]


def test_build_graphiti_uses_the_configured_embedding_provider():
    settings = Settings(
        _env_file=None,
        neo4j_password="secret",
        llm_api_key="k",
        llm_model="model",
        llm_base_url="http://127.0.0.1:1",
        embedding_api_key="pa-key",
        embedding_model="voyage-4-large",
    )

    graphiti = build_graphiti(settings)

    assert isinstance(graphiti.clients.embedder.client, VoyageEmbeddingClient)


async def test_graph_counts_only_counts_entities_and_facts():
    class FakeDriver:
        def __init__(self):
            self.queries = []

        async def execute_query(self, query, **kwargs):
            self.queries.append(query)
            count = 2 if ":Entity" in query and "RELATES_TO" not in query else 3
            return SimpleNamespace(records=[{"count": count}])

    graphiti = SimpleNamespace(driver=FakeDriver())
    assert await graph_counts(graphiti, "test_group") == (2, 3)
    assert ":Entity" in graphiti.driver.queries[0]
    assert "RELATES_TO" in graphiti.driver.queries[1]


async def test_chat_client_validates_response_model():
    class FakeCompletions:
        async def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content='{"aliases": ["Alice"], "role": "close friend"}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    class FakeClient:
        chat = SimpleNamespace(completions=FakeCompletions())

    client = ChatCompletionsLLMClient(
        LLMConfig(api_key="k", model="test", base_url="http://local"),
        client=FakeClient(),
    )
    result = await client._generate_response(
        [Message(role="user", content="extract")], response_model=ENTITY_TYPES["Person"]
    )
    assert result["aliases"] == ["Alice"]
    assert client.usage.input_tokens == 10


def test_ontology_never_shadows_graphiti_entity_fields():
    """Graphiti rejects custom entity attributes that collide with its own."""
    from graphiti_core.nodes import EntityNode

    protected = set(EntityNode.model_fields)
    for entity_type, model in ENTITY_TYPES.items():
        assert not (set(model.model_fields) & protected), entity_type


def test_ontology_attributes_tolerate_null_lists():
    person = ENTITY_TYPES["Person"].model_validate({"aliases": None, "role": None})
    assert person.aliases is None
    event = ENTITY_TYPES["Event"].model_validate({"participants": None})
    assert event.participants is None


def test_ontology_attributes_are_all_optional():
    """A model may omit any custom attribute without failing the chunk."""
    for entity_type, model in ENTITY_TYPES.items():
        model.model_validate({})
        assert all(
            not field.is_required() for field in model.model_fields.values()
        ), entity_type


async def test_chat_client_can_disable_provider_thinking():
    class FakeCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"name": "Alice"}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    completions = FakeCompletions()

    class FakeClient:
        chat = SimpleNamespace(completions=completions)

    client = ChatCompletionsLLMClient(
        LLMConfig(api_key="k", model="test", base_url="http://local"),
        client=FakeClient(),
        thinking="disabled",
    )
    await client._generate_response([Message(role="user", content="extract")])

    assert completions.calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


async def test_chat_client_omits_thinking_by_default():
    class FakeCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"name": "Alice"}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    completions = FakeCompletions()

    class FakeClient:
        chat = SimpleNamespace(completions=completions)

    client = ChatCompletionsLLMClient(
        LLMConfig(api_key="k", model="test", base_url="http://local"),
        client=FakeClient(),
    )
    await client._generate_response([Message(role="user", content="extract")])

    assert "extra_body" not in completions.calls[0]


async def test_answer_client_can_disable_provider_thinking():
    from temporal_memory.llm import CloudChatClient

    class FakeCompletions:
        def __init__(self):
            self.calls = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
            )

    completions = FakeCompletions()

    class FakeClient:
        chat = SimpleNamespace(completions=completions)

    settings = Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model="deepseek-flash",
        llm_base_url="http://local",
        llm_answer_thinking="disabled",
    )
    client = CloudChatClient(settings, client=FakeClient())
    await client.complete([{"role": "user", "content": "hi"}])

    assert completions.calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_ontology_has_custom_types_and_rules():
    assert set(ENTITY_TYPES) == {
        "Person", "Event", "EmotionalState", "RelationshipDynamic",
        "BehavioralPattern", "Commitment", "Conflict", "Topic",
    }
    assert "Never invent dates" in ONTOLOGY_INSTRUCTIONS


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_GRAPHITI_INTEGRATION") != "1"
    or not os.environ.get("TM_NEO4J_PASSWORD"),
    reason="set RUN_GRAPHITI_INTEGRATION=1 and TM_NEO4J_PASSWORD",
)
async def test_real_graphiti_connection():
    settings = Settings(
        _env_file=None,
        neo4j_password=os.environ["TM_NEO4J_PASSWORD"],
        llm_api_key="test",
        llm_model="test",
        llm_base_url="http://127.0.0.1:1",
        embedding_api_key="test",
        embedding_base_url="http://127.0.0.1:1",
    )
    graphiti = build_graphiti(settings)
    try:
        await graphiti.build_indices_and_constraints()
        assert await graph_counts(graphiti, "test_group") == (0, 0)
    finally:
        await close_graphiti(graphiti)
