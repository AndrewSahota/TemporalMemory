import os

import pytest

from temporal_memory.graph.health import check_neo4j


class FailingDriver:
    async def verify_connectivity(self):
        raise OSError("not running")

    async def close(self):
        return None


class PassingDriver:
    async def verify_connectivity(self):
        return None

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_health_returns_false_on_error(monkeypatch):
    monkeypatch.setattr(
        "temporal_memory.graph.health.AsyncGraphDatabase.driver",
        lambda *args, **kwargs: FailingDriver(),
    )
    assert await check_neo4j("bolt://local", "neo4j", "pw") is False


@pytest.mark.asyncio
async def test_health_returns_true_on_success(monkeypatch):
    monkeypatch.setattr(
        "temporal_memory.graph.health.AsyncGraphDatabase.driver",
        lambda *args, **kwargs: PassingDriver(),
    )
    assert await check_neo4j("bolt://local", "neo4j", "pw") is True


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_NEO4J_INTEGRATION") != "1"
    or not os.environ.get("TM_NEO4J_PASSWORD"),
    reason="set RUN_NEO4J_INTEGRATION=1 and TM_NEO4J_PASSWORD",
)
async def test_real_neo4j_connection():
    assert await check_neo4j(
        "bolt://127.0.0.1:7687", "neo4j", os.environ["TM_NEO4J_PASSWORD"]
    )
