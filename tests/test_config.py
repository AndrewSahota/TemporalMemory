import os

import pytest
from pydantic import ValidationError

from temporal_memory.config import Settings


def test_graphiti_telemetry_is_disabled_by_default():
    assert os.environ.get("GRAPHITI_TELEMETRY_ENABLED") == "false"


def test_settings_defaults(monkeypatch):
    monkeypatch.setenv("TM_ALLOW_CLOUD_LLM", "true")
    settings = Settings(_env_file=None)
    assert settings.chunk_tokens == 2000
    assert settings.chunk_overlap_tokens == 100
    assert settings.chunk_session_gap_minutes == 0
    assert settings.embedding_dim == 1024
    assert settings.db_path.name == "temporal_memory.db"


def test_cloud_disabled_raises():
    with pytest.raises(ValidationError, match="cloud LLM"):
        Settings(_env_file=None, allow_cloud_llm=False)


def test_secret_is_not_in_repr():
    settings = Settings(_env_file=None, llm_api_key="super-secret")
    assert "super-secret" not in repr(settings)


def test_vertex_requires_project(monkeypatch):
    for name in ("TM_VERTEX_PROJECT", "TM_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValidationError, match="vertex_project"):
        Settings(_env_file=None, llm_provider="vertex")


def test_vertex_defaults_to_flash_lite_and_global(monkeypatch):
    for name in ("TM_LLM_MODEL", "TM_VERTEX_LOCATION", "TM_VERTEX_THINKING_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None, llm_provider="vertex", vertex_project="demo")
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.vertex_location == "global"
    assert settings.vertex_thinking_level == "minimal"
    assert settings.llm_provider == "vertex"
