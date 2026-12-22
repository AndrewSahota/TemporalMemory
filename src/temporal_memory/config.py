from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Graphiti phones home to PostHog by default. Only model calls may leave this
# machine, so telemetry stays off unless the operator explicitly opts in.
os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")


class Settings(BaseSettings):
    """Runtime configuration. Secrets are wrapped so they never appear in reprs."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="TM_", extra="ignore")

    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/inbox")
    db_path: Path = Path("data/temporal_memory.db")

    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")

    # Extraction can run through any OpenAI-compatible endpoint ("openai_compatible")
    # or through Vertex AI using Application Default Credentials ("vertex").
    llm_provider: Literal["openai_compatible", "vertex"] = "openai_compatible"
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    llm_answer_model: str | None = None
    llm_max_tokens: int = 8192
    llm_temperature: float = 0.0
    llm_json_mode: bool = True
    llm_token_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    vertex_project: str = ""
    vertex_location: str = "global"
    # Gemini 3.x thinking tokens are billed as output. Extraction is a
    # structured data-filling task, so keep reasoning minimal by default.
    vertex_thinking_level: Literal["minimal", "low", "medium", "high", "default"] = "minimal"
    # Vertex-only output ceiling. Graphiti requests 8,192 output tokens per
    # call, which can truncate a large extraction; Gemini 3.x accepts far more.
    # Output is billed per generated token, so a high ceiling costs nothing
    # unless the model actually uses it.
    vertex_max_output_tokens: int = 65_535
    # DeepSeek-style providers enable reasoning ("thinking") by default and bill
    # it as output tokens. "default" sends no parameter; "disabled" turns it off
    # for extraction and/or answers.
    llm_thinking: Literal["default", "enabled", "disabled"] = "default"
    llm_answer_thinking: Literal["default", "enabled", "disabled"] = "default"

    embedding_provider: Literal["openai", "voyage"] = "voyage"
    embedding_base_url: str = ""
    embedding_api_key: SecretStr = SecretStr("")
    embedding_model: str = "voyage-4-large"
    embedding_dim: int = 1024
    embedding_send_dimensions: bool = False

    rerank_provider: Literal["jina", "voyage"] = "voyage"
    rerank_base_url: str = ""
    rerank_api_key: SecretStr = SecretStr("")
    rerank_model: str = "rerank-3"

    # Split chunks by the token budget only: 0 disables session-gap boundaries.
    # Extraction cost is driven by chunk count, so packing chat densely cuts
    # cost substantially; the trade-off is coarser timestamp boundaries.
    chunk_tokens: int = 2000
    chunk_overlap_tokens: int = 100
    chunk_session_gap_minutes: int = 0
    extraction_batch_size: int = 20
    extraction_concurrency: int = 2

    graph_group_id: str = "personal_chats"
    prototype_group_id: str = "prototype"
    chat_timezone: str = "Asia/Kolkata"
    allow_cloud_llm: bool = True

    # Merges write a pre-mutation snapshot here so they can be undone exactly.
    merge_journal_dir: Path = Path("data/merge_journal")
    # Below this combined summary length the LLM is skipped and properties are
    # unioned, like LightRAG's cheap-merge path.
    merge_summary_llm_threshold_chars: int = 1200

    @model_validator(mode="after")
    def _require_cloud_permission(self) -> Settings:
        if not self.allow_cloud_llm:
            raise ValueError("cloud LLM must be explicitly allowed")
        if self.llm_provider == "vertex":
            if not self.vertex_project:
                raise ValueError("vertex_project is required when llm_provider=vertex")
            if not self.llm_model:
                self.llm_model = "gemini-3.5-flash-lite"
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
