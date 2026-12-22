from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.embeddings import build_embedding_client
from temporal_memory.graph.client import build_graphiti
from temporal_memory.llm import CloudChatClient
from temporal_memory.rerank import build_reranker
from temporal_memory.search.vectors import VectorIndex


@dataclass
class AppDeps:
    settings: Settings
    conn: Any | None
    graphiti: Any | None
    embedder: Any | None
    reranker: Any | None
    chat_client: Any | None
    vector_index: Any | None


def create_app(deps: AppDeps) -> FastAPI:
    from temporal_memory.api.routes import router

    app = FastAPI(title="Temporal Memory")
    app.state.deps = deps
    app.state.templates = Jinja2Templates(
        directory=Path(__file__).parent / "templates"
    )
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    app.include_router(router)
    return app


def build_default_deps(settings: Settings) -> AppDeps:
    conn = connect(settings)
    init_db(conn)
    graphiti = build_graphiti(settings)
    embedder = build_embedding_client(settings)
    reranker = build_reranker(settings)
    vector_index = VectorIndex(conn, model=settings.embedding_model)
    vector_index.refresh()
    return AppDeps(
        settings=settings,
        conn=conn,
        graphiti=graphiti,
        embedder=embedder,
        reranker=reranker,
        chat_client=CloudChatClient(settings),
        vector_index=vector_index,
    )
