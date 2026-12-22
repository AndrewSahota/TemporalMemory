from __future__ import annotations

import logging
import sqlite3
from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import APIRouter, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from temporal_memory.answer import CitationError, answer_question
from temporal_memory.api.app import AppDeps
from temporal_memory.graph.explorer import graph_explorer
from temporal_memory.graph.health import check_neo4j
from temporal_memory.graph.merge import find_merge_conflicts, merge_entities
from temporal_memory.graph.profile import (
    entity_profile,
    entity_timeline,
    parse_bound,
)
from temporal_memory.graph.query import bolt_reachable
from temporal_memory.llm import LLMNotConfigured
from temporal_memory.search.context import (
    expand_passages_with_context,
    get_message_context,
)
from temporal_memory.search.fts import search_fts
from temporal_memory.search.hybrid import hybrid_search
from temporal_memory.stats import graph_coverage, store_stats

router = APIRouter()
logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=10, ge=1, le=20)


class MergeEntitiesRequest(BaseModel):
    canonical: str = Field(min_length=1, max_length=500)
    alias: str = Field(min_length=1, max_length=500)


def _deps(request: Request) -> AppDeps:
    return request.app.state.deps


def _sqlite_ok(deps: AppDeps) -> bool:
    if deps.conn is None:
        return False
    try:
        deps.conn.execute("SELECT 1").fetchone()
        return True
    except sqlite3.Error:
        return False


async def _neo4j_ok(deps: AppDeps) -> bool:
    if deps.graphiti is None:
        return False
    try:
        return await check_neo4j(
            deps.settings.neo4j_uri,
            deps.settings.neo4j_user,
            deps.settings.neo4j_password.get_secret_value(),
        )
    except Exception:  # noqa: BLE001 - health must never fail because Neo4j is down
        return False


async def _search(deps: AppDeps, query: str, limit: int, mode: str = "hybrid"):
    if mode == "exact":
        return search_fts(deps.conn, query, limit=limit) if deps.conn else []
    return await hybrid_search(
        query,
        conn=deps.conn,
        graphiti=deps.graphiti,
        embedder=deps.embedder,
        reranker=deps.reranker,
        vector_index=deps.vector_index,
        limit=limit,
        group_id=deps.settings.graph_group_id,
        neo4j_uri=deps.settings.neo4j_uri,
    )


@router.get("/health")
async def health(request: Request) -> dict[str, object]:
    deps = _deps(request)
    sqlite_ok = _sqlite_ok(deps)
    neo4j_ok = await _neo4j_ok(deps)
    return {
        "status": "ok" if sqlite_ok and neo4j_ok else "degraded",
        "sqlite": sqlite_ok,
        "neo4j": neo4j_ok,
    }


@router.get("/health/ready")
async def health_ready(request: Request) -> dict[str, str]:
    if not _sqlite_ok(_deps(request)):
        raise HTTPException(status_code=503, detail="sqlite unavailable")
    return {"status": "ready"}


@router.get("/api/search")
async def api_search(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=4000)],
    limit: Annotated[int, Query(ge=1, le=20)] = 10,
    mode: Annotated[Literal["hybrid", "exact"], Query()] = "hybrid",
) -> dict[str, list[dict[str, object]]]:
    if not q.strip():
        raise HTTPException(status_code=422, detail="query must not be blank")
    deps = _deps(request)
    try:
        passages = await _search(deps, q, limit, mode=mode)
    except sqlite3.Error:
        logger.warning("exact search failed; sqlite unavailable")
        raise HTTPException(status_code=503, detail="search unavailable") from None
    return {"passages": [asdict(passage) for passage in passages]}


@router.get("/api/messages/{message_id}")
async def api_message(request: Request, message_id: str) -> dict[str, object]:
    deps = _deps(request)
    if deps.conn is None:
        raise HTTPException(status_code=503, detail="sqlite unavailable")
    row = deps.conn.execute(
        "SELECT m.id, m.document_id, m.conversation_id, m.sender, m.sent_at, "
        "m.text, m.source_order, m.is_system, d.file_name "
        "FROM messages m JOIN documents d ON d.id = m.document_id "
        "WHERE m.id = ?",
        (message_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="message not found")
    return dict(row)


@router.get("/api/messages/{message_id}/context")
async def api_message_context(
    request: Request,
    message_id: str,
    window: Annotated[int, Query(ge=1, le=25)] = 5,
) -> dict[str, object]:
    deps = _deps(request)
    if deps.conn is None:
        raise HTTPException(status_code=503, detail="sqlite unavailable")
    try:
        context = get_message_context(deps.conn, message_id, window=window)
    except sqlite3.Error:
        raise HTTPException(status_code=503, detail="sqlite unavailable") from None
    if context is None:
        raise HTTPException(status_code=404, detail="message not found")
    return context


@router.post("/api/entities/merge")
async def api_merge_entities(
    request: Request,
    body: MergeEntitiesRequest,
) -> dict[str, object]:
    if not body.canonical.strip() or not body.alias.strip():
        raise HTTPException(status_code=422, detail="canonical and alias must not be blank")
    deps = _deps(request)
    graph = await _require_graph(deps)
    try:
        return await merge_entities(
            graph,
            deps.settings.graph_group_id,
            canonical_name=body.canonical.strip(),
            alias_name=body.alias.strip(),
            llm=deps.chat_client,
            embedder=deps.embedder,
            journal_dir=deps.settings.merge_journal_dir,
            summary_char_threshold=deps.settings.merge_summary_llm_threshold_chars,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from None
    except Exception as err:
        logger.exception("Failed to merge entities")
        raise HTTPException(status_code=500, detail=str(err)) from None


@router.get("/api/entities/conflicts")
async def api_entity_conflicts(
    request: Request,
    threshold: Annotated[float, Query(ge=0.0, le=1.0)] = 0.85,
) -> list[dict[str, object]]:
    deps = _deps(request)
    graph = await _require_graph(deps)
    try:
        return await find_merge_conflicts(
            graph,
            deps.settings.graph_group_id,
            similarity_threshold=threshold,
        )
    except Exception as err:
        logger.exception("Failed to find identity conflicts")
        raise HTTPException(status_code=500, detail=str(err)) from None


async def _require_graph(deps: AppDeps):
    if deps.graphiti is None or not await bolt_reachable(deps.settings.neo4j_uri):
        raise HTTPException(status_code=503, detail="graph unavailable")
    return deps.graphiti


def _validate_dates(since: str | None, until: str | None) -> None:
    try:
        parse_bound(since)
        parse_bound(until, end_of_day=True)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None


def _graph_unavailable(detail: str = "graph unavailable") -> JSONResponse:
    """Keep the graph page's response shape on every failure path."""
    return JSONResponse(
        status_code=503,
        content={
            "detail": detail,
            "nodes": [],
            "edges": [],
            "truncated": False,
            "found": False,
        },
    )


@router.get("/api/profile")
async def api_profile(
    request: Request,
    name: Annotated[str, Query(min_length=1, max_length=200)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, object]:
    if not name.strip():
        raise HTTPException(status_code=422, detail="name must not be blank")
    deps = _deps(request)
    if deps.conn is None:
        raise HTTPException(status_code=503, detail="sqlite unavailable")
    try:
        return await entity_profile(
            await _require_graph(deps),
            deps.conn,
            deps.settings.graph_group_id,
            name,
            limit=limit,
        )
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - a graph failure must not be a 500
        logger.warning("entity profile failed; graph unavailable")
        raise HTTPException(status_code=503, detail="graph unavailable") from None


@router.get("/api/timeline")
async def api_timeline(
    request: Request,
    name: Annotated[str | None, Query(max_length=200)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    since: Annotated[str | None, Query(max_length=40)] = None,
    until: Annotated[str | None, Query(max_length=40)] = None,
) -> dict[str, object]:
    deps = _deps(request)
    if deps.conn is None:
        raise HTTPException(status_code=503, detail="sqlite unavailable")
    _validate_dates(since, until)
    try:
        facts = await entity_timeline(
            await _require_graph(deps),
            deps.conn,
            deps.settings.graph_group_id,
            name=name,
            limit=limit + 1,
            since=since,
            until=until,
        )
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - a graph failure must not be a 500
        logger.warning("timeline failed; graph unavailable")
        raise HTTPException(status_code=503, detail="graph unavailable") from None
    return {"facts": facts[:limit], "truncated": len(facts) > limit}


@router.get("/api/stats")
async def api_stats(request: Request) -> dict[str, object]:
    deps = _deps(request)
    if deps.conn is None:
        raise HTTPException(status_code=503, detail="sqlite unavailable")
    return store_stats(deps.conn, deps.settings.graph_group_id)


@router.post("/api/ask")
async def api_ask(request: Request, body: AskRequest) -> dict[str, object]:
    if not body.question.strip():
        raise HTTPException(status_code=422, detail="question must not be blank")
    deps = _deps(request)
    passages = await _search(deps, body.question, body.limit)
    if deps.conn is not None:
        passages = expand_passages_with_context(deps.conn, passages, window=2)
    try:
        result = await answer_question(
            body.question, passages, deps.chat_client, max_passages=body.limit
        )
    except CitationError:
        raise HTTPException(
            status_code=502, detail="answer failed citation validation"
        ) from None
    except LLMNotConfigured as error:
        raise HTTPException(status_code=503, detail=str(error)) from None
    return {
        "answer": result.answer,
        "citations": [asdict(citation) for citation in result.citations],
        "passages": [asdict(passage) for passage in result.passages],
    }


def _render(request: Request, **context):
    return request.app.state.templates.TemplateResponse(
        request=request, name="index.html", context=context
    )


@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return _render(request, answer=None, citations=(), passages=(), question="")


def _render_search(request: Request, **context):
    return request.app.state.templates.TemplateResponse(
        request=request, name="search.html", context=context
    )


@router.get("/ui/search", response_class=HTMLResponse)
async def ui_search(
    request: Request,
    q: Annotated[str, Query(max_length=4000)] = "",
):
    if not q.strip():
        return _render_search(request, query="", passages=())
    try:
        passages = await _search(_deps(request), q, 20, mode="exact")
    except sqlite3.Error:
        logger.warning("exact search failed; sqlite unavailable")
        return _render_search(
            request,
            query=q,
            passages=(),
            error="Search is unavailable. Check the database and try again.",
        )
    return _render_search(request, query=q, passages=passages)


def _render_page(request: Request, template: str, **context):
    """Render a graph-backed page with corpus coverage for its banner."""
    deps = _deps(request)
    if "coverage" not in context and deps.conn is not None:
        try:
            context["coverage"] = graph_coverage(
                deps.conn, deps.settings.graph_group_id
            )
        except sqlite3.Error:
            logger.warning("graph coverage unavailable; sqlite error")
            context["coverage"] = None
    return request.app.state.templates.TemplateResponse(
        request=request, name=template, context=context
    )


@router.get("/ui/profile", response_class=HTMLResponse)
async def ui_profile(
    request: Request,
    name: Annotated[str, Query(max_length=200)] = "",
    since: Annotated[str | None, Query(max_length=40)] = None,
    until: Annotated[str | None, Query(max_length=40)] = None,
):
    deps = _deps(request)
    if not name.strip():
        return _render_page(request, "profile.html", name="", profile=None, facts=())
    if deps.conn is None:
        return _render_page(
            request,
            "profile.html",
            name=name,
            profile=None,
            facts=(),
            error="SQLite is unavailable.",
        )
    try:
        graph = await _require_graph(deps)
    except HTTPException:
        return _render_page(
            request,
            "profile.html",
            name=name,
            profile=None,
            facts=(),
            error="The temporal graph is unavailable. Start Neo4j and try again.",
        )
    try:
        profile = await entity_profile(
            graph, deps.conn, deps.settings.graph_group_id, name
        )
        facts = (
            await entity_timeline(
                graph,
                deps.conn,
                deps.settings.graph_group_id,
                name=name,
                since=since,
                until=until,
            )
            if profile["found"]
            else []
        )
    except ValueError as error:
        return _render_page(
            request,
            "profile.html",
            name=name,
            profile=None,
            facts=(),
            error=str(error),
        )
    except Exception:  # noqa: BLE001 - render an error page, not a 500
        logger.warning("profile page failed; graph unavailable")
        return _render_page(
            request,
            "profile.html",
            name=name,
            profile=None,
            facts=(),
            error="The temporal graph is unavailable. Start Neo4j and try again.",
        )
    return _render_page(
        request, "profile.html", name=name, profile=profile, facts=facts
    )


@router.get("/ui/timeline", response_class=HTMLResponse)
async def ui_timeline(
    request: Request,
    name: Annotated[str | None, Query(max_length=200)] = None,
    since: Annotated[str | None, Query(max_length=40)] = None,
    until: Annotated[str | None, Query(max_length=40)] = None,
):
    deps = _deps(request)
    if deps.conn is None:
        return _render_page(
            request,
            "timeline.html",
            name=name or "",
            facts=(),
            error="SQLite is unavailable.",
        )
    try:
        graph = await _require_graph(deps)
    except HTTPException:
        return _render_page(
            request,
            "timeline.html",
            name=name or "",
            facts=(),
            error="The temporal graph is unavailable. Start Neo4j and try again.",
        )
    try:
        facts = await entity_timeline(
            graph,
            deps.conn,
            deps.settings.graph_group_id,
            name=name,
            limit=101,
            since=since,
            until=until,
        )
    except ValueError as error:
        return _render_page(
            request,
            "timeline.html",
            name=name or "",
            facts=(),
            error=str(error),
        )
    except Exception:  # noqa: BLE001 - render an error page, not a 500
        logger.warning("timeline page failed; graph unavailable")
        return _render_page(
            request,
            "timeline.html",
            name=name or "",
            facts=(),
            error="The temporal graph is unavailable. Start Neo4j and try again.",
        )
    return _render_page(
        request,
        "timeline.html",
        name=name or "",
        facts=facts[:100],
        since=since or "",
        until=until or "",
        truncated=len(facts) > 100,
    )


@router.post("/ui/ask", response_class=HTMLResponse)
async def ui_ask(
    request: Request,
    question: Annotated[str, Form(min_length=1, max_length=4000)],
):
    if not question.strip():
        return _render(
            request,
            answer=None,
            citations=(),
            passages=(),
            question="",
            error="Enter a question.",
        )
    deps = _deps(request)
    passages = await _search(deps, question, 10)
    if deps.conn is not None:
        passages = expand_passages_with_context(deps.conn, passages, window=2)
    try:
        result = await answer_question(
            question, passages, deps.chat_client, max_passages=10
        )
    except CitationError:
        return _render(
            request,
            answer=None,
            citations=(),
            passages=passages,
            question=question,
            error="The answer failed citation validation. Please try again.",
        )
    except LLMNotConfigured:
        return _render(
            request,
            answer=None,
            citations=(),
            passages=passages,
            question=question,
            error="Answer generation is not configured. Add the LLM key and model to .env.",
        )
    return _render(
        request,
        answer=result.answer,
        citations=result.citations,
        passages=result.passages,
        question=question,
    )


@router.get("/api/graph")
async def api_graph(
    request: Request,
    name: Annotated[str | None, Query(max_length=200)] = None,
    depth: Annotated[int, Query(ge=1, le=3)] = 2,
    limit: Annotated[int, Query(ge=1, le=500)] = 300,
    since: Annotated[str | None, Query(max_length=40)] = None,
    until: Annotated[str | None, Query(max_length=40)] = None,
) -> dict[str, object]:
    deps = _deps(request)
    _validate_dates(since, until)
    if deps.conn is None:
        return _graph_unavailable("sqlite unavailable")
    if deps.graphiti is None or not await bolt_reachable(deps.settings.neo4j_uri):
        return _graph_unavailable()
    try:
        result = await graph_explorer(
            deps.graphiti,
            deps.conn,
            deps.settings.graph_group_id,
            name=name or None,
            depth=depth,
            limit=limit,
            since=since,
            until=until,
        )
    except Exception:  # noqa: BLE001 - a graph failure must not be a 500
        logger.warning("graph explorer failed; graph unavailable")
        return _graph_unavailable()
    return result


@router.get("/ui/graph", response_class=HTMLResponse)
async def ui_graph(
    request: Request,
    name: Annotated[str | None, Query(max_length=200)] = None,
    depth: Annotated[int, Query(ge=1, le=3)] = 2,
    limit: Annotated[int, Query(ge=1, le=500)] = 300,
    since: Annotated[str | None, Query(max_length=40)] = None,
    until: Annotated[str | None, Query(max_length=40)] = None,
):
    return _render_page(
        request,
        "graph.html",
        name=name or "",
        depth=depth,
        limit=limit,
        since=since or "",
        until=until or "",
    )
