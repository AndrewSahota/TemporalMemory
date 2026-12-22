from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from temporal_memory.answer import answer_question
from temporal_memory.config import Settings, get_settings
from temporal_memory.db import connect, init_db
from temporal_memory.embeddings import build_embedding_client
from temporal_memory.graph.client import build_graphiti, close_graphiti, graph_counts
from temporal_memory.graph.extract import (
    ORDER_CHOICES,
    chunk_status_counts,
    clear_group,
    extract_all,
    extract_chunks,
    gate_failures,
    select_chunks,
)
from temporal_memory.graph.merge import find_merge_conflicts, merge_entities
from temporal_memory.graph.merge_journal import undo_merge
from temporal_memory.graph.profile import entity_profile, entity_timeline, parse_bound
from temporal_memory.ingest import import_raw_documents, prepare_documents
from temporal_memory.llm import CloudChatClient
from temporal_memory.models import ChunkDraft
from temporal_memory.rerank import build_reranker
from temporal_memory.search.fts import optimize_fts
from temporal_memory.search.hybrid import embed_chunks, hybrid_search
from temporal_memory.search.vectors import VectorIndex
from temporal_memory.stats import failed_chunks, store_stats

app = typer.Typer(help="Local temporal memory over personal chat exports.", no_args_is_help=True)


@app.command("init-db")
def init_db_command() -> None:
    """Create or migrate the SQLite evidence store."""
    settings = get_settings()
    conn = connect(settings)
    init_db(conn)
    conn.close()
    typer.echo(f"initialized {settings.db_path}")


@app.command("optimize-index")
def optimize_index_command() -> None:
    """Merge the FTS index so exact search stays fast on a large archive."""
    settings = get_settings()
    conn = connect(settings)
    init_db(conn)
    optimize_fts(conn)
    conn.close()
    typer.echo("optimized the messages FTS index")


@app.command("import-docs")
def import_docs_command(
    source: Annotated[
        Path | None, typer.Option("--source", help="Directory containing raw exports.")
    ] = None,
) -> None:
    """Register raw .txt/.md exports. Re-running is idempotent."""
    settings = get_settings()
    source_dir = Path(source) if source else Path(settings.raw_dir)
    source_dir.mkdir(parents=True, exist_ok=True)
    conn = connect(settings)
    init_db(conn)
    report = import_raw_documents(conn, source_dir)
    conn.close()
    typer.echo(
        f"documents: {report.documents}, skipped: {report.skipped}, "
        f"replaced: {report.replaced}"
    )
    if report.replaced:
        typer.echo(
            "warning: replaced exports invalidate their graph evidence; "
            "run 'extract-all --reset' after prepare-documents.",
            err=True,
        )


@app.command("prepare-documents")
def prepare_documents_command(
    rechunk: Annotated[
        bool,
        typer.Option(
            "--rechunk",
            help=(
                "Re-chunk unchanged exports with the current chunk settings; "
                "invalidates their graph checkpoints."
            ),
        ),
    ] = False,
) -> None:
    """Parse registered exports into messages and chunks. Re-running is idempotent."""
    settings = get_settings()
    conn = connect(settings)
    init_db(conn)
    report = prepare_documents(conn, settings, rechunk=rechunk)
    conn.close()
    typer.echo(
        f"documents: {report.documents}, skipped: {report.skipped}, "
        f"messages: {report.messages}, chunks: {report.chunks}, "
        f"changed: {report.changed}"
    )
    if report.changed:
        typer.echo(
            "warning: changed documents invalidate their graph evidence; "
            "run 'extract-all --reset' to rebuild the graph.",
            err=True,
        )


def _load_prototype_chunks(
    conn, limit: int
) -> tuple[list[ChunkDraft], dict[str, str]]:
    """Select a coherent prototype sample without naming a specific export.

    Start with the export that has the fewest chunks (most likely a single
    conversation), take its chunks in order, then continue with the next
    smallest exports until *limit* chunks are collected. This keeps the
    prototype gate usable whatever the real archive looks like.
    """
    if limit <= 0:
        return [], {}

    # Sample only extraction-eligible chunks: a document cutoff marks
    # compressed history that must not reach a gate sample either.
    eligible = (
        "(d.extraction_cutoff IS NULL OR c.start_at IS NULL "
        "OR julianday(c.start_at) >= julianday(d.extraction_cutoff))"
    )
    documents = conn.execute(
        f"SELECT d.id, d.file_name, count(c.id) AS chunk_count "
        f"FROM documents d JOIN chunks c ON c.document_id = d.id "
        f"WHERE {eligible} "
        f"GROUP BY d.id, d.file_name "
        f"ORDER BY chunk_count ASC, d.file_name ASC"
    ).fetchall()

    rows = []
    for document in documents:
        remaining = limit - len(rows)
        if remaining <= 0:
            break
        rows.extend(
            conn.execute(
                f"SELECT c.*, d.file_name FROM chunks c "
                f"JOIN documents d ON c.document_id = d.id "
                f"WHERE c.document_id = ? AND {eligible} "
                f"ORDER BY c.start_at, c.id LIMIT ?",
                (document["id"], remaining),
            ).fetchall()
        )

    chunks = [
        ChunkDraft(
            id=row["id"],
            document_id=row["document_id"],
            conversation_id=row["conversation_id"],
            start_message_id=row["start_message_id"],
            end_message_id=row["end_message_id"],
            start_at=datetime.fromisoformat(row["start_at"]) if row["start_at"] else None,
            end_at=datetime.fromisoformat(row["end_at"]) if row["end_at"] else None,
            text=row["text"],
            token_count=row["token_count"],
        )
        for row in rows
    ]
    file_names = {row["document_id"]: row["file_name"] for row in rows}
    return chunks, file_names


# Rough per-chunk extraction input/output seen with Graphiti (entity/edge
# context is resent for every episode). The 125k input figure was measured per
# chunk on the Vertex prototype gate (flash-lite, minimal thinking); bulk
# batches and later chunks against a larger graph trend higher. Prices are USD
# per million tokens from Vertex AI.
_EXTRACTION_INPUT_TOKENS = 125_000
_EXTRACTION_OUTPUT_TOKENS = 1_000
_OFF_PEAK_USD_PER_CHUNK = 0.0053
# Far-future sentinel so "--all" excludes every chunk via the same date compare
# the extraction selection already uses.
_EXCLUDE_ALL_CUTOFF = "9999-12-31"
# Standard online "- Predictions" rates from the Cloud Billing catalog
# (service C7E2-9256-1C43), USD per 1M tokens. Off-peak/flex variants run
# at roughly half these rates but service_tier is not accepted on this
# project's endpoint; argon/pro are absent from the catalog (web prices).
_VERTEX_PRICES: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (2.00, 9.00),
    "gemini-3.6-flash": (2.00, 8.00),
    "gemini-3.7-flash": (2.00, 8.00),
    "gemini-3.8-flash": (2.00, 8.00),
    # Argon introductory rate; Google doubles it once the promo ends.
    "gemini-4-argon": (2.00, 10.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
}


def _usd_per_chunk(settings: Settings) -> float:
    if settings.llm_provider != "vertex":
        return _OFF_PEAK_USD_PER_CHUNK
    input_price, output_price = _VERTEX_PRICES.get(settings.llm_model, (0.30, 2.50))
    return (
        _EXTRACTION_INPUT_TOKENS * input_price
        + _EXTRACTION_OUTPUT_TOKENS * output_price
    ) / 1_000_000


def _echo_selection(
    selection, limit: int | None, filters: dict, settings: Settings
) -> None:
    """Report what a run would extract and roughly what it would cost."""
    described = [f"{key}={value}" for key, value in filters.items() if value]
    typer.echo(f"filters: {', '.join(described) or 'none'}")
    typer.echo(
        f"available: {selection.matching} chunks, "
        f"{selection.matching_tokens:,} tokens"
    )
    typer.echo(
        f"selected: {len(selection.chunks)} chunks, "
        f"{sum(chunk.token_count for chunk in selection.chunks):,} tokens"
        + (f" (limit {limit})" if limit is not None else "")
    )
    typer.echo(
        f"corpus: {selection.corpus_chunks} chunks, "
        f"{selection.corpus_tokens:,} tokens"
    )
    per_chunk = _usd_per_chunk(settings)
    estimate = len(selection.chunks) * per_chunk
    if settings.llm_provider == "vertex":
        typer.echo(
            f"estimated cost: ~${estimate:,.2f} on Vertex "
            f"({settings.llm_model}, rough; actual depends on the graph size)"
        )
    else:
        typer.echo(
            f"estimated cost: ~${estimate:,.2f} off-peak, "
            f"~${estimate * 2:,.2f} peak (rough; actual depends on the graph size)"
        )


def _dry_run(settings: Settings, limit: int | None, filters: dict) -> None:
    conn = connect(settings)
    init_db(conn)
    try:
        try:
            selection = select_chunks(
                conn,
                settings.graph_group_id,
                limit=limit,
                since=filters["since"],
                until=filters["until"],
                file_name=filters["file"],
                min_tokens=filters["min-tokens"],
                order=filters["order"],
            )
        except ValueError as error:
            raise typer.BadParameter(str(error)) from None
        _echo_selection(selection, limit, filters, settings)
        typer.echo("dry run: no model calls were made")
    finally:
        conn.close()


def _echo_token_usage(usage) -> None:
    """Report billed model tokens so extraction cost is measurable."""
    if usage is not None:
        typer.echo(
            f"tokens: input {usage.input_tokens}, output {usage.output_tokens}"
        )


def _echo_call_profile(client) -> None:
    """Summarize per-call LLM usage so extraction cost structure is visible."""
    calls = list(getattr(client, "calls", None) or [])
    if not calls:
        return
    inputs = sorted(call[0] for call in calls)
    outputs = sorted(call[1] for call in calls)
    cached = sum(call[2] for call in calls if len(call) > 2)
    total_input = sum(inputs)
    near_cap = sum(1 for out in outputs if out >= 8_150)
    cached_note = (
        f"; cached input {cached:,} ({cached / total_input:.0%} of input)"
        if cached
        else ""
    )
    typer.echo(
        f"llm calls: {len(calls)}; input min/median/max "
        f"{inputs[0]:,}/{inputs[len(inputs) // 2]:,}/{inputs[-1]:,}; "
        f"output max {outputs[-1]:,}; calls near 8k output cap: {near_cap}"
        f"{cached_note}"
    )


async def _extract_prototype(
    settings: Settings,
    limit: int,
    reset: bool,
    min_entities: int,
    min_facts: int,
) -> None:
    conn = connect(settings)
    init_db(conn)
    chunks, file_names = _load_prototype_chunks(conn, limit)
    if not chunks:
        conn.close()
        typer.echo("no prototype chunks; run prepare-documents first")
        raise typer.Exit(code=1)

    graphiti = build_graphiti(settings)
    usage = None
    client = None
    try:
        await graphiti.build_indices_and_constraints()
        if not reset:
            existing_nodes, existing_edges = await graph_counts(
                graphiti, settings.prototype_group_id
            )
            if existing_nodes or existing_edges:
                typer.echo(
                    "warning: the prototype graph is not empty, so the gate "
                    "counts include earlier runs; use --reset for a clean gate",
                    err=True,
                )
        if reset:
            await clear_group(graphiti, settings.prototype_group_id)
            conn.execute(
                "DELETE FROM graph_episodes WHERE graph_group_id = ?",
                (settings.prototype_group_id,),
            )
            conn.commit()
        report = await extract_chunks(
            graphiti,
            conn,
            chunks,
            settings.prototype_group_id,
            file_names,
        )
        nodes, edges = await graph_counts(graphiti, settings.prototype_group_id)
        client = getattr(graphiti, "llm_client", None)
        usage = getattr(client, "usage", None)
    finally:
        await close_graphiti(graphiti)
        conn.close()

    typer.echo(
        f"total: {report.total}, processed: {report.processed}, "
        f"failed: {report.failed}, nodes: {nodes}, edges: {edges}"
    )
    _echo_token_usage(usage)
    _echo_call_profile(client)
    failures = gate_failures(
        report.total,
        report.failed,
        nodes,
        edges,
        min_entities=min_entities,
        min_facts=min_facts,
    )
    for failure in failures:
        typer.echo(f"gate failed: {failure}", err=True)
    if failures:
        raise typer.Exit(code=1)
    typer.echo("prototype gate passed")


@app.command("extract-prototype")
def extract_prototype_command(
    limit: Annotated[int, typer.Option("--limit", help="Maximum chunks to extract.")] = 43,
    reset: Annotated[bool, typer.Option("--reset", help="Clear the prototype graph first.")] = False,
    min_entities: Annotated[
        int, typer.Option("--min-entities", help="Gate: minimum entities.")
    ] = 100,
    min_facts: Annotated[
        int, typer.Option("--min-facts", help="Gate: minimum facts/edges.")
    ] = 80,
) -> None:
    """Run the Graphiti quality gate over a small representative subset."""
    asyncio.run(
        _extract_prototype(
            get_settings(), limit, reset, min_entities, min_facts
        )
    )


def _echo_progress(report) -> None:
    typer.echo(
        f"progress: {report.processed + report.failed}/{report.total} chunks "
        f"(failed: {report.failed})",
        err=True,
    )
    if report.input_tokens or report.output_tokens:
        typer.echo(
            f"tokens so far: input {report.input_tokens:,}, "
            f"output {report.output_tokens:,}",
            err=True,
        )


async def _extract_all(
    settings: Settings,
    limit: int | None,
    reset: bool,
    *,
    since: str | None,
    until: str | None,
    file_name: str | None,
    min_tokens: int | None,
    order: str,
) -> None:
    conn = connect(settings)
    init_db(conn)
    graphiti = build_graphiti(settings)
    usage = None
    conflicts: list[dict] | None = None
    try:
        await graphiti.build_indices_and_constraints()
        report = await extract_all(
            graphiti,
            conn,
            settings,
            limit=limit,
            reset=reset,
            since=since,
            until=until,
            file_name=file_name,
            min_tokens=min_tokens,
            order=order,
            progress=_echo_progress,
        )
        counts = chunk_status_counts(conn, settings.graph_group_id)
        nodes, edges = await graph_counts(graphiti, settings.graph_group_id)
        client = getattr(graphiti, "llm_client", None)
        usage = getattr(client, "usage", None)
        if report.processed:
            # Post-batch duplicate scan keeps entity resolution cheap for the
            # chunks that follow; it is read-only and uses no LLM calls.
            try:
                conflicts = await find_merge_conflicts(
                    graphiti, settings.graph_group_id
                )
            except Exception:  # noqa: BLE001 - hygiene scan is best-effort
                conflicts = None
    finally:
        await close_graphiti(graphiti)
        conn.close()

    typer.echo(
        f"total: {report.total}, processed: {report.processed}, "
        f"failed: {report.failed}, nodes: {nodes}, edges: {edges}"
    )
    typer.echo(f"statuses: {counts}")
    _echo_token_usage(usage)
    _echo_call_profile(client)
    if conflicts:
        typer.echo(
            f"merge hygiene: {len(conflicts)} candidate duplicate pairs — "
            "review with graph-conflicts, consolidate with merge-entities"
        )
    elif conflicts == []:
        typer.echo("merge hygiene: no duplicate candidates found")
    if report.total and report.failed / report.total > 0.05:
        raise typer.Exit(code=1)


@app.command("extract-all")
def extract_all_command(
    batch_size: Annotated[
        int, typer.Option("--batch-size", help="Chunks per bulk request.")
    ] = 20,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Maximum chunks to process.")
    ] = None,
    reset: Annotated[
        bool, typer.Option("--reset", help="Clear the full graph first.")
    ] = False,
    since: Annotated[
        str | None,
        typer.Option("--since", help="Only chunks starting on/after this date."),
    ] = None,
    until: Annotated[
        str | None,
        typer.Option("--until", help="Only chunks starting on/before this date."),
    ] = None,
    file: Annotated[
        str | None,
        typer.Option("--file", help="Only chunks from this export file name."),
    ] = None,
    min_tokens: Annotated[
        int | None,
        typer.Option("--min-tokens", help="Skip chunks smaller than this."),
    ] = None,
    order: Annotated[
        str,
        typer.Option("--order", help="Processing order: oldest, recent, or largest."),
    ] = "oldest",
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Report the selection and estimated cost without model calls.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Allow --reset together with selection filters."),
    ] = False,
) -> None:
    """Extract unprocessed chunks in resumable, optionally filtered batches."""
    filters = {
        "since": since,
        "until": until,
        "file": file,
        "min-tokens": min_tokens,
        "order": order,
    }
    filtered = any(
        filters[key] is not None and filters[key] != ""
        for key in ("since", "until", "file", "min-tokens")
    )
    if order not in ORDER_CHOICES:
        raise typer.BadParameter(
            f"invalid --order {order!r}; choose one of {', '.join(ORDER_CHOICES)}"
        )
    if dry_run and reset:
        raise typer.BadParameter("--dry-run cannot be combined with --reset")
    if reset and filtered and not force:
        raise typer.BadParameter(
            "refusing to reset the graph while filtering; drop --reset or pass "
            "--force to rebuild only the selected range"
        )
    if reset and filtered:
        typer.echo(
            "warning: forcing --reset with filters clears the whole graph group, "
            "then extracts only the selected chunks",
            err=True,
        )

    settings = get_settings().model_copy(
        update={"extraction_batch_size": max(1, batch_size)}
    )
    if dry_run:
        _dry_run(
            settings,
            limit,
            {
                "since": since,
                "until": until,
                "file": file,
                "min-tokens": min_tokens,
                "order": order,
            },
        )
        return

    try:
        asyncio.run(
            _extract_all(
                settings,
                limit,
                reset,
                since=since,
                until=until,
                file_name=file,
                min_tokens=min_tokens,
                order=order,
            )
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None


@app.command("set-extraction-cutoff")
def set_extraction_cutoff_command(
    file: Annotated[
        str, typer.Option("--file", help="Export file name to set the policy for.")
    ],
    date: Annotated[
        str | None,
        typer.Option("--date", help="Never extract chunks starting before this date."),
    ] = None,
    all_chunks: Annotated[
        bool,
        typer.Option("--all", help="Never extract any chunk of this export."),
    ] = False,
    clear: Annotated[
        bool, typer.Option("--clear", help="Remove the cutoff for this export.")
    ] = False,
) -> None:
    """Set a per-export extraction cutoff; raw messages stay searchable."""
    if sum(1 for flag in (date, all_chunks, clear) if flag) != 1:
        raise typer.BadParameter("pass exactly one of --date, --all, or --clear")
    if all_chunks:
        cutoff = _EXCLUDE_ALL_CUTOFF
    elif date:
        try:
            cutoff = parse_bound(date).date().isoformat()
        except ValueError as error:
            raise typer.BadParameter(str(error)) from None
    else:
        cutoff = None

    settings = get_settings()
    conn = connect(settings)
    init_db(conn)
    try:
        row = conn.execute(
            "SELECT id FROM documents WHERE file_name = ?", (file,)
        ).fetchone()
        if row is None:
            known = [
                name for (name,) in conn.execute(
                    "SELECT file_name FROM documents ORDER BY file_name"
                )
            ]
            raise typer.BadParameter(
                f"unknown export {file!r}; available exports: "
                f"{', '.join(known) or 'none'}"
            )
        if cutoff is None:
            conn.execute(
                "UPDATE documents SET extraction_cutoff = NULL WHERE file_name = ?",
                (file,),
            )
            conn.commit()
            typer.echo(f"{file}: extraction cutoff cleared")
            return
        conn.execute(
            "UPDATE documents SET extraction_cutoff = ? WHERE file_name = ?",
            (cutoff, file),
        )
        conn.commit()
        excluded = conn.execute(
            "SELECT count(*) FROM chunks WHERE document_id = ? AND start_at < ?",
            (row["id"], cutoff),
        ).fetchone()[0]
        kept = conn.execute(
            "SELECT count(*) FROM chunks WHERE document_id = ? "
            "AND (start_at IS NULL OR start_at >= ?)",
            (row["id"], cutoff),
        ).fetchone()[0]
        typer.echo(
            f"{file}: cutoff {cutoff} - {excluded} chunks excluded from "
            f"extraction, {kept} remain (raw messages stay searchable)"
        )
    finally:
        conn.close()


@app.command("embed-chunks")
def embed_chunks_command() -> None:
    """Embed chunks that do not have a stored vector yet."""
    settings = get_settings()
    conn = connect(settings)
    init_db(conn)
    embedder = build_embedding_client(settings)
    count = asyncio.run(
        embed_chunks(
            conn,
            settings,
            embedder,
            VectorIndex(conn, model=settings.embedding_model),
        )
    )
    conn.close()
    typer.echo(f"embedded: {count}")


async def _search(
    settings: Settings, conn, query: str, limit: int
) -> list:
    graphiti = build_graphiti(settings)
    try:
        index = VectorIndex(conn, model=settings.embedding_model)
        index.refresh()
        return await hybrid_search(
            query,
            conn=conn,
            graphiti=graphiti,
            embedder=build_embedding_client(settings),
            reranker=build_reranker(settings),
            vector_index=index,
            limit=limit,
            group_id=settings.graph_group_id,
            neo4j_uri=settings.neo4j_uri,
        )
    finally:
        await close_graphiti(graphiti)


@app.command("search")
def search_command(
    query: Annotated[str, typer.Argument(help="Natural-language search query.")],
    limit: Annotated[int, typer.Option("--limit", help="Maximum passages.")] = 10,
) -> None:
    """Run hybrid FTS, vector, and graph retrieval."""
    settings = get_settings()
    conn = connect(settings)
    try:
        hits = asyncio.run(_search(settings, conn, query, limit))
    finally:
        conn.close()

    if not hits:
        typer.echo("no results")
        return
    for hit in hits:
        typer.echo(
            f"[{hit.source}] {hit.timestamp or 'unknown-time'} "
            f"{hit.sender or ''}: {hit.quote}"
        )


async def _profile_cli(settings: Settings, name: str, limit: int) -> dict:
    conn = connect(settings)
    graphiti = build_graphiti(settings)
    try:
        return await entity_profile(
            graphiti, conn, settings.graph_group_id, name, limit=limit
        )
    finally:
        await close_graphiti(graphiti)
        conn.close()


@app.command("profile")
def profile_command(
    name: Annotated[str, typer.Argument(help="Person or entity name.")],
    limit: Annotated[int, typer.Option("--limit", help="Maximum facts.")] = 50,
) -> None:
    """Show an entity's roles, relationships, and cited evidence as JSON."""
    result = asyncio.run(_profile_cli(get_settings(), name, limit))
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


async def _timeline_cli(
    settings: Settings,
    name: str | None,
    limit: int,
    since: str | None,
    until: str | None,
) -> list[dict]:
    conn = connect(settings)
    graphiti = build_graphiti(settings)
    try:
        return await entity_timeline(
            graphiti,
            conn,
            settings.graph_group_id,
            name=name,
            limit=limit,
            since=since,
            until=until,
        )
    finally:
        await close_graphiti(graphiti)
        conn.close()


@app.command("timeline")
def timeline_command(
    name: Annotated[
        str | None, typer.Option("--name", help="Limit to one entity.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", help="Maximum facts.")] = 100,
    since: Annotated[
        str | None, typer.Option("--since", help="Earliest date (YYYY-MM-DD).")
    ] = None,
    until: Annotated[
        str | None, typer.Option("--until", help="Latest date (YYYY-MM-DD).")
    ] = None,
) -> None:
    """Print facts in chronological order as JSON."""
    try:
        facts = asyncio.run(
            _timeline_cli(get_settings(), name, limit + 1, since, until)
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None
    if len(facts) > limit:
        typer.echo(
            f"showing the first {limit} facts; narrow the date range "
            "or raise --limit for the rest",
            err=True,
        )
    typer.echo(json.dumps(facts[:limit], ensure_ascii=False, indent=2))


async def _merge_entities_cli(
    settings: Settings, canonical: str, alias: str
) -> dict:
    graphiti = build_graphiti(settings)
    try:
        return await merge_entities(
            graphiti,
            settings.graph_group_id,
            canonical_name=canonical,
            alias_name=alias,
            llm=CloudChatClient(settings),
            embedder=build_embedding_client(settings),
            journal_dir=settings.merge_journal_dir,
            summary_char_threshold=settings.merge_summary_llm_threshold_chars,
        )
    finally:
        await close_graphiti(graphiti)


@app.command("merge-entities")
def merge_entities_command(
    canonical: Annotated[
        str, typer.Option("--canonical", help="Canonical entity name to keep.")
    ],
    alias: Annotated[
        str, typer.Option("--alias", help="Alias entity name to merge and delete.")
    ],
) -> None:
    """Merge duplicate entity node into canonical entity in Neo4j."""
    settings = get_settings()
    try:
        res = asyncio.run(_merge_entities_cli(settings, canonical, alias))
    except ValueError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(code=1) from None
    except Exception as err:  # noqa: BLE001
        typer.echo(f"Merge failed: {err}", err=True)
        raise typer.Exit(code=1) from None

    canon_name = res["canonical"]["name"]
    alias_name = res["alias"]["name"]
    typer.echo(f"Successfully merged '{alias_name}' into canonical '{canon_name}'.")
    typer.echo(
        f"Rewired {res['rewired_incoming']} incoming and {res['rewired_outgoing']} outgoing relationships."
    )
    typer.echo(
        f"Consolidated {res['consolidated_incoming']} incoming and {res['consolidated_outgoing']} outgoing duplicate relationships."
    )
    synthesis = "LLM synthesized" if res.get("synthesized") else "unioned (no LLM)"
    typer.echo(f"Summary and role: {synthesis}.")
    if res.get("embedding_refreshed"):
        typer.echo("Canonical name embedding refreshed.")
    typer.echo(f"Canonical aliases: {', '.join(res['canonical']['aliases'])}")
    if res.get("journal"):
        typer.echo(f"Undo journal: {res['journal']}")


async def _find_conflicts_cli(settings: Settings, threshold: float) -> list[dict]:
    graphiti = build_graphiti(settings)
    try:
        return await find_merge_conflicts(
            graphiti,
            settings.graph_group_id,
            similarity_threshold=threshold,
        )
    finally:
        await close_graphiti(graphiti)


@app.command("graph-conflicts")
def graph_conflicts_command(
    threshold: Annotated[
        float,
        typer.Option("--threshold", help="Name similarity threshold between 0.0 and 1.0."),
    ] = 0.85,
) -> None:
    """Report identity contradictions and likely duplicate names in Neo4j."""
    settings = get_settings()
    try:
        rows = asyncio.run(_find_conflicts_cli(settings, threshold))
    except Exception as err:  # noqa: BLE001
        typer.echo(f"Failed to find identity conflicts: {err}", err=True)
        raise typer.Exit(code=1) from None

    if not rows:
        typer.echo("No identity conflicts found above threshold.")
        return

    subject_width = max(len("SUBJECT"), max(len(r["subject"]) for r in rows))
    other_width = max(len("CONFLICTS WITH"), max(len(r["other"]) for r in rows))
    degrees_width = max(
        len("DEGREES"), max(len(f"{r['degrees'][0]}/{r['degrees'][1]}") for r in rows)
    )
    header = (
        f"{'SUBJECT':<{subject_width}}  {'CONFLICTS WITH':<{other_width}}  "
        f"{'DEGREES':<{degrees_width}}  {'SHARED':<6}  ACTION"
    )
    typer.echo(header)
    typer.echo("-" * len(header))
    for row in rows:
        degrees = f"{row['degrees'][0]}/{row['degrees'][1]}"
        if row["action"] == "drop_alias":
            action = f"drop alias from {row['subject']}"
        else:
            action = f"review (name match {row['score']:.2f})"
        typer.echo(
            f"{row['subject']:<{subject_width}}  {row['other']:<{other_width}}  "
            f"{degrees:<{degrees_width}}  {row['shared_neighbors']:<6}  {action}"
        )


async def _merge_undo_cli(settings: Settings, journal: Path) -> dict:
    graphiti = build_graphiti(settings)
    try:
        return await undo_merge(graphiti, journal)
    finally:
        await close_graphiti(graphiti)


@app.command("merge-undo")
def merge_undo_command(
    journal: Annotated[Path, typer.Argument(help="Path to a merge journal JSON file.")],
) -> None:
    """Restore the graph state recorded by a merge journal."""
    settings = get_settings()
    try:
        res = asyncio.run(_merge_undo_cli(settings, journal))
    except Exception as err:  # noqa: BLE001
        typer.echo(f"Undo failed: {err}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(
        f"Restored {res['restored_nodes']} entities and {res['restored_edges']} edges."
    )
    typer.echo(f"Removed {res['deleted_edges']} post-merge edges.")


@app.command("status")
def status_command(
    group: Annotated[
        str | None,
        typer.Option("--group", help="Graph group; defaults to the configured one."),
    ] = None,
) -> None:
    """Show evidence, embedding, and extraction counts."""
    settings = get_settings()
    conn = connect(settings)
    init_db(conn)
    stats = store_stats(conn, group or settings.graph_group_id)
    conn.close()
    for key, value in stats.items():
        typer.echo(f"{key}: {value}")


@app.command("failures")
def failures_command(
    all_groups: Annotated[
        bool, typer.Option("--all", help="Include every graph group.")
    ] = False,
) -> None:
    """List failed chunks that the next extraction run will retry."""
    settings = get_settings()
    conn = connect(settings)
    init_db(conn)
    failures = failed_chunks(
        conn, None if all_groups else settings.graph_group_id
    )
    conn.close()
    if not failures:
        typer.echo("no failed chunks")
        return
    for failure in failures:
        typer.echo(
            f"{failure['chunk_id']} {failure['file_name']}: {failure['error']}"
        )
    typer.echo("run 'extract-all' to retry these chunks")


@app.command("serve")
def serve_command(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8080,
) -> None:
    """Serve the local search and answer UI."""
    if host not in {"127.0.0.1", "localhost"}:
        raise typer.BadParameter("host must be 127.0.0.1 or localhost")

    import uvicorn

    from temporal_memory.api.app import build_default_deps, create_app

    deps = build_default_deps(get_settings())
    uvicorn.run(create_app(deps), host=host, port=port, access_log=False)


async def _run_eval_cli(settings: Settings, questions_path: Path, out_dir: Path) -> None:
    from evals.run_eval import (
        load_questions,
        question_file_hash,
        run_eval,
        summarize,
        write_results,
    )
    from temporal_memory.api.app import build_default_deps

    if not questions_path.is_file():
        typer.echo(f"questions file not found: {questions_path}")
        raise typer.Exit(code=1)

    deps = build_default_deps(settings)

    async def search_fn(question: str, k: int):
        return await hybrid_search(
            question,
            conn=deps.conn,
            graphiti=deps.graphiti,
            embedder=deps.embedder,
            reranker=deps.reranker,
            vector_index=deps.vector_index,
            limit=k,
            group_id=settings.graph_group_id,
            neo4j_uri=settings.neo4j_uri,
        )

    async def answer_fn(question: str, passages):
        return await answer_question(
            question, passages, deps.chat_client, max_passages=10
        )

    try:
        questions = load_questions(questions_path)
        results = await run_eval(questions, search_fn, answer_fn, k=10)
        run_dir = write_results(
            results, out_dir, question_file_hash(questions_path)
        )
        summary = summarize(results)
        typer.echo(
            f"questions: {len(results)}, "
            f"retrieval_recall_at_k: {summary['retrieval_recall_at_k']:.3f}, "
            f"citation_precision: {summary['citation_precision']:.3f}"
        )
        typer.echo(f"results: {run_dir}")
    finally:
        await close_graphiti(deps.graphiti)
        deps.conn.close()


@app.command("eval")
def eval_command(
    questions: Annotated[
        Path, typer.Option("--questions", help="JSONL evaluation questions.")
    ] = Path("evals/questions.jsonl"),
    out: Annotated[
        Path, typer.Option("--out", help="Directory for evaluation reports.")
    ] = Path("evals/results"),
) -> None:
    """Evaluate retrieval, citations, and unanswerable questions."""
    asyncio.run(_run_eval_cli(get_settings(), questions, out))


if __name__ == "__main__":
    app()
