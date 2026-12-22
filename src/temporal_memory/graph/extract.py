from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from graphiti_core.nodes import EpisodeType
from graphiti_core.utils.bulk_utils import RawEpisode

from temporal_memory.config import Settings
from temporal_memory.graph.ontology import ENTITY_TYPES, ONTOLOGY_INSTRUCTIONS
from temporal_memory.graph.profile import parse_bound
from temporal_memory.models import ChunkDraft

ORDER_CHOICES = ("oldest", "recent", "largest")

logger = logging.getLogger(__name__)


@dataclass
class ExtractionReport:
    total: int
    processed: int = 0
    failed: int = 0
    episode_uuids: list[str] = field(default_factory=list)
    # Billed model tokens so a long run can be cost-checked from its progress.
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ChunkSelection:
    """Chunks a filtered extraction run would process, with cost context."""

    chunks: list[ChunkDraft]
    file_names: dict[str, str]
    matching: int
    matching_tokens: int
    corpus_chunks: int
    corpus_tokens: int


def format_episode(chunk: ChunkDraft) -> str:
    return chunk.text


def gate_failures(
    total: int,
    failed: int,
    entities: int,
    facts: int,
    *,
    min_success: float = 0.95,
    min_entities: int = 100,
    min_facts: int = 80,
) -> list[str]:
    """Return every prototype-gate requirement that was not met."""
    if total <= 0:
        return ["no chunks were processed; the prototype gate has no result"]
    failures = []
    success = (total - failed) / total
    if success < min_success:
        failures.append(
            f"extraction success {success:.1%} is below the required "
            f"{min_success:.0%}"
        )
    if entities < min_entities:
        failures.append(
            f"entities {entities} is below the required {min_entities}"
        )
    if facts < min_facts:
        failures.append(f"facts {facts} is below the required {min_facts}")
    return failures


def episode_name(chunk: ChunkDraft, file_name: str) -> str:
    return f"{file_name}:{chunk.id}"


def _source_description(chunk: ChunkDraft, file_name: str) -> str:
    return (
        f"WhatsApp export {file_name}, messages "
        f"{chunk.start_message_id}..{chunk.end_message_id}"
    )


async def find_episode_uuids(
    graphiti, group_id: str, names: list[str]
) -> dict[str, str]:
    """Return UUIDs for episodes that already exist in this graph group.

    Graphiti treats a supplied UUID as an existing episode and raises
    ``NodeNotFoundError`` otherwise, so a UUID may only be sent after lookup.
    """
    unique_names = list(dict.fromkeys(names))
    driver = getattr(graphiti, "driver", None)
    if not unique_names or driver is None:
        return {}
    try:
        records, _, _ = await driver.execute_query(
            "MATCH (e:Episodic) "
            "WHERE e.group_id = $group_id AND e.name IN $names "
            "RETURN e.name AS name, e.uuid AS uuid",
            group_id=group_id,
            names=unique_names,
        )
    except Exception:  # noqa: BLE001 - reuse is best-effort
        logger.warning(
            "could not look up existing episodes; retries may create duplicates"
        )
        return {}
    return {
        str(record["name"]): str(record["uuid"])
        for record in records
        if record["name"] is not None and record["uuid"] is not None
    }


def chunk_to_episode(
    chunk: ChunkDraft, file_name: str, episode_uuid: str | None = None
) -> dict[str, Any]:
    episode: dict[str, Any] = {
        "name": episode_name(chunk, file_name),
        "episode_body": chunk.text,
        "source_description": _source_description(chunk, file_name),
        "reference_time": chunk.start_at or datetime.now(UTC),
        "source": EpisodeType.message,
    }
    if episode_uuid is not None:
        episode["uuid"] = episode_uuid
    return episode


def build_raw_episodes(
    chunks: list[ChunkDraft],
    file_name_by_doc: dict[str, str],
    existing_uuids: dict[str, str] | None = None,
) -> list[RawEpisode]:
    existing_uuids = existing_uuids or {}
    episodes = []
    for chunk in chunks:
        file_name = file_name_by_doc.get(chunk.document_id, "unknown")
        name = episode_name(chunk, file_name)
        episodes.append(
            RawEpisode(
                name=name,
                uuid=existing_uuids.get(name),
                content=chunk.text,
                source_description=_source_description(chunk, file_name),
                reference_time=chunk.start_at or datetime.now(UTC),
                source=EpisodeType.message,
            )
        )
    return episodes


def mark_chunk_status(
    conn,
    chunk_id: str,
    status: str,
    episode_uuid: str | None = None,
    error: str | None = None,
    group_id: str = "prototype",
) -> None:
    if episode_uuid is None:
        # Synthetic IDs include the group because one chunk can be processed in
        # the prototype and full graphs independently.
        episode_uuid = f"{status}:{group_id}:{chunk_id}"
    conn.execute(
        "INSERT OR REPLACE INTO graph_episodes "
        "(episode_uuid, chunk_id, graph_group_id, extracted_at, status, error) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            episode_uuid,
            chunk_id,
            group_id,
            datetime.now(UTC).isoformat(),
            status,
            error,
        ),
    )
    conn.commit()


async def clear_group(graphiti, group_id: str) -> None:
    await graphiti.driver.execute_query(
        "MATCH (n) WHERE n.group_id = $group_id DETACH DELETE n",
        group_id=group_id,
    )


async def extract_chunks(
    graphiti,
    conn,
    chunks: list[ChunkDraft],
    group_id: str,
    file_name_by_doc: dict[str, str],
    retries: int = 3,
    fail_fast: bool = False,
) -> ExtractionReport:
    report = ExtractionReport(total=len(chunks))
    attempts = max(1, retries)
    file_names = {
        chunk.document_id: file_name_by_doc.get(chunk.document_id, "unknown")
        for chunk in chunks
    }
    existing = await find_episode_uuids(
        graphiti,
        group_id,
        [episode_name(chunk, file_names[chunk.document_id]) for chunk in chunks],
    )

    for chunk in chunks:
        mark_chunk_status(conn, chunk.id, "processing", group_id=group_id)
        name = episode_name(chunk, file_names[chunk.document_id])
        episode = chunk_to_episode(
            chunk, file_names[chunk.document_id], existing.get(name)
        )

        for attempt in range(attempts):
            try:
                result = await graphiti.add_episode(
                    **episode,
                    group_id=group_id,
                    entity_types=ENTITY_TYPES,
                    custom_extraction_instructions=ONTOLOGY_INSTRUCTIONS,
                )
            except Exception as error:
                if attempt + 1 < attempts:
                    found = await find_episode_uuids(graphiti, group_id, [name])
                    if name in found:
                        episode["uuid"] = found[name]
                    else:
                        episode.pop("uuid", None)
                    await asyncio.sleep(2**attempt)
                    continue
                mark_chunk_status(
                    conn,
                    chunk.id,
                    "failed",
                    error=str(error)[:2000],
                    group_id=group_id,
                )
                report.failed += 1
                if fail_fast:
                    raise
                break
            else:
                episode_uuid = result.episode.uuid
                mark_chunk_status(
                    conn,
                    chunk.id,
                    "processed",
                    episode_uuid=episode_uuid,
                    group_id=group_id,
                )
                report.processed += 1
                report.episode_uuids.append(episode_uuid)
                break

    return report


def _chunk_from_row(row) -> ChunkDraft:
    return ChunkDraft(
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


def select_chunks(
    conn,
    group_id: str,
    *,
    limit: int | None = None,
    since: str | None = None,
    until: str | None = None,
    file_name: str | None = None,
    min_tokens: int | None = None,
    order: str = "oldest",
) -> ChunkSelection:
    """Select unprocessed chunks with optional date, file, and size filters.

    Filters only narrow *this run*; checkpoints for the group stay untouched, so
    topping up one export or one date range never redoes extracted work.
    """
    if order not in ORDER_CHOICES:
        raise ValueError(
            f"invalid order {order!r}; choose one of {', '.join(ORDER_CHOICES)}"
        )
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be greater than zero")
    if min_tokens is not None and min_tokens < 0:
        raise ValueError("--min-tokens must not be negative")

    where = [
        (
            "c.id NOT IN ("
            "SELECT chunk_id FROM graph_episodes "
            "WHERE status = 'processed' AND graph_group_id = ?"
            ")"
        )
    ]
    params: list[Any] = [group_id]

    if since:
        where.append("julianday(c.start_at) >= julianday(?)")
        params.append(parse_bound(since).isoformat())
    if until:
        where.append("julianday(c.start_at) <= julianday(?)")
        params.append(parse_bound(until, end_of_day=True).isoformat())
    if file_name:
        known = [
            row[0]
            for row in conn.execute(
                "SELECT file_name FROM documents ORDER BY file_name"
            )
        ]
        if file_name not in known:
            available = ", ".join(known) or "none"
            raise ValueError(
                f"unknown export {file_name!r}; available exports: {available}"
            )
        where.append("d.file_name = ?")
        params.append(file_name)
    if min_tokens is not None:
        where.append("c.token_count >= ?")
        params.append(min_tokens)
    # A document-level cutoff permanently excludes its older chunks from
    # extraction (compressed history: a summary document covers that period).
    # Undated chunks are never dropped by the cutoff.
    where.append(
        "(d.extraction_cutoff IS NULL OR c.start_at IS NULL "
        "OR julianday(c.start_at) >= julianday(d.extraction_cutoff))"
    )

    # julianday normalizes stored offsets, so ordering follows absolute time
    # even when exports were parsed in different time zones.
    order_sql = {
        "oldest": "julianday(c.start_at) ASC, c.id ASC",
        "recent": "julianday(c.start_at) DESC, c.id DESC",
        "largest": "c.token_count DESC, julianday(c.start_at) ASC, c.id ASC",
    }[order]
    rows = conn.execute(
        "SELECT c.*, d.file_name FROM chunks c "
        "JOIN documents d ON d.id = c.document_id "
        f"WHERE {' AND '.join(where)} ORDER BY {order_sql}",
        params,
    ).fetchall()

    matching = len(rows)
    matching_tokens = sum(int(row["token_count"] or 0) for row in rows)
    if limit is not None:
        rows = rows[:limit]

    corpus_chunks, corpus_tokens = conn.execute(
        "SELECT count(*), coalesce(sum(token_count), 0) FROM chunks"
    ).fetchone()
    return ChunkSelection(
        chunks=[_chunk_from_row(row) for row in rows],
        file_names={row["document_id"]: row["file_name"] for row in rows},
        matching=matching,
        matching_tokens=matching_tokens,
        corpus_chunks=int(corpus_chunks),
        corpus_tokens=int(corpus_tokens),
    )


async def extract_all(
    graphiti,
    conn,
    settings: Settings,
    limit: int | None = None,
    reset: bool = False,
    *,
    since: str | None = None,
    until: str | None = None,
    file_name: str | None = None,
    min_tokens: int | None = None,
    order: str = "oldest",
    progress: Callable[[ExtractionReport], None] | None = None,
) -> ExtractionReport:
    group_id = settings.graph_group_id
    if reset:
        await clear_group(graphiti, group_id)
        conn.execute(
            "DELETE FROM graph_episodes WHERE graph_group_id = ?", (group_id,)
        )
        conn.commit()

    selection = select_chunks(
        conn,
        group_id,
        limit=limit,
        since=since,
        until=until,
        file_name=file_name,
        min_tokens=min_tokens,
        order=order,
    )
    chunks = selection.chunks
    file_names = selection.file_names
    report = ExtractionReport(total=len(chunks))
    batch_size = max(1, settings.extraction_batch_size)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        for chunk in batch:
            mark_chunk_status(conn, chunk.id, "processing", group_id=group_id)

        batch_names = [
            episode_name(chunk, file_names.get(chunk.document_id, "unknown"))
            for chunk in batch
        ]
        existing = await find_episode_uuids(graphiti, group_id, batch_names)
        episodes = build_raw_episodes(batch, file_names, existing)
        bulk_succeeded = False
        for attempt in range(3):
            try:
                result = await graphiti.add_episode_bulk(
                    episodes,
                    group_id=group_id,
                    entity_types=ENTITY_TYPES,
                    custom_extraction_instructions=ONTOLOGY_INSTRUCTIONS,
                )
            except Exception:  # noqa: BLE001 - fall back to per-chunk extraction
                if attempt == 2:
                    break
                existing = await find_episode_uuids(graphiti, group_id, batch_names)
                episodes = build_raw_episodes(batch, file_names, existing)
                await asyncio.sleep(2**attempt)
            else:
                returned = {
                    episode.name: episode
                    for episode in (getattr(result, "episodes", None) or [])
                }
                for chunk in batch:
                    name = f"{file_names.get(chunk.document_id, 'unknown')}:{chunk.id}"
                    episode = returned.get(name)
                    if episode is None:
                        mark_chunk_status(
                            conn,
                            chunk.id,
                            "failed",
                            error="bulk result did not contain this episode",
                            group_id=group_id,
                        )
                        report.failed += 1
                        continue
                    mark_chunk_status(
                        conn,
                        chunk.id,
                        "processed",
                        episode_uuid=episode.uuid,
                        group_id=group_id,
                    )
                    report.processed += 1
                    report.episode_uuids.append(episode.uuid)
                bulk_succeeded = True
                break

        if not bulk_succeeded:
            logger.warning("bulk extraction failed; falling back to per-chunk extraction")
            single = await extract_chunks(
                graphiti, conn, batch, group_id, file_names
            )
            report.processed += single.processed
            report.failed += single.failed
            report.episode_uuids.extend(single.episode_uuids)

        usage = getattr(getattr(graphiti, "llm_client", None), "usage", None)
        if usage is not None:
            report.input_tokens = int(usage.input_tokens)
            report.output_tokens = int(usage.output_tokens)

        if progress is not None:
            progress(report)

    return report


def chunk_status_counts(conn, group_id: str | None = None) -> dict[str, int]:
    counts = {"pending": 0, "processing": 0, "processed": 0, "failed": 0}
    if group_id is None:
        rows = conn.execute(
            "SELECT status, count(*) AS count FROM graph_episodes GROUP BY status"
        )
    else:
        rows = conn.execute(
            "SELECT status, count(*) AS count FROM graph_episodes "
            "WHERE graph_group_id = ? GROUP BY status",
            (group_id,),
        )
    for row in rows:
        counts[row["status"]] = int(row["count"])
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    counts["unstored"] = max(0, int(total) - sum(counts.values()))
    return counts
