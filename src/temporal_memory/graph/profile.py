from __future__ import annotations

import logging
from datetime import UTC, date, datetime, time
from typing import Any

from temporal_memory.graph.query import load_episode_evidence

logger = logging.getLogger(__name__)

_ENTITY_QUERY = """
MATCH (n:Entity)
WHERE n.group_id = $group_id AND {condition}
RETURN n.uuid AS uuid, n.name AS name, labels(n) AS labels,
       n.summary AS summary, properties(n) AS properties
ORDER BY n.name
LIMIT 1
"""

_FACT_RETURN = """
RETURN r.uuid AS uuid, r.fact AS fact, r.name AS name,
       r.valid_at AS valid_at, r.invalid_at AS invalid_at,
       properties(r) AS properties,
       s.uuid AS source_uuid, s.name AS source_name,
       t.uuid AS target_uuid, t.name AS target_name
"""

_FACT_TIME_FILTER = (
    " AND ($since IS NULL OR r.valid_at >= $since)"
    " AND ($until IS NULL OR r.valid_at <= $until)"
)

_INTERNAL_PROPERTIES = {
    "uuid",
    "name",
    "name_embedding",
    "group_id",
    "summary",
    "created_at",
}


def _record_value(record: Any, key: str, default: Any = None) -> Any:
    try:
        return record[key]
    except (KeyError, IndexError, TypeError):
        return default


def _timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _labels(record: Any) -> list[str]:
    raw = _record_value(record, "labels", []) or []
    return sorted(str(label) for label in raw if str(label) != "Entity")


def _entity_from_record(record: Any) -> dict[str, Any]:
    properties = _record_value(record, "properties", {}) or {}
    attributes = {
        str(key): value
        for key, value in properties.items()
        if str(key) not in _INTERNAL_PROPERTIES
    }
    aliases = attributes.get("aliases") or []
    if not isinstance(aliases, list):
        aliases = [aliases]
    role = attributes.get("role")
    return {
        "uuid": _timestamp(_record_value(record, "uuid")) or "",
        "name": str(_record_value(record, "name", "") or ""),
        "labels": _labels(record),
        "summary": str(_record_value(record, "summary", "") or ""),
        "role": str(role) if role else None,
        "aliases": [str(alias) for alias in aliases],
        "attributes": attributes,
    }


async def _lookup_entity(graphiti, group_id: str, name: str, condition: str):
    driver = getattr(graphiti, "driver", None)
    if driver is None:
        return None
    records, _, _ = await driver.execute_query(
        _ENTITY_QUERY.format(condition=condition),
        group_id=group_id,
        name=name,
    )
    return records[0] if records else None


_EXACT_NAME = (
    "(toLower(n.name) = toLower($name) OR "
    "ANY(alias IN coalesce(properties(n)['aliases'], []) "
    "WHERE toLower(alias) = toLower($name)))"
)
_PARTIAL_NAME = (
    "(toLower(n.name) CONTAINS toLower($name) OR "
    "ANY(alias IN coalesce(properties(n)['aliases'], []) "
    "WHERE toLower(alias) CONTAINS toLower($name)))"
)


async def find_entity(graphiti, group_id: str, name: str) -> dict[str, Any] | None:
    """Find an entity by canonical name or alias, exact before substring."""
    if not name.strip():
        return None
    record = await _lookup_entity(graphiti, group_id, name, _EXACT_NAME)
    if record is None:
        record = await _lookup_entity(graphiti, group_id, name, _PARTIAL_NAME)
    return _entity_from_record(record) if record is not None else None


def parse_bound(value: str | None, *, end_of_day: bool = False) -> datetime | None:
    """Parse a date or ISO datetime; a plain date ends at 23:59:59.999999."""
    if value is None or not value.strip():
        return None
    text = value.strip()
    try:
        if len(text) == 10:
            day = date.fromisoformat(text)
            parsed = datetime.combine(day, time.max if end_of_day else time.min)
        else:
            parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"invalid date {value!r}; use YYYY-MM-DD") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _evidence_from_chunk(episode_uuid: str, item) -> dict[str, Any]:
    return {
        "episode_uuid": episode_uuid,
        "source": "chunk",
        "chunk_id": item.chunk_id,
        "file_name": item.file_name,
        "timestamp": item.start_at,
        "message_ids": list(item.message_ids),
        "quote": item.text[:1000],
    }


async def _episode_content(
    graphiti, group_id: str, episode_uuids: list[str]
) -> dict[str, Any]:
    """Load raw episode text when a SQLite checkpoint is missing."""
    driver = getattr(graphiti, "driver", None)
    if driver is None or not episode_uuids:
        return {}
    try:
        records, _, _ = await driver.execute_query(
            "MATCH (e:Episodic) "
            "WHERE e.group_id = $group_id AND e.uuid IN $uuids "
            "RETURN e.uuid AS uuid, e.name AS name, e.content AS content, "
            "e.valid_at AS valid_at",
            group_id=group_id,
            uuids=episode_uuids,
        )
    except Exception:  # noqa: BLE001 - checkpoint evidence still works
        logger.warning("could not load raw episode content for evidence")
        return {}
    return {
        str(_record_value(record, "uuid")): record for record in records
    }


def _episode_file_name(record: Any) -> str | None:
    name = str(_record_value(record, "name", "") or "")
    return name.rsplit(":", 1)[0] if ":" in name else None


async def _evidence_for_episodes(
    graphiti, conn, group_id: str, episodes: list[str]
) -> list[dict[str, Any]]:
    unique = list(dict.fromkeys(episodes))
    stored = load_episode_evidence(conn, unique)
    missing = [uuid for uuid in unique if uuid not in stored]
    fallback = await _episode_content(graphiti, group_id, missing)

    rows = []
    for episode_uuid in unique:
        item = stored.get(episode_uuid)
        if item is not None:
            rows.append(_evidence_from_chunk(episode_uuid, item))
            continue
        record = fallback.get(episode_uuid)
        if record is None:
            continue
        rows.append(
            {
                "episode_uuid": episode_uuid,
                "source": "episode",
                "chunk_id": None,
                "file_name": _episode_file_name(record),
                "timestamp": _timestamp(_record_value(record, "valid_at")),
                "message_ids": [],
                "quote": str(_record_value(record, "content", "") or "")[:1000],
            }
        )
    return rows


def _fact_from_record(record: Any, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "uuid": _timestamp(_record_value(record, "uuid")) or "",
        "fact": str(_record_value(record, "fact", "") or ""),
        "name": str(_record_value(record, "name", "") or ""),
        "valid_at": _timestamp(_record_value(record, "valid_at")),
        "invalid_at": _timestamp(_record_value(record, "invalid_at")),
        "source": {
            "uuid": _timestamp(_record_value(record, "source_uuid")) or "",
            "name": str(_record_value(record, "source_name", "") or ""),
        },
        "target": {
            "uuid": _timestamp(_record_value(record, "target_uuid")) or "",
            "name": str(_record_value(record, "target_name", "") or ""),
        },
        "evidence": evidence,
    }


async def _facts(
    graphiti,
    conn,
    group_id: str,
    limit: int,
    *,
    entity_uuid: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    descending: bool = False,
) -> list[dict[str, Any]]:
    driver = getattr(graphiti, "driver", None)
    if driver is None:
        return []
    query = (
        "MATCH (s:Entity)-[r:RELATES_TO]->(t:Entity) "
        "WHERE r.group_id = $group_id"
    )
    params: dict[str, Any] = {
        "group_id": group_id,
        "limit": limit,
        "since": since,
        "until": until,
    }
    if entity_uuid is not None:
        query += " AND (s.uuid = $uuid OR t.uuid = $uuid)"
        params["uuid"] = entity_uuid
    query += _FACT_TIME_FILTER + _FACT_RETURN
    query += " ORDER BY r.valid_at IS NULL, r.valid_at "
    query += "DESC" if descending else "ASC"
    query += " LIMIT $limit"

    records, _, _ = await driver.execute_query(
        query, **params
    )
    pending: list[tuple[Any, list[str]]] = []
    for record in records:
        properties = _record_value(record, "properties", {}) or {}
        raw_episodes = properties.get("episodes", []) if properties else []
        pending.append(
            (record, [str(episode) for episode in (raw_episodes or [])])
        )

    # Load every episode's evidence in one pass instead of one query per fact.
    episode_evidence: dict[str, dict[str, Any]] = {}
    all_episodes = [
        episode for _, episodes in pending for episode in episodes
    ]
    if all_episodes:
        for item in await _evidence_for_episodes(
            graphiti, conn, group_id, all_episodes
        ):
            episode_evidence[item["episode_uuid"]] = item

    facts = []
    for record, episodes in pending:
        facts.append(
            _fact_from_record(
                record,
                [episode_evidence[episode] for episode in episodes if episode in episode_evidence],
            )
        )
    return facts


async def entity_profile(
    graphiti,
    conn,
    group_id: str,
    name: str,
    limit: int = 50,
) -> dict[str, Any]:
    """Return an entity's roles, relationships, and cited evidence.

    The newest facts come first because a profile is about current
    relationships; ``truncated`` says whether older facts were left out.
    """
    entity = await find_entity(graphiti, group_id, name)
    if entity is None:
        return {
            "found": False,
            "name": name,
            "facts": [],
            "truncated": False,
        }
    facts = await _facts(
        graphiti,
        conn,
        group_id,
        limit + 1,
        entity_uuid=entity["uuid"],
        descending=True,
    )
    return {
        "found": True,
        "entity": entity,
        "facts": facts[:limit],
        "truncated": len(facts) > limit,
    }


async def entity_timeline(
    graphiti,
    conn,
    group_id: str,
    name: str | None = None,
    limit: int = 100,
    since: str | datetime | None = None,
    until: str | datetime | None = None,
) -> list[dict[str, Any]]:
    """Return facts in chronological order, optionally limited to one entity."""
    if isinstance(since, datetime):
        since_at = since
    else:
        since_at = parse_bound(since)
    if isinstance(until, datetime):
        until_at = until
    else:
        until_at = parse_bound(until, end_of_day=True)

    entity_uuid = None
    if name is not None and name.strip():
        entity = await find_entity(graphiti, group_id, name)
        if entity is None:
            return []
        entity_uuid = entity["uuid"]
    return await _facts(
        graphiti,
        conn,
        group_id,
        limit,
        entity_uuid=entity_uuid,
        since=since_at,
        until=until_at,
    )
