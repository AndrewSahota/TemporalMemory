"""Entity merging and candidate suggestion engine for Neo4j / Graphiti."""
from __future__ import annotations

import difflib
import json
import logging
import re
from pathlib import Path
from typing import Any

from temporal_memory.graph.llm_client import parse_json_object
from temporal_memory.graph.merge_journal import (
    capture_merge_state,
    write_merge_journal,
)
from temporal_memory.graph.profile import _entity_from_record

logger = logging.getLogger(__name__)

_ENTITY_LOOKUP_QUERY = """
MATCH (n:Entity)
WHERE n.group_id = $group_id AND {condition}
RETURN n.uuid AS uuid, n.name AS name, labels(n) AS labels,
       n.summary AS summary, properties(n) AS properties
ORDER BY n.name
LIMIT 1
"""

_ALL_ENTITIES_WITH_NEIGHBORS_QUERY = """
MATCH (n:Entity)
WHERE n.group_id = $group_id
OPTIONAL MATCH (n)-[r:RELATES_TO]-(neighbor:Entity)
WHERE r.group_id = $group_id
RETURN n.uuid AS uuid, n.name AS name, properties(n)['aliases'] AS aliases,
       collect(DISTINCT neighbor.uuid) AS neighbor_uuids,
       count(DISTINCT r) AS degree
"""

_GET_INCOMING_EDGES_QUERY = """
MATCH (x:Entity)-[r:RELATES_TO]->(alias:Entity {uuid: $alias_uuid})
WHERE r.group_id = $group_id AND x.uuid <> $canon_uuid AND x.uuid <> $alias_uuid
RETURN x.uuid AS other_uuid, r.uuid AS alias_rel_uuid, r.name AS name,
       r.episodes AS episodes,
       r.valid_at AS valid_at, r.invalid_at AS invalid_at, r.fact AS fact,
       r.created_at AS created_at, r.expired_at AS expired_at,
       r.reference_time AS reference_time, properties(r) AS properties
"""

_GET_OUTGOING_EDGES_QUERY = """
MATCH (alias:Entity {uuid: $alias_uuid})-[r:RELATES_TO]->(y:Entity)
WHERE r.group_id = $group_id AND y.uuid <> $canon_uuid AND y.uuid <> $alias_uuid
RETURN y.uuid AS other_uuid, r.uuid AS alias_rel_uuid, r.name AS name,
       r.episodes AS episodes,
       r.valid_at AS valid_at, r.invalid_at AS invalid_at, r.fact AS fact,
       r.created_at AS created_at, r.expired_at AS expired_at,
       r.reference_time AS reference_time, properties(r) AS properties
"""

_GET_PARALLEL_INCOMING_QUERY = """
MATCH (x:Entity {uuid: $other_uuid})-[r:RELATES_TO]->(canon:Entity {uuid: $canon_uuid})
WHERE r.group_id = $group_id
RETURN r.uuid AS canon_rel_uuid, r.name AS name, r.episodes AS episodes,
       r.valid_at AS valid_at, r.invalid_at AS invalid_at, r.fact AS fact,
       r.created_at AS created_at, r.expired_at AS expired_at,
       r.reference_time AS reference_time, properties(r) AS properties
ORDER BY r.valid_at, r.uuid
"""

_GET_PARALLEL_OUTGOING_QUERY = """
MATCH (canon:Entity {uuid: $canon_uuid})-[r:RELATES_TO]->(y:Entity {uuid: $other_uuid})
WHERE r.group_id = $group_id
RETURN r.uuid AS canon_rel_uuid, r.name AS name, r.episodes AS episodes,
       r.valid_at AS valid_at, r.invalid_at AS invalid_at, r.fact AS fact,
       r.created_at AS created_at, r.expired_at AS expired_at,
       r.reference_time AS reference_time, properties(r) AS properties
ORDER BY r.valid_at, r.uuid
"""

_CONSOLIDATE_REL_QUERY = """
MATCH ()-[r:RELATES_TO {uuid: $rel_uuid}]->()
WHERE r.group_id = $group_id
SET r.episodes = $episodes,
    r.valid_at = $valid_at,
    r.invalid_at = $invalid_at,
    r.expired_at = $expired_at,
    r.reference_time = $reference_time,
    r.fact = $fact,
    r += $attributes,
    r.fact_embedding = coalesce($fact_embedding, r.fact_embedding)
RETURN r
"""

_REWIRE_SINGLE_INCOMING_QUERY = """
MATCH (x:Entity)-[r:RELATES_TO {uuid: $rel_uuid}]->(alias:Entity)
WHERE r.group_id = $group_id
MATCH (canon:Entity {uuid: $canon_uuid})
WHERE canon.group_id = $group_id
CREATE (x)-[r2:RELATES_TO]->(canon)
SET r2 = properties(r)
WITH r, r2
DELETE r
RETURN count(r2) AS count
"""

_REWIRE_SINGLE_OUTGOING_QUERY = """
MATCH (alias:Entity)-[r:RELATES_TO {uuid: $rel_uuid}]->(y:Entity)
WHERE r.group_id = $group_id
MATCH (canon:Entity {uuid: $canon_uuid})
WHERE canon.group_id = $group_id
CREATE (canon)-[r2:RELATES_TO]->(y)
SET r2 = properties(r)
WITH r, r2
DELETE r
RETURN count(r2) AS count
"""

_DELETE_SINGLE_REL_QUERY = """
MATCH ()-[r:RELATES_TO {uuid: $rel_uuid}]->()
WHERE r.group_id = $group_id
DELETE r
RETURN count(r) AS count
"""

_DELETE_INTER_EDGES_QUERY = """
MATCH (alias:Entity {uuid: $alias_uuid})-[r:RELATES_TO]-(canon:Entity {uuid: $canon_uuid})
WHERE r.group_id = $group_id
DELETE r
RETURN count(r) AS count
"""

_UPDATE_CANONICAL_ALIASES_QUERY = """
MATCH (canon:Entity {uuid: $canon_uuid})
WHERE canon.group_id = $group_id
SET canon.aliases = $aliases
RETURN canon
"""

_UPDATE_CANONICAL_NODE_QUERY = """
MATCH (canon:Entity {uuid: $canon_uuid})
WHERE canon.group_id = $group_id
SET canon.summary = $summary,
    canon.role = $role,
    canon += $attributes
RETURN canon
"""

_UPDATE_CANONICAL_EMBEDDING_QUERY = """
MATCH (canon:Entity {uuid: $canon_uuid})
WHERE canon.group_id = $group_id
SET canon.name_embedding = $embedding
RETURN canon
"""

# Properties owned by the storage layer; never merged as custom attributes.
_NODE_INTERNAL_KEYS = {
    "uuid",
    "name",
    "labels",
    "name_embedding",
    "group_id",
    "summary",
    "role",
    "aliases",
    "created_at",
}

# Edge properties with dedicated semantics; everything else is a custom attribute.
_EDGE_INTERNAL_KEYS = {
    "uuid",
    "name",
    "fact",
    "fact_embedding",
    "episodes",
    "group_id",
    "created_at",
    "expired_at",
    "valid_at",
    "invalid_at",
    "reference_time",
}

_SYNTHESIS_SYSTEM_PROMPT = (
    "You merge duplicate entity records from a personal-memory knowledge graph. "
    "Combine both records into one accurate profile without inventing details. "
    "Reply with JSON only: "
    '{"summary": string, "role": string|null, "attributes": object}.'
)

_DETACH_DELETE_ALIAS_QUERY = """
MATCH (alias:Entity {uuid: $alias_uuid})
WHERE alias.group_id = $group_id
DETACH DELETE alias
RETURN count(alias) AS count
"""


def _get_driver(graphiti_or_driver: Any) -> Any:
    driver = getattr(graphiti_or_driver, "driver", None)
    if driver is not None:
        return driver
    if hasattr(graphiti_or_driver, "execute_query"):
        return graphiti_or_driver
    raise ValueError("Invalid graphiti or driver object; execute_query not available")


_NAME_ONLY = "toLower(n.name) = toLower($name)"


async def _resolve_entity(
    driver: Any, group_id: str, name: str
) -> dict[str, Any] | None:
    """Resolve a node by its own name.

    Alias matches are deliberately excluded: a merge deletes the resolved node, so
    a name that only exists as someone else's alias must not select that someone
    else. (Doing so previously merged a hub into one of its own duplicates.)
    """
    if not name or not name.strip():
        return None
    records, _, _ = await driver.execute_query(
        _ENTITY_LOOKUP_QUERY.format(condition=_NAME_ONLY),
        group_id=group_id,
        name=name.strip(),
    )
    if records:
        return _entity_from_record(records[0])
    return None


def _clean_string(s: str) -> str:
    """Normalize string for token-based comparison."""
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def _compute_string_similarity(name1: str, name2: str) -> float:
    """Compute combined string similarity using SequenceMatcher and token sort."""
    if not name1 or not name2:
        return 0.0
    n1 = name1.strip().casefold()
    n2 = name2.strip().casefold()
    if n1 == n2:
        return 1.0

    # Direct difflib ratio
    seq_ratio = difflib.SequenceMatcher(None, n1, n2).ratio()

    # Substring containment boost
    c1 = _clean_string(name1)
    c2 = _clean_string(name2)
    sub_score = 0.0
    if c1 and c2:
        if c1 == c2:
            return 1.0
        if c1 in c2 or c2 in c1:
            shorter = min(len(c1), len(c2))
            longer = max(len(c1), len(c2))
            if longer > 0:
                sub_score = shorter / longer

    # Token sort ratio
    t1 = " ".join(sorted(c1.split()))
    t2 = " ".join(sorted(c2.split()))
    token_ratio = difflib.SequenceMatcher(None, t1, t2).ratio()

    return max(seq_ratio, token_ratio, sub_score)


def _merge_episodes(episodes1: Any, episodes2: Any) -> list[str]:
    res: list[str] = []
    seen = set()
    for ep_list in (episodes1, episodes2):
        if not ep_list:
            continue
        if isinstance(ep_list, str):
            ep_list = [ep_list]
        for ep in ep_list:
            if ep and str(ep) not in seen:
                seen.add(str(ep))
                res.append(str(ep))
    return res


def _merge_timestamps(
    v1: Any, v2: Any, inv1: Any, inv2: Any
) -> tuple[Any, Any]:
    # valid_at: earliest timestamp
    valid_at = None
    if v1 is not None and v2 is not None:
        valid_at = min(v1, v2)
    else:
        valid_at = v1 if v1 is not None else v2

    # invalid_at: None if either is None (ongoing), else max
    invalid_at = None
    if inv1 is None or inv2 is None:
        invalid_at = None
    else:
        invalid_at = max(inv1, inv2)

    return valid_at, invalid_at


def _merge_facts(f1: Any, f2: Any) -> str:
    s1 = str(f1 or "").strip()
    s2 = str(f2 or "").strip()
    if not s1:
        return s2
    if not s2:
        return s1
    if s1.casefold() == s2.casefold():
        return s1
    return f"{s1}; {s2}"


def _custom_attributes(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in (entity.get("attributes") or {}).items()
        if str(key) not in _NODE_INTERNAL_KEYS
    }


def _custom_edge_attributes(properties: Any) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in (properties or {}).items()
        if str(key) not in _EDGE_INTERNAL_KEYS and value is not None
    }


def _sanitize_value(value: Any) -> Any:
    """Keep Neo4j-storable scalars; stringify nested structures."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            return value
        if all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in value
        ):
            return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _sanitize_attributes(attributes: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): _sanitize_value(value)
        for key, value in attributes.items()
        if value is not None
    }


def _merge_optional_min(a: Any, b: Any) -> Any:
    """Earliest non-null timestamp, or None when both are null."""
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _merge_expiry(a: Any, b: Any) -> Any:
    """Null while either edge is live; otherwise the later expiry."""
    if a is None or b is None:
        return None
    return max(a, b)


def _fallback_properties(
    canon_entity: dict[str, Any], alias_entity: dict[str, Any]
) -> dict[str, Any]:
    """Union properties when no LLM is available or synthesis fails."""
    summaries = [
        str(canon_entity.get("summary") or "").strip(),
        str(alias_entity.get("summary") or "").strip(),
    ]
    summary = "\n\n".join(part for part in summaries if part)
    role = canon_entity.get("role") or alias_entity.get("role")
    attributes = {
        **_custom_attributes(alias_entity),
        **_custom_attributes(canon_entity),
    }
    return {"summary": summary, "role": role, "attributes": attributes}


def _validated_synthesis(payload: dict[str, Any]) -> dict[str, Any] | None:
    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return None
    role = payload.get("role")
    if role is not None and not isinstance(role, str):
        return None
    attributes = payload.get("attributes") or {}
    if not isinstance(attributes, dict):
        return None
    cleaned = _sanitize_attributes(
        {
            str(key): value
            for key, value in attributes.items()
            if str(key) not in _NODE_INTERNAL_KEYS
        }
    )
    return {"summary": summary.strip(), "role": role, "attributes": cleaned}


async def _synthesize_properties(
    llm: Any,
    canon_entity: dict[str, Any],
    alias_entity: dict[str, Any],
    *,
    char_threshold: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Return merged node properties and why they were produced that way."""
    if llm is None:
        return _fallback_properties(canon_entity, alias_entity), "no_llm"

    if char_threshold is not None:
        combined = len(str(canon_entity.get("summary") or "").strip()) + len(
            str(alias_entity.get("summary") or "").strip()
        )
        if combined < char_threshold:
            return _fallback_properties(canon_entity, alias_entity), "below_threshold"

    payload = {
        "canonical": {
            "name": canon_entity.get("name"),
            "summary": canon_entity.get("summary"),
            "role": canon_entity.get("role"),
            "aliases": canon_entity.get("aliases") or [],
            "attributes": _custom_attributes(canon_entity),
        },
        "duplicate": {
            "name": alias_entity.get("name"),
            "summary": alias_entity.get("summary"),
            "role": alias_entity.get("role"),
            "aliases": alias_entity.get("aliases") or [],
            "attributes": _custom_attributes(alias_entity),
        },
    }
    try:
        raw = await llm.complete(
            [
                {"role": "system", "content": _SYNTHESIS_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False, default=str),
                },
            ],
            max_tokens=800,
            temperature=0.0,
        )
        parsed = _validated_synthesis(parse_json_object(raw))
    except Exception:  # merging must survive a provider outage
        logger.warning("entity synthesis failed; using concatenated fallback", exc_info=True)
        parsed = None

    if parsed is None:
        return _fallback_properties(canon_entity, alias_entity), "failed"
    # Keep a known role when the model omits or blanks it.
    parsed["role"] = (
        parsed["role"] or canon_entity.get("role") or alias_entity.get("role")
    )
    # Keep attributes the model omitted instead of dropping alias knowledge.
    merged_attributes = _sanitize_attributes(
        {
            **_custom_attributes(alias_entity),
            **_custom_attributes(canon_entity),
            **parsed["attributes"],
        }
    )
    parsed["attributes"] = merged_attributes
    return parsed, "llm"


async def _embed_name(embedder: Any, name: str) -> list[float]:
    """Embed a canonical name through either Graphiti or app embedder clients."""
    creator = getattr(embedder, "create", None)
    if creator is not None:
        vector = await creator(name)
    else:
        vectors = await embedder.embed([name], input_type="document")
        vector = vectors[0]
    return [float(value) for value in vector]


async def _consolidate_and_rewire_edges(
    driver: Any,
    group_id: str,
    canon_uuid: str,
    alias_uuid: str,
    embedder: Any = None,
) -> tuple[int, int, int, int]:
    """Process incoming and outgoing edges of the alias entity.

    Edges whose other endpoint already has an edge of the same relation name on
    the canonical node are merged into one edge; all other edges are rewired.

    Returns:
        (rewired_incoming, consolidated_incoming, rewired_outgoing, consolidated_outgoing)
    """
    # 1. Incoming edges (x)->(alias)
    in_records, _, _ = await driver.execute_query(
        _GET_INCOMING_EDGES_QUERY,
        group_id=group_id,
        alias_uuid=alias_uuid,
        canon_uuid=canon_uuid,
    )
    rewired_in, consolidated_in = await _process_edges(
        driver,
        group_id,
        canon_uuid,
        embedder,
        in_records,
        _GET_PARALLEL_INCOMING_QUERY,
        _REWIRE_SINGLE_INCOMING_QUERY,
    )

    # 2. Outgoing edges (alias)->(y)
    out_records, _, _ = await driver.execute_query(
        _GET_OUTGOING_EDGES_QUERY,
        group_id=group_id,
        alias_uuid=alias_uuid,
        canon_uuid=canon_uuid,
    )
    rewired_out, consolidated_out = await _process_edges(
        driver,
        group_id,
        canon_uuid,
        embedder,
        out_records,
        _GET_PARALLEL_OUTGOING_QUERY,
        _REWIRE_SINGLE_OUTGOING_QUERY,
    )

    return rewired_in, consolidated_in, rewired_out, consolidated_out


async def _process_edges(
    driver: Any,
    group_id: str,
    canon_uuid: str,
    embedder: Any,
    records: Any,
    parallel_query: str,
    rewire_query: str,
) -> tuple[int, int]:
    """Merge same-relation alias edges into canonical edges, rewire the rest."""
    rewired = 0
    consolidated = 0

    for rec in records or []:
        other_uuid = rec["other_uuid"]
        alias_rel_uuid = rec["alias_rel_uuid"]
        parallels, _, _ = await driver.execute_query(
            parallel_query,
            group_id=group_id,
            canon_uuid=canon_uuid,
            other_uuid=other_uuid,
        )
        # Different relation names are distinct facts; keep them as separate edges.
        matches = [
            par for par in (parallels or []) if par.get("name") == rec.get("name")
        ]
        if not matches:
            await driver.execute_query(
                rewire_query,
                group_id=group_id,
                rel_uuid=alias_rel_uuid,
                canon_uuid=canon_uuid,
            )
            rewired += 1
            continue

        target = matches[0]
        episodes = _merge_episodes(target.get("episodes"), rec.get("episodes"))
        valid_at, invalid_at = _merge_timestamps(
            target.get("valid_at"),
            rec.get("valid_at"),
            target.get("invalid_at"),
            rec.get("invalid_at"),
        )
        expired_at = _merge_expiry(
            target.get("expired_at"), rec.get("expired_at")
        )
        reference_time = _merge_optional_min(
            target.get("reference_time"), rec.get("reference_time")
        )
        created_at = _merge_optional_min(
            target.get("created_at"), rec.get("created_at")
        )
        attributes = {
            **_custom_edge_attributes(target.get("properties")),
            **_custom_edge_attributes(rec.get("properties")),
        }
        fact = _merge_facts(target.get("fact"), rec.get("fact"))

        # Collapse any pre-existing canonical duplicates of this relation.
        for extra in matches[1:]:
            episodes = _merge_episodes(episodes, extra.get("episodes"))
            valid_at, invalid_at = _merge_timestamps(
                valid_at,
                extra.get("valid_at"),
                invalid_at,
                extra.get("invalid_at"),
            )
            expired_at = _merge_expiry(expired_at, extra.get("expired_at"))
            reference_time = _merge_optional_min(
                reference_time, extra.get("reference_time")
            )
            created_at = _merge_optional_min(
                created_at, extra.get("created_at")
            )
            attributes = {
                **attributes,
                **_custom_edge_attributes(extra.get("properties")),
            }
            fact = _merge_facts(fact, extra.get("fact"))

        fact_embedding = None
        if embedder is not None and fact != str(target.get("fact") or "").strip():
            try:
                fact_embedding = await _embed_name(embedder, fact)
            except Exception:  # stale embedding is better than a failed merge
                logger.warning("could not refresh fact embedding", exc_info=True)

        await driver.execute_query(
            _CONSOLIDATE_REL_QUERY,
            group_id=group_id,
            rel_uuid=target["canon_rel_uuid"],
            episodes=episodes,
            valid_at=valid_at,
            invalid_at=invalid_at,
            expired_at=expired_at,
            reference_time=reference_time,
            fact=fact,
            attributes=_sanitize_attributes(attributes),
            fact_embedding=fact_embedding,
        )
        for extra in matches[1:]:
            await driver.execute_query(
                _DELETE_SINGLE_REL_QUERY,
                group_id=group_id,
                rel_uuid=extra["canon_rel_uuid"],
            )
        await driver.execute_query(
            _DELETE_SINGLE_REL_QUERY,
            group_id=group_id,
            rel_uuid=alias_rel_uuid,
        )
        consolidated += 1

    return rewired, consolidated


async def merge_entities(
    graphiti_or_driver: Any,
    group_id: str,
    canonical_name: str,
    alias_name: str,
    llm: Any = None,
    embedder: Any = None,
    journal_dir: str | Path | None = None,
    summary_char_threshold: int | None = None,
) -> dict[str, Any]:
    """Merge an alias entity into a canonical entity.

    Resolves both entities, validates them, journals the pre-merge state,
    rewires and consolidates incoming and outgoing RELATES_TO edges,
    synthesizes or unions node properties, refreshes the canonical name
    embedding when an embedder is supplied, and DETACH DELETEs the alias node.

    ``journal_dir`` enables an exact undo. The journal is written before the
    first mutation, so a failed write aborts the merge with nothing changed.
    ``summary_char_threshold`` skips the LLM for short, cheap merges.
    """
    driver = _get_driver(graphiti_or_driver)

    canon_entity = await _resolve_entity(
        driver, group_id, canonical_name
    )
    if canon_entity is None:
        raise ValueError(f"Canonical entity not found: {canonical_name!r}")

    alias_entity = await _resolve_entity(
        driver, group_id, alias_name
    )
    if alias_entity is None:
        raise ValueError(f"Alias entity not found: {alias_name!r}")

    canon_uuid = canon_entity["uuid"]
    alias_uuid = alias_entity["uuid"]

    if canon_uuid == alias_uuid:
        raise ValueError(f"cannot merge entity with itself: {canonical_name!r}")

    # 0. Journal the exact pre-merge state before anything is mutated.
    journal_path: Path | None = None
    if journal_dir is not None:
        state = await capture_merge_state(driver, group_id, canon_uuid, alias_uuid)
        journal_path = write_merge_journal(state, journal_dir)

    # 1. Delete direct relationships between alias and canon first
    await driver.execute_query(
        _DELETE_INTER_EDGES_QUERY,
        group_id=group_id,
        alias_uuid=alias_uuid,
        canon_uuid=canon_uuid,
    )

    # 2. Consolidate and rewire edges
    (
        rewired_incoming,
        consolidated_incoming,
        rewired_outgoing,
        consolidated_outgoing,
    ) = await _consolidate_and_rewire_edges(
        driver, group_id, canon_uuid, alias_uuid, embedder=embedder
    )

    # 4. Merge aliases
    # Rule: canon.aliases + [alias.name] + alias.aliases, deduplicate, remove canon.name
    existing_aliases = canon_entity.get("aliases") or []
    alias_name_val = alias_entity.get("name") or alias_name
    alias_node_aliases = alias_entity.get("aliases") or []

    combined_aliases_raw = list(existing_aliases) + [alias_name_val] + list(alias_node_aliases)
    # Deduplicate while preserving order, remove canonical name (case-insensitive or exact)
    canon_name_val = canon_entity.get("name") or canonical_name
    deduped_aliases: list[str] = []
    seen = {canon_name_val.casefold()}
    for a in combined_aliases_raw:
        if a and isinstance(a, str):
            folded = a.strip().casefold()
            if folded and folded not in seen:
                seen.add(folded)
                deduped_aliases.append(a.strip())

    await driver.execute_query(
        _UPDATE_CANONICAL_ALIASES_QUERY,
        group_id=group_id,
        canon_uuid=canon_uuid,
        aliases=deduped_aliases,
    )

    # 5. Synthesize (or union) node properties and persist them.
    merged_properties, synthesis_reason = await _synthesize_properties(
        llm,
        canon_entity,
        alias_entity,
        char_threshold=summary_char_threshold,
    )
    await driver.execute_query(
        _UPDATE_CANONICAL_NODE_QUERY,
        group_id=group_id,
        canon_uuid=canon_uuid,
        summary=merged_properties["summary"],
        role=merged_properties["role"],
        attributes=merged_properties["attributes"],
    )

    # 6. Refresh the canonical embedding so semantic lookup tracks the kept name.
    embedding_refreshed = False
    if embedder is not None:
        try:
            embedding = await _embed_name(embedder, canon_name_val)
            await driver.execute_query(
                _UPDATE_CANONICAL_EMBEDDING_QUERY,
                group_id=group_id,
                canon_uuid=canon_uuid,
                embedding=list(embedding),
            )
            embedding_refreshed = True
        except Exception:  # merge itself already succeeded
            logger.warning("could not refresh canonical embedding", exc_info=True)

    # 7. Detach delete alias node
    await driver.execute_query(
        _DETACH_DELETE_ALIAS_QUERY,
        group_id=group_id,
        alias_uuid=alias_uuid,
    )
    deleted_alias = True

    return {
        "canonical": {
            "uuid": canon_uuid,
            "name": canon_name_val,
            "aliases": deduped_aliases,
            "summary": merged_properties["summary"],
            "role": merged_properties["role"],
            "attributes": merged_properties["attributes"],
        },
        "alias": {
            "uuid": alias_uuid,
            "name": alias_name_val,
        },
        "synthesized": synthesis_reason == "llm",
        "synthesis_reason": synthesis_reason,
        "embedding_refreshed": embedding_refreshed,
        "rewired_incoming": rewired_incoming,
        "consolidated_incoming": consolidated_incoming,
        "rewired_outgoing": rewired_outgoing,
        "consolidated_outgoing": consolidated_outgoing,
        "deleted_alias": deleted_alias,
        "journal": str(journal_path) if journal_path is not None else None,
    }


_RELATIONAL_PATTERN = re.compile(r"'s\b", re.IGNORECASE)

# A name ending in one of these describes a relation or an attribute of
# something else, never an identity of its own.
_RELATIONAL_TAIL_WORDS = {
    "mom", "dad", "mother", "father", "brother", "sister", "parents", "cousin",
    "friend", "girlfriend", "boyfriend", "ex", "ex-girlfriend", "ex-boyfriend",
    "house", "home", "phone", "money", "debt", "exam", "class", "classmate",
    "hair", "poster", "posters", "birthday", "paper", "date", "story", "id",
    "dp", "chat", "call", "tuition", "match", "group", "photo", "number",
}


def _is_relational_name(name: str) -> bool:
    """True for relations and attributes (``X's dad``, ``X's phone``)."""
    if _RELATIONAL_PATTERN.search(name):
        return True
    tokens = re.split(r"[\s\-]+", name.casefold().strip())
    return bool(tokens) and tokens[-1] in _RELATIONAL_TAIL_WORDS


async def find_merge_conflicts(
    graphiti_or_driver: Any,
    group_id: str,
    similarity_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Report places where the graph contradicts itself about identity.

    Two kinds of row:

    - ``alias``: a node lists an alias that is another live node's name. The
      graph is claiming two nodes are the same person. Usually the alias is the
      mistake, so the action is ``drop_alias``.
    - ``name``: two names are similar and share neighbours. Only *names* are
      scored; aliases are never used as evidence, because they are LLM guesses.

    Each row carries what a human needs to decide: both degrees, shared
    neighbours and the name similarity. Alias rows sort first.
    """
    driver = _get_driver(graphiti_or_driver)
    records, _, _ = await driver.execute_query(
        _ALL_ENTITIES_WITH_NEIGHBORS_QUERY,
        group_id=group_id,
    )
    if not records:
        return []

    entities: list[dict[str, Any]] = []
    for r in records:
        aliases = r["aliases"] or []
        if not isinstance(aliases, list):
            aliases = [aliases]
        entities.append(
            {
                "uuid": r["uuid"],
                "name": r["name"] or "",
                "aliases": [str(a) for a in aliases if a],
                "neighbor_uuids": set(r["neighbor_uuids"] or []),
                "degree": int(r["degree"] or 0),
            }
        )

    by_name = {e["name"].strip().casefold(): e for e in entities if e["name"].strip()}
    rows: list[dict[str, Any]] = []
    paired: set[frozenset[str]] = set()

    # 1. Alias claims that point at a different live node.
    for entity in entities:
        for alias in entity["aliases"]:
            target = by_name.get(alias.strip().casefold())
            if target is None or target["uuid"] == entity["uuid"]:
                continue
            paired.add(frozenset((entity["uuid"], target["uuid"])))
            rows.append(
                {
                    "kind": "alias",
                    "subject": entity["name"],
                    "other": target["name"],
                    "alias": alias,
                    "degrees": (entity["degree"], target["degree"]),
                    "shared_neighbors": len(
                        entity["neighbor_uuids"] & target["neighbor_uuids"]
                    ),
                    "score": None,
                    "action": "drop_alias",
                }
            )

    # 2. Name-only similarity, skipping relations/attributes and any pair
    #    already reported as an alias conflict.
    for i, e1 in enumerate(entities):
        if _is_relational_name(e1["name"]):
            continue
        for e2 in entities[i + 1 :]:
            if _is_relational_name(e2["name"]):
                continue
            if frozenset((e1["uuid"], e2["uuid"])) in paired:
                continue
            similarity = _compute_string_similarity(e1["name"], e2["name"])
            if similarity < similarity_threshold:
                continue
            rows.append(
                {
                    "kind": "name",
                    "subject": e1["name"],
                    "other": e2["name"],
                    "alias": None,
                    "degrees": (e1["degree"], e2["degree"]),
                    "shared_neighbors": len(
                        e1["neighbor_uuids"] & e2["neighbor_uuids"]
                    ),
                    "score": round(similarity, 3),
                    "action": "review",
                }
            )

    rows.sort(
        key=lambda row: (0 if row["kind"] == "alias" else 1, -(row["score"] or 0.0))
    )
    return rows
