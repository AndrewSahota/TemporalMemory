"""Read-only graph explorer queries for the /api/graph endpoint.

Follows the same patterns as profile.py / query.py:
- Uses the existing Graphiti driver (no new writes)
- Reuses load_episode_evidence for citations
- Lets Neo4j failures propagate so the API can answer 503 instead of
  pretending the graph is empty; only missing evidence degrades locally.
"""
from __future__ import annotations

import logging
from typing import Any

from temporal_memory.graph.profile import (
    _evidence_for_episodes,
    _record_value,
    _timestamp,
    find_entity,
    parse_bound,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cypher
# ---------------------------------------------------------------------------

# Overview: rank candidate entities by degree within the requested window,
# then return the edges between them. The ranking must be filtered by group and
# date too, otherwise a narrow date range selects all-time hubs whose edges
# all fall outside the range and the page comes back empty. Edges are ordered
# by relationship uuid rather than valid_at: a chronological slice of the
# first N facts is dominated by a handful of hubs and renders as a hairball
# star, while a stable hash order samples the whole graph and lets the
# explorer show its breadth (types, clusters, long tail) within the same cap.
_OVERVIEW_QUERY = """\
MATCH (n:Entity)
WHERE n.group_id = $group_id
OPTIONAL MATCH (n)-[rel:RELATES_TO]-(:Entity)
WHERE rel.group_id = $group_id
  AND ($since IS NULL OR rel.valid_at >= $since)
  AND ($until IS NULL OR rel.valid_at <= $until)
WITH n, count(DISTINCT rel) AS deg
ORDER BY deg DESC, n.uuid
LIMIT $entity_limit
WITH collect(n.uuid) AS top_uuids
MATCH (s:Entity)-[r:RELATES_TO]->(t:Entity)
WHERE r.group_id = $group_id
  AND s.uuid IN top_uuids
  AND t.uuid IN top_uuids
  AND ($since IS NULL OR r.valid_at >= $since)
  AND ($until IS NULL OR r.valid_at <= $until)
RETURN s.uuid AS s_uuid, s.name AS s_name, labels(s) AS s_labels,
       s.summary AS s_summary, properties(s) AS s_props,
       t.uuid AS t_uuid, t.name AS t_name, labels(t) AS t_labels,
       t.summary AS t_summary, properties(t) AS t_props,
       r.uuid AS r_uuid, r.fact AS r_fact,
       r.valid_at AS r_valid_at, r.invalid_at AS r_invalid_at,
       properties(r) AS r_props
ORDER BY r.uuid
LIMIT $limit
"""

# Focal: BFS to `depth` hops from the focal entity resolved by find_entity
# (exact name/alias first, then partial), then all edges between the nodes
# discovered. Neo4j does not accept a parameter for a variable-length path
# bound, so `{depth}` is filled in from an int clamped to 1..3.
_FOCAL_QUERY_TEMPLATE = """\
MATCH (focal:Entity {uuid: $uuid})
WHERE focal.group_id = $group_id
MATCH path = (focal)-[:RELATES_TO*1..{depth}]-(neighbor:Entity)
WHERE ALL(r IN relationships(path) WHERE r.group_id = $group_id)
  AND ALL(r IN relationships(path)
         WHERE ($since IS NULL OR r.valid_at >= $since)
           AND ($until IS NULL OR r.valid_at <= $until))
WITH collect(DISTINCT neighbor.uuid) + [$uuid] AS node_uuids
MATCH (s:Entity)-[r:RELATES_TO]->(t:Entity)
WHERE r.group_id = $group_id
  AND s.uuid IN node_uuids
  AND t.uuid IN node_uuids
  AND ($since IS NULL OR r.valid_at >= $since)
  AND ($until IS NULL OR r.valid_at <= $until)
RETURN s.uuid AS s_uuid, s.name AS s_name, labels(s) AS s_labels,
       s.summary AS s_summary, properties(s) AS s_props,
       t.uuid AS t_uuid, t.name AS t_name, labels(t) AS t_labels,
       t.summary AS t_summary, properties(t) AS t_props,
       r.uuid AS r_uuid, r.fact AS r_fact,
       r.valid_at AS r_valid_at, r.invalid_at AS r_invalid_at,
       properties(r) AS r_props
ORDER BY r.valid_at, r.uuid
LIMIT $limit
"""


def _focal_query(depth: int) -> str:
    """Render the focal query with a literal hop bound.

    Neo4j's Cypher parser rejects a parameter inside a variable-length
    relationship pattern (`[:RELATES_TO*1..$depth]`). ``depth`` is clamped to
    1..3 before this is called, so a literal is safe to interpolate.
    """
    return _FOCAL_QUERY_TEMPLATE.replace("{depth}", str(int(depth)))


# ---------------------------------------------------------------------------
# Node / edge builders
# ---------------------------------------------------------------------------

def _node_from_row(
    uuid: str,
    name: str,
    labels_raw: list,
    summary: str | None,
    props: dict,
) -> dict[str, Any]:
    aliases = props.get("aliases") or []
    if not isinstance(aliases, list):
        aliases = [aliases]
    filtered_labels = sorted(
        str(label) for label in (labels_raw or []) if str(label) != "Entity"
    )
    return {
        "id": str(uuid or ""),
        "name": str(name or ""),
        "labels": filtered_labels,
        "summary": str(summary or ""),
        "aliases": [str(a) for a in aliases],
    }


def _node_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(entity.get("uuid") or ""),
        "name": str(entity.get("name") or ""),
        "labels": list(entity.get("labels") or []),
        "summary": str(entity.get("summary") or ""),
        "aliases": [str(alias) for alias in (entity.get("aliases") or [])],
    }


def _edge_from_row(
    r_uuid: str,
    s_uuid: str,
    t_uuid: str,
    fact: str | None,
    valid_at: Any,
    invalid_at: Any,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "id": str(r_uuid or ""),
        "source": str(s_uuid or ""),
        "target": str(t_uuid or ""),
        "fact": str(fact or ""),
        "valid_at": _timestamp(valid_at),
        "invalid_at": _timestamp(invalid_at),
        "evidence": [
            {
                "file_name": ev.get("file_name"),
                "timestamp": ev.get("timestamp"),
                "quote": ev.get("quote", ""),
                "message_ids": ev.get("message_ids", []),
            }
            for ev in evidence
        ],
    }


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

async def graph_explorer(
    graphiti,
    conn,
    group_id: str,
    *,
    name: str | None = None,
    depth: int = 2,
    limit: int = 150,
    since: str | None = None,
    until: str | None = None,
) -> dict[str, Any]:
    """Return {nodes, edges, truncated, found} for the graph explorer endpoint.

    - Blank *name*: highest-degree entity overview in the requested window,
      sampled across the whole graph rather than a single time slice.
    - Named *name*: BFS to *depth* hops from the resolved focal entity; the
      focal node is returned even when it has no edges in range.
    - ``found`` is False only when a named entity does not resolve.
    - Evidence comes from SQLite checkpoints; never invented.
    """
    depth = max(1, min(depth, 3))
    limit = max(1, min(limit, 500))

    since_at = parse_bound(since)
    until_at = parse_bound(until, end_of_day=True)

    driver = getattr(graphiti, "driver", None)
    if driver is None:
        return {"nodes": [], "edges": [], "truncated": False, "found": True}

    focal: dict[str, Any] | None = None
    if name and name.strip():
        # Same exact-then-partial resolution the profile page uses, so an
        # entity that resolves in /api/profile also resolves here.
        focal = await find_entity(graphiti, group_id, name.strip())
        if focal is None:
            return {"nodes": [], "edges": [], "truncated": False, "found": False}
        cypher = _focal_query(depth)
        params: dict[str, Any] = {
            "group_id": group_id,
            "uuid": focal["uuid"],
            "since": since_at,
            "until": until_at,
            "limit": limit + 1,
        }
    else:
        # Candidate pool for the overview: at least 200 highest-degree
        # entities so the sampled edges can reach the long tail; never fewer
        # than the requested limit.
        entity_limit = max(200, limit)
        cypher = _OVERVIEW_QUERY
        params = {
            "group_id": group_id,
            "entity_limit": entity_limit,
            "since": since_at,
            "until": until_at,
            "limit": limit + 1,
        }

    # Query failures (auth, Cypher, driver) propagate: the route turns them
    # into HTTP 503 so the page says "graph unavailable" rather than "empty".
    records, _, _ = await driver.execute_query(cypher, **params)

    nodes_by_uuid: dict[str, dict[str, Any]] = {}
    if focal is not None:
        focal_node = _node_from_entity(focal)
        nodes_by_uuid[focal_node["id"]] = focal_node

    raw_edges: list[tuple] = []  # (r_uuid, s_uuid, t_uuid, fact, valid_at, invalid_at, episodes)
    seen_edge_uuids: set[str] = set()

    for rec in records:
        s_uuid = str(_record_value(rec, "s_uuid") or "")
        t_uuid = str(_record_value(rec, "t_uuid") or "")
        r_uuid = str(_record_value(rec, "r_uuid") or "")

        if not s_uuid or not t_uuid:
            continue

        if s_uuid not in nodes_by_uuid:
            nodes_by_uuid[s_uuid] = _node_from_row(
                s_uuid,
                str(_record_value(rec, "s_name") or ""),
                list(_record_value(rec, "s_labels") or []),
                str(_record_value(rec, "s_summary") or ""),
                dict(_record_value(rec, "s_props") or {}),
            )
        if t_uuid not in nodes_by_uuid:
            nodes_by_uuid[t_uuid] = _node_from_row(
                t_uuid,
                str(_record_value(rec, "t_name") or ""),
                list(_record_value(rec, "t_labels") or []),
                str(_record_value(rec, "t_summary") or ""),
                dict(_record_value(rec, "t_props") or {}),
            )

        if r_uuid and r_uuid not in seen_edge_uuids:
            seen_edge_uuids.add(r_uuid)
            r_props = dict(_record_value(rec, "r_props") or {})
            episodes = [str(ep) for ep in (r_props.get("episodes") or [])]
            raw_edges.append((
                r_uuid, s_uuid, t_uuid,
                _record_value(rec, "r_fact"),
                _record_value(rec, "r_valid_at"),
                _record_value(rec, "r_invalid_at"),
                episodes,
            ))

    # Truncation is measured after edge de-duplication, not on raw rows.
    truncated = len(raw_edges) > limit
    raw_edges = raw_edges[:limit]

    kept_uuids: set[str] = set()
    for edge in raw_edges:
        kept_uuids.update((edge[1], edge[2]))
    if focal is not None:
        kept_uuids.add(str(focal["uuid"]))
    nodes = sorted(
        (node for uuid, node in nodes_by_uuid.items() if uuid in kept_uuids),
        key=lambda node: (node["name"].casefold(), node["id"]),
    )

    # ---- load all episode evidence in one pass -----------------------------
    all_episodes: list[str] = []
    for raw in raw_edges:
        all_episodes.extend(raw[6])

    episode_evidence: dict[str, dict[str, Any]] = {}
    if all_episodes:
        try:
            for ev in await _evidence_for_episodes(
                graphiti, conn, group_id, all_episodes
            ):
                episode_uuid = ev.get("episode_uuid", "")
                if episode_uuid:
                    episode_evidence[episode_uuid] = ev
        except Exception:  # noqa: BLE001 - citations may degrade, the graph may not
            logger.warning("graph explorer evidence load failed; returning no citations")

    edges: list[dict[str, Any]] = []
    for r_uuid, s_uuid, t_uuid, fact, valid_at, invalid_at, episodes in raw_edges:
        evidence = [episode_evidence[ep] for ep in episodes if ep in episode_evidence]
        edges.append(_edge_from_row(r_uuid, s_uuid, t_uuid, fact, valid_at, invalid_at, evidence))

    return {"nodes": nodes, "edges": edges, "truncated": truncated, "found": True}
