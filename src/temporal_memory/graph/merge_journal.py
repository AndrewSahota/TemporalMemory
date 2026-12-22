"""Pre-mutation journal for entity merges, so a merge can be undone exactly.

A merge rewires every edge of the alias node into the canonical node, folds
same-relation edges into one, rewrites the canonical node's summary/aliases and
deletes the alias node. Reconstructing that by hand is unreliable, so the full
state of both endpoints and every incident edge is written to disk *before* the
first mutation. :func:`undo_merge` replays it.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CAPTURE_NODES_QUERY = """
MATCH (n:Entity)
WHERE n.group_id = $group_id AND n.uuid IN $uuids
RETURN n.uuid AS uuid, labels(n) AS labels, properties(n) AS properties
"""

_CAPTURE_EDGES_QUERY = """
MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity)
WHERE r.group_id = $group_id AND (a.uuid IN $uuids OR b.uuid IN $uuids)
RETURN a.uuid AS source_uuid, b.uuid AS target_uuid, properties(r) AS properties
"""

_DELETE_INCIDENT_EDGES_QUERY = """
MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity)
WHERE r.group_id = $group_id AND (a.uuid IN $uuids OR b.uuid IN $uuids)
DELETE r
RETURN count(r) AS count
"""

_RESTORE_NODE_QUERY = """
MERGE (n:Entity {uuid: $uuid})
SET n = $properties
RETURN n.uuid AS uuid
"""

_ADD_LABEL_QUERY = (
    "MATCH (n:Entity {uuid: $uuid}) SET n:`__LABEL__` RETURN n.uuid AS uuid"
)

_CREATE_EDGE_QUERY = """
MATCH (a:Entity {uuid: $source_uuid})
MATCH (b:Entity {uuid: $target_uuid})
CREATE (a)-[r:RELATES_TO]->(b)
SET r = $properties
RETURN count(r) AS count
"""

_LABEL_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


def _get_driver(graphiti_or_driver: Any) -> Any:
    driver = getattr(graphiti_or_driver, "driver", None)
    if driver is not None:
        return driver
    if hasattr(graphiti_or_driver, "execute_query"):
        return graphiti_or_driver
    raise ValueError("Invalid graphiti or driver object; execute_query not available")


def _slug(value: Any) -> str:
    text = _SLUG_PATTERN.sub("_", str(value or "")).strip("_")
    return text[:60] or "unnamed"


async def capture_merge_state(
    graphiti_or_driver: Any, group_id: str, canon_uuid: str, alias_uuid: str
) -> dict[str, Any]:
    """Snapshot both endpoints and every edge incident to either of them."""
    driver = _get_driver(graphiti_or_driver)
    uuids = [canon_uuid, alias_uuid]
    nodes, _, _ = await driver.execute_query(
        _CAPTURE_NODES_QUERY, group_id=group_id, uuids=uuids
    )
    edges, _, _ = await driver.execute_query(
        _CAPTURE_EDGES_QUERY, group_id=group_id, uuids=uuids
    )
    by_uuid = {node["uuid"]: node for node in nodes or []}
    missing = [uuid for uuid in uuids if uuid not in by_uuid]
    if missing:
        raise ValueError(f"cannot journal merge: entity node not found: {missing}")

    def endpoint(uuid: str) -> dict[str, Any]:
        node = by_uuid[uuid]
        return {
            "uuid": uuid,
            "labels": list(node.get("labels") or []),
            "properties": dict(node.get("properties") or {}),
        }

    return {
        "created_at": datetime.now(UTC).isoformat(),
        "group_id": group_id,
        "canonical": endpoint(canon_uuid),
        "alias": endpoint(alias_uuid),
        "edges": [
            {
                "source_uuid": edge["source_uuid"],
                "target_uuid": edge["target_uuid"],
                "properties": dict(edge.get("properties") or {}),
            }
            for edge in edges or []
        ],
    }


def write_merge_journal(state: dict[str, Any], journal_dir: str | Path) -> Path:
    """Persist a captured merge state. Raises if the journal cannot be written."""
    directory = Path(journal_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    canon_name = (state.get("canonical") or {}).get("properties", {}).get("name")
    alias_name = (state.get("alias") or {}).get("properties", {}).get("name")
    path = directory / f"{stamp}-{_slug(canon_name)}-{_slug(alias_name)}.json"
    path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def read_journal(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_undo_plan(journal: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn a journal into an ordered list of restore operations."""
    canon_uuid = journal["canonical"]["uuid"]
    alias_uuid = journal["alias"]["uuid"]
    plan: list[dict[str, Any]] = [
        {"op": "delete_incident_edges", "uuids": [canon_uuid, alias_uuid]}
    ]
    for key in ("canonical", "alias"):
        node = journal[key]
        plan.append(
            {
                "op": "restore_node",
                "uuid": node["uuid"],
                "labels": list(node.get("labels") or []),
                "properties": dict(node.get("properties") or {}),
            }
        )
    for edge in journal.get("edges") or []:
        plan.append(
            {
                "op": "create_edge",
                "source_uuid": edge["source_uuid"],
                "target_uuid": edge["target_uuid"],
                "properties": dict(edge.get("properties") or {}),
            }
        )
    return plan


async def undo_merge(graphiti_or_driver: Any, journal_path: str | Path) -> dict[str, Any]:
    """Restore the graph state recorded in a merge journal.

    Undo merges newest-first: an older journal assumes the graph looked the way
    it did immediately after that merge.
    """
    driver = _get_driver(graphiti_or_driver)
    journal = read_journal(journal_path)
    group_id = journal["group_id"]
    deleted_edges = 0
    restored_nodes = 0
    restored_edges = 0

    for op in build_undo_plan(journal):
        if op["op"] == "delete_incident_edges":
            records, _, _ = await driver.execute_query(
                _DELETE_INCIDENT_EDGES_QUERY, group_id=group_id, uuids=op["uuids"]
            )
            deleted_edges = int((records or [{}])[0].get("count") or 0)
        elif op["op"] == "restore_node":
            await driver.execute_query(
                _RESTORE_NODE_QUERY, uuid=op["uuid"], properties=op["properties"]
            )
            for label in op["labels"]:
                if label == "Entity" or not _LABEL_PATTERN.match(label):
                    continue
                await driver.execute_query(
                    _ADD_LABEL_QUERY.replace("__LABEL__", label), uuid=op["uuid"]
                )
            restored_nodes += 1
        else:
            records, _, _ = await driver.execute_query(
                _CREATE_EDGE_QUERY,
                source_uuid=op["source_uuid"],
                target_uuid=op["target_uuid"],
                properties=op["properties"],
            )
            restored_edges += int((records or [{}])[0].get("count") or 0)

    return {
        "journal": str(Path(journal_path)),
        "group_id": group_id,
        "deleted_edges": deleted_edges,
        "restored_nodes": restored_nodes,
        "restored_edges": restored_edges,
    }
