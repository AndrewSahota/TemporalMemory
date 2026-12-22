from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = db_path.resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def verify_sqlite(db_path: Path) -> str:
    """Return ``ok`` or the integrity-check errors. The database is opened read-only."""
    db_path = Path(db_path)
    try:
        conn = _connect_readonly(db_path)
    except sqlite3.Error as error:
        return f"error: {error}"
    try:
        rows = [
            str(row[0]) for row in conn.execute("PRAGMA integrity_check").fetchall()
        ]
    except sqlite3.Error as error:
        return f"error: {error}"
    finally:
        conn.close()

    if rows == ["ok"]:
        return "ok"
    return "; ".join(rows) if rows else "error: integrity_check returned no result"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_sqlite(db_path: Path, dest_path: Path) -> None:
    """Copy a SQLite database with the backup API, then verify the copy."""
    db_path = Path(db_path)
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        Path(str(dest_path) + suffix).unlink(missing_ok=True)

    source = _connect_readonly(db_path)
    dest = sqlite3.connect(dest_path)
    try:
        source.backup(dest)
        dest.commit()
        # Force a single-file backup. A WAL source would otherwise leave -wal/-shm
        # sidecars next to the copy, which are easy to lose when zipping.
        dest.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        dest.execute("PRAGMA journal_mode=DELETE")
        dest.commit()
    finally:
        dest.close()
        source.close()

    integrity = verify_sqlite(dest_path)
    if integrity != "ok":
        raise RuntimeError(f"copied SQLite database failed integrity check: {integrity}")
    for suffix in ("-wal", "-shm"):
        Path(str(dest_path) + suffix).unlink(missing_ok=True)


def write_backup_manifest(
    db_path: Path, neo4j_dump_path: Path, out_path: Path
) -> dict[str, Any]:
    """Write sizes and hashes for a verified SQLite database and Neo4j dump."""
    db_path = Path(db_path)
    neo4j_dump_path = Path(neo4j_dump_path)
    out_path = Path(out_path)

    integrity = verify_sqlite(db_path)
    if integrity != "ok":
        raise RuntimeError(f"SQLite integrity check failed: {integrity}")

    files = {
        db_path.name: db_path.stat().st_size,
        neo4j_dump_path.name: neo4j_dump_path.stat().st_size,
    }
    hashes = {
        db_path.name: _sha256(db_path),
        neo4j_dump_path.name: _sha256(neo4j_dump_path),
    }
    manifest: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "sqlite_integrity": integrity,
        "files": files,
        "sha256": hashes,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
