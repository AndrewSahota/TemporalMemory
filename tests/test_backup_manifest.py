import hashlib
import sqlite3

import pytest

from temporal_memory.backup import copy_sqlite, verify_sqlite, write_backup_manifest


def test_manifest_records_sqlite_integrity_and_files(tmp_path):
    db = tmp_path / "memory.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()
    dump = tmp_path / "neo4j.dump"
    dump.write_bytes(b"dump")
    manifest = write_backup_manifest(db, dump, tmp_path / "manifest.json")
    assert manifest["sqlite_integrity"] == "ok"
    assert manifest["files"]["memory.db"] > 0
    assert manifest["files"]["neo4j.dump"] == 4
    assert manifest["sha256"]["neo4j.dump"] == hashlib.sha256(b"dump").hexdigest()
    assert (tmp_path / "manifest.json").exists()


def test_manifest_refuses_corrupt_database(tmp_path):
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"this is not a sqlite database")
    dump = tmp_path / "neo4j.dump"
    dump.write_bytes(b"dump")
    with pytest.raises(RuntimeError, match="integrity"):
        write_backup_manifest(bad, dump, tmp_path / "manifest.json")
    assert not (tmp_path / "manifest.json").exists()


def test_copy_sqlite_creates_a_consistent_single_file_copy(tmp_path):
    source = tmp_path / "source.db"
    conn = sqlite3.connect(source)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (x)")
    conn.execute("INSERT INTO t VALUES ('kept')")
    conn.commit()
    conn.close()

    dest = tmp_path / "copied.db"
    copy_sqlite(source, dest)

    assert verify_sqlite(dest) == "ok"
    assert not (tmp_path / "copied.db-wal").exists()
    assert not (tmp_path / "copied.db-shm").exists()
    copied = sqlite3.connect(dest)
    try:
        assert copied.execute("SELECT x FROM t").fetchone()[0] == "kept"
    finally:
        copied.close()
