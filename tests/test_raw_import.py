import hashlib

from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db
from temporal_memory.ingest import import_raw_documents


def test_import_is_idempotent(tmp_path):
    raw = tmp_path / "inbox"
    raw.mkdir()
    (raw / "chat.txt").write_text("4/10/23, 9:16 AM - Bob: hi\n", encoding="utf-8")
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    first = import_raw_documents(conn, raw)
    second = import_raw_documents(conn, raw)
    assert first.documents == 1
    assert second.documents == 0
    assert second.skipped == 1


def test_changed_export_updates_hash_and_keeps_document_id(tmp_path):
    raw = tmp_path / "inbox"
    raw.mkdir()
    path = raw / "chat.txt"
    path.write_text("4/10/23, 9:16 AM - Bob: hi\n", encoding="utf-8")
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    assert import_raw_documents(conn, raw).documents == 1
    original = conn.execute(
        "SELECT id, sha256 FROM documents WHERE file_name='chat.txt'"
    ).fetchone()

    path.write_text("4/10/23, 9:17 AM - Bob: hello again\n", encoding="utf-8")
    report = import_raw_documents(conn, raw)

    assert report.documents == 0
    assert report.skipped == 0
    assert report.replaced == 1
    updated = conn.execute(
        "SELECT id, sha256 FROM documents WHERE file_name='chat.txt'"
    ).fetchone()
    assert updated["id"] == original["id"]
    assert updated["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert updated["sha256"] != original["sha256"]


def test_import_ignores_unsupported_files(tmp_path):
    raw = tmp_path / "inbox"
    raw.mkdir()
    (raw / "notes.pdf").write_bytes(b"not a chat export")
    (raw / "chat.txt").write_text("4/10/23, 9:16 AM - Bob: hi\n", encoding="utf-8")
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)
    assert import_raw_documents(conn, raw).documents == 1
