from __future__ import annotations

from typer.testing import CliRunner

from temporal_memory.cli import _load_prototype_chunks, app
from temporal_memory.config import Settings
from temporal_memory.db import connect, init_db

runner = CliRunner()


def _seed_conn(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "m.db"))
    init_db(conn)

    def add_document(document_id: str, file_name: str, chunk_count: int) -> None:
        conn.execute(
            "INSERT INTO documents (id, file_name, source_type, sha256, raw_path, imported_at, metadata_json) VALUES (?,?,?,?,?,?,?)",
            (document_id, file_name, "whatsapp", "hash", file_name, "now", "{}"),
        )
        for index in range(chunk_count):
            message_id = f"{document_id}-m{index}"
            sent_at = f"2023-10-{index + 1:02d}T09:16:00+00:00"
            conn.execute(
                "INSERT INTO messages VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    message_id, document_id, "chat", "A", sent_at,
                    f"message {index}", "", index, 0, "{}",
                ),
            )
            conn.execute(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    f"{document_id}-c{index}", document_id, "chat",
                    message_id, message_id, sent_at, sent_at,
                    f"[{sent_at[:10]} 09:16] A: message {index}", 5, "now",
                ),
            )
        conn.commit()

    add_document("d-small", "small.txt", 2)
    add_document("d-big", "big.txt", 5)
    return conn


def test_prototype_sample_prefers_the_smallest_export(tmp_path):
    conn = _seed_conn(tmp_path)

    chunks, file_names = _load_prototype_chunks(conn, 4)

    assert [chunk.id for chunk in chunks] == [
        "d-small-c0", "d-small-c1", "d-big-c0", "d-big-c1",
    ]
    assert file_names == {"d-small": "small.txt", "d-big": "big.txt"}


def test_prototype_sample_takes_everything_when_the_archive_is_small(tmp_path):
    conn = _seed_conn(tmp_path)

    chunks, file_names = _load_prototype_chunks(conn, 43)

    assert len(chunks) == 7
    assert set(file_names) == {"d-small", "d-big"}


def test_prototype_sample_works_on_an_empty_archive(tmp_path):
    conn = connect(Settings(_env_file=None, db_path=tmp_path / "empty.db"))
    init_db(conn)

    assert _load_prototype_chunks(conn, 43) == ([], {})


def test_prototype_sample_skips_cutoff_excluded_chunks(tmp_path):
    conn = _seed_conn(tmp_path)
    conn.execute(
        "UPDATE documents SET extraction_cutoff = '9999-12-31' "
        "WHERE file_name = 'small.txt'"
    )
    conn.commit()

    chunks, file_names = _load_prototype_chunks(conn, 10)

    assert [chunk.id for chunk in chunks] == [f"d-big-c{i}" for i in range(5)]
    assert set(file_names.values()) == {"big.txt"}


def test_prototype_sample_rejects_a_non_positive_limit(tmp_path):
    conn = _seed_conn(tmp_path)

    assert _load_prototype_chunks(conn, 0) == ([], {})


def _use_seeded_db(monkeypatch, tmp_path):
    _seed_conn(tmp_path).close()
    settings = Settings(_env_file=None, db_path=tmp_path / "m.db")
    monkeypatch.setattr("temporal_memory.cli.get_settings", lambda: settings)


def test_merge_entities_cli_passes_clients_and_reports_consolidation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    captured = {}

    async def fake_merge(
        graph,
        group_id,
        canonical_name,
        alias_name,
        llm=None,
        embedder=None,
        journal_dir=None,
        summary_char_threshold=None,
    ):
        captured.update(llm=llm, embedder=embedder)
        return {
            "canonical": {"uuid": "u1", "name": canonical_name, "aliases": ["Virat"], "summary": "merged", "role": "cricketer", "attributes": {}},
            "alias": {"uuid": "u2", "name": alias_name},
            "synthesized": True,
            "embedding_refreshed": True,
            "rewired_incoming": 2,
            "consolidated_incoming": 1,
            "rewired_outgoing": 0,
            "consolidated_outgoing": 0,
            "deleted_alias": True,
        }

    async def fake_close(graph):
        return None

    monkeypatch.setattr("temporal_memory.cli.build_graphiti", lambda settings: object())
    monkeypatch.setattr("temporal_memory.cli.close_graphiti", fake_close)
    monkeypatch.setattr("temporal_memory.cli.merge_entities", fake_merge)
    monkeypatch.setattr(
        "temporal_memory.cli.CloudChatClient",
        lambda settings: SimpleNamespace(name="chat"),
        raising=False,
    )
    monkeypatch.setattr(
        "temporal_memory.cli.build_embedding_client",
        lambda settings: SimpleNamespace(name="embedder"),
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["merge-entities", "--canonical", "Virat Kohli", "--alias", "Virat"],
        env={"TM_DB_PATH": str(tmp_path / "m.db")},
    )

    assert result.exit_code == 0, result.output
    assert captured["llm"].name == "chat"
    assert captured["embedder"].name == "embedder"
    assert "consolidated" in result.output.lower()
    assert "synthesized" in result.output.lower()


def test_extract_all_dry_run_reports_selection_without_model_calls(
    tmp_path, monkeypatch
):
    _use_seeded_db(monkeypatch, tmp_path)

    result = runner.invoke(app, ["extract-all", "--dry-run", "--file", "small.txt"])

    assert result.exit_code == 0, result.output
    assert "file=small.txt" in result.output
    assert "selected: 2 chunks" in result.output
    assert "dry run: no model calls were made" in result.output


def test_extract_all_dry_run_rejects_an_unknown_export(tmp_path, monkeypatch):
    _use_seeded_db(monkeypatch, tmp_path)

    result = runner.invoke(app, ["extract-all", "--dry-run", "--file", "missing.txt"])

    assert result.exit_code != 0
    assert "unknown export" in result.output


def test_extract_all_refuses_to_reset_while_filtering(tmp_path, monkeypatch):
    _use_seeded_db(monkeypatch, tmp_path)

    result = runner.invoke(
        app, ["extract-all", "--reset", "--since", "2024-01-01"]
    )

    assert result.exit_code != 0
    assert "force" in result.output


def test_extract_all_rejects_a_bad_order(tmp_path, monkeypatch):
    _use_seeded_db(monkeypatch, tmp_path)

    result = runner.invoke(app, ["extract-all", "--dry-run", "--order", "newest"])

    assert result.exit_code != 0
    assert "invalid --order" in result.output


def test_set_extraction_cutoff_reports_excluded_chunks(tmp_path, monkeypatch):
    _use_seeded_db(monkeypatch, tmp_path)

    result = runner.invoke(
        app, ["set-extraction-cutoff", "--file", "small.txt", "--date", "2023-10-02"]
    )

    assert result.exit_code == 0, result.output
    assert "1 chunks excluded" in result.output
    assert "1 remain" in result.output

    dry = runner.invoke(app, ["extract-all", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "available: 6 chunks" in dry.output  # 7 chunks minus the cutoff


def test_set_extraction_cutoff_all_excludes_every_chunk(tmp_path, monkeypatch):
    _use_seeded_db(monkeypatch, tmp_path)

    result = runner.invoke(
        app, ["set-extraction-cutoff", "--file", "big.txt", "--all"]
    )

    assert result.exit_code == 0, result.output
    assert "5 chunks excluded" in result.output

    dry = runner.invoke(app, ["extract-all", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "available: 2 chunks" in dry.output


def test_set_extraction_cutoff_clear_and_validation(tmp_path, monkeypatch):
    _use_seeded_db(monkeypatch, tmp_path)

    neither = runner.invoke(app, ["set-extraction-cutoff", "--file", "small.txt"])
    assert neither.exit_code != 0
    assert "exactly one" in neither.output

    both = runner.invoke(
        app,
        ["set-extraction-cutoff", "--file", "small.txt", "--date", "2024-01-01", "--all"],
    )
    assert both.exit_code != 0

    bad_date = runner.invoke(
        app, ["set-extraction-cutoff", "--file", "small.txt", "--date", "not-a-date"]
    )
    assert bad_date.exit_code != 0

    unknown = runner.invoke(
        app, ["set-extraction-cutoff", "--file", "missing.txt", "--all"]
    )
    assert unknown.exit_code != 0
    assert "unknown export" in unknown.output

    cleared = runner.invoke(
        app,
        ["set-extraction-cutoff", "--file", "small.txt", "--date", "2023-10-02", "--clear"],
    )
    assert cleared.exit_code != 0  # --date together with --clear is not "exactly one"

    clear = runner.invoke(
        app, ["set-extraction-cutoff", "--file", "small.txt", "--clear"]
    )
    assert clear.exit_code == 0, clear.output
    assert "cleared" in clear.output
