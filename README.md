# TemporalMemory

A local-first search engine and temporal knowledge graph for unstructured text and message archives.

## Why I built this

Long text archives (notes, exports, threads) are painful to search. Keyword search misses context, basic vector search mixes up timelines ("when did X change to Y?"), and uploading personal archives to a third-party cloud tool is a non-starter.

`TemporalMemory` keeps all canonical text on your own machine in SQLite while building a local Neo4j temporal graph on top. Cloud LLMs are only called statelessly for extraction and grounded answers, so you keep full ownership of your data and every answer links back to the exact source message.

## What it does

- **Hybrid search**: combines SQLite FTS5 (BM25) exact recall, NumPy float32 vector search, and a local Neo4j / `graphiti-core` temporal graph (`valid_at` / `invalid_at`), fused with Reciprocal Rank Fusion and Voyage reranking.
- **Grounded Q&A with citations**: ask a question in the local FastAPI UI and click through any citation straight to the underlying message.
- **Timelines & entity profiles**: view how facts and relationships changed over time (`/ui/profile`, `/ui/timeline`).
- **Interactive graph explorer**: a custom HTML Canvas viewer (`/ui/graph`) with force network, ego orbit, cluster, and date-timeline layouts.
- **Privacy by default**: binds to `127.0.0.1`, disables Graphiti telemetry, and git-ignores `.env`, `data/`, and all `.db` files.

## Quick start

Requires Python 3.11 (`uv`) and a local Neo4j 5.26.9 instance for graph extraction (exact search and embeddings work without Neo4j).

```powershell
uv venv --python 3.11
uv sync --extra dev
Copy-Item .env.example .env      # add your Voyage / LLM keys
New-Item -ItemType Directory -Force data\inbox
# Drop your .txt or .md exports into data\inbox

uv run python -m temporal_memory.cli init-db
uv run python -m temporal_memory.cli import-docs --source data\inbox
uv run python -m temporal_memory.cli prepare-documents
uv run python -m temporal_memory.cli optimize-index
uv run python -m temporal_memory.cli embed-chunks
uv run python -m temporal_memory.cli extract-prototype --limit 43 --reset
uv run python -m temporal_memory.cli extract-all --batch-size 20
uv run python -m temporal_memory.cli serve --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` in your browser. See [docs/runbook.md](docs/runbook.md) for backup, restore, and retry commands.

## Tests

```powershell
uv run pytest -m "not integration"
uv run ruff check src tests
```
