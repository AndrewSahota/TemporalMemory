# Temporal Memory

Local-first temporal memory over personal chat exports. SQLite is the canonical evidence
store; Neo4j + Graphiti hold a derived temporal graph; FastAPI serves a localhost-only UI.
A zero-retention cloud LLM is used only for graph extraction and answer generation.

This is a fresh installation. Nothing is imported from another application's database,
graph, prompts, or derived storage. The original exports in `data/inbox/` are the only
evidence input.

## Quick start

```powershell
uv venv --python 3.11
uv sync --extra dev
Copy-Item .env.example .env      # fill in provider credentials
New-Item -ItemType Directory -Force data\inbox
# Place the original chat exports in data\inbox (.txt and .md only)
uv run python -m temporal_memory.cli init-db
uv run python -m temporal_memory.cli import-docs --source data\inbox
uv run python -m temporal_memory.cli prepare-documents
uv run python -m temporal_memory.cli optimize-index
uv run python -m temporal_memory.cli embed-chunks
# Run the prototype gate in docs/runbook.md before full extraction:
uv run python -m temporal_memory.cli extract-prototype --limit 43 --reset
if ($LASTEXITCODE -ne 0) { throw "prototype gate failed; do not run extract-all" }
uv run python -m temporal_memory.cli extract-all --batch-size 20
uv run python -m temporal_memory.cli status
uv run python -m temporal_memory.cli serve --host 127.0.0.1 --port 8080
```

Extraction needs a local Neo4j 5.26.9 instance; see `docs/runbook.md` for the prototype
gate, resume, backup, and restore commands. The UI is at `http://127.0.0.1:8080/`.

Embeddings default to Voyage `voyage-4-large` and reranking to Voyage `rerank-3`; set
`TM_EMBEDDING_API_KEY` and `TM_RERANK_API_KEY` (the same Voyage key) in `.env`. The
chat/extraction model is optional until you run extraction or ask questions: chunk
embedding, exact search, and status work without it.

## What the local UI and API expose

- **Ask** (`/`, `POST /api/ask`) — grounded answer with numbered citations.
- **Exact search** (`/ui/search`, `GET /api/search?mode=exact`) — word-for-word recall with
  sender, timestamp, and source file; no model call.
- **Entity profile** (`/ui/profile`, `GET /api/profile?name=Alice`) — roles, relationships,
  and cited evidence from the temporal graph.
- **Timeline** (`/ui/timeline`, `GET /api/timeline?name=Alice&since=2023-01-01`) — facts in
  chronological order with their temporal validity.
- **Graph explorer** (`/ui/graph`, `GET /api/graph?name=Alice&depth=2`) — the extracted
  entity/relationship graph with cited evidence per fact, filtered by name, hop depth, and
  date. Rendered by a local canvas engine (force network, ego orbit, type clusters, and
  date timeline layouts) that weights repeated entity-pair connections while keeping every
  fact in the dossier; returns HTTP 503 with an empty graph when Neo4j is down.
- **Audit** (`GET /api/messages/{message_id}`) — the original source message behind any
  citation.
- **Status** (`GET /api/stats`, `temporal-memory status`) — document, message, chunk,
  embedding, FTS, and extraction counts.

CLI equivalents: `profile NAME`, `timeline --name NAME`, `status`, and `failures` (list
failed chunks that the next `extract-all` retries).

## Tests

```powershell
uv run pytest -m "not integration"
uv run ruff check src tests evals
```

Integration tests require `RUN_PARSER_INTEGRATION=1`, `RUN_NEO4J_INTEGRATION=1`, or
`RUN_GRAPHITI_INTEGRATION=1` and the matching local files/services.

## Privacy

`data/inbox/`, `data/temporal_memory.db`, and `.env` are sensitive and git-ignored.
Raw message text is never logged at INFO. All local services bind `127.0.0.1`.
Graphiti's PostHog telemetry is disabled by default (`GRAPHITI_TELEMETRY_ENABLED=false`);
only configured chat, embedding, and reranking calls leave the machine.
