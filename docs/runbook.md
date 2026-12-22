# Local Temporal Memory runbook

This runbook covers a single-user, localhost-only installation. `data/inbox/`,
`data/temporal_memory.db`, `backups/`, and `.env` are sensitive and git-ignored. Never
commit them, paste them into an issue, or log raw message text at INFO.

## 1. Install Java and Neo4j

Use Java 21 and Neo4j Community 5.26.9. From the repository root:

```powershell
$pw = Read-Host -AsSecureString "Neo4j password"
.\scripts\setup_neo4j.ps1 -InstallDir .\tools -Password $pw
```

The setup script installs Java 21 if needed, downloads Neo4j into `tools\neo4j`,
binds it to `127.0.0.1`, and sets the initial password without printing it.

Start Neo4j in its own terminal and keep that terminal open:

```powershell
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-21.0.12.101-hotspot"
& .\tools\neo4j\bin\neo4j.bat console
```

If Neo4j is installed elsewhere, set `NEO4J_HOME` or pass `-Neo4jHome` to the backup and
restore scripts.

## 2. Configure `.env`

```powershell
Copy-Item .env.example .env
notepad .env
```

Fill in at least `TM_NEO4J_PASSWORD`, plus the model providers you want to use. The
current stack is Voyage:

```dotenv
TM_EMBEDDING_PROVIDER=voyage
TM_EMBEDDING_API_KEY=pa-...
TM_EMBEDDING_MODEL=voyage-4-large
TM_EMBEDDING_DIM=1024

TM_RERANK_PROVIDER=voyage
TM_RERANK_API_KEY=pa-...
TM_RERANK_MODEL=rerank-3
```

`TM_EMBEDDING_API_KEY` and `TM_RERANK_API_KEY` are the same Voyage key. The base URLs
default to the Voyage endpoints; set `TM_EMBEDDING_BASE_URL` or `TM_RERANK_BASE_URL`
only to override them. Leave every `TM_LLM_*` value blank if you only want embeddings:
extraction and answer generation stay disabled until a chat model is configured, while
`embed-chunks`, exact search, and local status keep working.

For an OpenAI-compatible embedding endpoint set `TM_EMBEDDING_PROVIDER=openai` and
provide its base URL and model. For Jina reranking set `TM_RERANK_PROVIDER=jina`.

For DeepSeek chat/extraction (OpenAI-compatible, JSON output, 1M context):

```dotenv
TM_LLM_BASE_URL=https://api.deepseek.com
TM_LLM_API_KEY=YOUR_API_KEY
TM_LLM_MODEL=deepseek-flash
TM_LLM_ANSWER_MODEL=deepseek-flash
# DeepSeek reasons by default, which is billed as output tokens. Disable it for
# extraction; enable per call only if answer quality needs it.
TM_LLM_THINKING=disabled
TM_LLM_ANSWER_THINKING=disabled
```

`deepseek-flash` (DeepSeek-V4.1-Flash-1017) supersedes `deepseek-v4-pro` on the
instruction-following and long-context tasks extraction depends on, and DeepSeek is phasing
V4-Pro out; the older Pro model is only worth a prototype comparison if the gate fails.
Both accept the OpenAI `response_format: json_object` mode this client uses. Run extraction
off-peak (01:00-04:00 and 06:00-10:00 UTC are peak) to halve the price. Each extraction run
prints `tokens: input N, output M` so cost can be checked against the provider's price
sheet.

For Gemini extraction on Vertex AI (first-party Google models are covered by the
$300 Free Trial credit; partner models served as managed APIs are not):

```dotenv
TM_LLM_PROVIDER=vertex
TM_LLM_MODEL=gemini-3.5-flash-lite
TM_VERTEX_PROJECT=your-project-id
TM_VERTEX_LOCATION=global
# Gemini 3.x thinking tokens are billed as output. minimal is cheapest; raise it
# only if the 43-chunk gate shows extraction quality needs more reasoning.
TM_VERTEX_THINKING_LEVEL=minimal
# Answers can stay on the OpenAI-compatible endpoint:
TM_LLM_BASE_URL=https://api.deepseek.com
TM_LLM_API_KEY=YOUR_API_KEY
TM_LLM_ANSWER_MODEL=deepseek-flash
```

Authenticate once with `gcloud auth application-default login` and
`gcloud auth application-default set-quota-project <project>`. The Vertex client retries
429/5xx responses and counts thinking tokens as output so `tokens:` matches the bill.
`gemini-3.5-flash-lite` costs $0.30/$2.50 per million input/output tokens. With batch
size 40 the measured cost is roughly $0.018 per chunk (about 54k input and 1k output
tokens), or ~$120 for 6,500 chunks; smaller batches resend the graph context more often
and cost slightly more per chunk. Use `extract-all --dry-run` to see the estimate for the current
model.

`TM_ALLOW_CLOUD_LLM` defaults to `true`. Keep it true for extraction and answers; set it
to `false` to make the app refuse cloud calls. Use a zero-retention provider for chat and
embeddings. Do not commit `.env`.

Graphiti's PostHog telemetry is disabled in code (`GRAPHITI_TELEMETRY_ENABLED=false`)
because only model calls may leave this machine. Do not opt in unless you intend to send
usage telemetry.

## 3. Install Python dependencies

```powershell
uv sync --extra dev
```

## 4. Initialize the evidence store

```powershell
uv run python -m temporal_memory.cli init-db
```

`init-db` applies schema migrations. The current schema is version 2, which makes extraction
checkpoints unique per `(chunk_id, graph_group_id)` instead of per chunk. Back up the
database before running it against an existing store.

## 5. Add fresh exports

Copy only fresh `.txt` or `.md` exports into `data\inbox`. The directory is sensitive and
git-ignored. Do not place the same export there twice.

```powershell
New-Item -ItemType Directory -Force data\inbox
# Copy the exports into data\inbox, then register and parse them:
uv run python -m temporal_memory.cli import-docs --source data\inbox
uv run python -m temporal_memory.cli prepare-documents
```

`import-docs` and `prepare-documents` are idempotent. Re-running them does not duplicate
unchanged documents. If a file with the same name has changed, `import-docs` updates its
hash, and `prepare-documents` replaces its messages and chunks. Replacing chunks also
deletes their SQLite checkpoints, but it cannot delete facts already in Neo4j. After
replacing an export, rebuild the graph with `extract-all --reset` (step 8). Both commands
print a warning when this is required.

Chunking is token-based by default: `TM_CHUNK_TOKENS=2000`, `TM_CHUNK_OVERLAP_TOKENS=100`,
and `TM_CHUNK_SESSION_GAP_MINUTES=0` (no session boundaries). Extraction cost is dominated
by Graphiti's per-chunk graph context (~30k input tokens per episode), so packing chat into
dense chunks is much cheaper than splitting on every conversation pause. An unchanged export
keeps its existing chunks even when these settings change, which protects extraction
checkpoints; pass `prepare-documents --rechunk` to apply new settings to existing exports.
`--rechunk` invalidates their checkpoints, so rebuild the affected graph with
`extract-all --reset`. Newly imported files always use the current settings.

## 6. Create chunk embeddings

```powershell
uv run python -m temporal_memory.cli embed-chunks
```

This embeds only chunks that do not already have a vector. It is safe to re-run after a
provider failure. Voyage sends `input_type=document` for chunks and `input_type=query`
for search queries.

Vectors from different embedding models are not comparable, even when their dimensions
match. Before changing `TM_EMBEDDING_MODEL`, delete the old vectors and re-embed:

```powershell
uv run python -c "import sqlite3; c=sqlite3.connect('data/temporal_memory.db'); c.execute('DELETE FROM chunk_embeddings'); c.commit()"
uv run python -m temporal_memory.cli embed-chunks
```

Search ignores vectors from other models, so a half-finished switch degrades to the
newly embedded rows instead of silently mixing models.

After a bulk import, merge the FTS index so exact search stays fast on a large archive:

```powershell
uv run python -m temporal_memory.cli optimize-index
```

Check progress at any point without calling a provider:

```powershell
uv run python -m temporal_memory.cli status
```

`status` reports document, message, chunk, embedding, FTS, and extraction-checkpoint counts
for the configured graph group, plus graph coverage: processed chunks and tokens, and the
extracted date range. Coverage is also shown as a banner on the Profile and Timeline pages.

## 7. Prototype extraction and gate

Do not start full extraction until this gate passes.

```powershell
uv run python -m temporal_memory.cli extract-prototype --limit 43 --reset
```

The command enforces the gate and exits non-zero if it fails:

- at least 95% of the prototype chunks processed without failure
- at least 100 entities (`--min-entities`)
- at least 80 facts/relationships (`--min-facts`)
- ten spot-check questions answered correctly with citations (manual)

Entity and fact counts exclude episodic nodes, communities, and mention edges. Record the
result in `evals/prototype_report.md`. If the gate fails, fix extraction or the provider
configuration and rerun. Do not proceed to full extraction on a failed gate. The gate
compares absolute graph counts, so always pass `--reset`; without it the command warns that
the counts include earlier runs. `extract-prototype` builds its sample from the smallest
export first and continues through the next-smallest exports until `--limit` chunks are
selected, so it does not depend on any particular file name.

## 8. Full extraction and resume

```powershell
uv run python -m temporal_memory.cli extract-all --batch-size 20 --reset
```

Rerun without `--reset` to resume failed or unprocessed chunks:

```powershell
uv run python -m temporal_memory.cli extract-all --batch-size 20
```

`--reset` clears the configured graph group and all of its checkpoints before extraction.
Use it after replacing an export; a plain resume cannot remove old graph facts for chunks
that were deleted or rewritten.

The second run must report zero newly processed chunks. The command exits non-zero when
more than 5% of the selected chunks fail. List the failed chunks (IDs and provider errors,
not message text) before resuming:

```powershell
uv run python -m temporal_memory.cli failures
```

Use `--all` to include every graph group. A plain `extract-all` retries these chunks.

### Selective extraction (cost control)

Filters narrow one run without touching existing checkpoints, so you can top up one export
or one period and never redo extracted work. Preview first; `--dry-run` makes no model calls
and prints the selected chunks, tokens, and a rough cost estimate:

```powershell
uv run python -m temporal_memory.cli extract-all --dry-run --file "sample_chat.txt"
uv run python -m temporal_memory.cli extract-all --dry-run --since 2025-10-22 --order recent
```

Then drop `--dry-run` to extract. Options:

- `--since` / `--until` — chunk start date bounds (`YYYY-MM-DD`), compared as absolute times.
- `--file` — exact export file name, as registered by `import-docs`.
- `--min-tokens` — skip chunks smaller than this (low-value fragments).
- `--order` — `oldest` (default), `recent`, or `largest`.
- `--limit` — cap the run after all filters are applied.

Filters combine with AND. `--reset` and filters refuse to run together unless `--force` is
passed; forcing clears the whole graph group and then extracts only the selected chunks, so
the rest of the group stays unextracted. Do not use `--reset` when topping up.

Chunk density changes the cost more than the filters do. With the token-only defaults
(2,000-token cap, no session gap), the current corpus averages ~1,980 tokens per chunk; an
8M-token archive therefore needs roughly 4,000 chunks and about $20-25 of extraction at
off-peak DeepSeek flash prices (~$0.005 per chunk). A 45-minute session gap or a smaller
token cap multiplies the chunk count and the bill. The dry run uses the measured per-chunk
rate, so preview the real archive before extracting.

Remember that search and Ask read every chunk, while Profile, Timeline, and graph views only
include extracted chunks. `status` and the Profile/Timeline banner show the current coverage
so partial graphs are not mistaken for complete ones.

## 9. Serve the UI

```powershell
uv run python -m temporal_memory.cli serve --host 127.0.0.1 --port 8080
```

Open <http://127.0.0.1:8080/>. The UI and API are localhost-only. A cloud LLM is used for
graph extraction and answer generation. Access logs are disabled so query text is not
written to the terminal.

- **Ask** — grounded answer with citation cards.
- **Exact search** — word-for-word FTS results; no model call.
- **Profile** — an entity's role, aliases, relationships, and cited evidence; newest facts
  first, and the page says when older facts were truncated.
- **Timeline** — facts oldest-first, optionally filtered by name and date. `since` and
  `until` are inclusive; a plain `until` date includes the whole day.
- **Graph** — entity/relationship graph for the archive, or a `depth`-hop neighborhood
  around one named entity. Tapping a fact shows its cited evidence. Cytoscape is served
  from `/static`, so the page needs no CDN; when Neo4j is down the page shows an error and
  the API returns HTTP 503 with empty `nodes`/`edges`.

Equivalent JSON endpoints:

```powershell
Invoke-RestMethod "http://127.0.0.1:8080/api/search?q=physics&mode=exact"
Invoke-RestMethod "http://127.0.0.1:8080/api/messages/<message_id>"
Invoke-RestMethod "http://127.0.0.1:8080/api/profile?name=Alice"
Invoke-RestMethod "http://127.0.0.1:8080/api/timeline?name=Alice&since=2023-01-01"
Invoke-RestMethod "http://127.0.0.1:8080/api/graph?name=Alice&depth=2&limit=150"
Invoke-RestMethod "http://127.0.0.1:8080/api/stats"
```

CLI equivalents are `profile NAME` and `timeline --name NAME`; both print JSON.

## 10. Health checks

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8080/health/ready
Invoke-RestMethod http://127.0.0.1:8080/api/stats
```

`/health/ready` returns HTTP 200 only when SQLite is reachable. `/health` reports SQLite and
Neo4j separately; `degraded` means at least one dependency is down. `/api/stats` counts
evidence, embeddings, and extraction checkpoints. Direct graph check:

```powershell
uv run python -c "import asyncio; from temporal_memory.config import get_settings; from temporal_memory.graph.health import check_neo4j; s=get_settings(); print(asyncio.run(check_neo4j(s.neo4j_uri, s.neo4j_user, s.neo4j_password.get_secret_value())))"
```

## 11. Backup

```powershell
.\scripts\backup.ps1
```

The script:

1. stops the API and Neo4j;
2. copies SQLite with `sqlite3.Connection.backup` and forces a single-file copy
   (no stale `-wal`/`-shm` sidecars);
3. dumps Neo4j while it is stopped to `backups\<timestamp>\neo4j.dump`;
4. writes `manifest.json` with integrity, sizes, and SHA-256 hashes;
5. zips `backups\<timestamp>\` and restarts Neo4j.

The API stays stopped after a backup; restart it with the `serve` command from step 9.
Backups contain derived personal data. Store them encrypted and never commit them. The
backup copy excludes `.env`, `tools/`, and raw exports, but the SQLite file still contains
message text.

For a SQLite-only smoke test (never for a production backup):

```powershell
.\scripts\backup.ps1 -DbPath C:\Temp\smoke.db -OutDir C:\Temp\backups -SkipNeo4j -SkipApiStop -NoZip
```

## 12. Restore

```powershell
.\scripts\restore.ps1 -BackupDir backups\<timestamp> -ConfirmRestore
```

The script verifies the manifest, sizes, hashes, and SQLite integrity before stopping
anything. It then:

1. stops the API and Neo4j;
2. copies the current SQLite file to a temporary rollback copy;
3. loads the Neo4j dump while the graph is stopped;
4. copies the backup SQLite file into place with the SQLite backup API, removing stale
   `-wal`/`-shm` sidecars;
5. restarts Neo4j and any API process it stopped.

`-ConfirmRestore` is mandatory. To restore from a zip, pass the `.zip` path. If the SQLite
replacement fails after the graph load, the SQLite rollback copy is restored automatically;
the graph may then be newer than SQLite, so rerun the restore. If the graph load fails,
SQLite is left unchanged.

Use `-SkipNeo4j` only when the graph dump is unavailable or a SQLite-only restore is
intended; the graph is then left untouched. Use `-SkipApiStop` only for a SQLite-only smoke
test. After restoring, check `/health` and `/health/ready`.

## 13. Logs

- API/UI: the terminal running `serve` (stdout/stderr); there is no separate app log file.
- Neo4j: `tools\neo4j\logs\neo4j.log`, `debug.log`, and `query.log`.
- Tests: the `pytest` terminal output.
- Raw message text is never logged at INFO. Do not add secrets or message content to logs.

## 14. Troubleshooting

### Provider rate limits

Wait for the provider quota to reset, lower `--batch-size` for extraction, and rerun
`extract-all`; processed chunks are skipped. For embeddings, rerun `embed-chunks`; stored
vectors are skipped. Reranker failures fall back to fused retrieval order, so search still
works without the reranker.

### Neo4j missing or unreachable

```powershell
Get-Process java -ErrorAction SilentlyContinue
Test-NetConnection 127.0.0.1 -Port 7687
```

Start Neo4j with the console command in step 1. Check `TM_NEO4J_PASSWORD` in `.env`. If the
graph is down, search falls back to FTS/vector results but graph passages are absent,
`/api/profile`, `/api/timeline`, and `/api/graph` return HTTP 503, and their UI pages show
an error instead of a stack trace.

### FTS errors

If the database is locked or the FTS index is unreadable, exact search returns HTTP 503
and the search page shows an error instead of claiming there were no matches; the API
terminal logs the underlying FTS error. Run `init-db` to apply schema migrations, then
check integrity:

```powershell
uv run python -m temporal_memory.cli init-db
uv run python -c "from pathlib import Path; from temporal_memory.backup import verify_sqlite; print(verify_sqlite(Path('data/temporal_memory.db')))"
```

If exact search is slow after a bulk import, merge the index:

```powershell
uv run python -m temporal_memory.cli optimize-index
```

If the index is stale, rebuild it:

```powershell
uv run python -c "import sqlite3; c=sqlite3.connect('data/temporal_memory.db'); c.execute(\"INSERT INTO messages_fts(messages_fts) VALUES('rebuild')\"); c.commit(); c.close()"
```

If integrity is not `ok`, stop the API and restore the last verified backup.

### Citation failures

`/api/ask` returns HTTP 502 and the UI shows an error when the model answer has no valid
`[n]` citation after one retry. Confirm retrieval returned passages, confirm
`TM_LLM_ANSWER_MODEL` is set, and retry a narrower question. Check the provider status and
the API terminal; do not paste raw answers or message text into public issues.

## Verification status

SQLite backup and restore were smoke-tested on temporary databases, including a zip
round-trip, stale `-wal`/`-shm` sidecars, and the restored database passed
`PRAGMA integrity_check`. The backup zip contains only `manifest.json`,
`temporal_memory.db`, and the dump (or a skip marker). The Neo4j dump/load and rollback paths
were not exercised against the live graph, so graph recovery remains unverified on this
machine. The commands use the installed Neo4j 5.26.9 syntax (`--to-path` and `--from-path`).
Verify a real graph backup and restore before relying on graph recovery.
