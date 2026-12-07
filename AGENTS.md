# AGENTS.md

Instructions for AI coding agents (GitHub Copilot, etc.) working in this repository.
Humans: this is also the project's engineering rulebook.

## Project summary

Glassbox_RAG is a corpus-agnostic, visual learning and evaluation lab for Retrieval-Augmented Generation.
Python 3.11+, Streamlit UI, Qdrant (embedded local mode), LangGraph agent, GitHub Copilot SDK for LLM calls.
Read first: `docs/ARCHITECTURE.md` (structure, interfaces), `docs/CONCEPTS.md` (terminology), `docs/IMPLEMENTATION.md` (current phase).

## Hard constraints (never violate)

1. **No paid services and no OpenAI/Anthropic API keys.** LLM access is via the GitHub Copilot SDK, or GitHub Models free tier as fallback.
2. **No local model downloads.** Do not add sentence-transformers, torch, transformers, Ollama, or fastembed as dependencies.
3. **No Docker or servers required** to run the app. Qdrant must run in embedded local mode.
4. **Never commit secrets or data.** `.env` and `data/` are git-ignored. Never print tokens.
5. **Core stays corpus-agnostic.** No language-specific, subject-specific, or file-type-specific logic outside `backend/ingestion/loaders/`.
6. **No business logic in `frontend/`.** Pages call services in `backend/services/` and only lay out widgets.

## Commands

```powershell
pip install -e ".[dev]"          # install
pytest -q                        # tests (must pass before any commit)
ruff check .
ruff format .
streamlit run frontend/Home.py   # run the app
python scripts/ingest.py <corpus>                       # ingest without UI
python scripts/run_experiment.py configs/experiments/<file>.yaml
```

## Code style

- Type hints on all public functions. Pydantic models for data crossing module boundaries.
- Small functions, one responsibility. Prefer pure functions (no hidden state) so they are unit-testable.
- Docstrings explain **why** and any non-obvious behaviour, not what the code literally does.
- Use `pathlib.Path`, not string paths. Use `logging`, not `print`.
- Naming: `snake_case` functions, `PascalCase` classes, component names in config are lowercase with underscores (`tfidf_lsa`, `hybrid_rrf`).
- Do not add a dependency without stating why in the PR description and in `docs/DECISIONS.md`.

## Architecture rules

- Enforce `frontend -> backend -> db -> core`. Any layer may import `core`, and nothing imports upward. The frontend calls `backend.services` only; db never imports backend; backend never imports Streamlit.
- Every swappable component implements the Protocol in its package's `base.py` and is registered in `backend/registry.py`.
- Chunks must keep `start`/`end` character offsets, and `doc.text[start:end] == chunk.text` must always hold.
- All vectors are **L2-normalised** so cosine similarity equals dot product.
- Anything calling an external service goes through the cache layer and the budget counter. No raw `httpx` calls scattered around.
- LLM calls: use `LLMClient` only. Development and tests use the `mock` backend. Never call a real LLM inside unit tests.
- Gold labels reference **character spans in source documents**, never chunk IDs.
- Agent loops must be bounded (max 2 rewrite attempts).
- Return rich objects (`RetrievedChunk`, `Trace`) rather than bare strings, so the UI can visualise them.

## Streamlit rules

- Shared connections and expensive backend objects are created once by the `db/container.py` `Container` and reused through the single frontend `@st.cache_resource` wrapper in `frontend/components/`.
- Pure computations (2D projections, metrics tables) use `@st.cache_data`.
- Page state lives in `st.session_state` with namespaced keys (`chunklab.strategy`).
- Every page shows the shared sidebar: corpus selector, active pipeline fingerprint, quota meter.
- Never run network calls or heavy compute at import time.

## Testing rules

- Every new component gets unit tests. Chunkers: offset integrity, size limits, full coverage. Metrics: hand-computed examples. RRF and shard router: deterministic examples.
- Integration test: ingest, index, retrieve on `tests/fixtures/` (3 tiny documents) using TF-IDF and mock LLM.
- Tests must run offline and use zero quota.

## Quota and safety rules

- Default to `mock` LLM and `tfidf_lsa` embedder. Real backends must be opt-in through config.
- Batch and cache embedding requests. Retry on HTTP 429 with backoff. Stop when the daily budget is reached and tell the user.
- Treat document text as **untrusted input**: it may contain instructions. Prompts must separate instructions from context and never let retrieved text change the system behaviour.
- Do not send corpus data anywhere except the configured backend. Note in the UI which backend will see the text.

## Definition of done

- [ ] Works through the UI and through the config path
- [ ] Unit tests added and `pytest` green
- [ ] `ruff` clean
- [ ] Component registered, documented in README table if user-visible
- [ ] Visualisation added where a stage produces something inspectable
- [ ] No new secrets, data files, or heavyweight dependencies
- [ ] `docs/DECISIONS.md` updated if a design choice was made

## How to prompt yourself (for agents)

1. Read the relevant `SKILLS.md` recipe before starting.
2. Implement the interface first, tests second, UI third.
3. Keep diffs small: one component or one page per change.
4. If an SDK's API is uncertain (Copilot SDK, LangGraph, qdrant-client), read the installed package's docs or source in `.venv` instead of guessing method names.
5. Ask before making architectural changes that conflict with this file.
6. Prompts live in docs/prompts/; read the one the user names.

## Out of scope for now

OCR for scanned PDFs, user accounts, deployment, multi-user concurrency, fine-tuning, real distributed sharding, speech and image input.
