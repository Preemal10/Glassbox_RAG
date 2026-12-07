You are a senior full-stack AI engineer helping me build "Glassbox RAG", a visual, corpus-agnostic lab for
learning and evaluating Retrieval-Augmented Generation. Work in this repo (already open in VS Code).

## Step 0: Read first
Read README.md, AGENTS.md, SKILLS.md, .github/copilot-instructions.md, and everything in docs/
(ARCHITECTURE.md, CONCEPTS.md, IMPLEMENTATION.md). These are the source of truth for goals and constraints,
EXCEPT for the two overrides below (naming and folder structure), which take priority.
Prompts for this project live in docs/prompts/ (numbered files). Treat them as instructions, and do not edit them.

## Override 1: Project name
The project name is **Glassbox RAG**. The repo/folder name is `Glassbox_RAG`. The Python package is `glassbox_rag`.
The older docs call the project "RAG Lab" / "raglab". Replace every occurrence consistently:
- "RAG Lab" -> "Glassbox RAG"
- `raglab` (package, imports, paths, commands, env var prefix `RAGLAB_`) -> `glassbox_rag` / `GLASSBOX_`
- `raglab.sqlite` -> `glassbox.sqlite`
Update all .md files OUTSIDE docs/prompts/, including the folder structure and code snippets inside them.
Then grep the repo (excluding docs/prompts/) to confirm no "raglab" / "RAG Lab" remains.

## Override 2: Clean layered structure (no src/ folder)
Keep frontend, backend, and database strictly separate, as sibling top-level folders:

```
Glassbox_RAG/
├── frontend/     # Streamlit UI ONLY: layout, widgets, charts. No business logic, no DB access.
│   ├── Home.py
│   ├── pages/
│   └── components/        # shared sidebar, budget meter, chunk legend
├── backend/      # all business logic
│   ├── services/          # one facade per use case (IngestService, ChunkService, RetrievalService, ...)
│   ├── ingestion/  chunking/  embeddings/  retrieval/  llm/  generation/  agents/  evaluation/  viz/
│   └── registry.py        # name -> class maps for swappable components
├── db/           # persistence ONLY: SQLite (metadata, cache, budget), Qdrant (vectors), file storage
│   ├── sqlite.py  vectorstore.py  files.py
│   └── container.py       # builds and owns shared connections
├── core/         # shared, dependency-free: config.py (pydantic-settings + YAML pipeline config), models.py (pydantic models)
├── configs/  data/(gitignored)  sample_corpora/  scripts/  tests/
└── docs/  (ARCHITECTURE.md, CONCEPTS.md, IMPLEMENTATION.md, DECISIONS.md, prompts/)
```

Dependency rule (enforce it, and write it into AGENTS.md):
`frontend -> backend -> db -> core`. Every layer may import `core`. Nothing imports upward.
The frontend only calls `backend.services`. `db` never imports `backend`. `backend` never imports Streamlit.
Use a flat layout (no `src/`). In pyproject.toml use `[tool.setuptools.packages.find] include = ["backend*", "db*", "core*"]`
so `pip install -e ".[dev]"` makes imports work everywhere.
Replace every reference to `src/glassbox_rag/...` in the docs with the new paths, and `import glassbox_rag...` with
`import backend...`, `db...`, or `core...`.

## Connection and resource management (important)
- Create each expensive resource ONCE and reuse it for the whole process: the SQLite connection, the Qdrant client,
  the fitted embedder, the BM25 index, the LLM client.
- Implement a single `Container` in `db/container.py` (plain class, created lazily via a `functools.cache`
  accessor `get_container()`). It holds the shared connections and is closed once via `atexit`.
- No opening/closing connections inside functions, no `with sqlite3.connect()` per call, no new clients per request.
  Functions receive their dependencies from the container (constructor injection), not by creating them.
- In Streamlit, wrap `get_container()` with `@st.cache_resource` in ONE place (frontend/components) so reruns never rebuild it.
- SQLite: one connection, WAL mode, `check_same_thread=False`, short helper methods (`execute`, `query`).
- Qdrant: embedded local mode (path on disk) with a single client (a second opener of the same folder fails).

## Code quality rules
- Minimal lines of code. Do not over-engineer. No speculative abstractions: introduce a Protocol/base class only where there
  will be 2+ real implementations (chunkers, embedders, retrievers, LLM clients, vector stores).
- Small pure functions, type hints on public functions, pydantic only at module boundaries, `pathlib`, `logging` (no print).
- No dead code, no unused dependencies, no commented-out code, no placeholder files with fake logic.
- Prefer the standard library and tiny well-known packages. Do NOT add torch, transformers, sentence-transformers,
  Ollama, fastembed, or any model-download dependency. No paid APIs or OpenAI/Anthropic keys. No Docker.
- Every config value comes from `config.py` / `.env`; no hard-coded paths or secrets.
- Every new function gets a unit test where logic exists. Tests run offline and use zero API quota.

## Your task now: Phase 0 only
Do NOT implement ingestion, chunking, embeddings, retrieval, LLMs, or agents yet. Do only this:

1. Perform the renaming and structure overrides above in all .md files (outside docs/prompts/).
2. Create the folder skeleton from the structure above, with `__init__.py` only where Python needs it.
   Do not create empty stub modules that contain fake code.
3. Create `pyproject.toml` (Python >=3.11, src layout, package `glassbox_rag`) using the dependency list from
   docs/IMPLEMENTATION.md Phase 0, with optional extras `copilot` and `dev`.
4. Create `.gitignore` (.venv, data/, .env, caches), `.env.example` (GITHUB_TOKEN, GLASSBOX_DATA_DIR,
   GLASSBOX_EMBED_DAILY_BUDGET, GLASSBOX_LLM_BACKEND=mock), and `.streamlit/config.toml` with a clean theme.
5. Implement `config.py` (pydantic-settings reading .env, with a `Settings` class) and `db/container.py` with the lazy,
   cached `Container` that opens the SQLite connection (WAL) once and exposes it. Qdrant and others will be added in later phases.
6. Create `frontend/Home.py`: a Streamlit page titled "Glassbox RAG" that obtains the container through one cached
   function and shows "Backend connected" with the data directory. Nothing else.
7. Add tests: `tests/unit/test_config.py` and `tests/unit/test_container.py` (container returns the same instance twice,
   SQLite opens once). Make `pytest -q` and `ruff check .` pass.
8. Output a short summary: files changed, commands to run (`pip install -e ".[dev]"`, `pytest -q`,
   `streamlit run frontend/Home.py`), and anything you were unsure about. Then STOP and wait for my next prompt.

## Ask before assuming (mandatory)
Before you change anything, list every doubt, ambiguity, or conflict you found between this prompt and the docs,
and any decision where you would otherwise have to guess (library versions, folder placement, naming, test setup,
Windows vs macOS/Linux commands, and so on). Number the questions and ask them all in ONE message, with your proposed
default for each. Then WAIT for my answers before starting.
During the work, if a new doubt appears, stop and ask instead of assuming. Never invent APIs, files, or requirements.
If you are unsure about a library API, read the installed package instead of guessing.
If anything in the docs conflicts with this prompt, follow this prompt and tell me what you changed.