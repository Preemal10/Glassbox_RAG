# Architecture

## 1. Design principles

1. **Core is corpus-agnostic.** Nothing in `backend/` mentions a language, a subject, or a file type except loaders.
2. **Everything swappable sits behind a small interface** (`Chunker`, `Embedder`, `VectorStore`, `Retriever`, `LLMClient`).
3. **Configuration over code.** A pipeline is a YAML file naming one component per stage. Experiments are lists of such files.
4. **UI is a thin layer.** Streamlit pages in `frontend/` call backend services; they contain no business logic or database access.
5. **Everything is inspectable.** Each stage returns rich objects (spans, scores, timings), not just text, so the UI can draw them.
6. **Quota-aware.** Anything that calls an external service is cached on disk and counted against a budget.

## 2. Folder structure and dependency direction

```
Glassbox_RAG/
├── README.md
├── AGENTS.md
├── SKILLS.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── .streamlit/
│   └── config.toml                 # theme (colors, fonts)
├── .github/
│   └── copilot-instructions.md     # points Copilot to AGENTS.md
├── frontend/                       # Streamlit UI only: layout, widgets, charts
│   ├── Home.py
│   ├── pages/
│   └── components/                 # shared sidebar, budget meter, chunk legend
├── backend/                        # all business logic; never imports Streamlit
│   ├── services/                   # one facade per use case (IngestService, ChunkService, RetrievalService, ...)
│   ├── ingestion/
│   ├── chunking/
│   ├── embeddings/
│   ├── retrieval/
│   ├── llm/
│   ├── generation/
│   ├── agents/
│   ├── evaluation/
│   ├── viz/
│   └── registry.py                 # name -> class maps for swappable components
├── db/                             # persistence only; never imports backend
│   ├── sqlite.py
│   ├── vectorstore.py              # Qdrant persistence adapter
│   ├── files.py
│   └── container.py                # owns shared connections and closes them at process exit
├── core/                           # dependency-free shared configuration and models
│   ├── config.py                   # pydantic-settings + YAML pipeline config
│   └── models.py                   # Document, Chunk, RetrievedChunk, Trace...
├── docs/
│   ├── ARCHITECTURE.md
│   ├── CONCEPTS.md
│   ├── IMPLEMENTATION.md
│   ├── DECISIONS.md                # short ADRs: why Qdrant local, why TF-IDF default, ...
│   └── prompts/                    # numbered implementation prompts (do not edit)
├── configs/
│   ├── pipeline.default.yaml       # one component per stage
│   └── experiments/
│       └── chunking_vs_retrieval.yaml
├── sample_corpora/                 # small, openly licensed demo data
│   └── SOURCES.md
├── data/                           # git-ignored, created at runtime
│   └── glassbox.sqlite             # metadata, cache, and budget counters
├── scripts/
│   ├── ingest.py                   # CLI: ingest a corpus without the UI
│   └── run_experiment.py           # CLI: run an experiment YAML
└── tests/
    ├── unit/                       # chunkers, metrics, RRF, shard router
    ├── integration/                # ingest -> index -> retrieve on a tiny corpus
    └── fixtures/
```

The dependency rule is strict: `frontend -> backend -> db -> core`. Any layer may import `core` directly, but nothing imports upward. The frontend calls `backend.services` only. The database layer never imports backend code, and backend code never imports Streamlit.

`db/container.py` owns shared connections and is instantiated lazily through a `functools.cache` accessor. It opens the SQLite database once (WAL mode, `check_same_thread=False`) and closes it at process exit. The frontend defines the single `@st.cache_resource` wrapper around that accessor so Streamlit reruns reuse the same container. Services and components receive resources through constructor injection; they do not open connections or clients themselves.

## 3. Core data models (`core/models.py`)

```python
from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str  # stable hash of content
    corpus: str
    source_path: str
    title: str
    text: str  # cleaned full text
    metadata: dict = {}  # page count, headings, language, ...


class Chunk(BaseModel):
    chunk_id: str  # f"{doc_id}:{index}"
    doc_id: str
    text: str
    start: int  # character offsets into Document.text
    end: int
    index: int
    parent_id: str | None = None
    metadata: dict = {}  # heading path, page, strategy name


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int
    retriever: str  # "dense" | "bm25" | "hybrid" | "mmr"
    debug: dict = {}  # per-retriever scores, shard id, ...
```

Keeping `start`/`end` offsets is the single most useful decision: it powers the chunk highlighter, overlap visualisation,
and evaluation (does the retrieved span overlap the gold span?).

## 4. Interfaces

```python
class Chunker(Protocol):
    name: str

    def chunk(self, doc: Document) -> list[Chunk]: ...


class Embedder(Protocol):
    name: str
    dim: int

    def fit(self, texts: list[str]) -> None: ...  # no-op for API embedders
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(
        self, vector: np.ndarray, k: int, filters: dict | None = None
    ) -> list[RetrievedChunk]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]: ...


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, *, max_tokens: int = 800) -> str: ...
```

## 5. Data flow

**Ingestion (offline, run once per corpus or config change)**

1. Loader: file bytes to raw text plus metadata.
2. Cleaner: normalise whitespace, fix hyphenated line breaks, strip repeated headers/footers.
3. Chunker: `Document` to `list[Chunk]` with offsets.
4. Embedder: chunk texts to vectors (cache checked first).
5. VectorStore: upsert vectors with payload (chunk_id, doc_id, text, metadata).
6. BM25 index built from the same chunks.
7. Everything written under `data/corpora/<name>/`, keyed by a **pipeline fingerprint** (hash of the YAML config), so several configurations can coexist and be compared.

**Query (online)**

1. Agent receives the question and routes it (no retrieval / single lookup / multi-step).
2. Retriever returns `RetrievedChunk`s.
3. Grader node asks: are these relevant enough? If not, rewrite the query and retry (bounded to 2 loops).
4. Generator packs context, calls the LLM, requires citations like `[3]`.
5. Verifier checks that each citation exists and (optionally, sampled) that the claim is supported.
6. A `Trace` object records every step with inputs, outputs, and timing, which the UI renders.

## 6. Pipeline configuration

```yaml
# configs/pipeline.default.yaml
corpus: my_notes
chunker: {name: recursive, size: 800, overlap: 120}
embedder: {name: tfidf_lsa, dim: 128}
vectorstore: {name: qdrant, shards: 1}
retriever: {name: hybrid_rrf, k: 5, k_dense: 20, k_bm25: 20}
llm: {name: copilot_sdk, model: "<a model included in your plan>"}
```

An experiment YAML lists values to vary (chunk sizes, embedders, retrievers) and the runner builds the cross product.

## 7. Sharding design (teaching simulator)

Embedded Qdrant is a single node, so real sharding does not happen. To still learn the idea, `sharded.py` implements:

- **Router:** `shard_id = hash(chunk_id) % N` (or by document, or by metadata field).
- **N collections** (one per shard) in the same local Qdrant.
- **Fan-out query:** search every shard for top-k, then **merge** by score into a global top-k.
- **Metrics shown in UI:** chunks per shard (balance), per-shard latency, how often the true best chunk lived in each shard, and an experiment showing that fan-out + merge returns the same top-k as an unsharded index (it should, for exact search).

The page also explains what *real* sharding adds (distributed nodes, replication, rebalancing) so the concept is not misrepresented.

## 8. Quota and caching strategy

| Resource | Protection |
|---|---|
| Embedding API | Batch many chunks per request, cache by `sha256(model + text)`, retry with backoff on HTTP 429, daily budget counter in SQLite with a UI meter. |
| LLM calls | Cache by `sha256(model + system + user)`, `mock` client for development, LLM-judge runs only on a sample. |
| Evaluation | Retrieval metrics are **free and deterministic**. They are the default. LLM-based metrics are opt-in. |

Check current limits in GitHub's documentation before relying on any number; free-tier limits change.

## 9. Error handling and observability

- Typed exceptions (`LoaderError`, `EmbeddingQuotaError`, `LLMUnavailableError`) with friendly UI messages.
- Structured logging via `logging` (JSON lines to `data/logs/`).
- Each pipeline stage logs duration and input/output counts. These feed the UI timings.

## 10. Extension points

Adding a new component means: implement the interface, register it in `registry.py`, add a unit test, add it to a YAML
option list. The UI discovers components from the registry, so no page edits are needed. See `SKILLS.md`.
