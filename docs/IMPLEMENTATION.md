# Implementation Plan

Build in **vertical slices**: after every phase the app runs and shows something new. Do not build all backend first.
Each phase lists: **goal, concept, steps, files, done when, what you should be able to explain**.


| Phase | Topic | Est. hours |
|---|---|---|
| 0 | Setup | 2-3 |
| 1 | Types, config, ingestion, Corpus page | 6-8 |
| 2 | Chunking + Chunking Lab | 8-10 |
| 3 | Embeddings + Embedding Explorer | 8-10 |
| 4 | Vector store + sharding + Index page | 8-10 |
| 5 | Retrieval + Retrieval Lab | 8-10 |
| 6 | LLM adapters + generation + basic Chat | 6-8 |
| 7 | LangGraph agent + trace | 8-10 |
| 8 | Evaluation harness | 10-14 |
| 9 | Failure analysis + report | 8-10 |
| 10 | Polish, docs, portfolio | 6-8 |

**Minimum impressive version = Phases 0-6 plus 8.** Phases 7 and 9 make it distinctive.

---

## Decisions already made (and why)

| Question | Decision | Reason |
|---|---|---|
| UI framework | Streamlit + Plotly | Fastest path to rich visual pages in pure Python. You can move to React + FastAPI later; the top-level `backend/` package is UI-independent. |
| Vector DB | Qdrant embedded local mode | `pip install`, folder on disk, real vector DB API, supports filters. No Docker. |
| Embeddings | TF-IDF+LSA offline, GitHub Models API optional | You cannot download models and will not pay. Both are free. |
| LLM | Copilot SDK primary, GitHub Models fallback, mock for dev | Uses what you already have. |
| Reranker | RRF + MMR, optional LLM rerank | Cross-encoders need model downloads. |
| 2D projection | PCA and t-SNE (scikit-learn) | UMAP is heavy to install. |
| BM25 | `rank-bm25` package | Pure Python, tiny. |
| Orchestration | LangGraph for the agent only | LangChain high-level chains hide the logic you are trying to learn. |

### Two things to verify yourself before relying on them

1. **GitHub Copilot SDK** is a technical-preview package (`github-copilot-sdk`) that drives the Copilot CLI over JSON-RPC. It needs the Copilot CLI/runtime available and your Copilot plan. Its API has been changing between pre-releases, so read its current README and pin a version. Also check which models your plan includes at no extra "premium request" cost. It does **not** provide embeddings.
2. **GitHub Models free tier** has per-minute and per-day limits, and embedding models have their own lower limits. Third-party summaries mention roughly 150 requests per day for embedding models on the free tier, but check GitHub's current rate-limit table. This is why embeddings are batched, cached and budget-tracked.

---

## Phase 0: Setup (VS Code, Python, Git, Copilot)

**Goal:** an empty but correctly layered project that runs `pytest` and Streamlit.

Steps:

1. Install Python 3.11+ and VS Code. VS Code extensions: Python, Pylance, Ruff, GitHub Copilot, GitHub Copilot Chat, Jupyter (optional), Mermaid preview (optional).
2. From the project root, initialize Git if needed and create the virtual environment:
   ```powershell
   git init
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   In VS Code: `Ctrl+Shift+P` > "Python: Select Interpreter" > choose `.venv`.
3. Create the folder skeleton from `docs/ARCHITECTURE.md` section 2. Add `__init__.py` only to Python packages that need to be importable; do not make placeholder modules.
4. Create `pyproject.toml`:
   ```toml
   [project]
   name = "glassbox-rag"
   version = "0.1.0"
   requires-python = ">=3.11"
   dependencies = [
     "streamlit", "plotly", "pandas", "numpy", "scikit-learn",
     "rank-bm25", "qdrant-client", "langgraph", "httpx", "pydantic",
     "pydantic-settings", "pyyaml", "pypdf", "python-docx",
     "beautifulsoup4", "python-dotenv", "tenacity",
   ]
   [project.optional-dependencies]
   copilot = ["github-copilot-sdk"]
   dev = ["pytest", "ruff", "pytest-asyncio"]
   [build-system]
   requires = ["setuptools"]
   build-backend = "setuptools.build_meta"
   [tool.setuptools.packages.find]
   include = ["backend*", "db*", "core*"]
   ```
   Install with `pip install -e ".[dev]"`. After you pick Copilot SDK, `pip install -e ".[copilot]"` and **pin the exact version** in the file.
5. `.gitignore`: `.venv/`, `data/`, `.env`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`.
6. `.env.example`:
   ```
   GITHUB_TOKEN=            # fine-grained PAT with "models: read", only needed for API embeddings / fallback LLM
   GLASSBOX_DATA_DIR=./data
   GLASSBOX_EMBED_DAILY_BUDGET=100
   GLASSBOX_LLM_BACKEND=mock  # mock | copilot_sdk | github_models
   ```
7. Keep the provided `AGENTS.md`, `SKILLS.md`, `README.md`, and `.github/copilot-instructions.md` aligned with the dependency rule: `frontend -> backend -> db -> core`. The flat packages are discovered from the repository root.
8. `.streamlit/config.toml`:
   ```toml
   [theme]
   primaryColor = "#4F46E5"
   backgroundColor = "#FFFFFF"
   secondaryBackgroundColor = "#F3F4F6"
   textColor = "#111827"
   font = "sans serif"
   ```
9. Implement `Settings` in `core/config.py` and the lazy, cached SQLite `Container` in `db/container.py`. Keep the connection open for the process, enable WAL, and close it once at exit.
10. Add the Streamlit container cache in `frontend/components/` and a minimal `frontend/Home.py` that displays the connection status and data directory.
11. Add unit tests for settings and container reuse. Run `pytest -q` and `ruff check .`.

**Done when:** the two checks pass, and `streamlit run frontend/Home.py` shows "Backend connected" and the configured data directory.

---

## Phase 1: Types, config, ingestion, Corpus page

**Goal:** upload files in the UI and see cleaned text.

**Concept:** loading and cleaning (CONCEPTS section 3). Also the idea of a *corpus* as a named folder of documents.

Steps:

1. `core/models.py`: `Document`, `Chunk`, `RetrievedChunk` (see ARCHITECTURE section 3).
2. `core/config.py`: `Settings` (pydantic-settings, reads `.env`) and `PipelineConfig` (pydantic model loaded from YAML) with a `fingerprint()` method: `sha256(json.dumps(config, sort_keys=True))[:10]`.
3. `db/files.py` helper: `corpus_dir(name)` creating `raw/`, `processed/`, `index/`, `evals/`.
4. Loaders (`backend/ingestion/loaders/`), each `load(path) -> LoadedFile(text, metadata)`:
   - `text.py` (.txt), `markdown.py` (.md, keep headings), `pdf.py` (pypdf, per-page text and page offsets), `docx.py` (python-docx, keep heading styles as Markdown `#`), `html.py` (BeautifulSoup, drop nav/script).
   - Register by file extension in `backend/registry.py`.
5. `cleaners.py`: functions `normalize_whitespace`, `fix_hyphenation`, `strip_repeated_lines` (lines repeated on many pages), each independently toggleable. Unit-test each with tiny strings.
6. `backend/ingestion/pipeline.py`: `ingest(corpus, files) -> list[Document]`; writes `processed/documents.jsonl`. `doc_id = sha256(text)[:12]` so re-uploading the same file is detected.
7. **Corpus page (`frontend/pages/1_Corpus.py`)**:
   - Corpus selector/creator in the sidebar (shared component).
   - `st.file_uploader(accept_multiple_files=True)`.
   - Table of documents (title, characters, pages).
   - Raw vs cleaned text side by side with cleaning toggles.
   - Warning banner when extracted text is suspiciously short (a scanned PDF).
8. Add 2-3 small sample files to `sample_corpora/` (public domain or your own notes) with `SOURCES.md`.

**Done when:** uploading a PDF and a Markdown file shows both in the table with readable text.

**You should be able to explain:** why PDF text extraction is lossy and what dedup by content hash buys you.

**Copilot prompt example:** "Implement `PdfLoader` in `backend/ingestion/loaders/pdf.py` following the `Loader` protocol in docs/ARCHITECTURE.md. Return per-page offsets in metadata. Add a pytest using a tiny generated PDF."

---

## Phase 2: Chunking + Chunking Lab (the visual centrepiece)

**Goal:** see exactly how each strategy cuts your text.

**Concept:** chunking, size, overlap (CONCEPTS section 4).

Steps:

1. `backend/chunking/base.py`: the `Chunker` protocol and a helper `make_chunk(doc, start, end, index, **meta)` that slices `doc.text[start:end]` so text and offsets can never disagree.
2. Implement strategies in this order (each one teaches something):
   1. **fixed.py**: sliding window by characters, `size`, `overlap`. Simple loop. Edge case: last window.
   2. **recursive.py**: separators `["\n\n", "\n", ". ", " ", ""]`. Split on the first separator; if a piece is still too big, recurse with the next. Then merge small neighbours up to `size`, adding overlap. (Write it yourself; compare against `langchain-text-splitters` in a test only.)
   3. **sentence.py**: regex sentence splitter (handle abbreviations like "z. B." and "e.g." with a small exception list), then group `n` sentences with sentence-level overlap.
   4. **structure.py**: split on Markdown headings; keep a `heading_path` in metadata ("Kapitel 2 > Dativ"); sub-split oversized sections with the recursive chunker.
   5. **parent_child.py**: produce child chunks (small) each with `parent_id` pointing to a larger parent chunk; store both.
   6. **semantic.py**: embed sentences (TF-IDF at first), compute cosine similarity between neighbours, start a new chunk where similarity falls below a percentile threshold. Implement after Phase 3's embedder exists.
3. `backend/viz/chunk_view.py`: `render_chunks_html(doc_text, chunks) -> str`:
   - Cycle through 8 pastel colors, wrap each chunk in a `<span style="background:...">`.
   - Overlap regions (covered by two chunks) get a striped CSS gradient.
   - Tooltip with chunk index, character range, word count.
   - Render with `st.html` or `streamlit.components.v1.html`, scrollable container.
4. **Chunking Lab page (`frontend/pages/2_Chunking_Lab.py`)**:
   - Pick a document, pick a strategy, sliders for size and overlap.
   - Left: colored text. Right: stats (count, mean/min/max size) and a Plotly histogram of chunk sizes.
   - **Compare mode:** two strategies side by side on the same document.
   - A "boundary quality" indicator: percentage of chunks that end mid-sentence (end char not in `.!?` or newline). A cheap but telling metric.
   - "Save chunks for this corpus" button writes `processed/chunks.<fingerprint>.jsonl`.
5. Unit tests: for every chunker assert `doc.text[c.start:c.end] == c.text`, no chunk exceeds `size` (except unsplittable pieces), and that concatenating non-overlapping parts covers the whole document.

**Done when:** you can switch strategies on a real document and watch the colored blocks change.

**You should be able to explain:** why overlap exists, why recursive beats fixed, and when parent-child helps.

---

## Phase 3: Embeddings + Embedding Explorer

**Goal:** turn chunks into vectors and see them on a map.

**Concept:** embeddings, cosine similarity, lexical vs semantic (CONCEPTS section 5).

Steps:

1. `backend/embeddings/base.py`: `Embedder` protocol (see ARCHITECTURE section 4). L2-normalise all outputs so cosine similarity equals a dot product.
2. **`backend/embeddings/tfidf_lsa.py`**:
   ```python
   from sklearn.feature_extraction.text import TfidfVectorizer
   from sklearn.decomposition import TruncatedSVD
   from sklearn.preprocessing import Normalizer
   from sklearn.pipeline import make_pipeline


   class TfidfLsaEmbedder:
       name = "tfidf_lsa"

       def __init__(self, dim=128):
           self.dim = dim
           self.pipe = None

       def fit(self, texts):
           n_comp = min(self.dim, max(2, len(texts) - 1))  # SVD cannot exceed corpus size
           self.pipe = make_pipeline(
               TfidfVectorizer(
                   sublinear_tf=True, ngram_range=(1, 2), min_df=1, strip_accents=None
               ),
               TruncatedSVD(n_components=n_comp, random_state=0),
               Normalizer(copy=False),
           ).fit(texts)

       def embed_documents(self, texts):
           return self.pipe.transform(texts)

       def embed_query(self, text):
           return self.pipe.transform([text])[0]
   ```
   Persist with `joblib` into `index/tfidf.joblib`. **Important lesson:** this embedder must be re-fit whenever the corpus changes, and the dimension is limited by corpus size. Neural embedders do not have this limitation.
3. **`backend/embeddings/github_models.py`**: POST to `https://models.github.ai/inference/embeddings` with `Authorization: Bearer $GITHUB_TOKEN` and body `{"model": "openai/text-embedding-3-small", "input": [..many texts..]}`.
   - Batch (for example 32-64 texts per request) because requests per day are the scarce resource.
   - Retry with exponential backoff on 429 using `tenacity`; respect `Retry-After`.
   - Check the cache first; only send uncached texts.
   - Increment the budget counter in SQLite per request; raise `EmbeddingQuotaError` when over `GLASSBOX_EMBED_DAILY_BUDGET`.
   - Verify the exact model IDs your token can use via GitHub's model catalog endpoint, and treat the model name as config.
4. `backend/embeddings/cache.py`: SQLite table `(key TEXT PRIMARY KEY, vector BLOB)`, key = `sha256(model + "\0" + text)`. Re-indexing the same corpus then costs zero requests.
5. `backend/viz/embed_plot.py`:
   - `project_2d(vectors, method)` with PCA (fast, linear) or t-SNE (`perplexity < n_samples`; guard small corpora).
   - Plotly scatter colored by document or heading, hover shows chunk preview.
   - Query overlay: embed the question, project it **using the same fitted projector** (PCA supports `transform`; t-SNE does not, so for t-SNE re-run on chunks plus the query), draw a star and lines to the top-k neighbours.
   - Heatmap of the similarity matrix for up to ~40 chunks.
6. **Embedding Explorer page (`frontend/pages/3_Embedding_Explorer.py`)**: choose embedder, "Embed chunks" button with progress bar and cost meter, scatter plot, query box.
7. **Experiment to do and write up:** pick 5 paraphrased questions that share no words with the answer chunk. Compare TF-IDF+LSA vs API embeddings. This is your first real finding.

**Done when:** you can type a question and see its nearest chunks highlighted on the map, and switch embedders.

**You should be able to explain:** what a vector is, why we normalise, why a 2D map can mislead.

---

## Phase 4: Vector store, sharding, Index page

**Goal:** persist vectors in Qdrant and demonstrate sharding.

**Concept:** vector databases, ANN, sharding (CONCEPTS sections 6 and 7).

Steps:

1. `backend/retrieval/numpy_store.py`: implement exact search with `scores = M @ q` and `np.argpartition` for top-k. This is your ground truth for tests.
2. `db/vectorstore.py`: implement the embedded Qdrant persistence adapter:
   ```python
   from qdrant_client import models

   client = container.qdrant  # created and owned by the shared Container
   client.create_collection(
       collection_name="chunks_ab12cd",  # includes pipeline fingerprint
       vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
   )
   client.upsert(
       "chunks_ab12cd",
       points=[
           models.PointStruct(
               id=i,
               vector=vec.tolist(),
               payload={
                   "chunk_id": c.chunk_id,
                   "doc_id": c.doc_id,
                   "text": c.text,
                   **c.metadata,
               },
           )
           for i, (c, vec) in enumerate(zip(chunks, vectors))
       ],
   )
   hits = client.query_points(
       "chunks_ab12cd",
       query=qvec.tolist(),
       limit=5,
       query_filter=models.Filter(
           must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value="..."))]
       ),
   ).points
   ```
   Check the installed `qdrant-client` version's docs, since method names evolve. Only one process may open a local-mode folder at a time, which matters with Streamlit reruns: create the client once with `@st.cache_resource`.
3. `backend/retrieval/sharding.py`: `ShardedStore(base_factory, n_shards, strategy)`.
   - Strategies: `hash_chunk` (balanced), `by_document` (all chunks of a doc together), `by_metadata(key)`.
   - `upsert`: route each chunk to a shard.
   - `search`: query every shard, take each shard's top-k, merge by score, return global top-k with `debug["shard"]`.
   - Test: for `n_shards in (1, 2, 4, 8)`, merged results equal the unsharded NumPy store's results (exact search should match).
4. **Index and Shards page (`frontend/pages/4_Index_and_Shards.py`)**:
   - "Build index" for the selected pipeline config; show chunk count, dimension, time taken.
   - Slider for shard count; bar chart of chunks per shard; table of imbalance (max/mean).
   - **Fan-out diagram:** run a query and draw the question, N shard boxes with their top hits and latency, and the merged list (Plotly or simple HTML/SVG).
   - Raw playground: paste or select a chunk and see its nearest vectors with cosine scores.
   - Collection inspector: payload sample, filters demo.
5. Write `DECISIONS.md` entry: why embedded Qdrant, and that sharding here is a simulation.

**Done when:** you can rebuild an index, change shard count, and prove merged results match the single index.

**You should be able to explain:** exact vs ANN search, HNSW at a high level, what real sharding adds (network, replication, rebalancing).

---

## Phase 5: Retrieval + Retrieval Lab

**Goal:** compare retrieval strategies side by side.

**Concept:** dense, BM25, hybrid RRF, MMR (CONCEPTS section 8).

Steps:

1. `backend/retrieval/dense.py`: embed query, search store, wrap as `RetrievedChunk(retriever="dense")`.
2. `backend/retrieval/bm25.py`: tokenizer that lowercases and splits on non-word characters (use Unicode-aware `\w+` so umlauts survive; optional umlaut folding as a configurable option, since this is a classic failure source). Build `BM25Okapi` over chunk tokens; persist with pickle.
3. `backend/retrieval/hybrid_rrf.py`:
   ```python
   def rrf(rank_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
       scores = {}
       for ranks in rank_lists:
           for r, chunk_id in enumerate(ranks, start=1):
               scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + r)
       return sorted(scores.items(), key=lambda x: x[1], reverse=True)
   ```
   Unit-test with hand-computed examples.
4. `backend/retrieval/mmr.py`: given candidate vectors, iteratively choose the item maximising `lambda * sim(q, d) - (1 - lambda) * max(sim(d, selected))`.
5. Optional `backend/retrieval/rerank_llm.py`: ask the LLM to score each of 10-20 candidates 0-3 in **one** call (JSON output), cached. This is a pointwise LLM rerank. Quota-aware, off by default.
6. `backend/retrieval/query_rewrite.py`: LLM call that turns a follow-up into a standalone query. Off by default.
7. **Retrieval Lab page (`frontend/pages/5_Retrieval_Lab.py`)**:
   - One query box, multi-select of retrievers, slider for k.
   - Columns per retriever: ranked chunks with scores, small badge showing which other retrievers also found it.
   - Overlap Venn-style summary ("dense and BM25 agree on 2 of 5").
   - Optional "mark the correct chunk" toggle that shows each retriever's rank of the correct chunk (feeds the gold set in Phase 8).

**Done when:** one question visibly produces different top-5 lists across retrievers, and you can say why.

**You should be able to explain:** why hybrid usually beats either alone, what RRF's constant 60 does, what MMR trades off.

---

## Phase 6: LLM adapters, generation, basic Chat

**Goal:** a grounded answer with citations, running on free resources.

**Concept:** grounding, citations (CONCEPTS section 9).

Steps:

1. `backend/llm/base.py`: `LLMClient` protocol with a sync `complete(system, user, max_tokens)`. Wrap async SDKs internally with `asyncio.run` (service calls are synchronous). Add a disk cache keyed by hash of (model, system, user).
2. `backend/llm/mock.py`: **offline extractive answerer**. It returns the top chunk's best-matching sentences with `[1]` style citations. This lets you develop the entire app, tests and UI with zero quota.
3. `backend/llm/copilot_sdk.py`: thin adapter. Pattern from the SDK's published examples (verify against the version you pin, as the API is evolving):
   ```python
   import asyncio
   from copilot import CopilotClient
   from copilot.session import PermissionHandler


   async def _ask(prompt: str, model: str) -> str:
       async with CopilotClient() as client:
           async with await client.create_session(
               # The SDK's examples use PermissionHandler.approve_all. For RAG you want NO tool access,
               # so write a small handler that denies every request (check the SDK docs for the exact signature).
               on_permission_request=my_deny_all_handler,
               model=model,
           ) as session:
               reply = await session.send_and_wait(prompt)
               return (
                   reply.data.content if reply else ""
               )  # response shape: confirm in the SDK README
   ```
   This sketch is based on the SDK's published examples and may not match your pinned version exactly. Treat it as a shape, not copy-paste code.
   Notes: the SDK is an agent runtime, so deny tool/permission requests and keep prompts self-contained. Starting a client per call is slow; hold one client in a module-level singleton once it works. Each call may consume premium requests under your plan, so cache aggressively and use the mock for everything except demos and sampled evaluation.
4. `backend/llm/github_models.py`: fallback using `httpx` against GitHub Models' chat completions endpoint with your PAT. Same interface.
5. `backend/generation/prompts.py` (all templates in one file):
   ```
   SYSTEM: You answer strictly from the numbered context. Cite sources like [1], [2].
   If the context does not contain the answer, reply exactly: NOT_FOUND.
   Do not use outside knowledge.
   ```
6. `backend/generation/answer.py`: pack the top chunks as `[1] text...` (cap total characters), call the LLM, parse citations with a regex, return `Answer(text, citations, used_chunks, refused)`.
7. **Chat page (`frontend/pages/6_Chat.py`)** v1: `st.chat_input`, answer with clickable citations that expand the cited chunk, sidebar showing active pipeline and LLM backend with a quota meter.

**Done when:** you can ask a question on a corpus with the mock backend, then switch to Copilot SDK and get a better answer.

**You should be able to explain:** why the prompt says "NOT_FOUND", and what makes an answer "grounded".

---

## Phase 7: LangGraph agent + trace

**Goal:** adaptive plus corrective RAG with a visible trace.

**Concept:** agentic RAG (CONCEPTS section 10).

Steps:

1. `backend/agents/state.py`:
   ```python
   from typing import TypedDict


   class RagState(TypedDict):
       question: str
       standalone_query: str
       route: str  # "direct" | "retrieve"
       retrieved: list  # RetrievedChunk
       relevance: str  # "good" | "poor"
       attempts: int
       answer: str
       refused: bool
       trace: list[dict]  # every node appends {node, input, output, ms}
   ```
2. `backend/agents/nodes.py`: each node is a plain function `state -> partial state`:
   - **route**: rule-based first (very short greeting, or "what is RAG"), LLM-based optional.
   - **retrieve**: call the configured retriever.
   - **grade**: cheap heuristic first (top score threshold; query-term coverage in top chunks). LLM grading optional and sampled.
   - **rewrite**: LLM or heuristic (drop stopwords, add synonyms from titles).
   - **generate**: from Phase 6.
   - **verify**: check every citation index exists, and (optional) one LLM yes/no support check.
3. `backend/agents/graph.py`:
   ```python
   from langgraph.graph import StateGraph, END

   g = StateGraph(RagState)
   g.add_node("route", route)
   g.add_node("retrieve", retrieve)
   g.add_node("grade", grade)
   g.add_node("rewrite", rewrite)
   g.add_node("generate", generate)
   g.add_node("verify", verify)
   g.set_entry_point("route")
   g.add_conditional_edges(
       "route", lambda s: s["route"], {"direct": "generate", "retrieve": "retrieve"}
   )
   g.add_edge("retrieve", "grade")
   g.add_conditional_edges(
       "grade",
       lambda s: (
           "generate"
           if s["relevance"] == "good"
           else ("rewrite" if s["attempts"] < 2 else "refuse")
       ),
       {"generate": "generate", "rewrite": "rewrite", "refuse": END},
   )
   g.add_edge("rewrite", "retrieve")
   g.add_edge("generate", "verify")
   g.add_edge("verify", END)
   app = g.compile()
   ```
   LangGraph's API evolves, so confirm against the installed version. The loop cap (`attempts < 2`) is essential, or you create an infinite loop that burns quota.
4. `backend/viz/trace_view.py`: timeline of nodes with durations; expandable input/output per step; a small Graphviz or Plotly drawing of the graph with the path taken highlighted (`app.get_graph().draw_mermaid()` can give you the structure).
5. Add a toggle on the Chat page: "Simple RAG" vs "Agentic RAG", so you can compare.

**Done when:** an ambiguous question triggers a rewrite loop you can watch, and an unanswerable question ends in a refusal.

**You should be able to explain:** state, nodes, conditional edges, and why bounded loops matter.

---

## Phase 8: Evaluation harness

**Goal:** measure, compare, and stop guessing. **This is the part employers remember.**

**Concept:** gold sets, retrieval metrics (CONCEPTS section 11).

Steps:

1. **Gold set format** (`evals/goldset.jsonl`), one JSON per line:
   ```json
   {"qid": "q001", "question": "...", "reference_answer": "...",
    "gold_chunk_spans": [{"doc_id": "ab12", "start": 1200, "end": 1650}],
    "answerable": true, "type": "factual", "split": "dev"}
   ```
   Store **spans in the source document** (not chunk IDs), so the gold set stays valid when you change chunking. A retrieved chunk counts as a hit if it overlaps a gold span by at least, say, 50% of the gold span or the chunk (configurable).
   Include 10-15% **unanswerable** questions (`answerable: false`) to test refusal. Tag a `split`: `dev` (tune on this) or `test` (look at it rarely).
2. **Building the gold set (UI, `7_Evaluation.py`, tab "Gold set")**:
   - Select text in a document view, write a question and reference answer, save. This hand-labelling is slow but it is the valuable part.
   - Optional "suggest questions" button: LLM drafts questions from a chunk; you must accept/edit each. Never trust generated questions blindly; they are easier than real ones.
   - Target 50-80 questions per corpus, roughly 70/30 dev/test.
3. `backend/evaluation/metrics.py`: `hit_at_k`, `recall_at_k`, `mrr`, `ndcg_at_k`, all pure functions with unit tests on hand-computed examples. Span-overlap helper in the same file.
4. `backend/evaluation/runner.py`: for each pipeline config in an experiment YAML:
   1. Build (or load cached) index for that fingerprint.
   2. For each question, run retrieval only, record the ranked chunks, compute metrics.
   3. Optionally (checkbox, sampled N) run generation and judge.
   4. Write `evals/runs/<run_id>.json` with config, per-question results, aggregates, timings.
   Retrieval-only runs cost zero LLM quota with the TF-IDF embedder and are fully repeatable.
5. `backend/evaluation/judge.py`: prompts for **faithfulness** (claims supported by context?) and **answer correctness** (vs reference). JSON output, cached, run on a sample of 10-20 questions. Record judge model name. Add a "human override" column so you can hand-check judgments and compute **judge-human agreement**.
6. **Evaluation page (`frontend/pages/7_Evaluation.py`)**:
   - Run configuration grid (multi-select chunkers x embedders x retrievers x k).
   - Results table (sortable), plus bar chart per metric, and a heatmap of chunk size vs overlap.
   - **No-retrieval baseline:** ask the LLM the question with no context. If it already answers correctly, the question tests memorisation rather than RAG.
   - Per-question drill-down: question, gold span, what each config retrieved.
7. Experiments to run (save results for the README):
   1. Chunk size 200 / 400 / 800 / 1200 x overlap 0 / 15%.
   2. Fixed vs recursive vs structure-aware.
   3. TF-IDF+LSA vs API embeddings.
   4. Dense vs BM25 vs hybrid.
   5. k = 3, 5, 10 (precision vs recall).

**Done when:** one command or button runs a grid and produces a table where you can say "config X beats Y on dev by Z points, confirmed on test".

---

## Phase 9: Failure analysis + report

**Goal:** explain *why* things fail, not just how often.

**Concept:** failure taxonomy (CONCEPTS section 12).

Steps:

1. `backend/evaluation/failures.py`: `FailureType` enum matching the taxonomy table in CONCEPTS.
2. **Rule-based classifier first** (free, transparent). For each failed question:
   - Gold span spread across two adjacent chunks and neither fully retrieved: `CHUNK_SPLIT`.
   - Gold text not in top-k, but in top-50 candidates: `RANKING_ERROR`.
   - Gold text not in top-50: `RETRIEVAL_MISS`. Sub-check: does the question share content words with the gold span? No overlap hints a lexical-vs-semantic gap.
   - Retrieved correctly but answer unsupported (judge says unfaithful): `HALLUCINATION`.
   - Answerable but answer was `NOT_FOUND`: `WRONG_REFUSAL`. Unanswerable but answered: `MISSING_REFUSAL`.
   - Citation indices pointing to chunks that lack the cited sentence: `CITATION_ERROR`.
   - Gold span text looks garbled (low dictionary ratio, odd characters): `PARSING_FAILURE`.
3. **Manual tagging UI** (`frontend/pages/8_Failure_Analysis.py`): list failed questions one by one with the retrieved chunks, let you assign or override a type and write a note. Doing at least 30 by hand is the real exercise (this is "error analysis").
4. Report the **agreement** between rule-based and manual tags.
5. **Report tab:**
   - Pie/bar of failure types per configuration.
   - "Top 3 fixes" suggestions derived from the biggest buckets (static mapping from failure type to remedy).
   - Before/after: baseline config vs improved config, with failure counts for each bucket.
   - Export as Markdown (`reports/<date>.md`) for pasting into your GitHub README.
6. Close the loop: pick the largest bucket, change one thing, re-run, record the improvement. This story is your portfolio write-up.

**Done when:** you can say "38% of baseline failures were chunk splits; structure-aware chunking cut them to 12%", with numbers from your own runs.

---

## Phase 10: Polish and portfolio

1. README: screenshots or a short GIF of each page, the experiment table, the failure-analysis story, "what I learned", "limitations" (small corpora, free-tier limits, LLM-judge noise).
2. Tests: `pytest` green, plus an integration test running ingest, index, retrieve, evaluate on a 3-document fixture.
3. `ruff` clean, type hints on public functions, docstrings stating *why*, not what.
4. Add GitHub Actions (optional): lint and tests on push, using the mock LLM and TF-IDF embedder so no secrets are needed.
5. `DECISIONS.md` complete. Tag `v1.0`.
6. A 90-second screen recording: upload docs, show chunk view, embedding map, retrieval comparison, agent trace, eval report.

---

## How to feed data (summary)

1. **UI:** Corpus page, drag and drop files, pick or create a corpus name.
2. **Folder:** copy files into `data/corpora/<name>/raw/` and click "Rescan" (or run `python scripts/ingest.py <name>`).
3. Each corpus is isolated, so B1 notes, workshop material and research papers can live side by side and be evaluated separately.
4. Suggested first corpus: **your own notes** (digital text) or 3-5 openly licensed articles. Small is fine: 20-100 pages is plenty for learning every concept.

For third-party material (course books, mock papers), keep it local and uncommitted, and do not publish retrieved excerpts.

## Common pitfalls

- **Streamlit reruns the script on every interaction.** Cache expensive objects with `st.cache_resource` (clients, indexes) and `st.cache_data` (projections), and keep state in `st.session_state`.
- **Local Qdrant allows one opener per folder.** One cached client per process.
- **TF-IDF+LSA with tiny corpora:** SVD components must be fewer than documents/features; the embedder code above guards this.
- **t-SNE perplexity** must be lower than the number of points.
- **Scanned PDFs** return empty text. Detect and warn; do not silently index nothing.
- **Gold labels by chunk ID** go stale when chunking changes. Use character spans.
- **Tuning on the test split** quietly inflates your results.
- **Quota surprises:** show the meter in the sidebar on every page, default to mock/TF-IDF, and fail loudly with a helpful message.

## Suggested weekly rhythm

Work phase by phase. At the end of each: run tests, commit with a meaningful message, write 3-5 sentences in `DECISIONS.md` or a learning log about what surprised you. That log becomes README material.
