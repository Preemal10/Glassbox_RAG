# SKILLS.md

Repeatable recipes for extending Glassbox_RAG. Each skill is a checklist: follow it in order.
For Copilot's automatic skill loading, you can later split each recipe into `.github/skills/<name>/SKILL.md`
(check GitHub's current documentation for the exact format). Until then, reference this file in your prompt:
"Follow the *add-chunker* skill in SKILLS.md to implement X."

---

## add-corpus

Use when: you want to learn RAG on new material.

1. Create a corpus in the UI (Corpus page), or `mkdir data/corpora/<name>/raw`.
2. Drop files in. Supported: PDF, DOCX, MD, TXT, HTML.
3. Check the extracted text on the Corpus page. If it is garbled or empty, fix the loader or cleaner before anything else.
4. Copy `configs/pipeline.default.yaml` to `configs/pipelines/<name>.yaml` and set `corpus: <name>`.
5. Ingest, chunk, embed, index (Index page or `scripts/ingest.py`).
6. Write 10 gold questions before changing any setting.
7. Licensing: if the material is third-party, keep it local and uncommitted.

## add-loader

Use when: a new file type is needed.

1. Create `backend/ingestion/loaders/<type>.py` with `load(path) -> LoadedFile(text, metadata)`.
2. Preserve structure that later stages can use: headings as Markdown `#`, page boundaries in `metadata["page_offsets"]`.
3. Raise `LoaderError` with a human-readable message on failure.
4. Register the extension in `registry.py`.
5. Test with a tiny fixture in `tests/fixtures/`. Assert non-empty text and expected headings.
6. Show a preview in the Corpus page automatically (no page change should be needed).

## add-chunker

Use when: you want a new splitting strategy.

1. Create `backend/chunking/<name>.py` implementing `Chunker` (`name`, `chunk(doc) -> list[Chunk]`).
2. Build chunks only via `make_chunk(...)` so offsets always match the text.
3. Expose parameters (`size`, `overlap`, ...) as constructor args with defaults, and a `params_schema` for UI sliders.
4. Register in `registry.py`.
5. Tests: offset integrity, size limit, coverage of the whole document, deterministic output, behaviour on empty and tiny documents.
6. Open the Chunking Lab and visually inspect it on a messy real document. Add a note to `DECISIONS.md` about when it helps.

## add-embedder

Use when: you want another way to turn text into vectors.

1. Implement `Embedder` in `backend/embeddings/<name>.py`: `fit`, `embed_documents`, `embed_query`, `dim`.
2. L2-normalise outputs.
3. If it calls an external service: batch inputs, use `cache.py`, retry 429 with backoff, count against the budget.
4. Register in `registry.py`.
5. Tests with a fake transport (no network). Check shape, normalisation, determinism, cache hits on a second call.
6. Run the paraphrase experiment (questions that share no words with their answer) and record the result.

## add-vector-store

Use when: you want a different database or index type.

1. Keep the `VectorStore` protocol and exact in-memory search implementation in `backend/retrieval/`; put persistence adapters in `db/vectorstore.py`. Support `upsert`, `search`, `count`, `reset`, and filters via a plain dict.
2. Compare against `numpy_store` in a test: top-k must match for exact-search backends.
3. Handle one-process-per-folder limits for embedded databases.
4. Register in `registry.py`. Check it works under the shard wrapper.
5. Show collection stats on the Index page.

## add-retriever

Use when: you want a new way to find chunks.

1. Implement `Retriever` in `backend/retrieval/<name>.py` returning `RetrievedChunk` with `retriever` set and `debug` filled (raw scores, ranks from sub-retrievers).
2. Keep scoring logic in pure functions and test them with hand-computed numbers.
3. Register and add to the Retrieval Lab multi-select (automatic from the registry).
4. Add it to an experiment YAML and compare against `dense`, `bm25`, `hybrid_rrf` on the gold set.

## add-agent-node

Use when: you want a new step in the LangGraph agent.

1. Write a pure function `node(state) -> dict` in `backend/agents/nodes.py` returning only the changed keys.
2. Append a trace entry `{node, input, output, ms}` for every execution.
3. Add the node and its edges in `backend/agents/graph.py`. Any loop needs an explicit counter and a maximum.
4. Provide a cheap heuristic implementation first and an LLM implementation behind a flag.
5. Test with a stub retriever and the mock LLM: assert the path taken for 3 scenarios (answerable, needs rewrite, unanswerable).
6. Confirm the trace panel shows the new node.

## add-viz-page

Use when: a stage should become visible.

1. Put drawing logic in `backend/viz/<name>.py` returning a Plotly figure or an HTML string. No Streamlit calls there.
2. Create `frontend/pages/<n>_<Title>.py` that only: picks inputs, calls backend services, renders the figure.
3. Cache heavy computation with `st.cache_data` and keep state in `st.session_state`.
4. Add a one-paragraph "What am I looking at?" explainer on the page. The project's purpose is learning.
5. Handle empty states (no corpus, no index yet) with a helpful message and a button to the page that fixes it.

## add-eval-metric

Use when: you need a new measurement.

1. Implement a pure function in `backend/evaluation/metrics.py` (retrieval) or `backend/evaluation/judge.py` (LLM-based).
2. Unit-test with at least 3 hand-computed examples including edge cases (no gold, all gold found, ties).
3. For LLM-based metrics: JSON-only output, cache, sample-only by default, record judge model, support human override.
4. Add the metric to the runner's aggregate output and the results table.
5. Document its meaning in `docs/CONCEPTS.md` section 11 in one or two sentences.

## add-failure-category

Use when: manual review reveals a pattern the taxonomy does not capture.

1. Add the value to `FailureType` in `backend/evaluation/failures.py`.
2. Write a rule-based detector if one is feasible; otherwise leave it manual-only.
3. Add a remedy suggestion in the failure-to-fix mapping.
4. Add the row to the taxonomy table in `docs/CONCEPTS.md`.
5. Re-tag existing manual labels if the new category splits an old one, and note it in `DECISIONS.md`.

## run-experiment

Use when: comparing configurations.

1. Write `configs/experiments/<name>.yaml` listing the values to vary.
2. Run on the `dev` split. Do not look at `test` yet.
3. Read at least 20 failures by hand before changing anything.
4. Change one thing, re-run, record before/after numbers.
5. Confirm the winner on `test` once, and write the finding into the README results section.

## debug-bad-answer

Use when: the chat gave a wrong answer.

1. Open the trace. Was the right chunk retrieved? If no: go to the Retrieval Lab with the same query.
2. If retrieved but low-ranked: try hybrid, MMR, smaller k.
3. If never in candidates: check the chunk view. Was the answer split or garbled at parsing?
4. If retrieved and top-ranked but the answer is wrong: inspect the prompt (context packing, instruction), then the model.
5. Add the question to the gold set with its correct span so the failure is permanently tested.
