# Glassbox RAG

A hands-on, visual laboratory for **learning and evaluating Retrieval-Augmented Generation (RAG)**.
Upload any documents (course notes, workshop material, research papers, docs) and watch every stage of the pipeline happen: 
**loading → chunking → embedding → indexing/sharding → retrieval → generation → evaluation**.

---

## Why this project exists

Most RAG demos are "load PDF, ask question". They hide everything that matters. Glassbox_RAG does the opposite:

- Every stage is **visible** (colored chunk views, 2D embedding maps, shard distribution, agent traces).
- Every stage is **swappable** (chunkers, embedders, vector stores, retrievers, LLMs behind small interfaces).
- Every change is **measurable** (an evaluation harness compares configurations and classifies failures).
- Any corpus works. The project core knows nothing about German, workshops, or papers.

## Features

| Area | What you can do |
|---|---|
| Corpus | Upload PDF, DOCX, MD, TXT, HTML. Manage multiple named corpora. |
| Chunking Lab | Compare fixed, recursive, sentence, structure-aware, semantic, parent-child chunking. See chunks highlighted on the source text. |
| Embedding Explorer | 2D map (PCA / t-SNE) of chunks, query point, nearest neighbours, similarity heatmap. |
| Index and Shards | Qdrant (embedded, no Docker) plus a teaching shard simulator: hash routing, fan-out, merge. |
| Retrieval Lab | Dense vs BM25 vs hybrid (RRF) vs MMR side by side, with scores. |
| Chat | Adaptive / corrective RAG as a LangGraph agent, with a visible trace and citations. |
| Evaluation | Gold question set, metric runs over configuration grids, failure taxonomy, report page. |

## Cost and hardware constraints (by design)

- **No paid APIs, no OpenAI/Anthropic keys.**
- **No local model downloads.** Nothing like sentence-transformers or Ollama is required.
- Generation goes through the **GitHub Copilot SDK** (or GitHub Models free tier as a fallback).
- Embeddings: a built-in **TF-IDF + LSA** embedder (offline, no model) and an optional **GitHub Models** embedding API (free tier, rate limited, cached).
- Vector DB: **Qdrant in embedded local mode** (`pip install`, no server).

## Architecture at a glance

```mermaid
flowchart LR
  A[Upload files] --> B[Loaders]
  B --> C[Chunkers]
  C --> D[Embedders]
  D --> E[(Vector store / shards)]
  C --> F[BM25 index]
  Q[Question] --> G[LangGraph agent]
  G --> H[Retrievers: dense, BM25, hybrid]
  E --> H
  F --> H
  H --> I[LLM adapter: Copilot SDK]
  I --> J[Answer + citations + trace]
  J --> K[Evaluation harness]
  K --> L[Failure analysis report]
```

Details: `docs/ARCHITECTURE.md`. Concepts in plain language: `docs/CONCEPTS.md`.

## Quick start (target state)

```powershell
git clone <your-repo-url> Glassbox_RAG
cd Glassbox_RAG
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env # add GITHUB_TOKEN only if you want API embeddings / fallback LLM
streamlit run frontend/Home.py
```

Run tests: `pytest -q`. Lint: `ruff check .` followed by `ruff format .`.

## Tech stack

Python 3.11+, Streamlit, Plotly, scikit-learn, rank-bm25, Qdrant (local mode), LangGraph, httpx, pydantic,
SQLite, pypdf, python-docx, BeautifulSoup, pytest, ruff.

## Project documents

| File | Purpose |
|---|---|
| `docs/IMPLEMENTATION.md` | Step-by-step build plan, phase by phase |
| `docs/ARCHITECTURE.md` | Folder structure, interfaces, data flow |
| `docs/CONCEPTS.md` | RAG concepts explained simply |
| `AGENTS.md` | Rules for AI coding agents (Copilot) working in this repo |
| `SKILLS.md` | Repeatable recipes: add a chunker, add a metric, and so on |

## Data and licensing notice

Do not commit private or copyrighted material. `data/` is git-ignored. Sample corpora in `sample_corpora/`
must be public domain or openly licensed, with attribution in `sample_corpora/SOURCES.md`.
