# RAG Concepts in Plain Language

Read this once before building, and again after each phase. Each section ends with where you will see it in Glassbox RAG.

---

## 1. What is RAG and why does it exist?

A language model (LLM) knows what it learned in training. It does not know your notes, your company documents, or last week's news,
and when unsure it may confidently invent things (hallucination).

**Retrieval-Augmented Generation** fixes this in two steps:

1. **Retrieve:** find the few passages in *your* documents that are relevant to the question.
2. **Generate:** give those passages to the LLM and say "answer using only this".

Think of an open-book exam. The LLM is the student, and retrieval is the student finding the right pages in the book.
If the student opens the wrong page, even a brilliant student answers badly. **Most RAG failures are retrieval failures**, which is why this project spends so much effort on retrieval and evaluation.

---

## 2. The pipeline, end to end

```
Files -> Load -> Clean -> Chunk -> Embed -> Store/Index   (done once, "indexing")
Question -> (Rewrite) -> Retrieve -> (Grade) -> Generate -> Verify -> Answer   (done per question, "querying")
```

---

## 3. Loading and cleaning

PDFs, Word files and web pages are containers, not text. A loader extracts text. Problems appear here first:
two-column PDFs read in the wrong order, hyphenated line breaks ("Verbin-\ndung"), repeated page headers, tables flattened into nonsense.
**Garbage in, garbage out.** If the text is bad, nothing downstream can fix it.

*Seen in:* Corpus page (raw text preview and cleaning toggles).

---

## 4. Chunking

LLMs and embedding models have limited input size, and a whole book as one vector would be a blurry average of everything.
So we cut documents into **chunks**, small enough to be specific and large enough to make sense alone.

| Strategy | How it cuts | Good for | Weakness |
|---|---|---|---|
| Fixed size | Every N characters/words | Baseline | Cuts mid-sentence, mid-table |
| Recursive | Tries paragraph, then line, then sentence, then word until it fits | General default | Ignores meaning |
| Sentence | Groups whole sentences | Prose, notes | Short sentences lose context |
| Structure-aware | Splits on headings (Markdown, numbered sections) | Docs, courses, legal text | Needs structure to exist |
| Semantic | Starts a new chunk when meaning shifts (embedding similarity drops) | Long, mixed-topic text | Slower, needs embeddings |
| Parent-child | Search small chunks, return the larger parent | Precision plus context | More storage, more logic |

Two knobs matter in every strategy:

- **Chunk size:** small = precise but lacks context; large = context-rich but blurry and costs more tokens.
- **Overlap:** repeating the last bit of chunk A at the start of chunk B, so an idea at the boundary is not lost.

*Seen in:* Chunking Lab. Your text is colored by chunk, overlaps are striped, and stats show chunk count and size distribution.

---

## 5. Embeddings

An **embedding** turns text into a list of numbers (a vector), such that **texts with similar meaning get vectors that point in similar directions**.
"Dativ nach mit" and "Which case follows 'mit'?" should be close even though they share no words.

**Cosine similarity** measures the angle between two vectors: 1 means the same direction, 0 unrelated.

```
cosine(a, b) = (a . b) / (|a| * |b|)
```

Two families you will meet in this project:

- **Sparse / lexical (TF-IDF, BM25):** vectors are about *words*. Fast, no model, great for exact terms and names. Cannot match synonyms or other languages.
- **Dense / semantic (neural embeddings):** vectors are about *meaning*. Handles paraphrase. Can miss exact rare terms.

Glassbox RAG ships two embedders:

1. **TF-IDF + LSA** (offline, no download): TF-IDF counts weighted words, then LSA (a matrix technique called truncated SVD) compresses them into a few hundred dimensions so words that co-occur get grouped. It is a *classical* dense embedding. Its limits (no real semantics, must be refit when the corpus changes) are a teaching point.
2. **API embeddings via GitHub Models** (free tier, rate limited): real neural semantics. Used sparingly and cached.

Comparing the two on the same questions is one of the best experiments in the project.

*Seen in:* Embedding Explorer. Chunks as dots in 2D, your question as a star, lines to its nearest neighbours.
Note: the 2D map is a **lossy squash** of hundreds of dimensions. Use it for intuition, not proof.

---

## 6. Vector databases

A **vector database** stores vectors and answers: "give me the k vectors closest to this one", fast.

- **Exact search:** compare against every vector. Perfect, but slow at scale. With a small dataset it is totally fine, and Glassbox RAG includes a NumPy brute-force store so you can see how simple the core idea is.
- **Approximate nearest neighbour (ANN):** build a clever index that finds *almost* the best answer much faster. The popular one is **HNSW**: a layered graph where you hop from far-away nodes toward closer ones, like zooming from country to city to street.
- **Payload / metadata:** each vector carries data (source file, heading, page) so you can **filter** ("only chapter 3").

**Qdrant** is the database used here, in *embedded local mode*: a normal Python package that stores data in a folder. No Docker, no server.

*Seen in:* Index and Shards page (collection size, dimension, metadata, a "search by raw vector" playground).

---

## 7. Sharding, replication, partitioning

When data outgrows one machine, you split it.

- **Sharding:** split the data across machines. Each shard holds a different part. A query goes to **all shards** (fan-out), each returns its best k, and a coordinator **merges** them.
- **Replication:** copy the same data to several machines for speed and fault tolerance.
- **Partitioning by metadata:** split by meaning (per corpus, per tenant, per language) so queries touch fewer partitions.

With a small dataset you do not *need* sharding. Glassbox RAG **simulates** it so you can see routing, balance and merging.
It is honest about being a simulation: embedded Qdrant is one node.

*Seen in:* Index and Shards page. Change the shard count and watch the distribution and the fan-out.

---

## 8. Retrieval strategies

- **Dense retrieval:** embed the query, find nearest chunk vectors.
- **BM25:** the classic keyword ranking (like a smarter Ctrl+F). Rewards rare matching words, penalises very long chunks.
- **Hybrid with RRF:** run both and merge. **Reciprocal Rank Fusion** gives each result `1 / (60 + rank)` from each list and sums. No score tuning needed, because ranks, not raw scores, are combined.
- **MMR (Maximal Marginal Relevance):** picks results that are relevant *and different from each other*, so you do not get five near-duplicate chunks.
- **Reranking:** retrieve 20 candidates cheaply, then reorder with a smarter (slower) judge. Real systems use a cross-encoder model. Since no model downloads are allowed here, Glassbox RAG offers an optional LLM-based reranker and compares it with hybrid+MMR.
- **Query rewriting:** the user's wording is often a poor search query ("what about the other one?"). Rewriting makes it self-contained.
- **Top-k:** how many chunks you keep. Too few misses answers; too many drowns the LLM in noise and costs tokens.

*Seen in:* Retrieval Lab. The same question run through each retriever side by side, with scores and overlaps highlighted.

---

## 9. Generation and grounding

After retrieval, the prompt contains instructions, the numbered chunks, and the question. Good practice:

- Tell the model to **answer only from the context** and say "not found" otherwise.
- Require **citations** like `[2]` so answers can be checked.
- Keep context short. Models can lose information buried in the middle of very long prompts.

**Grounding** means every claim in the answer is supported by the retrieved text. **Hallucination** is a claim that is not.

---

## 10. Agentic RAG (LangGraph)

A plain pipeline always does the same steps. An **agent** decides what to do next. A graph of nodes makes it explicit:

```
question -> route
  route -> "no retrieval needed" -> generate
  route -> retrieve -> grade
        grade: relevant     -> generate -> verify -> answer
        grade: not relevant -> rewrite query -> retrieve (max 2 loops) -> or answer "I don't know"
```

This is **adaptive RAG** (route by question type) combined with **corrective RAG** (grade, then fix or refuse).
**LangGraph** models this as a state machine: nodes read and update a shared *state*, and conditional edges choose the next node.

*Seen in:* Chat page, with a step-by-step trace panel.

---

## 11. Evaluation

You cannot improve what you do not measure. Evaluation needs a **gold set**: questions with known correct source passages and reference answers.

**Retrieval metrics (free, deterministic, run these first):**

| Metric | Question it answers |
|---|---|
| Hit@k | Did the right chunk appear in the top k at all? |
| Recall@k | What fraction of the needed chunks appeared in the top k? |
| MRR | How high was the first right chunk? (1/rank, averaged) |
| nDCG@k | Are right chunks ranked above wrong ones, weighted by position? |

**Generation metrics (cost LLM calls, run on samples):**

| Metric | Question it answers |
|---|---|
| Faithfulness | Is every claim in the answer supported by the retrieved chunks? |
| Answer correctness | Does the answer match the reference answer? |
| Refusal accuracy | Does it say "not found" when the answer truly is not in the corpus, and only then? |

**LLM-as-judge** means asking an LLM to grade answers. It is convenient but biased and noisy. Always hand-check a sample and report agreement.

**Overfitting warning:** if you tune settings against the same 40 questions you report on, your score is flattering. Keep a **held-out test split** that you do not tune on.

---

## 12. Failure analysis

Averages hide *why* things fail. A **failure taxonomy** sorts failures into causes so you fix the right layer:

| Category | Symptom | Typical fix |
|---|---|---|
| Parsing failure | Answer text never made it into the corpus correctly | Better loader/cleaner |
| Chunk split | Answer sits across two chunks, neither retrieved fully | Larger size, more overlap, structure-aware |
| Retrieval miss | Right chunk not in top k | Hybrid, query rewrite, larger k, better embedder |
| Ranking error | Right chunk retrieved but ranked low | MMR/rerank, smaller k |
| Context noise | Right chunk present, buried among noise | Fewer, better chunks |
| Hallucination | Claim not in any retrieved chunk | Stricter prompt, verifier |
| Wrong refusal | Answer existed but the system said "not found" | Grader threshold, rewrite |
| Missing refusal | Answer did not exist but system answered anyway | Stronger "not found" rule |
| Citation error | Citation points to a chunk that does not say it | Citation checker |

The workflow is: run evaluation, **read the failures by hand**, name the patterns, count them, fix the biggest bucket, re-run.

---

## 13. Glossary

- **Token:** a piece of a word; models count length in tokens (about 0.75 words in English).
- **Context window:** the maximum tokens an LLM can read at once.
- **Index:** a data structure that makes searching fast.
- **Fingerprint:** a hash of a configuration, used to tell experiments apart.
- **Payload:** metadata attached to a vector.
- **Fan-out / merge:** query all shards, combine the results.
- **Cold start:** the first query on an empty or unindexed corpus.
