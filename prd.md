# PRD — Local Elasticsearch RAG (Python + uv + LangChain + OpenAI)

## 1) Summary

Build a **local, file-first RAG system** that ingests arbitrary PDFs and supports **hybrid retrieval (BM25 + dense)** with **RRF re-ranking** and **LLM-generated answers with citations**.
Tech: **Python**, **uv** for env/build, **LangChain** for the pipeline, **OpenAI** for embeddings + LLM (no reasoning models), **Elasticsearch** running locally.

---

## 2) Goals & Non-Goals

**Goals**

* Local **Elasticsearch** index storing text + vectors.
* **PDF ingestion**: reliably extract **text** (MVP), with optional **images/tables** extraction.
* **Chunking**: configurable, sensible defaults for PDFs.
* **Embeddings**: OpenAI `text-embedding-3-large` (3072-dim) by default.
* **Hybrid search**: BM25 + vector KNN and **RRF** fusion to produce final context.
* **Answering**: OpenAI (e.g., `gpt-4o-mini`) generates grounded answer + citations.
* Simple **CLI** + **FastAPI** endpoints; reproducible with `uv` and `docker compose`.

**Non-Goals (v1)**

* Multi-tenant auth, full UI, or advanced feedback learning.
* Heavy reasoning models, or non-OpenAI LLMs/embedders.
* Online deployment (cloud). Local is the target.

---

## 3) Users & Primary Use Cases

* Individual engineer running local RAG over PDFs.
* Use cases: Q&A over a folder of PDFs, quick semantic lookup + hybrid search, copy-ready answers with citations.

---

## 4) Functional Requirements

1. **Local ES**: Dockerized Elasticsearch 8.x, single node, persistent volume.
2. **PDF Processing**

   * MVP: extract text + page numbers; store file path, title, created_at.
   * Optional (stretch):
     a) **Images**: extract images, caption via OCR or `gpt-4o-mini` vision, index captions as text.
     b) **Tables**: extract via `pdfplumber`/`camelot`, serialize to markdown/CSV-like text, index.
3. **Chunking**

   * Default: token-aware **RecursiveCharacterTextSplitter** (e.g., 800 tokens / 120 overlap).
   * Optional: header-aware splitter (MarkdownHeaderTextSplitter) when PDFs are structured.
4. **Vectorization**

   * OpenAI embeddings (`text-embedding-3-large` by default; env-switchable to `3-small`).
5. **Indexing**

   * ES index with fields: `content`, `doc_id`, `chunk_id`, `page`, `metadata`, `embedding (dense_vector, 3072)`; cosine similarity.
6. **Retrieval**

   * **BM25**: `match`/`match_phrase` on `content`.
   * **Vector**: ES KNN with dense vectors.
   * **RRF** fusion (client-side) to combine BM25@k and KNN@k into final top-k.
7. **Re-ranking**

   * **RRF** is required. (Optional mode: LLM score-rerank for ablation, but not required.)
8. **Answering**

   * LangChain RAG chain (stuff/refine) with **grounding guardrails**:

     * “Use only provided context; if missing, say you don’t know.”
     * Always **return citations**: `filename:page`.
9. **Interfaces**

   * **CLI**: `ingest`, `query` commands.
   * **API** (FastAPI): `/ingest`, `/query` (returns answer + sources), `/health`.
10. **Observability**

    * Basic timing logs (ingest time, embed time, query latency), and retrieval debug output.
11. **Config**

    * `.env` / env vars: `OPENAI_API_KEY`, `ES_URL`, `ES_INDEX`, `OPENAI_EMBED_MODEL`, `OPENAI_CHAT_MODEL`.
12. **Performance Targets (local dev)**

    * Ingest: ≥ 2 PDFs/min (text-only) on a laptop.
    * Query p50 end-to-end < 2.0s (for k=8+8, fusion=RRF) excluding cold ES start.
13. **Acceptance Criteria**

    * All bullets in the “最低要求” met:

      * Local ES; PDF text extracted; chunking; embeddings; indexing to ES; **hybrid search**; **RRF** or reranker for final ranking; LLM answers using retrieved results.
    * Optional: images/tables extraction works on at least one sample PDF.

---

## 5) Architecture (high level)

* **Ingestion Service**

  * PDF Loader → Chunker → Embedder → ES Indexer
* **Query Service**

  * User Query → Embed → (BM25 search + Vector KNN) → **RRF** → LangChain QA → Answer + Citations
* **Storage**

  * Elasticsearch index (`rag_docs_v1`) with text + `dense_vector`.

---

## 6) Data Model (ES mapping)

* `content` (text) – BM25 searchable
* `embedding` (dense_vector, dims=3072, `index:true`, `similarity:cosine`)
* `doc_id` (keyword), `chunk_id` (keyword)
* `source` (keyword, file path/basename)
* `page` (integer)
* `metadata` (object: title, created_at, etc.)

---

## 7) RAG Details

* **Chunking defaults:** 800 tokens / 120 overlap; keep page boundary hints in metadata.
* **Hybrid retrieval:** fetch BM25@12 and KNN@12; **RRF(k=60)** → top 10 for generation.
* **Answering prompt (system-style):**

  * “Answer strictly from the provided context. If context is insufficient, say you don’t know. Return a short answer followed by bullet citations of the form `filename:page`.”

---

## 8) Security & Privacy

* Keys via env; never log keys or raw documents.
* Local only; no network exposure by default (FastAPI binds 127.0.0.1).

---

## 9) Risks & Mitigations

* **PDF variability** → start with robust text pipeline (`pypdf` + `pdfplumber` fallback).
* **Vector dim mismatch** → mapping generated from selected embedding model once at index creation.
* **ES memory** → set JVM opts to 1–2 GB for laptop; small shards.

---

# Actionable Implementation Plan

## A. Repo & Tooling (Day 0)

**Structure**

```
rag-es/
├─ pyproject.toml
├─ uv.lock                      # generated by uv
├─ .env.example
├─ docker-compose.yml           # Elasticsearch
├─ src/
│  ├─ config.py
│  ├─ es_index.py               # create index, mappings
│  ├─ pdf_load.py               # text/img/table extraction
│  ├─ chunking.py
│  ├─ embed.py
│  ├─ ingest.py                 # pipeline: load → chunk → embed → index
│  ├─ retrievers/
│  │   ├─ bm25.py
│  │   ├─ vector.py
│  │   └─ hybrid_rrf.py
│  ├─ rag_chain.py              # LangChain QA chain
│  ├─ api.py                    # FastAPI endpoints
│  └─ cli.py                    # Typer CLI: ingest/query
└─ tests/
```

**pyproject (key deps)**

* `langchain`, `langchain-community`, `openai`, `tiktoken`
* `elasticsearch` (8.x)
* `pypdf`, `pdfplumber` (text + tables), `pymupdf` (optional images)
* `fastapi`, `uvicorn`, `typer`, `python-dotenv`
* `rich`, `pydantic`
* (optional OCR) `pytesseract`, `Pillow`

**uv**

* `uv init` → add deps in `pyproject.toml`
* `uv sync`

**Docker (Elasticsearch)**

```yaml
# docker-compose.yml
services:
  es:
    image: docker.elastic.co/elasticsearch/elasticsearch:8.14.0
    environment:
      - discovery.type=single-node
      - xpack.security.enabled=false
      - ES_JAVA_OPTS=-Xms1g -Xmx1g
    ports: ["9200:9200"]
    volumes: ["esdata:/usr/share/elasticsearch/data"]
volumes: { esdata: {} }
```

## B. Index & Config (Day 1)

* Implement `src/es_index.py`:

  * Create index with mapping for selected embedding dims (read from `OPENAI_EMBED_MODEL`).
  * Idempotent: if exists, skip or validate.
* `.env.example`:

  * `OPENAI_API_KEY=`
  * `ES_URL=http://localhost:9200`
  * `ES_INDEX=rag_docs_v1`
  * `OPENAI_EMBED_MODEL=text-embedding-3-large`
  * `OPENAI_CHAT_MODEL=gpt-4o-mini`

## C. Ingestion (Days 1–2)

* `pdf_load.py`:

  * Extract **text per page** with `pypdf` (fallback to `pdfplumber`).
  * Optional flags:

    * `--tables`: extract table text via `pdfplumber`/`camelot`.
    * `--images`: extract images via `pymupdf`; generate captions:

      * OCR via `pytesseract` or (optional) send to `gpt-4o-mini` vision for a 1–2 sentence caption; store as `content` with tag `type=image`.
* `chunking.py`:

  * `RecursiveCharacterTextSplitter` (token aware) with defaults; expose CLI args.
* `embed.py`:

  * Thin wrapper around `OpenAIEmbeddings` (LangChain).
* `ingest.py`:

  * Walk a folder of PDFs → load → chunk → embed → bulk index to ES (batch size 128).
* CLI:

  * `uv run python -m src.cli ingest --path ./docs --images --tables`
  * Emits counts, timing.

## D. Retrieval & RRF (Day 3)

* `retrievers/bm25.py`: ES `search` on `content` (top_k).
* `retrievers/vector.py`: ES KNN query on `embedding` (top_k, cosine).
* `retrievers/hybrid_rrf.py`:

  * Fetch BM25@K1 and KNN@K2.
  * **RRF**: score(doc) = Σ 1/(k + rank_m(doc)), with `k=60` default.
  * Return merged, deduped top_k, preserving `source` + `page`.

## E. QA Chain (Day 3–4)

* `rag_chain.py`:

  * Build **LangChain** `ChatOpenAI` + `PromptTemplate` + `Runnable`:

    * `retriever = HybridRRFRetriever(...)`
    * Stuff top-k chunks; include **citations** fields.
  * Output schema:

    * `answer`, `citations: [{source, page, snippet}]`, `latency_ms`.

**Prompt (concise)**

```
You are a careful assistant. Use ONLY the Context to answer the Question.
If the answer is not in Context, say “I don’t know from these documents.”
Return a short answer, then a bullet list of citations as file:page.

Question: {question}
Context:
{context}
```

## F. API & CLI (Day 4)

* **FastAPI** `/ingest` (folder path), `/query` (q: str, k_bm25, k_knn), `/health`.
* **CLI**:

  * `uv run python -m src.cli query "What is X?" --k-bm25 12 --k-knn 12 --topk 10`

## G. Tests & Acceptance (Day 5)

* Unit tests for: mapping creation, chunker, RRF merger, citation formatting.
* E2E:

  1. `docker compose up -d`
  2. `uv run python -m src.cli setup-index`
  3. `uv run python -m src.cli ingest --path ./sample_pdfs`
  4. `uv run python -m src.cli query "test question"`
* Verify: hybrid works, citations present, RRF behavior sane.

## H. Optional Stretch (Day 6–7)

* **Tables**: convert to markdown; index with `type=table`.
* **Images**: OCR or short LLM caption; index with `type=image`.
* **LLM score-rerank** (toggle): ask `gpt-4o-mini` to score relevance 1–5 on top 20, then re-rank.
* **Quality eval**: small golden set with NDCG/MAP@k script.
* **MMR** retriever variant to diversify chunks.

---

## Commands Cheat-Sheet

```bash
# 0) Start ES
docker compose up -d

# 1) Setup env & deps
uv sync

# 2) Create index
uv run python -m src.cli setup-index

# 3) Ingest PDFs (text MVP)
uv run python -m src.cli ingest --path ./docs

# (Optional) with tables/images
uv run python -m src.cli ingest --path ./docs --tables --images

# 4) Query
uv run python -m src.cli query "How do we do hybrid search?"

# 5) API
uv run uvicorn src.api:app --reload
```

---

## Implementation Notes & Defaults

* **Models**

  * Embeddings: `text-embedding-3-large` (dims=3072). Switchable via env.
  * LLM: `gpt-4o-mini` (fast/cost-effective). “No reasoning models.”
* **Chunking**: 800/120 works well for PDFs; expose flags for tuning.
* **Top-k**: BM25@12 + KNN@12 → RRF → top 10 to the LLM.
* **Citations**: `basename.pdf:page` + 1–2-line snippet for transparency.
* **Cost control**: Cache embeddings locally (SQLite/duckdb kv) keyed by (filehash, chunkhash, model).

---

## Done = ✅ when

* You can run the five commands in the cheat-sheet and:

  * ES comes up locally,
  * PDFs are ingested and chunked,
  * Hybrid search with **RRF** returns ranked passages,
  * `gpt-4o-mini` produces a grounded answer **with citations**,
  * (Optional) images/tables ingestion toggles work on a sample.

If you want, I can also draft the initial `pyproject.toml`, `docker-compose.yml`, and the `setup-index`/`ingest` scripts inline next.
