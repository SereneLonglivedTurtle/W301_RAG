# System Architecture

## High-Level Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAG-ES SYSTEM                           │
│                                                                 │
│  ┌──────────────┐              ┌──────────────┐                │
│  │   CLI/API    │              │  FastAPI     │                │
│  │  Interface   │              │  Server      │                │
│  └──────┬───────┘              └──────┬───────┘                │
│         │                             │                         │
│         └─────────────┬───────────────┘                         │
│                       │                                         │
│         ┌─────────────▼─────────────┐                          │
│         │    RAG Chain Manager       │                          │
│         │  (rag_chain.py)            │                          │
│         └─────────────┬──────────────┘                          │
│                       │                                         │
│         ┌─────────────▼─────────────┐                          │
│         │   Hybrid Retriever         │                          │
│         │  (hybrid_rrf.py)           │                          │
│         └─────┬──────────────┬──────┘                          │
│               │              │                                  │
│      ┌────────▼─────┐  ┌────▼────────┐                         │
│      │ BM25 Search  │  │ Vector KNN  │                         │
│      │ (bm25.py)    │  │ (vector.py) │                         │
│      └────────┬─────┘  └────┬────────┘                         │
│               │              │                                  │
│               └──────┬───────┘                                  │
│                      │                                          │
│         ┌────────────▼────────────┐                             │
│         │   Elasticsearch          │                             │
│         │  (Docker Container)      │                             │
│         │                          │                             │
│         │  • Text Fields (BM25)    │                             │
│         │  • Vector Fields (KNN)   │                             │
│         │  • Metadata              │                             │
│         └──────────────────────────┘                             │
└─────────────────────────────────────────────────────────────────┘
```

## Ingestion Pipeline

```
PDF Files (documents/)
    │
    ▼
┌─────────────────────┐
│  PDF Loader         │
│  (pdf_load.py)      │  ── Uses pypdf/pdfplumber
│                     │  ── Extracts text per page
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Text Chunker       │
│  (chunking.py)      │  ── RecursiveCharacterTextSplitter
│                     │  ── 800 tokens / 120 overlap
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Embedder           │
│  (embed.py)         │  ── OpenAI text-embedding-3-large
│                     │  ── Batch processing (128/batch)
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  ES Indexer         │
│  (ingest.py)        │  ── Bulk indexing to ES
│                     │  ── Progress tracking
└─────────┬───────────┘
          │
          ▼
    Elasticsearch
   (indexed data)
```

## Query Pipeline

```
User Question
    │
    ▼
┌──────────────────────────┐
│  Query Embedding         │
│  (embed.py)              │ ── OpenAI embedding
└──────────┬───────────────┘
           │
           ├──────────────────────┐
           │                      │
           ▼                      ▼
┌──────────────────┐   ┌──────────────────┐
│  BM25 Search     │   │  Vector KNN      │
│  (bm25.py)       │   │  (vector.py)     │
│                  │   │                  │
│  • Match query   │   │  • Cosine sim    │
│  • Top 12        │   │  • Top 12        │
└────────┬─────────┘   └────────┬─────────┘
         │                      │
         └──────────┬───────────┘
                    │
                    ▼
         ┌────────────────────┐
         │  RRF Fusion        │
         │  (hybrid_rrf.py)   │  ── score = Σ 1/(k+rank)
         │                    │  ── k=60, merge & dedupe
         └──────────┬─────────┘
                    │
                    ▼
         ┌────────────────────┐
         │  Top-10 Chunks     │
         └──────────┬─────────┘
                    │
                    ▼
         ┌────────────────────┐
         │  Context Builder   │  ── Format chunks with
         │  (rag_chain.py)    │     source & page info
         └──────────┬─────────┘
                    │
                    ▼
         ┌────────────────────┐
         │  LLM Generator     │  ── GPT-4o-mini
         │  (OpenAI)          │  ── Grounded prompt
         │                    │  ── Return citations
         └──────────┬─────────┘
                    │
                    ▼
         ┌────────────────────┐
         │  Answer +          │
         │  Citations         │
         └────────────────────┘
```

## Data Model

### Elasticsearch Index Schema

```json
{
  "mappings": {
    "properties": {
      "content": {
        "type": "text",
        "analyzer": "standard"
      },
      "embedding": {
        "type": "dense_vector",
        "dims": 3072,
        "index": true,
        "similarity": "cosine"
      },
      "doc_id": {
        "type": "keyword"
      },
      "chunk_id": {
        "type": "keyword"
      },
      "source": {
        "type": "keyword"
      },
      "page": {
        "type": "integer"
      },
      "metadata": {
        "type": "object",
        "properties": {
          "title": { "type": "text" },
          "created_at": { "type": "date" },
          "file_path": { "type": "keyword" },
          "chunk_type": { "type": "keyword" }
        }
      }
    }
  }
}
```

### Document Structure

Each indexed document (chunk) contains:

```python
{
  "_id": "abc123_0",              # chunk_id
  "_source": {
    "content": "The actual text content...",
    "embedding": [0.123, -0.456, ...],  # 3072-dim vector
    "doc_id": "abc123",           # MD5 hash of file path
    "chunk_id": "abc123_0",       # doc_id + chunk index
    "source": "paper.pdf",        # filename
    "page": 5,                    # page number (1-indexed)
    "metadata": {
      "file_path": "/path/to/paper.pdf",
      "chunk_type": "text",       # text/image/table
      "created_at": "2025-01-15T10:30:00"
    }
  }
}
```

## Module Responsibilities

### Core Modules

| Module | Responsibility | Key Functions |
|--------|---------------|---------------|
| `config.py` | Configuration management | `get_settings()`, `get_embedding_dims()` |
| `es_index.py` | Index setup & ES client | `create_index()`, `get_es_client()` |
| `pdf_load.py` | PDF text extraction | `load_pdf()`, `load_pdfs_from_directory()` |
| `chunking.py` | Text chunking | `create_text_splitter()`, `chunk_pdf_pages()` |
| `embed.py` | Embedding generation | `embed_texts()`, `embed_query()` |
| `ingest.py` | Complete ingestion pipeline | `ingest_directory()` |

### Retrieval Modules

| Module | Responsibility | Key Functions |
|--------|---------------|---------------|
| `retrievers/bm25.py` | BM25 lexical search | `bm25_search()` |
| `retrievers/vector.py` | Vector KNN search | `knn_search()` |
| `retrievers/hybrid_rrf.py` | Hybrid search with RRF | `hybrid_search()`, `reciprocal_rank_fusion()` |

### Application Modules

| Module | Responsibility | Key Functions |
|--------|---------------|---------------|
| `rag_chain.py` | RAG QA with citations | `answer_question()`, `format_context()` |
| `cli.py` | Command-line interface | `ingest()`, `query()`, `health()` |
| `api.py` | FastAPI REST endpoints | `/ingest`, `/query`, `/health` |

## Technology Stack

```
┌─────────────────────────────────────────┐
│          Application Layer              │
│                                         │
│  • Python 3.11+                         │
│  • LangChain (RAG framework)            │
│  • Typer (CLI)                          │
│  • FastAPI (API server)                 │
│  • Rich (console output)                │
│  • Pydantic (data validation)           │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│           Processing Layer              │
│                                         │
│  • pypdf / pdfplumber (PDF parsing)     │
│  • tiktoken (tokenization)              │
│  • OpenAI API (embeddings + LLM)        │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│            Storage Layer                │
│                                         │
│  • Elasticsearch 8.14.0                 │
│  • Docker (containerization)            │
│  • Local volumes (persistence)          │
└─────────────────────────────────────────┘
```

## Configuration Flow

```
.env file
    │
    ▼
┌──────────────────┐
│  Settings class  │  (Pydantic BaseSettings)
│  (config.py)     │
└────────┬─────────┘
         │
         ├─────► ES client configuration
         ├─────► OpenAI API configuration
         ├─────► Chunking parameters
         └─────► Retrieval parameters
```

## Error Handling & Resilience

1. **PDF Loading**: pypdf → pdfplumber fallback
2. **ES Connection**: Health checks before operations
3. **Batch Processing**: Progress tracking, error reporting
4. **API Validation**: Pydantic models for request/response
5. **Graceful Degradation**: Informative error messages

## Scalability Considerations

Current implementation is optimized for:
- **Documents**: 100s to 1,000s of PDFs
- **Chunks**: 10,000s to 100,000s of chunks
- **Queries**: Single-user, local usage
- **Latency**: 1-3 seconds per query

For larger scale:
- Add Elasticsearch sharding/replicas
- Implement caching layer
- Use async/await for concurrent operations
- Consider distributed embedding generation

## Security Model

- **Local-only**: No external exposure by default
- **API keys**: Environment variables only
- **No logging**: Sensitive data not logged
- **Docker isolation**: ES runs in container
- **FastAPI binding**: 127.0.0.1 (localhost only)

## Performance Characteristics

### Ingestion
- **Bottleneck**: OpenAI API rate limits
- **Optimization**: Batch processing (128 chunks/batch)
- **Typical**: ~30-60s for 3 academic papers

### Query
- **Components**:
  - ES retrieval: ~100-200ms
  - OpenAI embedding: ~200-500ms
  - OpenAI chat: ~500-2000ms
- **Total**: ~1-3 seconds end-to-end

### Storage
- **Elasticsearch**: ~1-2GB RAM
- **Index size**: ~1-2KB per chunk
- **Typical**: 1000 chunks = ~2MB index

## Extension Points

The architecture supports future extensions:

1. **New Retrievers**: Add to `retrievers/` (e.g., MMR, ColBERT)
2. **New Re-rankers**: Modify `hybrid_rrf.py` or add score-based
3. **Table/Image**: Extend `pdf_load.py` with extraction logic
4. **Multi-modal**: Add vision models for image understanding
5. **Feedback Loop**: Add user feedback collection and model tuning

