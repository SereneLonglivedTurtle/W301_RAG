# RAG-ES: Local Elasticsearch RAG System

A local, file-first RAG (Retrieval Augmented Generation) system with hybrid search (BM25 + dense vector), RRF re-ranking, and LLM-generated answers with citations.

## Features

- **Local Elasticsearch** for storing text and vectors
- **PDF Ingestion** with reliable text extraction
- **Chunking** with configurable token-aware splitting
- **OpenAI Embeddings** (text-embedding-3-large, 3072-dim by default)
- **Hybrid Search** combining BM25 and vector KNN
- **RRF (Reciprocal Rank Fusion)** for result merging
- **Grounded Answers** with source citations using OpenAI (gpt-4o-mini)
- **CLI** and **FastAPI** interfaces

## Quick Start

### Prerequisites

- Python 3.11+
- Docker and Docker Compose (must be running)
- OpenAI API key
- [uv](https://github.com/astral-sh/uv) for dependency management

### Automated Setup & Test

The easiest way to get started is using the test script:

```bash
# 1. Make sure Docker Desktop is running

# 2. Install dependencies
uv sync

# 3. Create .env file and add your OpenAI API key
echo "OPENAI_API_KEY=sk-your-key-here" > .env
# Or manually create .env from .env.example

# 4. Run the automated test script
./test_system.sh
```

The test script will:
- Check Docker is running
- Start Elasticsearch
- Create the index
- Ingest PDFs from `./documents/`
- Run a test query

### Manual Setup

If you prefer to run commands manually:

**1. Install dependencies**

```bash
uv sync
```

**2. Configure environment**

```bash
# Create .env file
cat > .env << EOF
OPENAI_API_KEY=sk-your-key-here
ES_URL=http://localhost:9200
ES_INDEX=rag_docs_v1
OPENAI_EMBED_MODEL=text-embedding-3-large
OPENAI_CHAT_MODEL=gpt-4o-mini
EOF
```

**3. Start Elasticsearch**

```bash
# Start Elasticsearch with Docker Compose
docker compose up -d

# Wait for it to be ready (check health)
uv run python -m src.cli health
```

**4. Create Index**

```bash
# Create the Elasticsearch index with proper mappings
uv run python -m src.cli setup-index-cmd
```

**5. Ingest PDFs**

```bash
# Ingest PDFs from the documents folder
uv run python -m src.cli ingest --path ./documents
```

**6. Query**

```bash
# Ask questions
uv run python -m src.cli query "What is retrieval augmented generation?"

# With custom parameters
uv run python -m src.cli query "Explain hybrid search" --k-bm25 15 --k-knn 15 --topk 12

# Show retrieved context
uv run python -m src.cli query "What is RAG?" --show-context
```

## CLI Commands

### Health Check

```bash
uv run python -m src.cli health
```

### Setup Index

```bash
uv run python -m src.cli setup-index-cmd
```

### Ingest PDFs

```bash
uv run python -m src.cli ingest --path <directory>
  Options:
    --tables          Extract tables (not implemented)
    --images          Extract images (not implemented)
    --batch-size INT  Batch size for embeddings (default: 128)
```

### Query

```bash
uv run python -m src.cli query "your question"
  Options:
    --k-bm25 INT      Number of BM25 results to fetch
    --k-knn INT       Number of KNN results to fetch
    --topk INT        Number of final results for answering
    --rrf-k INT       RRF constant (default: 60)
    --show-context    Display retrieved context
```

## API Server

### Start the API

```bash
# Start FastAPI server
uv run uvicorn src.api:app --reload

# Or with custom host/port
uv run uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### API Endpoints

- `GET /` - API information
- `GET /health` - System health check
- `POST /ingest` - Ingest PDFs from a directory
- `POST /query` - Query the RAG system

### Example API Usage

```bash
# Health check
curl http://localhost:8000/health

# Ingest PDFs
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"path": "./documents", "batch_size": 128}'

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "return_context": false}'
```

## Configuration

Configuration is managed through environment variables in `.env`:

```bash
# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_EMBED_MODEL=text-embedding-3-large  # or text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini

# Elasticsearch
ES_URL=http://localhost:9200
ES_INDEX=rag_docs_v1

# Chunking
CHUNK_SIZE=800
CHUNK_OVERLAP=120

# Retrieval
BM25_K=12        # Number of BM25 results
KNN_K=12         # Number of KNN results
FINAL_TOP_K=10   # Number of results for LLM
RRF_K=60         # RRF constant
```

## Architecture

```
Ingestion Pipeline:
  PDF → Text Extraction → Chunking → Embedding → Elasticsearch

Query Pipeline:
  Question → Embed → [BM25 Search + Vector KNN] → RRF Fusion → LLM QA → Answer + Citations
```

## Project Structure

```
W301_RAG/
├── src/
│   ├── config.py              # Configuration management
│   ├── es_index.py            # Elasticsearch index setup
│   ├── pdf_load.py            # PDF text extraction
│   ├── chunking.py            # Text chunking
│   ├── embed.py               # OpenAI embeddings wrapper
│   ├── ingest.py              # Ingestion pipeline
│   ├── retrievers/
│   │   ├── bm25.py           # BM25 retrieval
│   │   ├── vector.py         # Vector KNN retrieval
│   │   └── hybrid_rrf.py     # Hybrid search with RRF
│   ├── rag_chain.py           # RAG chain with citations
│   ├── cli.py                 # CLI interface
│   └── api.py                 # FastAPI endpoints
├── documents/                 # PDF files to ingest
├── docker-compose.yml         # Elasticsearch setup
├── pyproject.toml            # Dependencies
└── README.md
```

## Troubleshooting

### Elasticsearch not connecting

```bash
# Check if Elasticsearch is running
docker ps

# View Elasticsearch logs
docker compose logs es

# Restart Elasticsearch
docker compose restart es
```

### Index already exists

The system will skip index creation if it already exists. To recreate:

```bash
# Delete index (WARNING: deletes all data)
curl -X DELETE http://localhost:9200/rag_docs_v1

# Recreate
uv run python -m src.cli setup-index-cmd
```

### Slow queries

- Reduce `BM25_K` and `KNN_K` in `.env`
- Use `text-embedding-3-small` for faster (but lower quality) embeddings
- Ensure Elasticsearch has sufficient memory

## Performance Targets

- **Ingestion**: ≥ 2 PDFs/min (text-only) on a laptop
- **Query**: p50 end-to-end < 2.0s (for default k=12+12 with RRF)

## License

MIT

