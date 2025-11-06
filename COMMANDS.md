# Command Reference

Complete reference of all available commands for the RAG-ES system.

## Prerequisites

```bash
# Start Docker Desktop first!
docker ps  # Should succeed if Docker is running
```

## Installation & Setup

```bash
# 1. Install dependencies
uv sync

# 2. Create .env file with your OpenAI API key
cat > .env << 'EOF'
OPENAI_API_KEY=sk-your-actual-key-here
ES_URL=http://localhost:9200
ES_INDEX=rag_docs_v1
OPENAI_EMBED_MODEL=text-embedding-3-large
OPENAI_CHAT_MODEL=gpt-4o-mini
EOF

# 3. Start Elasticsearch
docker compose up -d

# Wait ~10 seconds for ES to initialize
sleep 10

# 4. Verify ES is running
curl http://localhost:9200/_cluster/health
```

## CLI Commands

### System Management

```bash
# Check system health
uv run python -m src.cli health

# Create/setup the Elasticsearch index
uv run python -m src.cli setup-index-cmd
```

### Ingestion

```bash
# Ingest PDFs from a directory
uv run python -m src.cli ingest --path ./documents

# With custom batch size
uv run python -m src.cli ingest --path ./documents --batch-size 64

# Flags for future features (not yet implemented)
uv run python -m src.cli ingest --path ./documents --tables --images
```

### Querying

```bash
# Basic query
uv run python -m src.cli query "What is this document about?"

# Show retrieved context along with answer
uv run python -m src.cli query "Explain the methodology" --show-context

# Custom retrieval parameters
uv run python -m src.cli query "What are the findings?" \
  --k-bm25 15 \
  --k-knn 15 \
  --topk 12 \
  --rrf-k 60

# All available query options:
#   --k-bm25 INT       Number of BM25 results to fetch (default: 12)
#   --k-knn INT        Number of KNN vector results to fetch (default: 12)
#   --topk INT         Final number of results for LLM (default: 10)
#   --rrf-k INT        RRF constant for fusion (default: 60)
#   --show-context     Display retrieved documents
```

## API Server

### Starting the Server

```bash
# Development server with auto-reload
uv run uvicorn src.api:app --reload

# Production server
uv run uvicorn src.api:app --host 0.0.0.0 --port 8000

# Custom port
uv run uvicorn src.api:app --port 8080
```

### API Endpoints

Once the server is running (default: http://localhost:8000):

```bash
# Get API info
curl http://localhost:8000/

# Health check
curl http://localhost:8000/health | jq

# Ingest PDFs
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "path": "./documents",
    "batch_size": 128,
    "extract_tables": false,
    "extract_images": false
  }' | jq

# Query (simple)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is RAG?",
    "return_context": false
  }' | jq

# Query (with all options)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain hybrid search",
    "k_bm25": 15,
    "k_knn": 15,
    "final_top_k": 12,
    "rrf_k": 60,
    "return_context": true
  }' | jq
```

### Interactive API Documentation

Visit in your browser:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Docker Management

```bash
# Start Elasticsearch
docker compose up -d

# View logs
docker compose logs -f es

# Stop (keeps data)
docker compose stop

# Start again
docker compose start

# Stop and remove (deletes all data!)
docker compose down -v
```

## Elasticsearch Direct Access

```bash
# Check cluster health
curl http://localhost:9200/_cluster/health?pretty

# Get index info
curl http://localhost:9200/rag_docs_v1?pretty

# Count documents
curl http://localhost:9200/rag_docs_v1/_count?pretty

# Search directly (BM25)
curl -X POST http://localhost:9200/rag_docs_v1/_search?pretty \
  -H "Content-Type: application/json" \
  -d '{
    "query": {
      "match": {
        "content": "retrieval augmented generation"
      }
    },
    "size": 5
  }'

# Delete index (WARNING: deletes all data!)
curl -X DELETE http://localhost:9200/rag_docs_v1
```

## Automated Testing

```bash
# Run full system test
./test_system.sh

# The script will:
# 1. Check Docker
# 2. Start Elasticsearch
# 3. Create index
# 4. Ingest PDFs
# 5. Run test query
```

## Example Workflows

### First Time Setup

```bash
# 1. Install and configure
uv sync
echo "OPENAI_API_KEY=sk-xxx" > .env

# 2. Start infrastructure
docker compose up -d
sleep 10

# 3. Initialize system
uv run python -m src.cli setup-index-cmd
uv run python -m src.cli ingest --path ./documents

# 4. Test
uv run python -m src.cli query "What are the main topics?"
```

### Daily Usage

```bash
# Start Elasticsearch (if stopped)
docker compose start

# Run queries
uv run python -m src.cli query "your question here"

# Or use API
uv run uvicorn src.api:app --reload
```

### Adding New Documents

```bash
# 1. Add PDFs to documents/ folder
cp ~/Downloads/*.pdf ./documents/

# 2. Re-run ingestion (will add new documents)
uv run python -m src.cli ingest --path ./documents

# 3. Query immediately
uv run python -m src.cli query "What's in the new documents?"
```

### Reset Everything

```bash
# 1. Stop and remove Elasticsearch data
docker compose down -v

# 2. Start fresh
docker compose up -d
sleep 10

# 3. Recreate index and re-ingest
uv run python -m src.cli setup-index-cmd
uv run python -m src.cli ingest --path ./documents
```

## Environment Variables Reference

All configurable via `.env`:

```bash
# Required
OPENAI_API_KEY=sk-...              # Your OpenAI API key

# OpenAI Models
OPENAI_EMBED_MODEL=text-embedding-3-large   # or text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini               # LLM for answers

# Elasticsearch
ES_URL=http://localhost:9200       # ES connection URL
ES_INDEX=rag_docs_v1              # Index name

# Chunking
CHUNK_SIZE=800                     # Tokens per chunk
CHUNK_OVERLAP=120                  # Overlapping tokens

# Retrieval
BM25_K=12                         # BM25 results to fetch
KNN_K=12                          # Vector results to fetch
FINAL_TOP_K=10                    # Results to send to LLM
RRF_K=60                          # RRF fusion constant
```

## Performance Tuning

### Faster Ingestion

```bash
# Use smaller embedding model
OPENAI_EMBED_MODEL=text-embedding-3-small

# Increase batch size (uses more API concurrency)
uv run python -m src.cli ingest --path ./documents --batch-size 256
```

### Faster Queries

```bash
# Reduce retrieval counts
export BM25_K=8
export KNN_K=8
export FINAL_TOP_K=6

uv run python -m src.cli query "question"
```

### Better Relevance

```bash
# Increase retrieval counts
export BM25_K=20
export KNN_K=20
export FINAL_TOP_K=15

# Smaller chunks for more precise retrieval
export CHUNK_SIZE=500
export CHUNK_OVERLAP=100
```

## Troubleshooting Commands

```bash
# Check if Docker is running
docker info

# Check if Elasticsearch is responding
curl -f http://localhost:9200/_cluster/health || echo "ES not ready"

# Check if index exists
curl http://localhost:9200/_cat/indices?v

# View recent ES logs
docker compose logs --tail=50 es

# Check Python environment
uv run python --version
uv run python -c "import src.config; print(src.config.get_settings())"

# Test OpenAI connection (requires valid API key)
uv run python -c "from src.embed import get_embedder; e=get_embedder(); print(len(e.embed_query('test')))"
```

