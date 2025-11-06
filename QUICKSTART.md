# Quick Start Guide

This guide will help you get the RAG-ES system up and running in 5 minutes.

## Prerequisites Checklist

Before you begin, make sure you have:

- [ ] **Python 3.11+** installed
- [ ] **Docker Desktop** installed and **RUNNING** (check system tray/menu bar)
- [ ] **OpenAI API key** (get one at https://platform.openai.com/api-keys)
- [ ] **uv** installed (install with: `curl -LsSf https://astral.sh/uv/install.sh | sh`)

## Step-by-Step Setup

### Step 1: Verify Docker is Running

```bash
# This command should succeed
docker ps

# If it fails, start Docker Desktop and wait for it to be ready
```

### Step 2: Install Dependencies

```bash
cd W301_RAG
uv sync
```

This will create a virtual environment and install all required packages.

### Step 3: Configure Your API Key

Create a `.env` file with your OpenAI API key:

```bash
# Option 1: Create manually
cat > .env << 'EOF'
OPENAI_API_KEY=sk-your-actual-key-here
ES_URL=http://localhost:9200
ES_INDEX=rag_docs_v1
OPENAI_EMBED_MODEL=text-embedding-3-large
OPENAI_CHAT_MODEL=gpt-4o-mini
CHUNK_SIZE=800
CHUNK_OVERLAP=120
BM25_K=12
KNN_K=12
FINAL_TOP_K=10
RRF_K=60
EOF

# Option 2: Or edit the file
# nano .env
```

**Important:** Replace `sk-your-actual-key-here` with your real OpenAI API key!

### Step 4: Run the Automated Test

```bash
./test_system.sh
```

This script will:
1. ✓ Check Docker is running
2. ✓ Start Elasticsearch in a container
3. ✓ Create the search index with proper mappings
4. ✓ Ingest all PDFs from the `documents/` folder
5. ✓ Run a test query to verify everything works

### Step 5: Start Querying!

Now you can ask questions about your documents:

```bash
# Basic query
uv run python -m src.cli query "What is this document about?"

# Show the retrieved context
uv run python -m src.cli query "Explain the main concepts" --show-context

# Customize retrieval parameters
uv run python -m src.cli query "What are the key findings?" --k-bm25 15 --k-knn 15 --topk 12
```

## What Just Happened?

The system:
1. **Loaded** all PDFs from `documents/` folder
2. **Extracted** text from each page
3. **Chunked** the text into ~800-token pieces with 120-token overlap
4. **Embedded** each chunk using OpenAI's `text-embedding-3-large` (3072 dimensions)
5. **Indexed** everything to Elasticsearch with both full-text and vector search

When you query:
1. **BM25 search** finds relevant chunks based on keyword matching
2. **Vector search** finds semantically similar chunks
3. **RRF fusion** intelligently merges both result sets
4. **GPT-4o-mini** generates a grounded answer with citations

## Using the API Instead of CLI

Start the FastAPI server:

```bash
uv run uvicorn src.api:app --reload
```

Then visit http://localhost:8000/docs for the interactive API documentation.

Example API calls:

```bash
# Health check
curl http://localhost:8000/health | jq

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is this about?",
    "return_context": false
  }' | jq
```

## Common Issues

### "Docker is not running"
- Start Docker Desktop
- Wait for it to fully start (whale icon in system tray should be stable)

### "Cannot connect to Elasticsearch"
```bash
# Check if Elasticsearch container is running
docker ps

# View logs
docker compose logs es

# Restart if needed
docker compose restart es
```

### "Index does not exist"
```bash
# Create it
uv run python -m src.cli setup-index-cmd
```

### "OpenAI API key not set"
- Edit your `.env` file
- Make sure the key starts with `sk-`
- No quotes needed in the .env file

### Slow queries
- Use a smaller embedding model: `OPENAI_EMBED_MODEL=text-embedding-3-small` in .env
- Reduce retrieval counts: `BM25_K=8` and `KNN_K=8` in .env

## Next Steps

1. **Add more PDFs**: Drop them in the `documents/` folder and run `uv run python -m src.cli ingest --path ./documents`

2. **Tune retrieval**: Experiment with different values for `--k-bm25`, `--k-knn`, and `--topk`

3. **Try the API**: Start the FastAPI server for programmatic access

4. **Explore the code**: Check out `src/` to understand how everything works

## Stopping the System

```bash
# Stop Elasticsearch (but keep data)
docker compose stop

# Stop and remove everything (including indexed data)
docker compose down -v
```

## Cost Estimate

- **Embeddings**: ~$0.13 per 1M tokens with `text-embedding-3-large`
- **Chat**: ~$0.15 per 1M input tokens with `gpt-4o-mini`
- **Typical 3-page PDF**: ~$0.001 to ingest, ~$0.0001 per query

For the sample PDFs in `documents/` (academic papers), expect:
- Ingestion: < $0.05 total
- Per query: < $0.001

## Getting Help

- Check `README.md` for full documentation
- Review the PRD in `prd.md` for system design details
- Examine logs: `docker compose logs es`
- Run health check: `uv run python -m src.cli health`

