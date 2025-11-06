#!/bin/bash
# Test script for RAG-ES system

set -e

echo "==================================="
echo "RAG-ES System Test Script"
echo "==================================="
echo ""

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker Desktop."
    exit 1
fi

echo "✓ Docker is running"
echo ""

# Start Elasticsearch
echo "1. Starting Elasticsearch..."
docker compose up -d
echo "   Waiting for Elasticsearch to be ready..."
sleep 10

# Check Elasticsearch health
if curl -s http://localhost:9200/_cluster/health > /dev/null; then
    echo "✓ Elasticsearch is ready"
else
    echo "❌ Elasticsearch is not responding"
    exit 1
fi
echo ""

# Check if OpenAI API key is set
if [ -f .env ]; then
    if grep -q "your-api-key-here" .env; then
        echo "⚠️  WARNING: OpenAI API key not set in .env file"
        echo "   Please edit .env and add your OPENAI_API_KEY"
        echo "   You can continue with setup, but queries will fail"
        echo ""
    else
        echo "✓ OpenAI API key is configured"
        echo ""
    fi
else
    echo "⚠️  WARNING: .env file not found"
    echo "   Creating .env file with defaults..."
    cp .env.example .env 2>/dev/null || echo "OPENAI_API_KEY=your-api-key-here" > .env
    echo "   Please edit .env and add your OPENAI_API_KEY"
    echo ""
fi

# Setup index
echo "2. Creating Elasticsearch index..."
uv run python -m src.cli setup-index-cmd
echo ""

# Health check
echo "3. Running health check..."
uv run python -m src.cli health
echo ""

# Ingest PDFs
echo "4. Ingesting PDFs from ./documents..."
if [ -d "documents" ] && [ "$(ls -A documents/*.pdf 2>/dev/null)" ]; then
    uv run python -m src.cli ingest --path ./documents
    echo ""
else
    echo "⚠️  No PDF files found in ./documents directory"
    echo "   Skipping ingestion"
    echo ""
fi

# Run a test query (if API key is set)
if [ -f .env ] && ! grep -q "your-api-key-here" .env; then
    echo "5. Running test query..."
    echo ""
    uv run python -m src.cli query "What is this document about?"
    echo ""
else
    echo "5. Skipping test query (API key not configured)"
    echo ""
fi

echo "==================================="
echo "✓ System test complete!"
echo "==================================="
echo ""
echo "Next steps:"
echo "  • Query: uv run python -m src.cli query 'your question'"
echo "  • API:   uv run uvicorn src.api:app --reload"
echo "  • Stop:  docker compose down"

