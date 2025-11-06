"""FastAPI endpoints for RAG-ES system."""
from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from elasticsearch import Elasticsearch

from src.config import get_settings
from src.es_index import get_es_client
from src.ingest import ingest_directory
from src.rag_chain import answer_question

app = FastAPI(
    title="RAG-ES API",
    description="Local Elasticsearch RAG system with hybrid search",
    version="0.1.0"
)


# Request/Response models
class IngestRequest(BaseModel):
    """Request model for ingestion endpoint."""
    path: str = Field(..., description="Path to directory containing PDFs")
    extract_tables: bool = Field(False, description="Extract tables from PDFs")
    extract_images: bool = Field(False, description="Extract images from PDFs")
    batch_size: int = Field(128, description="Batch size for embedding", ge=1, le=512)


class IngestResponse(BaseModel):
    """Response model for ingestion endpoint."""
    status: str
    pdf_count: int
    page_count: int
    chunk_count: int
    indexed_count: int
    total_time_seconds: float


class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    question: str = Field(..., description="Question to ask", min_length=1)
    k_bm25: Optional[int] = Field(None, description="Number of BM25 results", ge=1, le=100)
    k_knn: Optional[int] = Field(None, description="Number of KNN results", ge=1, le=100)
    final_top_k: Optional[int] = Field(None, description="Number of final results", ge=1, le=50)
    rrf_k: Optional[int] = Field(None, description="RRF constant", ge=1)
    return_context: bool = Field(False, description="Include retrieved documents in response")


class Citation(BaseModel):
    """Citation model."""
    source: str
    page: int
    snippet: str


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    answer: str
    citations: List[Citation]
    retrieved_docs: int
    latency_ms: float
    context: Optional[List[Dict[str, Any]]] = None


class HealthResponse(BaseModel):
    """Response model for health endpoint."""
    status: str
    elasticsearch: Dict[str, Any]
    configuration: Dict[str, str]


# Global ES client (initialized on startup)
es_client: Optional[Elasticsearch] = None


@app.on_event("startup")
async def startup_event():
    """Initialize connections on startup."""
    global es_client
    es_client = get_es_client()


@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "RAG-ES API",
        "version": "0.1.0",
        "description": "Local Elasticsearch RAG with hybrid search and RRF re-ranking",
        "endpoints": {
            "/health": "Check system health",
            "/ingest": "Ingest PDFs from directory",
            "/query": "Query the RAG system"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health():
    """Check system health and configuration."""
    settings = get_settings()
    
    # Check Elasticsearch
    es_status = {"connected": False, "index_exists": False, "document_count": 0}
    
    if es_client and es_client.ping():
        es_status["connected"] = True
        
        if es_client.indices.exists(index=settings.es_index):
            es_status["index_exists"] = True
            count_response = es_client.count(index=settings.es_index)
            es_status["document_count"] = count_response["count"]
    
    return {
        "status": "healthy" if es_status["connected"] else "degraded",
        "elasticsearch": es_status,
        "configuration": {
            "es_url": settings.es_url,
            "es_index": settings.es_index,
            "embed_model": settings.openai_embed_model,
            "chat_model": settings.openai_chat_model
        }
    }


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest(request: IngestRequest):
    """
    Ingest PDFs from a directory.
    
    This endpoint:
    1. Loads all PDFs from the specified directory
    2. Chunks the text into smaller pieces
    3. Generates embeddings using OpenAI
    4. Indexes to Elasticsearch
    """
    if not es_client or not es_client.ping():
        raise HTTPException(status_code=503, detail="Elasticsearch not available")
    
    result = ingest_directory(
        directory=request.path,
        extract_tables=request.extract_tables,
        extract_images=request.extract_images,
        batch_size=request.batch_size
    )
    
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    
    return IngestResponse(
        status="success",
        pdf_count=result["pdf_count"],
        page_count=result["page_count"],
        chunk_count=result["chunk_count"],
        indexed_count=result["indexed_count"],
        total_time_seconds=result["total_time_seconds"]
    )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(request: QueryRequest):
    """
    Query the RAG system with a question.
    
    This endpoint:
    1. Performs hybrid search (BM25 + vector KNN)
    2. Merges results using RRF (Reciprocal Rank Fusion)
    3. Generates a grounded answer using the LLM
    4. Returns the answer with citations
    """
    if not es_client or not es_client.ping():
        raise HTTPException(status_code=503, detail="Elasticsearch not available")
    
    response = answer_question(
        es_client,
        request.question,
        k_bm25=request.k_bm25,
        k_knn=request.k_knn,
        final_top_k=request.final_top_k,
        rrf_k=request.rrf_k,
        return_context=request.return_context
    )
    
    return QueryResponse(
        answer=response["answer"],
        citations=[Citation(**c) for c in response["citations"]],
        retrieved_docs=response["retrieved_docs"],
        latency_ms=response["latency_ms"],
        context=response.get("context") if request.return_context else None
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

