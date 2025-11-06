"""Configuration management for RAG-ES system."""
import os
from typing import Optional
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load .env file if it exists
load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # OpenAI Configuration
    openai_api_key: str
    openai_embed_model: str = "text-embedding-3-small"  # 1536 dims, compatible with ES 7.x & 8.x
    openai_chat_model: str = "gpt-4o-mini"
    
    # Elasticsearch Configuration
    es_url: str = "http://localhost:9200"
    es_index: str = "rag_docs_v1"
    
    # Chunking Configuration
    chunk_size: int = 800
    chunk_overlap: int = 120
    
    # Retrieval Configuration
    bm25_k: int = 12
    knn_k: int = 12
    final_top_k: int = 10
    rrf_k: int = 60
    
    class Config:
        env_file = ".env"
        case_sensitive = False


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()


def get_embedding_dims(model_name: str) -> int:
    """Get embedding dimensions for a given OpenAI model."""
    dims_map = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }
    return dims_map.get(model_name, 3072)

