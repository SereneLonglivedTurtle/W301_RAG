"""Embedding generation using OpenAI."""
from typing import List
from langchain_openai import OpenAIEmbeddings
from src.config import get_settings


def get_embedder() -> OpenAIEmbeddings:
    """
    Create and return an OpenAI embeddings instance.
    
    Returns:
        OpenAIEmbeddings configured with the model from settings
    """
    settings = get_settings()
    
    return OpenAIEmbeddings(
        model=settings.openai_embed_model,
        openai_api_key=settings.openai_api_key
    )


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of text strings.
    
    Args:
        texts: List of text strings to embed
        
    Returns:
        List of embedding vectors
    """
    if not texts:
        return []
    
    embedder = get_embedder()
    return embedder.embed_documents(texts)


def embed_query(query: str) -> List[float]:
    """
    Embed a single query string.
    
    Args:
        query: Query text to embed
        
    Returns:
        Embedding vector
    """
    embedder = get_embedder()
    return embedder.embed_query(query)

