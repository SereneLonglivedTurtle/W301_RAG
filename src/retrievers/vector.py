"""Dense vector KNN retrieval."""
from typing import List, Dict, Any
from elasticsearch import Elasticsearch
from src.config import get_settings


def knn_search(es_client: Elasticsearch, query_vector: List[float], top_k: int = 12, index_name: str = None) -> List[Dict[str, Any]]:
    """
    Perform KNN vector search.
    
    Args:
        es_client: Elasticsearch client
        query_vector: Query embedding vector
        top_k: Number of results to return
        index_name: Index name (defaults to settings)
        
    Returns:
        List of search results with metadata
    """
    settings = get_settings()
    index_name = index_name or settings.es_index
    
    search_body = {
        "knn": {
            "field": "embedding",
            "query_vector": query_vector,
            "k": top_k,
            "num_candidates": top_k * 2  # Internal candidate pool
        },
        "_source": ["content", "source", "page", "doc_id", "chunk_id", "metadata"]
    }
    
    response = es_client.search(index=index_name, body=search_body)
    
    results = []
    for hit in response["hits"]["hits"]:
        result = {
            "id": hit["_id"],
            "score": hit["_score"],
            "content": hit["_source"]["content"],
            "source": hit["_source"]["source"],
            "page": hit["_source"]["page"],
            "doc_id": hit["_source"]["doc_id"],
            "chunk_id": hit["_source"]["chunk_id"],
            "metadata": hit["_source"].get("metadata", {})
        }
        results.append(result)
    
    return results

