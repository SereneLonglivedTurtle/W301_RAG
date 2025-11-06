"""Hybrid retrieval with Reciprocal Rank Fusion (RRF)."""
from typing import List, Dict, Any
from collections import defaultdict
from elasticsearch import Elasticsearch

from src.config import get_settings
from src.retrievers.bm25 import bm25_search
from src.retrievers.vector import knn_search
from src.embed import embed_query


def reciprocal_rank_fusion(
    bm25_results: List[Dict[str, Any]],
    knn_results: List[Dict[str, Any]],
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    Merge BM25 and KNN results using Reciprocal Rank Fusion.
    
    RRF formula: score(doc) = sum(1 / (k + rank_method(doc))) across all methods
    
    Args:
        bm25_results: Results from BM25 search
        knn_results: Results from KNN search
        k: RRF constant (default 60)
        
    Returns:
        Merged and re-ranked results
    """
    # Compute RRF scores
    rrf_scores = defaultdict(float)
    doc_data = {}  # Store document data
    
    # Process BM25 results
    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["id"]
        rrf_scores[doc_id] += 1.0 / (k + rank)
        if doc_id not in doc_data:
            doc_data[doc_id] = result
    
    # Process KNN results
    for rank, result in enumerate(knn_results, start=1):
        doc_id = result["id"]
        rrf_scores[doc_id] += 1.0 / (k + rank)
        if doc_id not in doc_data:
            doc_data[doc_id] = result
    
    # Sort by RRF score
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    
    # Build final results
    merged_results = []
    for doc_id, rrf_score in sorted_docs:
        result = doc_data[doc_id].copy()
        result["rrf_score"] = rrf_score
        merged_results.append(result)
    
    return merged_results


def hybrid_search(
    es_client: Elasticsearch,
    query: str,
    k_bm25: int = None,
    k_knn: int = None,
    final_top_k: int = None,
    rrf_k: int = None
) -> List[Dict[str, Any]]:
    """
    Perform hybrid search combining BM25 and KNN with RRF fusion.
    
    Args:
        es_client: Elasticsearch client
        query: Search query
        k_bm25: Number of BM25 results to fetch (defaults to settings)
        k_knn: Number of KNN results to fetch (defaults to settings)
        final_top_k: Number of final results to return (defaults to settings)
        rrf_k: RRF constant (defaults to settings)
        
    Returns:
        Merged and re-ranked search results
    """
    settings = get_settings()
    
    k_bm25 = k_bm25 or settings.bm25_k
    k_knn = k_knn or settings.knn_k
    final_top_k = final_top_k or settings.final_top_k
    rrf_k = rrf_k or settings.rrf_k
    
    # Perform BM25 search
    bm25_results = bm25_search(es_client, query, top_k=k_bm25)
    
    # Perform KNN search
    query_vector = embed_query(query)
    knn_results = knn_search(es_client, query_vector, top_k=k_knn)
    
    # Merge with RRF
    merged_results = reciprocal_rank_fusion(bm25_results, knn_results, k=rrf_k)
    
    # Return top-k
    return merged_results[:final_top_k]

