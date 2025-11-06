"""RAG chain with grounded answers and citations."""
import time
from typing import List, Dict, Any
from elasticsearch import Elasticsearch
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_settings
from src.retrievers.hybrid_rrf import hybrid_search


# System prompt for grounded QA with citations
SYSTEM_PROMPT = """You are a careful assistant that answers questions using ONLY the provided context.

Instructions:
1. Use ONLY the information in the Context below to answer the Question.
2. If the answer is not in the Context, say "I don't know from these documents."
3. Provide a clear, concise answer.
4. After your answer, list citations as bullet points in the format: "- filename:page"

Be factual and precise. Do not make up information."""

HUMAN_PROMPT_TEMPLATE = """Question: {question}

Context:
{context}

Answer:"""


def format_context(results: List[Dict[str, Any]]) -> str:
    """
    Format search results into context string.
    
    Args:
        results: List of search results
        
    Returns:
        Formatted context string
    """
    context_parts = []
    
    for i, result in enumerate(results, 1):
        source = result["source"]
        page = result["page"]
        content = result["content"]
        
        context_parts.append(f"[{i}] {source}:page {page}\n{content}")
    
    return "\n\n".join(context_parts)


def extract_citations(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract citation information from search results.
    
    Args:
        results: List of search results
        
    Returns:
        List of citation dictionaries
    """
    citations = []
    seen = set()
    
    for result in results:
        source = result["source"]
        page = result["page"]
        citation_key = f"{source}:{page}"
        
        if citation_key not in seen:
            citations.append({
                "source": source,
                "page": page,
                "snippet": result["content"][:200] + "..." if len(result["content"]) > 200 else result["content"]
            })
            seen.add(citation_key)
    
    return citations


def answer_question(
    es_client: Elasticsearch,
    question: str,
    k_bm25: int = None,
    k_knn: int = None,
    final_top_k: int = None,
    rrf_k: int = None,
    return_context: bool = False
) -> Dict[str, Any]:
    """
    Answer a question using RAG with hybrid search and citations.
    
    Args:
        es_client: Elasticsearch client
        question: User question
        k_bm25: Number of BM25 results
        k_knn: Number of KNN results
        final_top_k: Number of final results to use
        rrf_k: RRF constant
        return_context: Whether to include retrieved context in response
        
    Returns:
        Dictionary with answer, citations, and metadata
    """
    start_time = time.time()
    settings = get_settings()
    
    # Step 1: Retrieve relevant documents
    retrieve_start = time.time()
    results = hybrid_search(
        es_client,
        question,
        k_bm25=k_bm25,
        k_knn=k_knn,
        final_top_k=final_top_k,
        rrf_k=rrf_k
    )
    retrieve_time = (time.time() - retrieve_start) * 1000  # Convert to ms
    
    if not results:
        return {
            "answer": "I couldn't find any relevant information in the documents.",
            "citations": [],
            "retrieved_docs": 0,
            "latency_ms": (time.time() - start_time) * 1000
        }
    
    # Step 2: Format context
    context = format_context(results)
    citations = extract_citations(results)
    
    # Step 3: Generate answer with LLM
    llm_start = time.time()
    llm = ChatOpenAI(
        model=settings.openai_chat_model,
        temperature=0,
        openai_api_key=settings.openai_api_key
    )
    
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=HUMAN_PROMPT_TEMPLATE.format(
            question=question,
            context=context
        ))
    ]
    
    response = llm.invoke(messages)
    answer = response.content
    llm_time = (time.time() - llm_start) * 1000  # Convert to ms
    
    # Build response
    total_time = (time.time() - start_time) * 1000
    
    result = {
        "answer": answer,
        "citations": citations,
        "retrieved_docs": len(results),
        "latency_ms": total_time,
        "timings": {
            "retrieve_ms": retrieve_time,
            "llm_ms": llm_time,
            "total_ms": total_time
        }
    }
    
    if return_context:
        result["context"] = results
    
    return result


def format_answer_display(response: Dict[str, Any]) -> str:
    """
    Format answer response for display.
    
    Args:
        response: Response dictionary from answer_question
        
    Returns:
        Formatted string for display
    """
    output = []
    
    output.append("=" * 80)
    output.append("ANSWER:")
    output.append("=" * 80)
    output.append(response["answer"])
    output.append("")
    
    if response["citations"]:
        output.append("=" * 80)
        output.append("CITATIONS:")
        output.append("=" * 80)
        for citation in response["citations"]:
            output.append(f"• {citation['source']}:page {citation['page']}")
            output.append(f"  {citation['snippet']}")
            output.append("")
    
    output.append("=" * 80)
    output.append(f"Retrieved {response['retrieved_docs']} documents | Latency: {response['latency_ms']:.0f}ms")
    output.append("=" * 80)
    
    return "\n".join(output)

