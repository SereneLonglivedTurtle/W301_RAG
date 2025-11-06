"""Elasticsearch index management."""
from elasticsearch import Elasticsearch
from rich.console import Console
from src.config import get_settings, get_embedding_dims

console = Console()


def create_index(es_client: Elasticsearch, index_name: str, dims: int) -> bool:
    """
    Create Elasticsearch index with proper mappings for hybrid search.
    
    Args:
        es_client: Elasticsearch client instance
        index_name: Name of the index to create
        dims: Embedding dimensions
        
    Returns:
        True if index was created, False if it already existed
    """
    if es_client.indices.exists(index=index_name):
        console.print(f"[yellow]Index '{index_name}' already exists. Skipping creation.[/yellow]")
        return False
    
    mappings = {
        "properties": {
            "content": {
                "type": "text",
                "analyzer": "standard"
            },
            "embedding": {
                "type": "dense_vector",
                "dims": dims,
                "index": True,
                "similarity": "cosine"
            },
            "doc_id": {
                "type": "keyword"
            },
            "chunk_id": {
                "type": "keyword"
            },
            "source": {
                "type": "keyword"
            },
            "page": {
                "type": "integer"
            },
            "metadata": {
                "type": "object",
                "properties": {
                    "title": {"type": "text"},
                    "created_at": {"type": "date"},
                    "file_path": {"type": "keyword"},
                    "chunk_type": {"type": "keyword"}  # text, image, table
                }
            }
        }
    }
    
    settings = {
        "number_of_shards": 1,
        "number_of_replicas": 0
    }
    
    es_client.indices.create(
        index=index_name,
        mappings=mappings,
        settings=settings
    )
    
    console.print(f"[green]✓ Created index '{index_name}' with {dims}-dim embeddings[/green]")
    return True


def get_es_client() -> Elasticsearch:
    """Create and return an Elasticsearch client."""
    settings = get_settings()
    return Elasticsearch(
        hosts=[settings.es_url],
        verify_certs=False,
        request_timeout=30
    )


def setup_index() -> None:
    """Setup Elasticsearch index with appropriate mappings."""
    settings = get_settings()
    es_client = get_es_client()
    
    # Check ES connection
    if not es_client.ping():
        console.print("[red]✗ Cannot connect to Elasticsearch at {settings.es_url}[/red]")
        console.print("[yellow]Make sure Elasticsearch is running: docker compose up -d[/yellow]")
        return
    
    console.print(f"[green]✓ Connected to Elasticsearch at {settings.es_url}[/green]")
    
    # Get embedding dimensions
    dims = get_embedding_dims(settings.openai_embed_model)
    console.print(f"[blue]Using model: {settings.openai_embed_model} ({dims} dims)[/blue]")
    
    # Create index
    create_index(es_client, settings.es_index, dims)

