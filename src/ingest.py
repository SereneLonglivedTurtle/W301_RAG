"""PDF ingestion pipeline: load → chunk → embed → index."""
import time
import hashlib
from typing import List
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from langchain_core.documents import Document
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from src.config import get_settings
from src.es_index import get_es_client
from src.pdf_load import load_pdfs_from_directory
from src.chunking import chunk_all_pdfs
from src.embed import embed_texts

console = Console()


def generate_doc_id(file_path: str) -> str:
    """Generate a unique document ID from file path."""
    return hashlib.md5(file_path.encode()).hexdigest()[:16]


def generate_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Generate a unique chunk ID."""
    return f"{doc_id}_{chunk_index}"


def prepare_bulk_actions(chunks: List[Document], embeddings: List[List[float]], index_name: str) -> List[dict]:
    """
    Prepare bulk indexing actions for Elasticsearch.
    
    Args:
        chunks: List of Document objects
        embeddings: List of embedding vectors
        index_name: Name of the ES index
        
    Returns:
        List of bulk action dictionaries
    """
    actions = []
    
    for chunk, embedding in zip(chunks, embeddings):
        doc_id = generate_doc_id(chunk.metadata["file_path"])
        chunk_id = generate_chunk_id(doc_id, chunk.metadata["chunk_index"])
        
        action = {
            "_index": index_name,
            "_id": chunk_id,
            "_source": {
                "content": chunk.page_content,
                "embedding": embedding,
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "source": chunk.metadata["source"],
                "page": chunk.metadata["page"],
                "metadata": {
                    "file_path": chunk.metadata["file_path"],
                    "chunk_type": chunk.metadata.get("chunk_type", "text"),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")
                }
            }
        }
        actions.append(action)
    
    return actions


def ingest_directory(
    directory: str,
    extract_tables: bool = False,
    extract_images: bool = False,
    batch_size: int = 128
) -> dict:
    """
    Ingest all PDFs from a directory into Elasticsearch.
    
    Args:
        directory: Path to directory containing PDFs
        extract_tables: Whether to extract tables
        extract_images: Whether to extract images
        batch_size: Number of chunks to process in each batch
        
    Returns:
        Dictionary with ingestion statistics
    """
    start_time = time.time()
    settings = get_settings()
    es_client = get_es_client()
    
    # Check ES connection
    if not es_client.ping():
        console.print(f"[red]✗ Cannot connect to Elasticsearch at {settings.es_url}[/red]")
        return {"error": "Cannot connect to Elasticsearch"}
    
    console.print(f"[green]✓ Connected to Elasticsearch[/green]")
    
    # Step 1: Load PDFs
    console.print(f"\n[bold blue]Step 1: Loading PDFs from {directory}[/bold blue]")
    pdf_data = load_pdfs_from_directory(directory, extract_tables, extract_images)
    
    if not pdf_data:
        console.print("[yellow]No PDFs loaded. Exiting.[/yellow]")
        return {"error": "No PDFs found"}
    
    total_pages = sum(len(pages) for pages in pdf_data.values())
    console.print(f"[green]✓ Loaded {len(pdf_data)} PDFs with {total_pages} pages[/green]")
    
    # Step 2: Chunk PDFs
    console.print(f"\n[bold blue]Step 2: Chunking documents[/bold blue]")
    chunk_start = time.time()
    chunks = chunk_all_pdfs(pdf_data)
    chunk_time = time.time() - chunk_start
    
    console.print(f"[green]✓ Created {len(chunks)} chunks in {chunk_time:.2f}s[/green]")
    
    if not chunks:
        console.print("[yellow]No chunks created. Exiting.[/yellow]")
        return {"error": "No chunks created"}
    
    # Step 3: Embed chunks
    console.print(f"\n[bold blue]Step 3: Generating embeddings[/bold blue]")
    embed_start = time.time()
    
    all_embeddings = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        task = progress.add_task(f"Embedding {len(chunks)} chunks...", total=len(chunks))
        
        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [chunk.page_content for chunk in batch]
            batch_embeddings = embed_texts(texts)
            all_embeddings.extend(batch_embeddings)
            progress.update(task, advance=len(batch))
    
    embed_time = time.time() - embed_start
    console.print(f"[green]✓ Generated {len(all_embeddings)} embeddings in {embed_time:.2f}s[/green]")
    
    # Step 4: Index to Elasticsearch
    console.print(f"\n[bold blue]Step 4: Indexing to Elasticsearch[/bold blue]")
    index_start = time.time()
    
    actions = prepare_bulk_actions(chunks, all_embeddings, settings.es_index)
    
    success_count, errors = bulk(es_client, actions, raise_on_error=False, refresh=True)
    index_time = time.time() - index_start
    
    if errors:
        console.print(f"[yellow]Indexed {success_count} documents with {len(errors)} errors[/yellow]")
    else:
        console.print(f"[green]✓ Indexed {success_count} documents in {index_time:.2f}s[/green]")
    
    # Summary
    total_time = time.time() - start_time
    console.print(f"\n[bold green]✓ Ingestion complete![/bold green]")
    console.print(f"[blue]Total time: {total_time:.2f}s[/blue]")
    console.print(f"[blue]PDFs processed: {len(pdf_data)}[/blue]")
    console.print(f"[blue]Pages extracted: {total_pages}[/blue]")
    console.print(f"[blue]Chunks created: {len(chunks)}[/blue]")
    console.print(f"[blue]Documents indexed: {success_count}[/blue]")
    
    return {
        "pdf_count": len(pdf_data),
        "page_count": total_pages,
        "chunk_count": len(chunks),
        "indexed_count": success_count,
        "total_time_seconds": total_time,
        "chunk_time_seconds": chunk_time,
        "embed_time_seconds": embed_time,
        "index_time_seconds": index_time,
    }

