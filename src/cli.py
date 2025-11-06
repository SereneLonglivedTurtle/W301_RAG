"""CLI interface for RAG-ES system."""
import typer
from typing import Optional
from rich.console import Console

from src.es_index import setup_index, get_es_client
from src.ingest import ingest_directory
from src.rag_chain import answer_question, format_answer_display

app = typer.Typer(help="Local Elasticsearch RAG System")
console = Console()


@app.command()
def setup_index_cmd():
    """Create Elasticsearch index with proper mappings."""
    console.print("[bold blue]Setting up Elasticsearch index...[/bold blue]")
    setup_index()


@app.command()
def ingest(
    path: str = typer.Option(..., "--path", "-p", help="Path to directory containing PDFs"),
    tables: bool = typer.Option(False, "--tables", help="Extract tables from PDFs (not implemented)"),
    images: bool = typer.Option(False, "--images", help="Extract images from PDFs (not implemented)"),
    batch_size: int = typer.Option(128, "--batch-size", help="Batch size for embedding")
):
    """Ingest PDFs from a directory into Elasticsearch."""
    console.print(f"[bold blue]Ingesting PDFs from: {path}[/bold blue]\n")
    
    result = ingest_directory(
        directory=path,
        extract_tables=tables,
        extract_images=images,
        batch_size=batch_size
    )
    
    if "error" not in result:
        console.print("\n[bold green]✓ Ingestion successful![/bold green]")


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask"),
    k_bm25: Optional[int] = typer.Option(None, "--k-bm25", help="Number of BM25 results to fetch"),
    k_knn: Optional[int] = typer.Option(None, "--k-knn", help="Number of KNN results to fetch"),
    topk: Optional[int] = typer.Option(None, "--topk", help="Number of final results to use for answering"),
    rrf_k: Optional[int] = typer.Option(None, "--rrf-k", help="RRF constant"),
    show_context: bool = typer.Option(False, "--show-context", help="Show retrieved context")
):
    """Query the RAG system with a question."""
    console.print(f"[bold blue]Question:[/bold blue] {question}\n")
    console.print("[dim]Searching and generating answer...[/dim]\n")
    
    es_client = get_es_client()
    
    # Check ES connection
    if not es_client.ping():
        console.print("[red]✗ Cannot connect to Elasticsearch[/red]")
        console.print("[yellow]Make sure Elasticsearch is running: docker compose up -d[/yellow]")
        raise typer.Exit(1)
    
    response = answer_question(
        es_client,
        question,
        k_bm25=k_bm25,
        k_knn=k_knn,
        final_top_k=topk,
        rrf_k=rrf_k,
        return_context=show_context
    )
    
    # Display answer
    formatted = format_answer_display(response)
    console.print(formatted)
    
    # Optionally show context
    if show_context and "context" in response:
        console.print("\n[bold blue]RETRIEVED CONTEXT:[/bold blue]")
        for i, doc in enumerate(response["context"], 1):
            console.print(f"\n[bold cyan][{i}] {doc['source']}:page {doc['page']} (RRF: {doc.get('rrf_score', 'N/A'):.4f})[/bold cyan]")
            console.print(doc["content"][:500] + "..." if len(doc["content"]) > 500 else doc["content"])


@app.command()
def health():
    """Check system health and connectivity."""
    console.print("[bold blue]Checking system health...[/bold blue]\n")
    
    # Check Elasticsearch
    es_client = get_es_client()
    if es_client.ping():
        console.print("[green]✓ Elasticsearch: Connected[/green]")
        
        # Check index exists
        from src.config import get_settings
        settings = get_settings()
        
        if es_client.indices.exists(index=settings.es_index):
            # Get document count
            count_response = es_client.count(index=settings.es_index)
            doc_count = count_response["count"]
            console.print(f"[green]✓ Index '{settings.es_index}': {doc_count} documents[/green]")
        else:
            console.print(f"[yellow]⚠ Index '{settings.es_index}' does not exist[/yellow]")
            console.print("[yellow]  Run: uv run python -m src.cli setup-index[/yellow]")
    else:
        console.print("[red]✗ Elasticsearch: Not reachable[/red]")
        console.print("[yellow]  Run: docker compose up -d[/yellow]")
    
    # Check OpenAI API key
    from src.config import get_settings
    settings = get_settings()
    
    if settings.openai_api_key and settings.openai_api_key != "your-api-key-here":
        console.print("[green]✓ OpenAI API Key: Set[/green]")
    else:
        console.print("[red]✗ OpenAI API Key: Not set[/red]")
        console.print("[yellow]  Set OPENAI_API_KEY in .env file[/yellow]")
    
    console.print(f"\n[blue]Configuration:[/blue]")
    console.print(f"  Embed Model: {settings.openai_embed_model}")
    console.print(f"  Chat Model: {settings.openai_chat_model}")
    console.print(f"  ES URL: {settings.es_url}")
    console.print(f"  ES Index: {settings.es_index}")


if __name__ == "__main__":
    app()

