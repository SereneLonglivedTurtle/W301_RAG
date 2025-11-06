"""PDF text extraction with fallback strategies."""
import os
from typing import List, Dict, Any
from pathlib import Path
from rich.console import Console

console = Console()


class PDFPage:
    """Represents a single page from a PDF with its content."""
    
    def __init__(self, page_num: int, text: str, source: str):
        self.page_num = page_num
        self.text = text
        self.source = source


def extract_text_pypdf(pdf_path: str) -> List[PDFPage]:
    """
    Extract text from PDF using pypdf.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List of PDFPage objects
    """
    try:
        from pypdf import PdfReader
        
        reader = PdfReader(pdf_path)
        pages = []
        
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                pages.append(PDFPage(
                    page_num=i + 1,  # 1-indexed
                    text=text,
                    source=os.path.basename(pdf_path)
                ))
        
        return pages
    except Exception as e:
        console.print(f"[yellow]pypdf failed: {e}[/yellow]")
        return []


def extract_text_pdfplumber(pdf_path: str) -> List[PDFPage]:
    """
    Extract text from PDF using pdfplumber (fallback).
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List of PDFPage objects
    """
    try:
        import pdfplumber
        
        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append(PDFPage(
                        page_num=i + 1,
                        text=text,
                        source=os.path.basename(pdf_path)
                    ))
        
        return pages
    except Exception as e:
        console.print(f"[red]pdfplumber failed: {e}[/red]")
        return []


def load_pdf(pdf_path: str, extract_tables: bool = False, extract_images: bool = False) -> List[PDFPage]:
    """
    Load a PDF and extract text (and optionally tables/images).
    
    Args:
        pdf_path: Path to the PDF file
        extract_tables: Whether to extract tables (not implemented in MVP)
        extract_images: Whether to extract images (not implemented in MVP)
        
    Returns:
        List of PDFPage objects
    """
    if not os.path.exists(pdf_path):
        console.print(f"[red]File not found: {pdf_path}[/red]")
        return []
    
    # Try pypdf first, fallback to pdfplumber
    pages = extract_text_pypdf(pdf_path)
    
    if not pages:
        console.print(f"[yellow]Falling back to pdfplumber for {pdf_path}[/yellow]")
        pages = extract_text_pdfplumber(pdf_path)
    
    if pages:
        console.print(f"[green]✓ Extracted {len(pages)} pages from {os.path.basename(pdf_path)}[/green]")
    else:
        console.print(f"[red]✗ Failed to extract text from {pdf_path}[/red]")
    
    # TODO: Implement table and image extraction if needed
    if extract_tables:
        console.print("[yellow]Table extraction not yet implemented (stretch goal)[/yellow]")
    
    if extract_images:
        console.print("[yellow]Image extraction not yet implemented (stretch goal)[/yellow]")
    
    return pages


def load_pdfs_from_directory(directory: str, extract_tables: bool = False, extract_images: bool = False) -> Dict[str, List[PDFPage]]:
    """
    Load all PDFs from a directory.
    
    Args:
        directory: Path to directory containing PDFs
        extract_tables: Whether to extract tables
        extract_images: Whether to extract images
        
    Returns:
        Dictionary mapping file paths to lists of PDFPage objects
    """
    pdf_dir = Path(directory)
    if not pdf_dir.exists():
        console.print(f"[red]Directory not found: {directory}[/red]")
        return {}
    
    pdf_files = list(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        console.print(f"[yellow]No PDF files found in {directory}[/yellow]")
        return {}
    
    console.print(f"[blue]Found {len(pdf_files)} PDF files[/blue]")
    
    results = {}
    for pdf_file in pdf_files:
        pages = load_pdf(str(pdf_file), extract_tables, extract_images)
        if pages:
            results[str(pdf_file)] = pages
    
    return results

