"""Text chunking utilities."""
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import get_settings
from src.pdf_load import PDFPage


def create_text_splitter(chunk_size: int = None, chunk_overlap: int = None) -> RecursiveCharacterTextSplitter:
    """
    Create a text splitter with token-aware chunking.
    
    Args:
        chunk_size: Number of tokens per chunk (defaults to settings)
        chunk_overlap: Number of overlapping tokens (defaults to settings)
        
    Returns:
        RecursiveCharacterTextSplitter instance
    """
    settings = get_settings()
    
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
    )


def chunk_pdf_pages(
    pages: List[PDFPage],
    file_path: str,
    chunk_size: int = None,
    chunk_overlap: int = None
) -> List[Document]:
    """
    Chunk PDF pages into smaller pieces while preserving metadata.
    
    Args:
        pages: List of PDFPage objects
        file_path: Original file path
        chunk_size: Tokens per chunk
        chunk_overlap: Overlapping tokens
        
    Returns:
        List of LangChain Document objects with metadata
    """
    splitter = create_text_splitter(chunk_size, chunk_overlap)
    chunks = []
    
    for page in pages:
        # Create a document for the page
        page_text = page.text.strip()
        if not page_text:
            continue
        
        # Split the page into chunks
        page_chunks = splitter.split_text(page_text)
        
        # Create Document objects with metadata
        for i, chunk_text in enumerate(page_chunks):
            metadata = {
                "source": page.source,
                "file_path": file_path,
                "page": page.page_num,
                "chunk_index": i,
                "chunk_type": "text"
            }
            
            chunks.append(Document(
                page_content=chunk_text,
                metadata=metadata
            ))
    
    return chunks


def chunk_all_pdfs(pdf_data: Dict[str, List[PDFPage]], chunk_size: int = None, chunk_overlap: int = None) -> List[Document]:
    """
    Chunk all PDFs from a dictionary of PDF data.
    
    Args:
        pdf_data: Dictionary mapping file paths to PDFPage lists
        chunk_size: Tokens per chunk
        chunk_overlap: Overlapping tokens
        
    Returns:
        List of all Document chunks
    """
    all_chunks = []
    
    for file_path, pages in pdf_data.items():
        chunks = chunk_pdf_pages(pages, file_path, chunk_size, chunk_overlap)
        all_chunks.extend(chunks)
    
    return all_chunks

