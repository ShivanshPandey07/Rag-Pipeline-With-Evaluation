from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any
from ingestion.preprocessing.metadata_extractor import add_chunk_metadata
from config.settings import settings


def chunk_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Split page dicts into smaller chunks using recursive character splitting.
    Preserves and enriches metadata on every chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks = []
    for page in pages:
        raw_chunks = splitter.split_text(page["text"])
        chunks_with_meta = add_chunk_metadata(
            chunks=raw_chunks,
            source_metadata=page["metadata"],
            chunk_start_index=len(all_chunks),
        )
        all_chunks.extend(chunks_with_meta)

    print(f"Created {len(all_chunks)} chunks from {len(pages)} pages")
    return all_chunks