from fastapi import APIRouter, HTTPException
from api.schemas import IngestRequest, IngestResponse
from ingestion.loaders.web_loader import load_url
from ingestion.loaders.pdf_loader import load_pdf
from ingestion.preprocessing.cleaner import clean_pages
from ingestion.chunking.recursive_splitter import chunk_pages
from embeddings.batch_embedder import embed_chunks
from vectorstore.faiss_store import get_store
from retrieval.sparse_retriever import build_bm25_index

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest):
    if not request.url and not request.file_path:
        raise HTTPException(
            status_code=400,
            detail="Provide either a url or file_path"
        )

    try:
        # Load
        if request.url:
            pages = load_url(request.url)
            source = request.url
        else:
            pages = load_pdf(request.file_path)
            source = request.file_path

        # Process
        pages = clean_pages(pages)
        chunks = chunk_pages(pages)
        chunks = embed_chunks(chunks)

        # Store
        store = get_store()
        store.add_chunks(chunks)
        store.save()
        build_bm25_index(
            store.metadata_store
        )

        return IngestResponse(
            status="success",
            chunks_created=len(chunks),
            source=source,
            message=f"Successfully ingested {len(chunks)} chunks from {source}",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))