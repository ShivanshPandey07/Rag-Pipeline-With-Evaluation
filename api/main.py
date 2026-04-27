from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import query, ingest, health
from vectorstore.faiss_store import get_store
from config.settings import settings

app = FastAPI(
    title="RAG Pipeline API",
    description="Production RAG pipeline with hybrid retrieval and evaluation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["health"])
app.include_router(ingest.router, tags=["ingestion"])
app.include_router(query.router, tags=["query"])


@app.on_event("startup")
async def startup():
    """Pre-load the FAISS index on startup so first query is fast."""
    print("Starting RAG Pipeline API...")
    store = get_store()
    print(f"Index loaded: {store.index.ntotal} vectors ready")
    print(f"Model: {settings.openai_model}")
    print("API ready!")