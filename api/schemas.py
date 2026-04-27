from pydantic import BaseModel, Field
from typing import List, Optional


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    use_reranker: bool = True


class SourceChunk(BaseModel):
    chunk_id: str
    filename: str
    page_number: int | str
    score: float
    text_preview: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[SourceChunk]
    model: str
    latency_ms: float
    chunks_retrieved: int
    chunks_used: int
    usage: dict


class IngestRequest(BaseModel):
    url: Optional[str] = None
    file_path: Optional[str] = None


class IngestResponse(BaseModel):
    status: str
    chunks_created: int
    source: str
    message: str


class HealthResponse(BaseModel):
    status: str
    model: str
    index_size: int
    version: str = "1.0.0"