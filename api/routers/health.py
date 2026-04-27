from fastapi import APIRouter
from api.schemas import HealthResponse
from vectorstore.faiss_store import get_store
from config.settings import settings

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check():
    store = get_store()
    return HealthResponse(
        status="ok",
        model=settings.openai_model,
        index_size=store.index.ntotal,
    )