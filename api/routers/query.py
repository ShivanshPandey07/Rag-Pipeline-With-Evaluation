from fastapi import APIRouter, HTTPException
from api.schemas import QueryRequest, QueryResponse
from generation.chain import run_rag_chain

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        result = run_rag_chain(
            query=request.question,
            top_k_rerank=request.top_k,
            use_reranker=request.use_reranker,
        )
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))