from sentence_transformers import CrossEncoder
from typing import List, Dict, Any
from config.settings import settings

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model = None


def _load_reranker():
    global _model
    if _model is None:
        print(f"Loading reranker: {RERANKER_MODEL}")
        _model = CrossEncoder(RERANKER_MODEL, max_length=512)
        print("Reranker ready")


def rerank(
    query: str,
    results: List[Dict[str, Any]],
    top_k: int = None,
) -> List[Dict[str, Any]]:
    """
    Cross-encoder reranking using sentence-transformers CrossEncoder.
    Scores each (query, chunk) pair jointly — more accurate than bi-encoder.
    Only run on top candidates from hybrid retrieval.
    """
    if top_k is None:
        top_k = settings.top_k_rerank

    if not results:
        return []

    _load_reranker()

    pairs = [(query, r["text"]) for r in results]
    scores = _model.predict(pairs)

    for result, score in zip(results, scores):
        result["rerank_score"] = float(score)

    reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]