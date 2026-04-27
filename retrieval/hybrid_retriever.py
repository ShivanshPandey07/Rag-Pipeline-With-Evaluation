from typing import List, Dict, Any
from retrieval.dense_retriever import dense_retrieve
from retrieval.sparse_retriever import sparse_retrieve
from config.settings import settings


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    k: int = 60,
) -> List[Dict[str, Any]]:
    """
    Combine dense and sparse results using Reciprocal Rank Fusion (RRF).
    RRF score = sum of 1/(k + rank) across all result lists.
    k=60 is the standard default from the original RRF paper.
    """
    fused_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}

    for rank, result in enumerate(dense_results):
        cid = result["metadata"]["chunk_id"]
        fused_scores[cid] = fused_scores.get(cid, 0) + 1 / (k + rank + 1)
        chunk_map[cid] = result

    for rank, result in enumerate(sparse_results):
        cid = result["metadata"]["chunk_id"]
        fused_scores[cid] = fused_scores.get(cid, 0) + 1 / (k + rank + 1)
        if cid not in chunk_map:
            chunk_map[cid] = result

    sorted_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)

    fused = []
    for cid in sorted_ids:
        entry = chunk_map[cid].copy()
        entry["score"] = fused_scores[cid]
        entry["retrieval_method"] = "hybrid_rrf"
        fused.append(entry)

    return fused


def hybrid_retrieve(query: str, top_k: int = None) -> List[Dict[str, Any]]:
    """
    Hybrid retrieval: dense + sparse fused via RRF.
    Returns re-ranked combined results.
    """
    if top_k is None:
        top_k = settings.top_k_retrieval

    dense_results = dense_retrieve(query, top_k=top_k)
    sparse_results = sparse_retrieve(query, top_k=top_k)
    fused = reciprocal_rank_fusion(dense_results, sparse_results)

    return fused[:top_k]