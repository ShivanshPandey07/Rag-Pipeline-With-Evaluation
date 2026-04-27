from rank_bm25 import BM25Okapi
from typing import List, Dict, Any
from config.settings import settings

_bm25 = None
_corpus_chunks: List[Dict[str, Any]] = []


def build_bm25_index(chunks: List[Dict[str, Any]]) -> None:
    """
    Build a BM25 index from a list of chunk dicts.
    Call this after ingestion, before querying.
    """
    global _bm25, _corpus_chunks
    _corpus_chunks = chunks
    tokenized = [chunk["text"].lower().split() for chunk in chunks]
    _bm25 = BM25Okapi(tokenized)
    print(f"BM25 index built with {len(chunks)} documents")


def sparse_retrieve(query: str, top_k: int = None) -> List[Dict[str, Any]]:
    """
    Keyword-based BM25 retrieval.
    Great for exact term matches that dense search misses.
    """
    if _bm25 is None:
        print("Warning: BM25 index not built yet — returning empty results")
        return []

    if top_k is None:
        top_k = settings.top_k_retrieval

    tokenized_query = query.lower().split()
    scores = _bm25.get_scores(tokenized_query)

    top_indices = sorted(
        range(len(scores)), key=lambda i: scores[i], reverse=True
    )[:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            continue
        results.append({
            "text": _corpus_chunks[idx]["text"],
            "metadata": _corpus_chunks[idx]["metadata"],
            "score": float(scores[idx]),
            "retrieval_method": "sparse",
        })

    return results