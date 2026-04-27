from typing import List, Dict, Any
from embeddings.encoder import embed_query
from vectorstore.faiss_store import get_store
from config.settings import settings


def dense_retrieve(query: str, top_k: int = None) -> List[Dict[str, Any]]:
    """
    Pure vector similarity search using FAISS.
    Fast but misses exact keyword matches.
    """
    if top_k is None:
        top_k = settings.top_k_retrieval

    query_vec = embed_query(query)
    store = get_store()
    results = store.search(query_vec, top_k=top_k)

    for r in results:
        r["retrieval_method"] = "dense"

    return results