import time
from typing import Dict, Any, List
from retrieval.hybrid_retriever import hybrid_retrieve
from retrieval.reranker import rerank
from generation.prompt_templates import build_rag_prompt
from generation.llm_client import generate
from config.settings import settings


def run_rag_chain(
    query: str,
    top_k_retrieve: int = None,
    top_k_rerank: int = None,
    use_reranker: bool = True,
) -> Dict[str, Any]:
    """
    Full RAG chain: query → hybrid retrieve → rerank → generate.
    Returns answer, sources, and performance metadata.
    """
    start = time.time()

    # Step 1 — Retrieve
    retrieved = hybrid_retrieve(
        query,
        top_k=top_k_retrieve or settings.top_k_retrieval
    )

    # Step 2 — Rerank
    if use_reranker and retrieved:
        final_chunks = rerank(
            query,
            retrieved,
            top_k=top_k_rerank or settings.top_k_rerank
        )
    else:
        final_chunks = retrieved[:top_k_rerank or settings.top_k_rerank]

    # Step 3 — Build prompt and generate
    messages = build_rag_prompt(query, final_chunks)
    result = generate(messages)

    elapsed = round((time.time() - start) * 1000, 2)

    # Step 4 — Assemble response
    return {
        "query": query,
        "answer": result["answer"],
        "sources": [
            {
                "chunk_id": c["metadata"]["chunk_id"],
                "filename": c["metadata"].get("filename", "unknown"),
                "page_number": c["metadata"].get("page_number", "?"),
                "score": round(c.get("rerank_score", c.get("score", 0)), 4),
                "text_preview": c["text"][:150],
            }
            for c in final_chunks
        ],
        "model": result["model"],
        "usage": result["usage"],
        "latency_ms": elapsed,
        "chunks_retrieved": len(retrieved),
        "chunks_used": len(final_chunks),
    }