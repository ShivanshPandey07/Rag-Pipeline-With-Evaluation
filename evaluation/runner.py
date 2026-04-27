import json
import time
from datetime import datetime
from typing import List, Dict, Any
from generation.chain import run_rag_chain
from evaluation.metrics.faithfulness import score_faithfulness
from evaluation.metrics.answer_relevance import score_answer_relevance


def run_evaluation(
    qa_pairs: List[Dict[str, Any]],
    run_id: str = None,
) -> Dict[str, Any]:
    """
    Run the full evaluation suite against a list of QA pairs.
    For each question: run RAG chain, score faithfulness + relevance.
    Returns aggregated metrics and per-question results.
    """
    if run_id is None:
        run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    print(f"\n=== Evaluation run: {run_id} ===")
    print(f"Questions: {len(qa_pairs)}\n")

    results = []

    for i, qa in enumerate(qa_pairs):
        print(f"[{i+1}/{len(qa_pairs)}] {qa['question'][:60]}...")

        # Run RAG chain
        rag_result = run_rag_chain(qa["question"])

        # Score metrics
        faithfulness = score_faithfulness(
            question=qa["question"],
            answer=rag_result["answer"],
            context_chunks=[
                {"text": s["text_preview"]} for s in rag_result["sources"]
            ],
        )

        relevance = score_answer_relevance(
            question=qa["question"],
            answer=rag_result["answer"],
        )

        result = {
            "question": qa["question"],
            "ground_truth": qa.get("ground_truth", ""),
            "answer": rag_result["answer"],
            "faithfulness": faithfulness["score"],
            "faithfulness_reason": faithfulness["reason"],
            "answer_relevance": relevance["score"],
            "answer_relevance_reason": relevance["reason"],
            "latency_ms": rag_result["latency_ms"],
            "tokens_used": rag_result["usage"]["total_tokens"],
            "sources_used": len(rag_result["sources"]),
        }
        results.append(result)
        print(f"  faithfulness={faithfulness['score']:.2f}  relevance={relevance['score']:.2f}")

    # Aggregate
    avg_faithfulness = sum(r["faithfulness"] for r in results) / len(results)
    avg_relevance = sum(r["answer_relevance"] for r in results) / len(results)
    avg_latency = sum(r["latency_ms"] for r in results) / len(results)
    avg_tokens = sum(r["tokens_used"] for r in results) / len(results)

    report = {
        "run_id": run_id,
        "timestamp": datetime.utcnow().isoformat(),
        "n_questions": len(qa_pairs),
        "metrics": {
            "avg_faithfulness": round(avg_faithfulness, 4),
            "avg_answer_relevance": round(avg_relevance, 4),
            "avg_latency_ms": round(avg_latency, 2),
            "avg_tokens_per_query": round(avg_tokens, 1),
        },
        "results": results,
    }

    # Save to disk
    output_path = f"evaluation/datasets/eval_run_{run_id}.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== Results ===")
    print(f"Avg faithfulness:     {avg_faithfulness:.4f}")
    print(f"Avg answer relevance: {avg_relevance:.4f}")
    print(f"Avg latency:          {avg_latency:.1f}ms")
    print(f"Report saved to:      {output_path}")

    return report