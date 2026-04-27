import requests
import json
from typing import Dict, Any

OLLAMA_BASE_URL = "http://localhost:11434"


def score_faithfulness(
    question: str,
    answer: str,
    context_chunks: list,
) -> Dict[str, Any]:
    """
    Faithfulness: is every claim in the answer supported by the context?
    Score 0.0 to 1.0 — 1.0 means fully grounded, 0.0 means hallucinated.
    """
    context = "\n\n".join([c["text"] for c in context_chunks])

    prompt = f"""You are an evaluation assistant. 
Given a question, an answer, and the context used to generate the answer,
score how faithful the answer is to the context.

A faithful answer only contains claims that are supported by the context.

Question: {question}
Answer: {answer}
Context: {context[:1500]}

Score the faithfulness from 0.0 to 1.0.
Respond in this exact JSON format:
{{"score": 0.0, "reason": "..."}}

JSON only:"""

    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": "llama3.2:3b",
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.0},
        },
        timeout=60,
    )
    response.raise_for_status()
    content = response.json()["message"]["content"].strip()

    try:
        start = content.find("{")
        end = content.rfind("}") + 1
        result = json.loads(content[start:end])
        return {
            "score": float(result.get("score", 0.0)),
            "reason": result.get("reason", ""),
        }
    except Exception:
        return {"score": 0.0, "reason": "parse error"}