import requests
import json
from typing import Dict, Any

OLLAMA_BASE_URL = "http://localhost:11434"


def score_answer_relevance(
    question: str,
    answer: str,
) -> Dict[str, Any]:
    """
    Answer relevance: does the answer actually address the question?
    Score 0.0 to 1.0 — 1.0 means perfectly relevant.
    """
    prompt = f"""You are an evaluation assistant.
Score how relevant the answer is to the question asked.
A relevant answer directly addresses the question without unnecessary information.

Question: {question}
Answer: {answer}

Score relevance from 0.0 to 1.0.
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