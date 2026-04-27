import requests
from typing import List, Dict, Any
from config.settings import settings

OLLAMA_BASE_URL = "http://localhost:11434"


def generate(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> Dict[str, Any]:
    """
    Call local Ollama API for chat completion.
    Completely free — runs on your Mac, no API key needed.
    """
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": settings.openai_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()

    answer = data["message"]["content"]
    prompt_tokens = data.get("prompt_eval_count", 0)
    completion_tokens = data.get("eval_count", 0)

    return {
        "answer": answer,
        "model": data.get("model", settings.openai_model),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }