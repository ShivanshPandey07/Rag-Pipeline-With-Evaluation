import json
import requests
from typing import List, Dict, Any

OLLAMA_BASE_URL = "http://localhost:11434"


def generate_qa_pairs(
    chunks: List[Dict[str, Any]],
    num_pairs: int = 10,
) -> List[Dict[str, Any]]:
    """
    Auto-generate question/answer pairs from corpus chunks using local LLM.
    These become the eval dataset we test our RAG pipeline against.
    """
    qa_pairs = []
    step = max(1, len(chunks) // num_pairs)
    selected_chunks = chunks[::step][:num_pairs]

    for i, chunk in enumerate(selected_chunks):
        print(f"Generating QA pair {i+1}/{len(selected_chunks)}...")

        prompt = f"""Based on the following text, generate one clear question and its answer.
The question should be answerable purely from this text.

Text:
{chunk['text'][:600]}

Respond in this exact JSON format:
{{"question": "...", "answer": "..."}}

JSON only, no other text:"""

        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": "llama3.2:3b",
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.3},
            },
            timeout=60,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"].strip()

        try:
            # Extract JSON even if model adds extra text
            start = content.find("{")
            end = content.rfind("}") + 1
            qa = json.loads(content[start:end])
            qa_pairs.append({
                "question": qa["question"],
                "ground_truth": qa["answer"],
                "source_chunk_id": chunk["metadata"]["chunk_id"],
                "source": chunk["metadata"].get("filename", "unknown"),
            })
        except Exception as e:
            print(f"  Skipped pair {i+1} — parse error: {e}")
            continue

    print(f"Generated {len(qa_pairs)} QA pairs")
    return qa_pairs