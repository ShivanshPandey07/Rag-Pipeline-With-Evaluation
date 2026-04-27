from pathlib import Path


def load_system_prompt(version: str = "v1") -> str:
    """Load system prompt from versioned text file."""
    path = Path(f"config/prompts/{version}_system.txt")
    if not path.exists():
        raise FileNotFoundError(f"Prompt version not found: {version}")
    return path.read_text().strip()


def build_context_block(chunks: list) -> str:
    """
    Format retrieved chunks into a numbered context block for the prompt.
    Each chunk gets a number so the LLM can cite it.
    """
    lines = []
    for i, chunk in enumerate(chunks):
        source = chunk["metadata"].get("filename", "unknown")
        page = chunk["metadata"].get("page_number", "?")
        lines.append(f"[{i+1}] (source: {source}, page: {page})\n{chunk['text']}")
    return "\n\n".join(lines)


def build_rag_prompt(query: str, chunks: list) -> list:
    """
    Build the full message list for the OpenAI chat API.
    Returns a list of role/content dicts.
    """
    system_prompt = load_system_prompt("v1")
    context_block = build_context_block(chunks)

    user_message = f"""Context:
{context_block}

Question: {query}

Answer:"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]