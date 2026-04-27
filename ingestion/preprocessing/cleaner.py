import re
from typing import List, Dict, Any


def clean_text(text: str) -> str:
    """
    Clean raw extracted text — remove noise while preserving meaning.
    """
    # Collapse multiple blank lines into one
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Collapse multiple spaces
    text = re.sub(r' {2,}', ' ', text)

    # Remove non-printable characters except newlines and tabs
    text = re.sub(r'[^\x09\x0A\x0D\x20-\x7E]', '', text)

    # Remove lines that are just punctuation or single chars
    lines = text.splitlines()
    lines = [l for l in lines if len(l.strip()) > 2]

    return "\n".join(lines).strip()


def clean_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Apply clean_text to a list of page dicts.
    Drops pages that become empty after cleaning.
    """
    cleaned = []
    for page in pages:
        clean = clean_text(page["text"])
        if clean:
            cleaned.append({**page, "text": clean})

    print(f"Cleaned {len(cleaned)}/{len(pages)} pages kept")
    return cleaned