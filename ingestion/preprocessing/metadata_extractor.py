import hashlib
from typing import List, Dict, Any
from datetime import datetime


def add_chunk_metadata(
    chunks: List[str],
    source_metadata: Dict[str, Any],
    chunk_start_index: int = 0,
) -> List[Dict[str, Any]]:
    """
    Wrap raw text chunks with full metadata.
    Every chunk gets a unique deterministic chunk_id.
    """
    result = []
    for i, chunk_text in enumerate(chunks):
        chunk_id = hashlib.md5(
            f"{source_metadata.get('source', '')}_{chunk_start_index + i}_{chunk_text[:50]}".encode()
        ).hexdigest()

        result.append({
            "text": chunk_text,
            "metadata": {
                **source_metadata,
                "chunk_id": chunk_id,
                "chunk_index": chunk_start_index + i,
                "char_count": len(chunk_text),
                "word_count": len(chunk_text.split()),
                "ingested_at": datetime.utcnow().isoformat(),
            }
        })

    return result