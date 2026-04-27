from typing import List, Dict, Any
from embeddings.encoder import embed_texts


def embed_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Take chunked docs and add an 'embedding' field to each.
    Processes in batches to avoid memory issues with large corpora.
    """
    batch_size = 64
    texts = [chunk["text"] for chunk in chunks]
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        embeddings = embed_texts(batch)
        all_embeddings.extend(embeddings)
        print(f"Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks")

    for chunk, embedding in zip(chunks, all_embeddings):
        chunk["embedding"] = embedding

    return chunks