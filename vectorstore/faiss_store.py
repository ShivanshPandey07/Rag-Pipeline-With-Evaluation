import faiss
import numpy as np
import json
import os
from typing import List, Dict, Any
from config.settings import settings


class FAISSStore:
    """
    Wraps a FAISS index with metadata storage.
    FAISS stores vectors — we store the matching chunk metadata separately.
    """

    def __init__(self):
        self.index = faiss.IndexFlatIP(settings.embedding_dimension)
        self.metadata_store: List[Dict[str, Any]] = []
        self.index_path = settings.faiss_index_path

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Add embedded chunks to the FAISS index.
        Each chunk must have an 'embedding' field.
        """
        embeddings = np.array(
            [chunk["embedding"] for chunk in chunks], dtype=np.float32
        )
        self.index.add(embeddings)

        for chunk in chunks:
            self.metadata_store.append({
                "text": chunk["text"],
                "metadata": chunk["metadata"],
            })

        print(f"Added {len(chunks)} chunks — index total: {self.index.ntotal}")

    def search(
        self, query_embedding: List[float], top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Search the index for the top_k most similar chunks.
        Returns list of dicts with text, metadata, and score.
        """
        if top_k is None:
            top_k = settings.top_k_retrieval

        if self.index.ntotal == 0:
            return []

        query = np.array([query_embedding], dtype=np.float32)
        scores, indices = self.index.search(query, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            entry = self.metadata_store[idx]
            results.append({
                "text": entry["text"],
                "metadata": entry["metadata"],
                "score": float(score),
            })

        return results

    def save(self) -> None:
        """Persist index and metadata to disk."""
        os.makedirs(self.index_path, exist_ok=True)
        faiss.write_index(self.index, f"{self.index_path}/index.faiss")
        with open(f"{self.index_path}/metadata.json", "w") as f:
            json.dump(self.metadata_store, f)
        print(f"Saved index ({self.index.ntotal} vectors) to {self.index_path}")

    def load(self) -> bool:
        """Load index and metadata from disk. Returns True if successful."""
        index_file = f"{self.index_path}/index.faiss"
        meta_file = f"{self.index_path}/metadata.json"

        if not os.path.exists(index_file):
            print("No saved index found — starting fresh")
            return False

        self.index = faiss.read_index(index_file)
        with open(meta_file, "r") as f:
            self.metadata_store = json.load(f)

        print(f"Loaded index ({self.index.ntotal} vectors) from {self.index_path}")
        return True


_store = None


def get_store(fresh: bool = False) -> FAISSStore:
    """Global singleton store — load once, reuse everywhere."""
    global _store
    if _store is None or fresh:
        _store = FAISSStore()
        _store.load()
    return _store