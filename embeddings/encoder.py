from sentence_transformers import SentenceTransformer
from typing import List
from config.settings import settings

_model = None


def get_model() -> SentenceTransformer:
    """
    Lazy-load the embedding model once and reuse it.
    First call downloads the model (~90MB), subsequent calls are instant.
    """
    global _model
    if _model is None:
        print(f"Loading embedding model: {settings.embedding_model}")
        _model = SentenceTransformer(settings.embedding_model)
        print("Embedding model ready")
    return _model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of strings into vectors.
    Returns list of float vectors, one per input text.
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        show_progress_bar=len(texts) > 20,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """
    Embed a single query string.
    Kept separate so we can optimise query embedding differently later.
    """
    model = get_model()
    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embedding.tolist()