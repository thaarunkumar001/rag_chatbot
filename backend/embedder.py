from typing import List
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def _get_model() -> SentenceTransformer:
    """Lazily load and cache the sentence embedding model."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def embed_chunks(chunks: List[str]) -> List[List[float]]:
    embeddings = _get_model().encode(
        chunks,
        convert_to_numpy=True,
    )
    return embeddings.tolist()
