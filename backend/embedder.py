from typing import List
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks: List[str])-> List[List[float]]:
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True
    )

    return embeddings.tolist()
