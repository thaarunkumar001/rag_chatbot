import os
import sys
from pathlib import Path

import chromadb

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent / "backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from embedder import embed_chunks  # noqa: E402

CHROMA_PATH = os.getenv("CHROMA_PATH", str(BACKEND_DIR / "chroma_db"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "deep_learning_docs")

client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def search_chunks(query: str, top_k: int = 3):
    """Retrieve the most relevant text chunks for a query."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    total_chunks = collection.count()
    if total_chunks == 0:
        print("No documents found. Please run mainstem.py to ingest PDFs first.")
        return []

    query_embedding = embed_chunks([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks),
        include=["documents", "distances", "metadatas"],
    )

    documents = (results.get("documents") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    if not metadatas:
        metadatas = [{}] * len(documents)

    return [
        {
            "text": document,
            "distance": distance,
            "metadata": metadata or {},
        }
        for document, distance, metadata in zip(
            documents,
            distances,
            metadatas,
        )
    ]


if __name__ == "__main__":
    question = input("Ask a question: ")

    for i, result in enumerate(search_chunks(question), start=1):
        source = result["metadata"].get("source", "unknown")
        print(f"\n--- Result {i} ({source}) ---")
        print(f"Distance: {result['distance']:.4f}")
        print(result["text"])