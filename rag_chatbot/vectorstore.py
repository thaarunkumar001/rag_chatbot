import os
from pathlib import Path

import chromadb

DEFAULT_CHROMA_PATH = Path(__file__).resolve().parent.parent / "backend" / "chroma_db"
CHROMA_PATH = os.getenv("CHROMA_PATH", str(DEFAULT_CHROMA_PATH))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "deep_learning_docs")

client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def store_chunks(chunks, embeddings, source_name: str = "document"):
    """Store text chunks, embeddings, and source metadata in ChromaDB."""
    if not chunks:
        print("No chunks to store.")
        return

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks must match the number of embeddings."
        )

    ids = [f"{source_name}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": source_name, "chunk_index": i}
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(
        f"Stored {len(chunks)} chunks from '{source_name}' in ChromaDB ({CHROMA_PATH})."
    )