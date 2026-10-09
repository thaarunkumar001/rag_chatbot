import chromadb
from embedder import embed_chunks

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="deep_learning_docs",
    metadata={"hnsw:space": "cosine"}
)


def search_chunks(query: str, top_k: int = 3):
    """Retrieve the most relevant text chunks for a query."""

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    total_chunks = collection.count()

    if total_chunks == 0:
        print("No documents found. Please store chunks first.")
        return []

    query_embedding = embed_chunks([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks),
        include=["documents", "distances"]
    )

    return [
        {"text": document, "distance": distance}
        for document, distance in zip(
            results["documents"][0],
            results["distances"][0]
        )
    ]


if __name__ == "__main__":
    question = input("Ask a question: ")

    for i, result in enumerate(search_chunks(question), start=1):
        print(f"\n--- Result {i} ---")
        print(f"Distance: {result['distance']:.4f}")
        print(result["text"])