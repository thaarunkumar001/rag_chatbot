import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="deep_learning_docs",
    metadata={"hnsw:space": "cosine"}
)


def store_chunks(chunks, embeddings):
    """Store text chunks and their embeddings in ChromaDB."""

    if not chunks:
        print("No chunks to store.")
        return

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks must match the number of embeddings."
        )

    ids = [f"chunk_{i}" for i in range(len(chunks))]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB.")