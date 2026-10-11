import os
from google import genai
from dotenv import load_dotenv
import chromadb
from embedder import embed_chunks

# Load environment variables (for GEMINI_API_KEY)
load_dotenv()

# Initialize Gemini client
gemini_client = genai.Client()

# Initialize ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="deep_learning_docs",
    metadata={"hnsw:space": "cosine"}
)


def search_chunks(query: str, top_k: int = 3):
    #"""Retrieve the most relevant text chunks for a query."""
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


def answer_rag_question(question: str):
    """Retrieves context via vector search and generates an answer using Gemini."""
    print(f"\nSearching for context related to: '{question}'...")
    retrieved_results = search_chunks(question, top_k=3)

    if not retrieved_results:
        print("No relevant context found in the database.")
        return

    # Combine all retrieved text chunks into a single context string
    context_text = "\n\n".join([res["text"] for res in retrieved_results])

    # Construct the RAG prompt
    prompt = f"""You are a helpful AI assistant. Answer the user's question using ONLY the provided context below.
    If the answer cannot be found in the context, say "I cannot find the answer in the provided documents."

    ---
    Context:
    {context_text}
    ---

    Question: {question}"""

    print("Generating answer with Gemini...")
    response = gemini_client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )

    return response.text


if __name__ == "__main__":
    question = input("Ask a question: ")
    
    answer = answer_rag_question(question)
    
    if answer:
        print("\n=== Gemini RAG Answer ===")
        print(answer)