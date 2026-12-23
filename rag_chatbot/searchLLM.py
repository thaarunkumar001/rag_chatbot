import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent / "backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from embedder import embed_chunks  # noqa: E402

# Load environment variables (GEMINI_API_KEY, GEMINI_MODEL, etc.)
load_dotenv(dotenv_path=BACKEND_DIR / ".env")

CHROMA_PATH = os.getenv("CHROMA_PATH", str(BACKEND_DIR / "chroma_db"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "deep_learning_docs")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

gemini_client = genai.Client()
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
        include=["documents", "distances"],
    )

    return [
        {"text": document, "distance": distance}
        for document, distance in zip(
            results["documents"][0],
            results["distances"][0],
        )
    ]


def answer_rag_question(question: str):
    """Retrieve context via vector search and generate an answer using Gemini."""
    print(f"\nSearching for context related to: '{question}'...")
    retrieved_results = search_chunks(question, top_k=3)

    if not retrieved_results:
        print("No relevant context found in the database.")
        return None

    context_text = "\n\n".join([res["text"] for res in retrieved_results])

    prompt = f"""You are a helpful AI assistant. Answer the user's question using ONLY the provided context below.
If the answer cannot be found in the context, say "I cannot find the answer in the provided documents."

---
Context:
{context_text}
---

Question: {question}"""

    print(f"Generating answer with Gemini ({GEMINI_MODEL})...")
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )

    return response.text


if __name__ == "__main__":
    question = input("Ask a question: ")
    answer = answer_rag_question(question)

    if answer:
        print("\n=== Gemini RAG Answer ===")
        print(answer)