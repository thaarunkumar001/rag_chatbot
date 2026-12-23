import logging
import os
import textwrap
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai

from embedder import embed_chunks

logger = logging.getLogger(__name__)

# BASE_DIR points to backend/
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

CHROMA_PATH = os.getenv("CHROMA_PATH", str(BASE_DIR / "chroma_db"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "deep_learning_docs")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

_chroma_client = None
_collection = None
_gemini_client = None


def _get_collection():
    """Lazily initialize and return the ChromaDB collection."""
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _get_gemini_client():
    """Lazily initialize and return the Gemini API client."""
    global _gemini_client
    if _gemini_client is None:
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set in backend/.env")
        _gemini_client = genai.Client()
    return _gemini_client


def search_chunks(query: str, top_k: int = 3):
    """Retrieve the most relevant text chunks and metadata for a query."""
    if top_k < 1:
        return []

    try:
        collection = _get_collection()
        total_chunks = collection.count()
        if total_chunks == 0:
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
                "distance": round(float(distance), 4),
                "metadata": metadata or {},
            }
            for document, distance, metadata in zip(
                documents,
                distances,
                metadatas,
            )
        ]
    except Exception:
        logger.exception("Embedding or ChromaDB search error")
        return []


def generate_rag_response(question: str):
    """Execute RAG retrieval and synthesize an answer with Gemini."""
    try:
        if _get_collection().count() == 0:
            return (
                "No documents are indexed yet. Run the ingestion script to populate the knowledge base first.",
                [],
            )
    except Exception:
        logger.exception("Failed to access ChromaDB collection")
        return (
            "The knowledge base is currently unavailable. Please verify ChromaDB setup and try again.",
            [],
        )

    retrieved_results = search_chunks(question, top_k=3)
    if not retrieved_results:
        return (
            "I couldn't find any relevant information in your documents to answer that.",
            [],
        )

    context_text = "\n\n".join([res["text"] for res in retrieved_results])

    prompt = textwrap.dedent(
        f"""
        You are a helpful assistant. Use the following context pieces to answer the user's question clearly and conversationally. If the answer cannot be found in the context, state that you don't know based on the provided documents.

        Context:
        {context_text}

        User Question: {question}
        """
    ).strip()

    try:
        response = _get_gemini_client().models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        answer = response.text or "I received an empty response from the language model."
    except RuntimeError as exc:
        logger.error("Gemini configuration error: %s", exc)
        answer = "The language model is not configured. Please set GEMINI_API_KEY in backend/.env."
    except Exception:
        logger.exception("Gemini API error")
        answer = "Sorry, the language model is temporarily unavailable. Please try again later."

    return answer, retrieved_results