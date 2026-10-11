import os
import chromadb
from embedder import embed_chunks
from google import genai 
import os
from pathlib import Path
from dotenv import load_dotenv

# Build path to the root directory (one level up from 'backend/')
BASE_DIR = Path(__file__).resolve().parent.parent
env_path = BASE_DIR / '.env'

# Explicitly load the .env file from the root directory
load_dotenv(dotenv_path=env_path)


# Initialize ChromaDB
CHROMA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name="deep_learning_docs",
    metadata={"hnsw:space": "cosine"}
)

# Initialize Gemini Client (it looks for GEMINI_API_KEY environment variable automatically)
# If you are temporarily hardcoding or passing an env variable, ensure it's available.
gemini_client = genai.Client()

def search_chunks(query: str, top_k: int = 2):
    """Retrieve the most relevant text chunks for a query to use as context."""
    if top_k < 1:
        return []

    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    try:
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
    except Exception as e:
        print(f"Embedding or Search Error: {e}")
        return []

def generate_rag_response(question: str):
    """Executes RAG retrieval and passes context to Gemini LLM for a natural response."""
    # 1. Retrieve relevant context chunks from ChromaDB
    retrieved_results = search_chunks(question, top_k=2)

    if not retrieved_results:
        return "I couldn't find any relevant information in your documents to answer that.", []

    # Combine the retrieved text chunks into a single context block
    context_text = "\n\n".join([res["text"] for res in retrieved_results])

    # 2. Build the prompt for Gemini telling it to use the context
    prompt = f"""
    You are a helpful assistant. Use the following context pieces to answer the user's question clearly and conversationally. If the answer cannot be found in the context, state that you don't know based on the provided documents.

    Context:
    {context_text}

    User Question: {question}
    """

    try:
        # 3. Call Gemini model to generate a fluid, complete response
        response = gemini_client.models.generate_content(
            model='gemini-3.8-flash',  # or 'gemini-1.5-flash' depending on your preference
            contents=prompt
        )
        answer = response.text
    except Exception as e:
        print(f"Gemini API Error: {e}")
        # Fallback to returning raw text if the API errors out
        answer = f"Retrieved Context (LLM unavailable):\n{context_text}"

    return answer, retrieved_results