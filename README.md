# Full-Stack RAG Knowledge Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-DRF-092E20?logo=django&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6B35)
![Gemini](https://img.shields.io/badge/LLM-Gemini%20Flash-4285F4?logo=google&logoColor=white)

A full-stack **Retrieval-Augmented Generation (RAG)** web application built from scratch to query PDF knowledge bases using local embeddings (`Sentence-Transformers`), `ChromaDB`, `Django REST Framework`, `Google Gemini`, and `React`.

<!-- TODO: Replace with a screenshot or short demo GIF before posting on LinkedIn -->
<!-- ![RAG Knowledge Assistant Demo](docs/demo.gif) -->

---

## Features

- **From-Scratch Ingestion Pipeline:** Extracts PDF text with `pypdf`, splits into overlapping word-boundary-aware chunks, embeds locally with `all-MiniLM-L6-v2`, and stores vectors + source metadata in `ChromaDB`.
- **Multi-Document Support:** Chunk IDs are scoped per source filename (`{filename}_chunk_{i}`), so ingesting additional PDFs won't overwrite existing documents.
- **Grounded Q&A with Citations:** Django REST API retrieves the top matching chunks and synthesizes context-grounded answers with Gemini, returning source snippets and cosine similarity distances.
- **Interactive React Chat UI:** Displays answers with collapsible source citations, relevance match badges, auto-scrolling, and clear loading/error states.
- **Environment-Driven Config:** Configurable Gemini model, ChromaDB path, Django settings, CORS origins, and frontend API URL via `.env` files.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion Pipeline (Offline)"]
        PDF["PDF Files (rag_chatbot/resources/)"] --> Reader["pdfreader.py"]
        Reader --> Chunker["chunker.py (Word-aware)"]
        Chunker --> Embed1["backend/embedder.py (all-MiniLM-L6-v2)"]
        Embed1 --> DB[("ChromaDB (backend/chroma_db/)")]
    end

    subgraph Query["Query Flow (Runtime)"]
        UI["React + Vite Chat UI"] -->|"POST /api/chat/"| API["Django REST API"]
        API --> Embed2["backend/embedder.py"]
        Embed2 --> DB
        DB -->|"Top-k Chunks + Metadata"| API
        API -->|"Prompt + Context"| LLM["Google Gemini API"]
        LLM --> API
        API -->|"Answer + Sources"| UI
    end
```

---

## Tech Stack

- **Frontend:** React 19, Vite, Axios, CSS
- **Backend:** Django, Django REST Framework (DRF), `django-cors-headers`
- **Embeddings & Vector Store:** `sentence-transformers` (`all-MiniLM-L6-v2`), `ChromaDB`
- **PDF Processing:** `pypdf`
- **LLM Synthesis:** Google GenAI SDK (`google-genai`, default `gemini-3.8-flash`)

---

## Project Structure

```text
rag_chatbot/
├── backend/                  # Django REST API & RAG service layer
│   ├── chat/                 # API view, URL routes, RAG service, and tests
│   ├── core/                 # Django settings, WSGI/ASGI, root URLs
│   ├── .env.example          # Environment variable template
│   ├── embedder.py           # Shared lazy-loaded SentenceTransformer embedder
│   ├── manage.py
│   └── requirements.txt      # Python dependencies for backend & ingestion
├── frontend/                 # React + Vite user interface
│   ├── public/
│   ├── src/                  # App.jsx, index.css, main.jsx
│   ├── .env.example          # Frontend API URL template
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── rag_chatbot/              # PDF ingestion & CLI query scripts
│   ├── resources/            # Drop PDF documents here (includes sample PDF)
│   ├── chunker.py            # Word-boundary-aware overlapping chunker
│   ├── mainstem.py           # Ingestion entrypoint (all PDFs or CLI paths)
│   ├── pdfreader.py          # PDF text extraction
│   ├── searchchunk.py        # CLI vector-search test script
│   ├── searchLLM.py          # CLI end-to-end RAG test script
│   └── vectorstore.py        # ChromaDB upsert helper with metadata
├── .gitignore
└── README.md
```

---

## Getting Started Locally

### Prerequisites

- Python 3.10+
- Node.js 18+ and npm
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Clone the Repository

```bash
git clone https://github.com/thaarunkumar001/rag_chatbot.git
cd rag_chatbot
```

### 2. Backend Setup (Django)

```bash
cd backend
python -m venv .venv

# Activate virtual environment:
# Windows:    .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Copy the environment template and add your Gemini API key:

```bash
# macOS/Linux
cp .env.example .env

# Windows (PowerShell)
Copy-Item .env.example .env
```

Edit `backend/.env` and set:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.8-flash
```

### 3. Ingest Documents into ChromaDB

From the `backend/` directory (with the virtual environment active), run the ingestion script. By default it ingests every `.pdf` in `rag_chatbot/resources/` and writes the vector store directly to `backend/chroma_db/`:

```bash
python ../rag_chatbot/mainstem.py
```

You can also pass specific PDF file paths:

```bash
python ../rag_chatbot/mainstem.py path/to/doc1.pdf path/to/doc2.pdf
```

### 4. Run the Django Backend Server

```bash
python manage.py migrate
python manage.py runserver
```

The API will be available at `http://127.0.0.1:8000`.

### 5. Frontend Setup (React + Vite)

Open a new terminal from the repository root:

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

*(On Windows PowerShell, use `Copy-Item .env.example .env`.)*

Open `http://localhost:5173` in your browser to start asking questions.

---

## Updating the Knowledge Base

1. Add one or more PDF files to `rag_chatbot/resources/`.
2. Re-run `python ../rag_chatbot/mainstem.py` from `backend/`.
3. Restart the Django server if you want a fresh ChromaDB client state.

You can also test retrieval or full RAG answers from the terminal using `python ../rag_chatbot/searchchunk.py` or `python ../rag_chatbot/searchLLM.py`.

---

## API Reference

### `POST /api/chat/`

**Request**

```json
{
  "message": "What is deep learning?"
}
```

**Response (`200 OK`)**

```json
{
  "response": "Deep learning is a subset of machine learning that uses multi-layered neural networks...",
  "sources": [
    {
      "text": "Deep learning uses artificial neural networks with many layers...",
      "distance": 0.2143,
      "metadata": {
        "source": "deep_learning.pdf",
        "chunk_index": 0
      }
    }
  ]
}
```

**Validation Errors (`400 Bad Request`)**

- Missing, empty, or non-string `message`
- `message` exceeding 2,000 characters

---

## Running Tests

From `backend/` (with the virtual environment active):

```bash
python manage.py test
```

Includes API validation tests for `/api/chat/` (with mocked RAG generation) and unit tests for `rag_chatbot/chunker.py`.

---

## Roadmap

This project is currently a local learning prototype. Planned next steps toward production readiness include:

- PDF upload endpoint & drag-and-drop UI
- Page-number metadata and hybrid retrieval / reranking
- Multi-turn conversation history & streaming responses (SSE)
- Docker & `docker-compose.yml` deployment setup
- Authentication, DRF rate limiting, and Gunicorn/Uvicorn production server
- Automated RAG evaluation suite (retrieval recall & faithfulness)

---

## AI Assistance Disclosure

Parts of the code refactoring, configuration templates, and documentation were developed with the assistance of AI tools.
