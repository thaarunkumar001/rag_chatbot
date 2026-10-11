```markdown
# Full-Stack RAG Knowledge Assistant

A modern, full-stack Retrieval-Augmented Generation (RAG) web application that enables users to query document knowledge bases and receive natural, context-aware responses synthesized by Google's Gemini LLM.

---

## 🛠️ Tech Stack

* **Frontend:** React, Vite, Axios, Modern CSS
* **Backend:** Django, Django REST Framework (DRF)
* **Vector Database & Embeddings:** ChromaDB, Sentence-Transformers
* **LLM Synthesis:** Google GenAI SDK (`google-genai` with Gemini Flash)

---

## 📁 Project Structure

```text
my_workspace/
├── backend/            # Django REST API & RAG Services
│   ├── chat/           # Django app containing views & services
│   ├── core/           # Django project settings & URLs
│   ├── .env            # Environment variables (API keys - excluded from Git)
│   ├── manage.py
│   └── requirements.txt
├── frontend/           # React + Vite User Interface
│   ├── src/            # Components, styles, and UI logic
│   ├── package.json
│   └── vite.config.js
├── rag_chatbot/        # Ingestion scripts & PDF processor sandbox
│   ├── embedder.py
│   ├── pdfreader.py
│   └── resources/      # Source documents/PDFs for vector embedding
└── README.md
🚀 Getting Started Locally
Prerequisites
Python 3.10+

Node.js & npm

1. Clone the Repository
Bash
git clone https://github.com/thaarunkumar001/rag_chatbot.git
cd your-repo-name
2. Backend Setup (Django)
Navigate to the backend/ directory, create a virtual environment, and install dependencies:

Bash
cd backend
python -m venv .venv

# Activate virtual environment:
# On Windows: .venv\Scripts\activate
# On Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt
Create a .env file inside the backend/ directory and add your Gemini API key:

Code snippet
GEMINI_API_KEY=your_actual_gemini_api_key_here
3. Ingest Documents into Vector Database
Because vector databases are excluded from version control to prevent repository bloat, run the embedding script once to generate your local ChromaDB vector store from source documents:

Bash
# Ensure virtual environment is active
python ../rag_chatbot/embedder.py
4. Run Django Backend Server
Run database migrations and start the Django development server:

Bash
python manage.py migrate
python manage.py runserver
(The backend API will run on http://127.0.0.1:8000)

5. Frontend Setup (React + Vite)
Open a new terminal window, navigate to the frontend/ directory, install packages, and start the Vite dev server:

Bash
cd frontend
npm install
npm run dev
(The frontend application will run on http://localhost:5173)

📂 Updating the Knowledge Base
If you want to add new documents or PDFs to test the RAG assistant:

- Place your new PDF or text files inside the rag_chatbot/resources/ directory.

- Modify the path argument in your ChromaDB client inside embedder.py so it explicitly outputs to your backend directory:

Python
'''
import os
import chromadb

# Point ChromaDB directly to the backend directory
BACKEND_CHROMA_PATH = os.path.join(os.path.dirname(__file__), "../backend/chroma_db")

client = chromadb.PersistentClient(path=BACKEND_CHROMA_PATH)
'''

Re-run the embedding script to update your local ChromaDB vector store:

Bash
python ../rag_chatbot/embedder.py
Restart your Django backend server to pick up the updated vector store.

💡 How It Works
Document Ingestion: PDFs/text documents are processed, chunked, and embedded into high-dimensional vectors stored locally in ChromaDB using Sentence-Transformers.

Retrieval: User queries submitted via the React chat UI are sent to the Django REST API, which performs a cosine-similarity search in ChromaDB for relevant context.

LLM Synthesis: The retrieved document chunks and user question are passed as a structured prompt to the Gemini API (google-genai).

Response: Gemini synthesizes a natural language answer grounded in the retrieved document context, which is rendered in the React interface.

## 🔄 How the RAG Pipeline Works

1. **User Input:** The user submits a question through the React chat UI.
2. **API Request:** Axios fires a POST request (`/api/chat/`) to the Django backend.
3. **Retrieval Layer:** Django embeds the query text and queries the local ChromaDB vector store for the most relevant document chunks.
4. **Synthesis Layer:** The retrieved context snippets and user question are wrapped into a prompt and sent to the Google Gemini API.
5. **Response Delivery:** Gemini returns a comprehensive, conversational answer, which is sent back through the Django REST API and rendered instantly in the React chat bubble.

---

🤖 AI Assistance Disclosure
Parts of the code structure, configuration blueprints, and documentation for this project were developed with the assistance of AI tools. Please review before use.
