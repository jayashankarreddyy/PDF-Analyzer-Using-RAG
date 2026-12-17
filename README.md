
# PDF Analyzer Using RAG

## Project Overview

PDF Analyzer is an AI-powered application
built using Retrieval-Augmented Generation (RAG).

It allows users to upload PDF documents and
ask questions based on their content.

## Features

- Upload PDF documents
- Extract text from PDFs
- Split text into smaller chunks
- Generate text embeddings
- Store embeddings using FAISS
- Retrieve relevant information
- Generate answers using Llama 3.2
- Display source page references

## Technologies Used

- Python
- Streamlit
- PyMuPDF
- Sentence Transformers
- FAISS
- Ollama
- Llama 3.2

## Project Workflow

1. Upload PDF
2. Extract text
3. Split text into chunks
4. Generate embeddings
5. Store vectors in FAISS
6. Retrieve relevant chunks
7. Generate answers using LLM

## Installation

Clone the repository:

```bash
git clone https://github.com/jayashankarreddyy/PDF-Analyzer-Using-RAG.git
cd PDF-Analyzer-Using-RAG
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the AI model (for local Ollama):

```bash
ollama pull llama3.2
```

Run the application:

```bash
streamlit run app.py
```

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to `app.py`.
3. Under **App settings → Secrets**, configure **either** a free hosted LLM API (recommended) **or** a remote Ollama server:

**Option A — Groq (recommended, free Llama 3 API):**

```toml
GROQ_API_KEY = "gsk_..."
GROQ_MODEL = "llama-3.1-8b-instant"
```

**Option B — Google Gemini:**

```toml
GEMINI_API_KEY = "AIza..."
GEMINI_MODEL = "gemini-2.5-flash"
```

**Option C — Remote Ollama:**

```toml
OLLAMA_HOST = "https://your-remote-ollama-url"
OLLAMA_MODEL = "llama3.2"
# Optional, if your remote Ollama endpoint requires bearer authentication:
# OLLAMA_API_KEY = "your-api-key"
```

## Author

Jaya Shankar Reddy

Alliance University