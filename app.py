import os

import faiss
import httpx
import numpy as np
import ollama
import pymupdf
import streamlit as st

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

PROVIDERS = ["Groq", "Gemini", "Ollama"]
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def get_config_value(key: str) -> str | None:
    """Read a config value from environment variables or Streamlit secrets."""
    env_value = os.getenv(key)
    if env_value and env_value.strip():
        return env_value.strip()

    try:
        if key in st.secrets:
            secret_value = str(st.secrets[key]).strip()
            if secret_value:
                return secret_value
    except Exception:
        pass

    return None


def resolve_default_provider(
    groq_key: str | None,
    gemini_key: str | None,
    ollama_host: str | None,
) -> str:
    """Choose the default LLM provider based on configured secrets or env vars."""
    configured = get_config_value("LLM_PROVIDER")
    if configured:
        normalized = configured.strip().lower()
        for option in PROVIDERS:
            if option.lower() == normalized:
                return option

    if groq_key:
        return "Groq"
    if gemini_key:
        return "Gemini"
    if ollama_host:
        return "Ollama"
    return "Ollama"


@st.cache_resource
def get_ollama_client(host: str, api_key: str | None = None) -> ollama.Client:
    """Create a cached Ollama client for the target host."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    return ollama.Client(host=host, headers=headers, timeout=120.0)


@st.cache_resource
def get_http_client() -> httpx.Client:
    """Create a cached HTTPX client for hosted LLM API calls."""
    return httpx.Client(timeout=120.0)


def extract_http_error_message(exc: httpx.HTTPStatusError) -> str:
    """Extract a readable message from an HTTP error response."""
    try:
        payload = exc.response.json()
        if isinstance(payload, dict) and "error" in payload:
            err = payload["error"]
            if isinstance(err, dict) and err.get("message"):
                return f"HTTP {exc.response.status_code}: {err['message']}"
            return f"HTTP {exc.response.status_code}: {err}"
    except Exception:
        pass
    return f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"


# Page configuration
st.set_page_config(
    page_title="PDF Analyzer using RAG",
    page_icon="📚",
    layout="wide",
)

st.title("📚 PDF Analyzer using RAG")
st.write("Upload a PDF and ask questions about its content.")

configured_groq_key = get_config_value("GROQ_API_KEY")
configured_gemini_key = get_config_value("GEMINI_API_KEY")
configured_ollama_host = get_config_value("OLLAMA_HOST")
configured_ollama_key = get_config_value("OLLAMA_API_KEY")

default_provider = resolve_default_provider(
    configured_groq_key,
    configured_gemini_key,
    configured_ollama_host,
)

with st.sidebar:
    st.header("Model settings")
    provider = st.segmented_control(
        "LLM provider",
        PROVIDERS,
        default=default_provider,
        required=True,
        key="llm_provider",
    ) or default_provider

    groq_api_key = configured_groq_key
    gemini_api_key = configured_gemini_key
    ollama_host = configured_ollama_host or DEFAULT_OLLAMA_HOST

    if provider == "Groq":
        if configured_groq_key:
            st.caption("Using configured `GROQ_API_KEY` secret.")
        else:
            groq_api_key = st.text_input(
                "Groq API key",
                type="password",
                key="groq_api_key_input",
                help="Free API key from console.groq.com.",
            ).strip() or None
        selected_model = (
            st.text_input(
                "Groq model",
                value=get_config_value("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
                key="groq_model_input",
                help="Example: llama-3.1-8b-instant or llama-3.3-70b-versatile.",
            ).strip()
            or DEFAULT_GROQ_MODEL
        )
    elif provider == "Gemini":
        if configured_gemini_key:
            st.caption("Using configured `GEMINI_API_KEY` secret.")
        else:
            gemini_api_key = st.text_input(
                "Gemini API key",
                type="password",
                key="gemini_api_key_input",
                help="Free API key from aistudio.google.com.",
            ).strip() or None
        selected_model = (
            st.text_input(
                "Gemini model",
                value=get_config_value("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
                key="gemini_model_input",
                help="Example: gemini-2.5-flash or gemini-2.5-flash-lite.",
            ).strip()
            or DEFAULT_GEMINI_MODEL
        )
    else:
        if configured_ollama_host:
            st.caption("Using configured `OLLAMA_HOST` secret.")
        else:
            ollama_host = (
                st.text_input(
                    "Ollama server URL",
                    value=DEFAULT_OLLAMA_HOST,
                    key="ollama_host_input",
                    help="Local or remote Ollama endpoint (e.g. http://localhost:11434).",
                ).strip()
                or DEFAULT_OLLAMA_HOST
            )
        selected_model = (
            st.text_input(
                "Ollama model",
                value=get_config_value("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL,
                key="ollama_model_input",
                help="Model name available on your Ollama server.",
            ).strip()
            or DEFAULT_OLLAMA_MODEL
        )


# Load embedding model lazily on first use
@st.cache_resource
def load_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


# Extract text from PDF
def extract_text(pdf_file):
    document = pymupdf.open(
        stream=pdf_file.read(),
        filetype="pdf",
    )

    pages = []

    for page_number, page in enumerate(document):
        text = page.get_text()

        if text.strip():
            pages.append({
                "page": page_number + 1,
                "text": text,
            })

    document.close()

    return pages


# Divide text into chunks
def create_chunks(pages, chunk_size=500):
    chunks = []

    for page in pages:
        text = page["text"]

        for i in range(0, len(text), chunk_size):
            chunk = text[i:i + chunk_size]

            if chunk.strip():
                chunks.append({
                    "text": chunk,
                    "page": page["page"],
                })

    return chunks


# Generate embeddings and create FAISS index
def create_vector_database(chunks):
    embedding_model = load_embedding_model()
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32",
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


# Retrieve relevant chunks
def retrieve_chunks(question, chunks, index, top_k=3):
    embedding_model = load_embedding_model()
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32",
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks)),
    )

    results = []

    for idx in indices[0]:
        if idx != -1:
            results.append(chunks[idx])

    return results


def build_rag_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """Build the grounded RAG prompt from retrieved PDF chunks."""
    context = "\n\n".join(
        [
            f"Page {chunk['page']}: {chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    return f"""Answer the question using only the provided context.

If the answer is not available in the context, clearly say that the information was not found in the uploaded PDF.

Context:
{context}

Question:
{question}
"""


def generate_answer_groq(prompt: str, model: str, api_key: str) -> str:
    """Generate an answer using Groq's OpenAI-compatible chat API."""
    client = get_http_client()
    response = client.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def generate_answer_gemini(prompt: str, model: str, api_key: str) -> str:
    """Generate an answer using the Gemini Developer API."""
    client = get_http_client()
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    response = client.post(
        url,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json={
            "contents": [{"parts": [{"text": prompt}]}],
        },
    )
    response.raise_for_status()
    data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates for this request.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text


def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    provider: str,
    model: str,
    groq_key: str | None = None,
    gemini_key: str | None = None,
    ollama_host: str = DEFAULT_OLLAMA_HOST,
    ollama_key: str | None = None,
) -> str:
    """Generate an answer using the selected LLM provider."""
    prompt = build_rag_prompt(question, retrieved_chunks)

    if provider == "Groq":
        if not groq_key:
            raise ValueError(
                "Missing Groq API key. Add GROQ_API_KEY in Streamlit Secrets or enter it under Model settings in the left sidebar."
            )
        return generate_answer_groq(prompt, model, groq_key)

    if provider == "Gemini":
        if not gemini_key:
            raise ValueError(
                "Missing Gemini API key. Add GEMINI_API_KEY in Streamlit Secrets or enter it under Model settings in the left sidebar."
            )
        return generate_answer_gemini(prompt, model, gemini_key)

    client = get_ollama_client(ollama_host, ollama_key)
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


# PDF upload
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"],
    key="pdf_uploader",
)

if uploaded_file:
    if st.button("Process PDF", key="process_pdf_btn"):
        with st.spinner("Reading and processing PDF..."):
            pages = extract_text(uploaded_file)

            if not pages:
                st.error(
                    "No readable text found. "
                    "This PDF may require OCR."
                )
                st.stop()

            chunks = create_chunks(pages)
            index = create_vector_database(chunks)

            st.session_state.chunks = chunks
            st.session_state.index = index

            st.success(
                f"PDF processed successfully! "
                f"{len(pages)} pages and "
                f"{len(chunks)} chunks created."
            )

# Question and answer section
if "index" in st.session_state:
    st.subheader("💬 Ask questions about your PDF")

    question = st.text_input(
        "Enter your question",
        key="question_input",
    )

    if st.button("Get answer", key="get_answer_btn"):
        if question.strip():
            with st.spinner("Finding answer..."):
                retrieved = retrieve_chunks(
                    question,
                    st.session_state.chunks,
                    st.session_state.index,
                )

                try:
                    answer = generate_answer(
                        question=question,
                        retrieved_chunks=retrieved,
                        provider=provider,
                        model=selected_model,
                        groq_key=groq_api_key,
                        gemini_key=gemini_api_key,
                        ollama_host=ollama_host,
                        ollama_key=configured_ollama_key,
                    )
                except httpx.HTTPStatusError as exc:
                    st.error(
                        f"Could not generate answer from {provider} ({extract_http_error_message(exc)})."
                    )
                    st.stop()
                except ValueError as exc:
                    st.error(str(exc))
                    st.stop()
                except Exception as exc:
                    extra_hint = ""
                    if provider == "Ollama" and "localhost" in ollama_host:
                        extra_hint = (
                            " If you are using Streamlit Cloud, open the left sidebar (>>) "
                            "and switch LLM provider to Groq or Gemini, or set GROQ_API_KEY / "
                            "GEMINI_API_KEY in Streamlit Secrets."
                        )
                    st.error(f"Could not generate answer from {provider} ({exc}).{extra_hint}")
                    st.stop()

                st.subheader("Answer")
                st.write(answer)

                st.subheader("📖 Sources")

                for chunk in retrieved:
                    st.write(f"Page {chunk['page']}")
                    st.caption(chunk["text"])

        else:
            st.warning("Please enter a question.")
