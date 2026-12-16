import os

import faiss
import numpy as np
import ollama
import pymupdf
import streamlit as st

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"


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


@st.cache_resource
def get_ollama_client(host: str, api_key: str | None = None) -> ollama.Client:
    """Create a cached Ollama client for the target host."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    return ollama.Client(host=host, headers=headers, timeout=120.0)


# Page configuration
st.set_page_config(
    page_title="PDF Analyzer using RAG",
    page_icon="📚",
    layout="wide",
)

st.title("📚 PDF Analyzer using RAG")
st.write("Upload a PDF and ask questions about its content.")

configured_host = get_config_value("OLLAMA_HOST")
configured_model = get_config_value("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
configured_api_key = get_config_value("OLLAMA_API_KEY")

with st.sidebar:
    st.header("Model settings")
    if configured_host:
        ollama_host = configured_host
        st.caption("Connected via configured `OLLAMA_HOST` secret.")
    else:
        ollama_host = st.text_input(
            "Ollama server URL",
            value=DEFAULT_OLLAMA_HOST,
            key="ollama_host_input",
            help="Remote or local Ollama endpoint (e.g. https://your-ollama-host).",
        ).strip() or DEFAULT_OLLAMA_HOST

    ollama_model = st.text_input(
        "Ollama model",
        value=configured_model,
        key="ollama_model_input",
        help="Model name available on your Ollama server.",
    ).strip() or DEFAULT_OLLAMA_MODEL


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
                    "page": page["page"]
                })

    return chunks

# Generate embeddings and create FAISS index
def create_vector_database(chunks):
    embedding_model = load_embedding_model()
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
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
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for idx in indices[0]:

        if idx != -1:
            results.append(chunks[idx])

    return results

# Generate answer using Ollama
def generate_answer(question, retrieved_chunks, host, model, api_key=None):
    context = "\n\n".join(
        [
            f"Page {chunk['page']}: {chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = f"""
    Answer the question using only the provided context.

    If the answer is not available in the context,
    clearly say that the information was not found
    in the uploaded PDF.

    Context:
    {context}

    Question:
    {question}
    """

    client = get_ollama_client(host, api_key)
    response = client.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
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
                        question,
                        retrieved,
                        ollama_host,
                        ollama_model,
                        configured_api_key,
                    )
                except Exception as exc:
                    st.error(
                        f"Could not generate answer from Ollama ({exc}). "
                        "Check that your Ollama server is reachable and the model is available."
                    )
                    st.stop()

                st.subheader("Answer")
                st.write(answer)

                st.subheader("📖 Sources")

                for chunk in retrieved:
                    st.write(f"Page {chunk['page']}")
                    st.caption(chunk["text"])

        else:
            st.warning("Please enter a question.")