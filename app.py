
import streamlit as st
import fitz
import numpy as np
import faiss
import ollama

from sentence_transformers import SentenceTransformer

# Page configuration
st.set_page_config(
    page_title="PDF Analyzer using RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF Analyzer Using RAG")
st.write("Upload a PDF and ask questions about its content.")

# Load embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# Extract text from PDF
def extract_text(pdf_file):

    document = fitz.open(
        stream=pdf_file.read(),
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text()

        if text.strip():
            pages.append({
                "page": page_number + 1,
                "text": text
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
def generate_answer(question, retrieved_chunks):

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

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]

# PDF upload
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:

    if st.button("Process PDF"):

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

    st.subheader("💬 Ask Questions About Your PDF")

    question = st.text_input(
        "Enter your question"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Finding answer..."):

                retrieved = retrieve_chunks(
                    question,
                    st.session_state.chunks,
                    st.session_state.index
                )

                answer = generate_answer(
                    question,
                    retrieved
                )

                st.subheader("Answer")
                st.write(answer)

                st.subheader("📖 Sources")

                for chunk in retrieved:
                    st.write(
                        f"Page {chunk['page']}"
                    )
                    st.caption(chunk["text"])

        else:
            st.warning("Please enter a question.")
