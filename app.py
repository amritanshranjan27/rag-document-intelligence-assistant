
import streamlit as st
import time
from pathlib import Path

from pdf_loader import load_multiple_pdfs
from text_splitter import split_documents
from vector_store import create_vector_store, search_vector_store
from rag_pipeline import client, MODEL_NAME

from database import (
    create_tables,
    add_document,
    get_all_documents,
    delete_document
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)

UPLOAD_DIR = Path("data/uploaded_pdfs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 2


# ==========================================
# 2. DATABASE INITIALIZATION
# ==========================================

try:
    create_tables()
    db_ready = True
except Exception as e:
    db_ready = False
    st.error(f"Database connection failed: {e}")


# ==========================================
# 3. SESSION STATE
# ==========================================

if "indexed" not in st.session_state:
    st.session_state.indexed = False

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("📚 Document Manager")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# ==========================================
# 5. PROCESS DOCUMENTS
# ==========================================

if st.sidebar.button("Process Documents", type="primary"):

    if not db_ready:
        st.sidebar.error("PostgreSQL is unavailable.")

    else:
        try:

            if uploaded_files:

                for uploaded_file in uploaded_files:

                    file_path = UPLOAD_DIR / Path(
                        uploaded_file.name
                    ).name

                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

            pdf_files = list(UPLOAD_DIR.glob("*.pdf"))

            if not pdf_files:

                st.sidebar.error("Upload PDFs first.")

            else:

                with st.spinner("Processing PDFs..."):

                    # Extract text
                    documents = load_multiple_pdfs(
                        str(UPLOAD_DIR)
                    )

                    # Split into chunks
                    chunks = split_documents(documents)

                    # Build FAISS index
                    create_vector_store(chunks)

                    # Save document records in PostgreSQL
                    for pdf_file in pdf_files:

                        file_name = pdf_file.name

                        page_count = sum(
                            1 for doc in documents
                            if doc["metadata"]["source"] == file_name
                        )

                        chunk_count = sum(
                            1 for chunk in chunks
                            if chunk["metadata"]["source"] == file_name
                        )

                        existing = [
                            dict(doc) for doc in get_all_documents()
                            if doc["filename"] == file_name
                        ]

                        if not existing:

                            add_document(
                                file_name,
                                str(pdf_file),
                                page_count,
                                chunk_count
                            )

                    st.session_state.indexed = True
                    st.session_state.messages = []

                st.sidebar.success(
                    f"Successfully processed {len(pdf_files)} PDFs "
                    f"and {len(chunks)} chunks!"
                )

        except Exception as e:

            st.sidebar.error(f"Processing error: {e}")


# ==========================================
# 6. DISPLAY DOCUMENTS FROM POSTGRESQL
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("📂 Stored Documents")

if db_ready:

    try:

        stored_documents = get_all_documents()

        if stored_documents:

            for doc in stored_documents:

                st.sidebar.write(
                    f"📄 {doc['filename']}"
                )

                st.sidebar.caption(
                    f"Pages: {doc['total_pages']} | "
                    f"Chunks: {doc['total_chunks']}"
                )

                if st.sidebar.button(
                    f"Delete {doc['filename']}",
                    key=f"delete_{doc['id']}"
                ):

                    try:

                        file_path = Path(doc["file_path"])

                        if file_path.exists():
                            file_path.unlink()

                        delete_document(doc["id"])

                        st.session_state.indexed = False
                        st.session_state.messages = []

                        st.rerun()

                    except Exception as e:
                        st.sidebar.error(str(e))

        else:
            st.sidebar.info("No documents stored yet.")

    except Exception as e:
        st.sidebar.error(f"Could not load documents: {e}")


# ==========================================
# 7. MAIN INTERFACE
# ==========================================

st.title("📚 RAG-Based Document Intelligence Assistant")

st.write(
    "Upload multiple PDF documents and ask questions. "
    "Get AI-generated answers with document references."
)

st.divider()


# ==========================================
# 8. CHAT HISTORY
# ==========================================

if st.session_state.indexed:

    st.success("Your documents are ready. Ask a question below.")

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                with st.expander("📄 View source documents"):

                    for source in message.get("sources", []):

                        st.write(
                            f"**{source['document']}** | "
                            f"Page: {source['page']} | "
                            f"Similarity: {source['score']}"
                        )

else:

    st.info(
        "Upload PDFs and click Process Documents "
        "to start asking questions."
    )


# ==========================================
# 9. GEMINI STREAMING
# ==========================================

def stream_gemini_answer(prompt):

    response_stream = client.models.generate_content_stream(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "temperature": 0.2,
            "max_output_tokens": 250
        }
    )

    for chunk in response_stream:

        if chunk.text:
            yield chunk.text


# ==========================================
# 10. QUESTION ANSWERING
# ==========================================

if st.session_state.indexed:

    question = st.chat_input("Ask something about your PDFs...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                # Retrieve relevant chunks
                start_time = time.time()

                results = search_vector_store(
                    question,
                    top_k=TOP_K
                )

                retrieval_time = round(
                    time.time() - start_time, 2
                )

                st.caption(
                    f"Retrieved information in "
                    f"{retrieval_time} seconds."
                )

                sources = []

                if not results:

                    answer = "No relevant information found."

                    st.markdown(answer)

                else:

                    context_parts = []

                    for result in results:

                        metadata = result["metadata"]

                        score = result.get(
                            "score",
                            result.get("similarity", 0.0)
                        )

                        context_parts.append(
                            f"""
Document: {metadata['source']}
Page: {metadata['page']}
Content: {result['text']}
"""
                        )

                        sources.append({
                            "document": metadata["source"],
                            "page": metadata["page"],
                            "score": round(float(score), 4)
                        })

                    context = "\n\n".join(context_parts)

                    prompt = f"""
You are a PDF question-answering assistant.

Answer using ONLY the provided context.

Give accurate and concise answers.
Do not invent facts.
If information is unavailable, say so.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

                    answer = st.write_stream(
                        stream_gemini_answer(prompt)
                    )

                if sources:

                    with st.expander("📄 View source documents"):

                        for source in sources:

                            st.write(
                                f"**{source['document']}** | "
                                f"Page: {source['page']} | "
                                f"Similarity: {source['score']}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(f"Something went wrong: {e}")
