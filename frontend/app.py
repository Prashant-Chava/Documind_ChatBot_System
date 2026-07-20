"""
app.py
------
Streamlit frontend for DocuMind.

Provides:
    - A sidebar to upload one or more PDF documents.
    - A chat-style Q&A interface backed by the FastAPI backend.

Run with:
    streamlit run frontend/app.py
"""

import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("DOCUMIND_API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    # Each entry: {"question": str, "answer": str, "sources": list[str]}
    st.session_state.chat_history = []

if "documents_uploaded" not in st.session_state:
    st.session_state.documents_uploaded = False


# ---------------------------------------------------------------------------
# Sidebar - document upload
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 DocuMind")
    st.caption("AI-powered document Q&A")

    st.markdown("### 1. Upload your PDFs")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload the documents you want to ask questions about.",
    )

    upload_clicked = st.button("Upload & Process", type="primary", use_container_width=True)

    if upload_clicked:
        if not uploaded_files:
            st.warning("Please select at least one PDF file first.")
        else:
            with st.spinner("Processing documents... this may take a moment."):
                try:
                    files_payload = [
                        ("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_files
                    ]
                    response = requests.post(f"{API_BASE_URL}/upload", files=files_payload, timeout=300)

                    if response.status_code == 200:
                        data = response.json()
                        st.success(data["message"])
                        if data.get("skipped_files"):
                            st.warning(f"Skipped: {', '.join(data['skipped_files'])}")
                        st.session_state.documents_uploaded = True
                    else:
                        detail = response.json().get("detail", response.text)
                        st.error(f"Upload failed: {detail}")

                except requests.exceptions.ConnectionError:
                    st.error(
                        "Could not connect to the DocuMind API. "
                        f"Make sure the backend is running at {API_BASE_URL}."
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Unexpected error: {exc}")

    st.divider()
    st.markdown("### 2. Ask questions")
    st.caption("Once documents are uploaded, use the main panel to ask questions.")

    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat history", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


# ---------------------------------------------------------------------------
# Main panel - chat interface
# ---------------------------------------------------------------------------
st.header("Ask a question about your documents")

if not st.session_state.documents_uploaded:
    st.info("👈 Upload one or more PDF documents from the sidebar to get started.")

# Render existing chat history in a chat-style layout.
for entry in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        st.write(entry["answer"])
        if entry.get("sources"):
            st.caption(f"Sources: {', '.join(entry['sources'])}")

# Chat input box (sticks to the bottom of the page, Streamlit-native chat UX).
question = st.chat_input("Type your question here...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/ask",
                    json={"question": question},
                    timeout=120,
                )

                if response.status_code == 200:
                    data = response.json()
                    st.write(data["answer"])
                    if data.get("sources"):
                        st.caption(f"Sources: {', '.join(data['sources'])}")
                    st.session_state.chat_history.append(
                        {
                            "question": question,
                            "answer": data["answer"],
                            "sources": data.get("sources", []),
                        }
                    )
                else:
                    detail = response.json().get("detail", response.text)
                    st.error(f"Error: {detail}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to the DocuMind API. "
                    f"Make sure the backend is running at {API_BASE_URL}."
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Unexpected error: {exc}")
