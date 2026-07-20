# DocuMind - AI Powered Document Question Answering System

## Overview

DocuMind is a RAG (Retrieval-Augmented Generation) based application that allows users to upload PDF documents and ask questions in natural language. Instead of searching through long documents manually, users can simply ask a question and receive an answer based on the uploaded document.

The project uses Google Gemini for answer generation, LangChain for building the RAG pipeline, ChromaDB as the vector database, FastAPI for the backend, and Streamlit for the frontend.

---

## Features

- Upload one or multiple PDF documents
- Ask questions about the uploaded documents
- Semantic search using vector embeddings
- AI-generated answers based only on document content
- FastAPI REST APIs
- Simple Streamlit interface

---

## Tech Stack

- Python
- FastAPI
- Streamlit
- LangChain
- Google Gemini
- ChromaDB
- Hugging Face Sentence Transformers
- Pydantic

---

## Project Structure

```
DocuMind
│
├── backend
│   ├── main.py
│   ├── rag_pipeline.py
│   ├── document_loader.py
│   ├── vector_store.py
│   ├── embeddings.py
│   └── ...
│
├── frontend
│   └── app.py
│
├── docs
├── uploads
├── chroma_db
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone <repository-url>
cd DocuMind
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment

Windows

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
source venv/bin/activate
```

Install the dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file and add your Google Gemini API key.

```env
GOOGLE_API_KEY=your_api_key
GEMINI_MODEL=gemini-2.5-flash
```

---

## Run the Backend

```bash
uvicorn backend.main:app --reload
```

The backend will start at

```
http://localhost:8000
```

---

## Run the Frontend

Open another terminal and run

```bash
streamlit run frontend/app.py
```

The application will open in your browser.

---

## How It Works

1. Upload one or more PDF files.
2. The documents are converted into text.
3. The text is divided into smaller chunks.
4. Embeddings are generated and stored in ChromaDB.
5. When a user asks a question, the most relevant chunks are retrieved.
6. Google Gemini generates an answer using the retrieved context.

---

## Future Improvements

- Support DOCX and TXT files
- Add chat history
- User authentication
- Cloud deployment
- Docker support

---

## Author

**Prashant Chavan**

AI/ML Engineer | Data Science Enthusiast

LinkedIn: *https://www.linkedin.com/in/prashant-chavan-538980285/*

GitHub: *https://github.com/prashant-chava*