import re
from pathlib import Path
from typing import List, Tuple

import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_logger, settings
from backend.document_loader import DocumentLoadError, load_pdfs
from backend.vector_store import add_documents, similarity_search

logger = get_logger(__name__)

if settings.GOOGLE_API_KEY:
    genai.configure(api_key=settings.GOOGLE_API_KEY)


class AnswerGenerationError(Exception):
    pass


def _build_model_candidates() -> List[str]:
    configured = [name.strip() for name in str(settings.GEMINI_MODEL).split(",") if name.strip()]
    candidates: List[str] = []

    for name in configured:
        if name not in candidates:
            candidates.append(name)

    for fallback in ["gemini-1.5-flash-latest", "gemini-2.0-flash", "gemini-2.0-flash-lite"]:
        if fallback not in candidates:
            candidates.append(fallback)

    return candidates


def _get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _extract_answer_from_context(question: str, context_docs: List[Document]) -> str:
    context_text = "\n\n".join(doc.page_content for doc in context_docs)
    if not context_text:
        return settings.NO_ANSWER_MESSAGE

    normalized_question = question.lower()

    email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", context_text)
    if "email" in normalized_question and email_match:
        return email_match.group(0)

    phone_match = re.search(r"\+?\d[\d -]{7,}\d", context_text)
    if ("phone" in normalized_question or "mobile" in normalized_question or "contact" in normalized_question) and phone_match:
        return phone_match.group(0).strip()

    sentences = [segment.strip() for segment in re.split(r"(?<=[.!?])\s+|\n+", context_text) if segment.strip()]
    if not sentences:
        return settings.NO_ANSWER_MESSAGE

    question_tokens = {token for token in re.findall(r"[a-z0-9]+", normalized_question) if token not in {"what", "which", "the", "is", "are", "a", "an", "does", "do", "did", "who", "where", "when", "why", "how"}}

    best_sentence = sentences[0]
    best_score = -1

    for sentence in sentences:
        sentence_lower = sentence.lower()
        sentence_tokens = {token for token in re.findall(r"[a-z0-9]+", sentence_lower) if token}
        overlap = len(question_tokens & sentence_tokens)
        score = overlap
        if any(token in sentence_lower for token in normalized_question.split() if len(token) > 2):
            score += 2
        if score > best_score:
            best_score = score
            best_sentence = sentence

    if best_score <= 0:
        return settings.NO_ANSWER_MESSAGE

    return best_sentence[:400].strip()


def ingest_pdfs(file_paths: List[Path]) -> Tuple[int, int, List[str]]:
    loaded_docs = load_pdfs(file_paths)

    processed_filenames = {doc.filename for doc in loaded_docs}
    skipped = [p.name for p in file_paths if p.name not in processed_filenames]

    if not loaded_docs:
        return 0, 0, skipped

    splitter = _get_text_splitter()
    all_chunks: List[Document] = []

    for doc in loaded_docs:
        chunks = splitter.split_text(doc.text)
        for i, chunk_text in enumerate(chunks):
            all_chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "source": doc.filename,
                        "chunk_index": i,
                        "num_pages": doc.num_pages,
                    },
                )
            )

    num_added = add_documents(all_chunks)
    logger.info(
        "Ingestion complete: %d file(s) processed, %d chunk(s) created.",
        len(loaded_docs),
        num_added,
    )
    return len(loaded_docs), num_added, skipped


def retrieve_context(question: str, top_k: int | None = None) -> List[Document]:
    return similarity_search(question, top_k=top_k)


def generate_answer(question: str, context_docs: List[Document]) -> str:
    from backend.prompt import build_qa_prompt

    if not settings.GOOGLE_API_KEY:
        raise AnswerGenerationError(
            "GOOGLE_API_KEY is not configured. Add it to your .env file."
        )

    if not context_docs:
        return settings.NO_ANSWER_MESSAGE

    context_text = "\n\n".join(doc.page_content for doc in context_docs)
    prompt = build_qa_prompt(question=question, context=context_text)

    last_error: Exception | None = None

    for model_name in _build_model_candidates():
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            answer = (response.text or "").strip()
            break
        except ResourceExhausted as exc:
            last_error = exc
            logger.warning("Gemini model '%s' hit quota limits: %s", model_name, exc)
        except Exception as exc:  # noqa: BLE001 - surface any SDK/network failure uniformly
            last_error = exc
            logger.warning("Gemini model '%s' failed: %s", model_name, exc)
    else:
        if isinstance(last_error, ResourceExhausted):
            logger.warning("Falling back to context-based answer extraction after quota error.")
            return _extract_answer_from_context(question, context_docs)

        logger.warning("Falling back to context-based answer extraction after generation error: %s", last_error)
        return _extract_answer_from_context(question, context_docs)

    if not answer:
        return settings.NO_ANSWER_MESSAGE

    return answer


def answer_question(question: str, top_k: int | None = None) -> dict:
    context_docs = retrieve_context(question, top_k=top_k)
    answer = generate_answer(question, context_docs)

    sources = sorted({doc.metadata.get("source", "unknown") for doc in context_docs})

    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(context_docs),
    }


__all__ = [
    "ingest_pdfs",
    "retrieve_context",
    "generate_answer",
    "answer_question",
    "AnswerGenerationError",
    "DocumentLoadError",
]
