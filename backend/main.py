import shutil
import uuid
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_logger, settings
from backend.rag_pipeline import AnswerGenerationError, answer_question, ingest_pdfs
from backend.schemas import AskRequest, AskResponse, HealthResponse, UploadResponse
from backend.vector_store import collection_is_empty

logger = get_logger(__name__)
settings.validate()

app = FastAPI(
    title="DocuMind API",
    description="AI-powered document question-answering system using a RAG pipeline.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".pdf"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB per file


@app.get("/", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    return HealthResponse()


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_documents(files: List[UploadFile] = File(...)) -> UploadResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    saved_paths: List[Path] = []
    rejected: List[str] = []

    for upload_file in files:
        filename = upload_file.filename or ""
        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            logger.warning("Rejected non-PDF file: %s", filename)
            rejected.append(filename)
            continue

        safe_name = f"{uuid.uuid4().hex[:8]}_{Path(filename).name}"
        destination = settings.UPLOAD_DIR / safe_name

        try:
            with destination.open("wb") as out_file:
                shutil.copyfileobj(upload_file.file, out_file)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to save uploaded file '%s': %s", filename, exc)
            rejected.append(filename)
            continue
        finally:
            await upload_file.close()

        if destination.stat().st_size == 0:
            logger.warning("Uploaded file '%s' is empty; skipping.", filename)
            rejected.append(filename)
            destination.unlink(missing_ok=True)
            continue

        if destination.stat().st_size > MAX_FILE_SIZE_BYTES:
            logger.warning("Uploaded file '%s' exceeds max size; skipping.", filename)
            rejected.append(filename)
            destination.unlink(missing_ok=True)
            continue

        saved_paths.append(destination)

    if not saved_paths:
        raise HTTPException(
            status_code=400,
            detail=f"No valid PDF files were uploaded. Rejected: {rejected}",
        )

    try:
        num_files, num_chunks, skipped_during_ingest = ingest_pdfs(saved_paths)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error during document ingestion.")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    all_skipped = rejected + skipped_during_ingest

    if num_files == 0:
        raise HTTPException(
            status_code=422,
            detail=f"None of the uploaded PDFs could be processed. Skipped: {all_skipped}",
        )

    return UploadResponse(
        message=f"Successfully processed {num_files} document(s) into {num_chunks} chunks.",
        files_processed=num_files,
        chunks_created=num_chunks,
        skipped_files=all_skipped,
    )


@app.post("/ask", response_model=AskResponse, tags=["Question Answering"])
def ask_question(request: AskRequest) -> AskResponse:
    if collection_is_empty():
        raise HTTPException(
            status_code=400,
            detail="No documents have been uploaded yet. Please upload PDFs via /upload first.",
        )

    try:
        result = answer_question(request.question, top_k=request.top_k)
    except AnswerGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error while answering question.")
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {exc}") from exc

    return AskResponse(
        question=request.question,
        answer=result["answer"],
        sources=result["sources"],
        chunks_used=result["chunks_used"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host=settings.API_HOST, port=settings.API_PORT, reload=True)
