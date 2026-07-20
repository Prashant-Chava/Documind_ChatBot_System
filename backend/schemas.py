from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class UploadResponse(BaseModel):
    """Response returned by POST /upload."""

    message: str = Field(..., description="Human-readable summary of the upload result.")
    files_processed: int = Field(..., description="Number of PDFs successfully ingested.")
    chunks_created: int = Field(..., description="Number of text chunks stored in the vector DB.")
    skipped_files: List[str] = Field(
        default_factory=list,
        description="Filenames that could not be processed (corrupted, empty, or unreadable).",
    )


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1, description="Natural-language question about the uploaded documents.")
    top_k: Optional[int] = Field(
        default=None, ge=1, le=20, description="Optional override for number of chunks to retrieve."
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank.")
        return value.strip()


class AskResponse(BaseModel):
    """Response returned by POST /ask."""

    question: str
    answer: str
    sources: List[str] = Field(default_factory=list, description="Filenames the answer was drawn from.")
    chunks_used: int = Field(..., description="Number of retrieved chunks used to ground the answer.")


class HealthResponse(BaseModel):
    """Response returned by GET /."""

    status: str = "ok"
    service: str = "DocuMind"
    message: str = "DocuMind API is running."


class ErrorResponse(BaseModel):
    """Standard error envelope returned on failures."""

    detail: str
