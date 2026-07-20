import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from backend.config import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedDocument:
    filename: str
    text: str
    num_pages: int
    metadata: dict = field(default_factory=dict)


class DocumentLoadError(Exception):
    pass


def clean_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", raw_text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_pdf(file_path: Path) -> LoadedDocument:
    if not file_path.exists():
        raise DocumentLoadError(f"File not found: {file_path}")

    try:
        reader = PdfReader(str(file_path))
    except PdfReadError as exc:
        raise DocumentLoadError(f"Corrupted or unreadable PDF: {file_path.name}") from exc
    except Exception as exc:  # noqa: BLE001 - we want to convert any parser failure
        raise DocumentLoadError(f"Failed to open PDF '{file_path.name}': {exc}") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise DocumentLoadError(
                f"'{file_path.name}' is password-protected and cannot be read."
            ) from exc

    pages_text: List[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to extract text from page %d of %s: %s", page_number, file_path.name, exc)
            page_text = ""
        pages_text.append(page_text)

    full_text = clean_text(" ".join(pages_text))

    if not full_text:
        raise DocumentLoadError(
            f"'{file_path.name}' contains no extractable text "
            f"(it may be a scanned/image-only PDF or empty)."
        )

    logger.info("Loaded '%s' (%d pages, %d characters)", file_path.name, len(reader.pages), len(full_text))

    return LoadedDocument(
        filename=file_path.name,
        text=full_text,
        num_pages=len(reader.pages),
        metadata={"source": file_path.name, "num_pages": len(reader.pages)},
    )


def load_pdfs(file_paths: List[Path]) -> List[LoadedDocument]:
    loaded_docs: List[LoadedDocument] = []
    for path in file_paths:
        try:
            loaded_docs.append(load_pdf(path))
        except DocumentLoadError as exc:
            logger.warning("Skipping file: %s", exc)
    return loaded_docs
