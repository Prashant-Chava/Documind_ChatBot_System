from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from backend.config import get_logger, settings
from backend.embeddings import get_embedding_function

logger = get_logger(__name__)

_vector_store: Optional[Chroma] = None


def get_vector_store() -> Chroma:
    global _vector_store
    if _vector_store is None:
        logger.info("Initializing ChromaDB at '%s'", settings.CHROMA_DIR)
        _vector_store = Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=get_embedding_function(),
            persist_directory=str(settings.CHROMA_DIR),
        )
    return _vector_store


def add_documents(documents: List[Document]) -> int:
    if not documents:
        return 0

    store = get_vector_store()
    store.add_documents(documents)
    logger.info("Added %d chunks to the vector store.", len(documents))
    return len(documents)


def similarity_search(query: str, top_k: Optional[int] = None) -> List[Document]:
    k = top_k or settings.TOP_K
    store = get_vector_store()
    results = store.similarity_search(query, k=k)
    logger.info("Retrieved %d chunks for query: %r", len(results), query)
    return results


def collection_is_empty() -> bool:
    store = get_vector_store()
    try:
        count = store._collection.count()  # noqa: SLF001 - Chroma has no public count() API
    except Exception:  # noqa: BLE001
        count = 0
    return count == 0


def reset_collection() -> None:
    store = get_vector_store()
    store.delete_collection()
    global _vector_store
    _vector_store = None
    logger.info("Vector store collection has been reset.")
