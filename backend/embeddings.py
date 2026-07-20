from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from backend.config import get_logger, settings

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embedding_function() -> HuggingFaceEmbeddings:
    logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
    embedding_function = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info("Embedding model loaded successfully.")
    return embedding_function
