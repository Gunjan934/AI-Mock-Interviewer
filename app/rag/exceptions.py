"""Exceptions for Phase 6 RAG components."""


class RAGError(Exception):
    """Base RAG error."""


class DocumentIngestionError(RAGError):
    """Document loading/extraction/processing failed."""


class EmbeddingError(RAGError):
    """Embedding model or vector generation failed."""


class VectorStoreError(RAGError):
    """Vector database operation failed."""


class RetrievalError(RAGError):
    """Retrieval/query failed."""


class RAGGenerationError(RAGError):
    """Grounded generation failed."""
