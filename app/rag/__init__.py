"""RAG module.

LangChain-based retrieval-augmented generation foundations plus the
resume → job-recommendation pipeline:

* :mod:`app.rag.document_loader` — LangChain document loaders
  (``PyPDFLoader``, ``Docx2txtLoader``, ``TextLoader``) → ``Document`` objects.
* :mod:`app.rag.text_splitter` — ``RecursiveCharacterTextSplitter``.
* :mod:`app.rag.embeddings` — LangChain ``HuggingFaceEmbeddings``.
* :mod:`app.rag.vector_store` — LangChain ``Chroma`` (persistent).
* :mod:`app.rag.retriever` — semantic retrieval with user isolation.
* :mod:`app.rag.context_builder` — grounded context building for UI/LLM.
* :mod:`app.rag.job_ingestion` — index job descriptions (DB → Chroma).
* :mod:`app.rag.job_recommendation_chain` / ``prompts`` / ``llm_adapter`` /
  ``job_recommendation_service`` — resume → job recommendations.

The resume→job pipeline lives in ``job_ingestion`` /
``job_recommendation_service``. The Interview Knowledge Gap Detector
(``app.knowledge_gap``) reuses the same embeddings/vector store with its own
collection and metadata isolation.
"""
