"""The job-recommendation LCEL chain (LangChain pipes).

Logical flow (see ``job_recommendation_service.recommend_jobs``):

1. ``store.as_retriever(search_kwargs={"k": top_k})`` — retrieve job documents.
2. ``format_docs`` — join the retrieved Documents into a readable context.
3. ``RunnablePassthrough.assign(context=...)`` — attach the context to the input dict.
4. ``JOB_MATCHING_PROMPT`` (``ChatPromptTemplate``) — build system+user messages.
5. LLM adapter (NVIDIA via ``AIService``).
6. ``StrOutputParser`` — extract the text from the AIMessage.

``RunnableLambda`` is used for the tiny ``format_docs`` step to keep the chain
readable; ``RunnableParallel`` would only add complexity here.
"""
from __future__ import annotations

from typing import Any, List, Optional

from langchain.schema import Document
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda, RunnablePassthrough

from app.rag.config import get_rag_config
from app.rag.job_ingestion import get_job_store
from app.rag.llm_adapter import get_llm_adapter
from app.rag.prompts import JOB_MATCHING_PROMPT


def format_docs(documents: List[Document]) -> str:
    """Format retrieved job Documents as a readable context block for the prompt."""
    blocks = []
    for i, doc in enumerate(documents or [], 1):
        meta = dict(doc.metadata or {})
        title = meta.get("job_title") or meta.get("document_name") or "Untitled job"
        header = f"[Job {i}] {title}"
        if meta.get("company"):
            header += f" — {meta['company']}"
        if meta.get("job_id") is not None:
            header += f" (job_id: {meta['job_id']})"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(blocks)


def dedupe_jobs_by_id(documents: List[Document], top_k: Optional[int] = None) -> List[Document]:
    """Deduplicate retrieved job Documents by ``job_id`` (most relevant first).

    Vector retrieval returns one Document per chunk; jobs whose id repeats are
    collapsed to their first (most relevant) result. Falls back to normalized
    text when no job_id is present.
    """
    seen: set[Any] = set()
    unique: List[Document] = []
    for doc in documents or []:
        meta = dict(doc.metadata or {})
        key = meta.get("job_id") if meta.get("job_id") is not None else f"text::{(doc.page_content or '')[:80]}"
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
        if top_k is not None and len(unique) >= int(top_k):
            break
    return unique


def retrieve_jobs_for_resume_query(query: str, app=None, top_k: Optional[int] = None) -> List[Document]:
    """Retrieve job documents for a resume query via the job store's ``as_retriever()``."""
    cfg = get_rag_config(app)
    retriever = get_job_store(app).as_retriever(search_kwargs={"k": int(top_k or cfg.get("RAG_TOP_K", 5))})
    return dedupe_jobs_by_id(retriever.invoke(query or ""), top_k=top_k or cfg.get("RAG_TOP_K", 5))


def build_job_matching_chain(app=None, llm=None, top_k: Optional[int] = None):
    """Assemble the LCEL chain: retriever -> prompt -> LLM -> string output.

    ``RunnablePassthrough.assign`` runs the retrieval branch on the input dict
    and adds the formatted context under the ``context`` key; the prompt then
    receives ``{resume_summary, context}``.
    """
    cfg = get_rag_config(app)
    retriever = get_job_store(app).as_retriever(search_kwargs={"k": int(top_k or cfg.get("RAG_TOP_K", 5))})
    llm = llm if llm is not None else get_llm_adapter(app)

    def _retrieve_context(d: dict) -> str:
        # as_retriever returns Documents for the resume query.
        return format_docs(retriever.invoke(d.get("resume_summary") or ""))

    chain = (
        RunnablePassthrough.assign(context=RunnableLambda(_retrieve_context))
        | JOB_MATCHING_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain
