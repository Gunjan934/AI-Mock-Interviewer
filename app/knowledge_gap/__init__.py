"""Interview Knowledge Gap Detector.

RAG-powered analysis of a candidate's resume + supporting documents against a
target job description:

* :mod:`app.knowledge_gap.extraction` - PDF/DOCX/TXT extraction with page and
  section provenance.
* :mod:`app.knowledge_gap.preprocessing` - NLP cleaning, sentence segmentation,
  section detection and skill normalisation.
* :mod:`app.knowledge_gap.chunking` - section-aware chunking with metadata.
* :mod:`app.knowledge_gap.ingestion` - embedding generation + Chroma indexing
  (per-user, per-analysis metadata isolation).
* :mod:`app.knowledge_gap.requirement_analyzer` - dynamic job-requirement
  extraction (LLM + deterministic NLP fallback).
* :mod:`app.knowledge_gap.evidence_retriever` - hybrid semantic + keyword
  evidence retrieval with document/page provenance.
* :mod:`app.knowledge_gap.gap_analyzer` - evidence-based skill classification
  and readiness scoring.
* :mod:`app.knowledge_gap.roadmap_generator` - personalised learning roadmap
  and targeted interview questions.
* :mod:`app.knowledge_gap.report_service` - persistence and orchestration.
"""
