"""Configuration helpers for Phase 6 RAG."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "RAG_ENABLED": False,
    "RAG_VECTOR_STORE_PATH": str(BASE_DIR / "instance" / "vector_store"),
    "RAG_EMBEDDING_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
    "RAG_TOP_K": 5,
    "RAG_CHUNK_SIZE": 800,
    "RAG_CHUNK_OVERLAP": 150,
    "RAG_SIMILARITY_THRESHOLD": 0.35,  # cosine similarity; higher = more similar
    "RAG_MAX_CONTEXT_CHARS": 6000,
    "RAG_COLLECTION_NAME": "interview_knowledge",
    "RAG_DISTANCE_METRIC": "cosine",
    "RAG_JOB_COLLECTION_NAME": "job_descriptions",
}


def get_rag_config(app=None) -> dict:
    cfg = {}
    source = app.config if app is not None else os.environ
    for key, default in DEFAULTS.items():
        if app is not None:
            cfg[key] = app.config.get(key, default)
        else:
            cfg[key] = source.get(key, default)
    # normalize types from env
    if not isinstance(cfg.get("RAG_ENABLED"), bool):
        cfg["RAG_ENABLED"] = str(cfg.get("RAG_ENABLED", "0")).strip().lower() in {"1", "true", "yes", "on"}
    for k in ("RAG_TOP_K", "RAG_CHUNK_SIZE", "RAG_CHUNK_OVERLAP", "RAG_MAX_CONTEXT_CHARS"):
        try:
            cfg[k] = int(cfg.get(k, DEFAULTS[k]))
        except Exception:
            cfg[k] = DEFAULTS[k]
    try:
        cfg["RAG_SIMILARITY_THRESHOLD"] = float(cfg.get("RAG_SIMILARITY_THRESHOLD", DEFAULTS["RAG_SIMILARITY_THRESHOLD"]))
    except Exception:
        cfg["RAG_SIMILARITY_THRESHOLD"] = DEFAULTS["RAG_SIMILARITY_THRESHOLD"]
    return cfg
