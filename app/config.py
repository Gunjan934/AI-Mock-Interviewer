"""Application configuration.

MySQL is the application's primary and default database. Credentials are read
from DATABASE_URL in .env. There is deliberately no SQLite fallback for the
running application; SQLite only exists as a preserved backup of old data and
as an isolated in-memory fixture in the test suite.
"""
import logging
import os
from urllib.parse import parse_qsl, urlencode

from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Load .env from the project root before reading any settings. This keeps
# provider credentials/config available even when Config is imported before the
# app factory runs (safe no-op when .env is absent; does not override existing
# environment variables).
load_dotenv(os.path.join(BASE_DIR, ".env"))


# Template URL. Replace the placeholder credentials in .env with your real
# MySQL login. This default is intentionally MySQL — it is not a silent
# fallback to a local file database.
DEFAULT_DATABASE_URL = "mysql+pymysql://intervia:CHANGE_ME@localhost:3306/intervia?charset=utf8mb4"


def is_migration_command() -> bool:
    """True when the app is being created by a Flask/Alembic CLI command."""
    import sys

    return any(arg in {"db", "upgrade", "downgrade", "revision", "migrate"}
               for arg in sys.argv[1:])


def is_ssl_mode_param(name: str) -> bool:
    """True for ``ssl-mode``/``ssl_mode``/``sslMode``-style parameter names."""
    return name.lower().replace("-", "").replace("_", "") == "sslmode"


def strip_ssl_mode_query_params(database_uri: str) -> str:
    """Remove unsupported ``ssl-mode``-family query params from a database URL.

    Aiven-style connection strings often end with ``?ssl-mode=REQUIRED``.
    ``ssl-mode`` is a JDBC/MySQL-Connector option, not a PyMySQL argument:
    SQLAlchemy forwards URL query keys verbatim to ``pymysql.connect()``,
    which fails with ``Connection.__init__() got an unexpected keyword
    argument 'ssl-mode'``. TLS verification here is configured via
    ``MYSQL_SSL_CA`` (``connect_args={"ssl": {"ca": ...}}``) instead, so
    dropping the param does not weaken verification. Only the query string
    is edited — scheme/host/port/database/userinfo (including any
    URL-encoded password) are preserved exactly as supplied. Removed
    parameter *names* (never values or credentials) are logged.
    """
    if not database_uri or "?" not in database_uri:
        return database_uri
    base, _, query = database_uri.partition("?")
    if not query:
        return database_uri
    pairs = parse_qsl(query, keep_blank_values=True)
    removed = [key for key, _ in pairs if is_ssl_mode_param(key)]
    if not removed:
        return database_uri
    kept = [(key, value) for key, value in pairs if not is_ssl_mode_param(key)]
    logging.getLogger(__name__).warning(
        "Removed unsupported PyMySQL database URL parameter(s) %s; "
        "TLS certificate verification is configured via MYSQL_SSL_CA instead.",
        ", ".join(sorted(set(removed))),
    )
    return f"{base}?{urlencode(kept)}" if kept else base


def _resolve_database_uri() -> str:
    """Return the MySQL URL from .env, or the documented MySQL template.

    No SQLite path is constructed anywhere in the running application.
    """
    raw = (os.environ.get("DATABASE_URL") or "").strip() or DEFAULT_DATABASE_URL
    return strip_ssl_mode_query_params(raw)


def resolve_mysql_ssl_ca() -> str:
    """Return the MySQL CA certificate path from the environment, or "".

    ``MYSQL_SSL_CA`` is the name configured on Render (the Aiven CA uploaded
    as a Secret File, mounted at ``/etc/secrets/ca.pem``).
    ``DATABASE_SSL_CA`` is kept as a legacy alias so existing deployments
    do not break.
    """
    return (
        os.environ.get("MYSQL_SSL_CA") or os.environ.get("DATABASE_SSL_CA") or ""
    ).strip()


def require_mysql_ssl_ca(ca_path: str) -> str:
    """Return ``ca_path`` if the certificate file exists, else raise clearly.

    Used by the application factory before the SQLAlchemy engine is created:
    when a CA path was explicitly configured, the app must not silently fall
    back to a connection without certificate verification.
    """
    if not os.path.isfile(ca_path):
        raise RuntimeError(
            f"MySQL SSL CA certificate not found at '{ca_path}'. "
            "MYSQL_SSL_CA/DATABASE_SSL_CA is set, so the app refuses to "
            "connect without certificate verification. On Render, add the "
            "Aiven CA certificate as a Secret File (e.g. ca.pem, mounted at "
            "/etc/secrets/ca.pem) and set MYSQL_SSL_CA to that path."
        )
    return ca_path


def _engine_options(database_uri: str) -> dict:
    """Return simple SQLAlchemy connection-pool options.

    MySQL closes idle connections. ``pool_pre_ping`` checks a connection
    before using it, and ``pool_recycle`` replaces connections older than
    280 seconds. Other dialects (only the isolated test fixture) get none.

    When ``MYSQL_SSL_CA`` (legacy alias ``DATABASE_SSL_CA``) points at a CA
    bundle, MySQL connections use TLS (managed MySQL providers such as
    Aiven require it). With PyMySQL, ``{"ssl": {"ca": <path>}}`` is the
    supported ``connect_args`` form. The file's existence is validated by
    the application factory against the *actual* app URI, just before
    ``db.init_app()`` creates the engine.
    """
    if database_uri.startswith("mysql"):
        options = {"pool_pre_ping": True, "pool_recycle": 280}
        ssl_ca = resolve_mysql_ssl_ca()
        if ssl_ca:
            options["connect_args"] = {"ssl": {"ca": ssl_ca}}
        return options
    return {}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = str(os.environ.get(name, "") or "").strip().lower().rstrip("s")
    try:
        return float(raw) if raw else float(default)
    except (TypeError, ValueError):
        return float(default)


def _env_int(name: str, default: int) -> int:
    raw = str(os.environ.get(name, "") or "").strip()
    try:
        return int(float(raw)) if raw else int(default)
    except (TypeError, ValueError):
        return int(default)


class Config:
    # --- Environment / production flags --------------------------------------
    # APP_ENV=production enables stricter configuration checks. Local
    # development keeps the permissive defaults.
    APP_ENV = (os.environ.get("APP_ENV") or "development").strip().lower()
    IS_PRODUCTION = APP_ENV == "production"
    DEBUG = False
    TESTING = False
    LOG_LEVEL = (os.environ.get("LOG_LEVEL") or "INFO").strip().upper()

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")
    SQLALCHEMY_DATABASE_URI = _resolve_database_uri()
    SQLALCHEMY_ENGINE_OPTIONS = _engine_options(SQLALCHEMY_DATABASE_URI)
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = os.environ.get(
        "UPLOAD_FOLDER", os.path.join(BASE_DIR, "uploads")
    )
    MAX_CONTENT_LENGTH = _env_int("MAX_CONTENT_LENGTH_MB", 5) * 1024 * 1024
    ALLOWED_RESUME_EXTENSIONS = {"pdf"}

    # --- Sessions / cookies --------------------------------------------------
    # `SESSION_COOKIE_SECURE` is off locally (plain HTTP) and must be set to 1
    # on Render (HTTPS). SameSite=Lax keeps normal form flows working while
    # blocking cross-site POSTs (CSRF tokens are the primary defense).
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = (os.environ.get("SESSION_COOKIE_SAMESITE") or "Lax").strip()
    SESSION_COOKIE_SECURE = _env_bool("SESSION_COOKIE_SECURE", False)
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = SESSION_COOKIE_SAMESITE
    REMEMBER_COOKIE_SECURE = SESSION_COOKIE_SECURE
    PREFERRED_URL_SCHEME = (os.environ.get("PREFERRED_URL_SCHEME") or "http").strip()

    # --- Camera recording & monitoring (webcam interview recordings) ---------
    # Private storage OUTSIDE static/. Recordings are never served publicly;
    # access goes through authenticated, ownership-checked routes.
    RECORDING_STORAGE_DIR = os.environ.get(
        "RECORDING_STORAGE_DIR",
        os.path.join(BASE_DIR, "instance", "interview_recordings"),
    )
    # Reasonable limits. Chunked uploads keep each request small (see
    # RECORDING_CHUNK_MAX_MB); total size/duration are enforced server-side.
    MAX_RECORDING_SIZE_MB = _env_int("MAX_RECORDING_SIZE_MB", 500)
    MAX_RECORDING_DURATION_SECONDS = _env_int("MAX_RECORDING_DURATION_SECONDS", 4 * 60 * 60)
    RECORDING_CHUNK_MAX_MB = _env_int("RECORDING_CHUNK_MAX_MB", 4)
    # Browser-side chunk interval (seconds) suggested to MediaRecorder/JS.
    RECORDING_CHUNK_SECONDS = _env_int("RECORDING_CHUNK_SECONDS", 5)
    ALLOWED_RECORDING_EXTENSIONS = {"webm", "mp4", "mov", "m4v", "mkv", "avi"}
    ALLOWED_RECORDING_MIME_TYPES = {
        "video/webm", "video/mp4", "video/quicktime", "video/x-matroska",
        "video/x-msvideo", "video/avi", "video/m4v", "video/mpeg",
        "application/octet-stream",  # chunk pieces; final content is re-validated
    }
    # OpenCV monitoring: process sampled frames, not every frame.
    CAMERA_MONITORING_SAMPLE_SECONDS = _env_float("CAMERA_MONITORING_SAMPLE_SECONDS", 0.5)
    CAMERA_MONITORING_MAX_FRAMES = _env_int("CAMERA_MONITORING_MAX_FRAMES", 4000)
    CAMERA_FACE_MIN_SIZE = _env_int("CAMERA_FACE_MIN_SIZE", 60)
    CAMERA_FACE_ABSENCE_MIN_SECONDS = _env_float("CAMERA_FACE_ABSENCE_MIN_SECONDS", 1.0)
    CAMERA_EXTENDED_ABSENCE_SECONDS = _env_float("CAMERA_EXTENDED_ABSENCE_SECONDS", 5.0)
    CAMERA_ATTENTION_MIN_SECONDS = _env_float("CAMERA_ATTENTION_MIN_SECONDS", 1.5)
    CAMERA_MULTIPLE_FACE_MIN_SECONDS = _env_float("CAMERA_MULTIPLE_FACE_MIN_SECONDS", 0.5)

    # --- NVIDIA NIM (Phase 1). Never hardcode keys — read from env. ---
    # Obtain a key at https://build.nvidia.com (see README §NVIDIA NIM).
    # The app runs fully offline when these are empty (deterministic mode).
    NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
    NVIDIA_API_BASE_URL = os.environ.get(
        "NVIDIA_API_BASE_URL", "https://integrate.api.nvidia.com/v1"
    )
    NVIDIA_CHAT_MODEL = os.environ.get("NVIDIA_CHAT_MODEL", "")
    NVIDIA_TIMEOUT_SECONDS = _env_float("NVIDIA_TIMEOUT_SECONDS", 60.0)
    NVIDIA_MAX_RETRIES = _env_int("NVIDIA_MAX_RETRIES", 2)
    NVIDIA_RETRY_BACKOFF_SECONDS = _env_float("NVIDIA_RETRY_BACKOFF_SECONDS", 1.0)

    # --- AI Interview Agent (Phase 2). ---
    # Maximum follow-up questions the agent may attach per answered question.
    AI_MAX_FOLLOW_UPS = _env_int("AI_MAX_FOLLOW_UPS", 2)

    # --- AI Answer Evaluation (Phase 3). ---
    # When enabled and AI is configured, answers are evaluated with ai_v1
    # (structured, evidence-based) and fall back to baseline_v1 on failure.
    AI_ANSWER_EVALUATION = str(os.environ.get("AI_ANSWER_EVALUATION", "1")).strip().lower() in {
        "1", "true", "yes", "on"}

    # --- ML Answer Evaluation (fresh TF-IDF + LinearSVC evaluator). ---
    # Disabled by default. When enabled and a valid trained model artifact exists,
    # the LinearSVC prediction runs independently and is stored separately from
    # baseline/AI. Old evaluator artifacts were archived and are never read here.
    ML_ANSWER_EVALUATION_ENABLED = str(os.environ.get("ML_ANSWER_EVALUATION_ENABLED", "0")).strip().lower() in {
        "1", "true", "yes", "on"}
    ML_MODEL_PATH = os.environ.get(
        "ML_MODEL_PATH", os.path.join(BASE_DIR, "ml_artifacts", "ml_evaluator", "linear_svc_model.joblib")
    )
    ML_MODEL_METADATA_PATH = os.environ.get(
        "ML_MODEL_METADATA_PATH", os.path.join(BASE_DIR, "ml_artifacts", "ml_evaluator", "model_metadata.json")
    )

    # --- RAG Knowledge Retrieval (Phase 6). ---
    # Disabled by default until ingestion/retrieval/integration are verified.
    RAG_ENABLED = str(os.environ.get("RAG_ENABLED", "0")).strip().lower() in {"1", "true", "yes", "on"}
    RAG_VECTOR_STORE_PATH = os.environ.get("RAG_VECTOR_STORE_PATH", os.path.join(BASE_DIR, "instance", "vector_store"))
    RAG_EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    RAG_TOP_K = _env_int("RAG_TOP_K", 5)
    RAG_CHUNK_SIZE = _env_int("RAG_CHUNK_SIZE", 800)
    RAG_CHUNK_OVERLAP = _env_int("RAG_CHUNK_OVERLAP", 150)
    RAG_SIMILARITY_THRESHOLD = _env_float("RAG_SIMILARITY_THRESHOLD", 0.35)
    RAG_MAX_CONTEXT_CHARS = _env_int("RAG_MAX_CONTEXT_CHARS", 6000)
    RAG_COLLECTION_NAME = os.environ.get("RAG_COLLECTION_NAME", "interview_knowledge")
    RAG_JOB_COLLECTION_NAME = os.environ.get("RAG_JOB_COLLECTION_NAME", "job_descriptions")
    RAG_DISTANCE_METRIC = os.environ.get("RAG_DISTANCE_METRIC", "cosine")

    # --- Interview Knowledge Gap Detector ----------------------------------
    # RAG-powered resume-vs-job-description gap analysis. It reuses the RAG
    # embedding model / vector store above but keeps its own collection and
    # private upload folder. It is not gated by RAG_ENABLED (that flag belonged
    # to the removed generic knowledge base).
    KNOWLEDGE_GAP_UPLOAD_FOLDER = os.environ.get(
        "KNOWLEDGE_GAP_UPLOAD_FOLDER", os.path.join(BASE_DIR, "uploads", "knowledge_gap")
    )
    KNOWLEDGE_GAP_COLLECTION_NAME = os.environ.get("KNOWLEDGE_GAP_COLLECTION_NAME", "interview_knowledge_gap")
    KNOWLEDGE_GAP_TOP_K = _env_int("KNOWLEDGE_GAP_TOP_K", 6)
    KNOWLEDGE_GAP_EVIDENCE_THRESHOLD = _env_float("KNOWLEDGE_GAP_EVIDENCE_THRESHOLD", 0.15)
    KNOWLEDGE_GAP_MAX_REQUIREMENTS = _env_int("KNOWLEDGE_GAP_MAX_REQUIREMENTS", 30)
    KNOWLEDGE_GAP_MAX_SUPPORTING_FILES = _env_int("KNOWLEDGE_GAP_MAX_SUPPORTING_FILES", 5)
    # AI refinement is best-effort and time-bounded: the deterministic pipeline
    # always produces a complete report, and a slow provider can never block it.
    KNOWLEDGE_GAP_AI_REFINEMENT = str(os.environ.get("KNOWLEDGE_GAP_AI_REFINEMENT", "1")).strip().lower() in {
        "1", "true", "yes", "on"}
    KNOWLEDGE_GAP_AI_BUDGET_SECONDS = _env_float("KNOWLEDGE_GAP_AI_BUDGET_SECONDS", 45)
    KNOWLEDGE_GAP_AI_CALL_TIMEOUT = _env_float("KNOWLEDGE_GAP_AI_CALL_TIMEOUT", 15)

