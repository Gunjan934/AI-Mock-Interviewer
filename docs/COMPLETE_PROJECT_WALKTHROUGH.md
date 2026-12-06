# Intervia — Complete Project Technical Walkthrough

> **Purpose of this document:** A file-by-file, module-by-module, workflow-by-workflow walkthrough of the existing Intervia (AI Mock Interviewer) codebase. All statements below are based on reading the actual files in the repository (verified by reading/tracing the code, not assuming). This is a documentation/read-only audit — nothing in the project was modified, and no migrations or live data changes were made.

---

## 1. Project Overview

**Intervia — AI Mock Interviewer** is a Flask web application that lets candidates practice job interviews. It is organized around four feature pillars:

1. **Mock interviews** — role-specific, difficulty-based practice sessions (question-bank sessions and NVIDIA-AI-generated sessions).
2. **Resume management** — PDF upload, text extraction, heuristic fact extraction, human review/confirmation.
3. **Job Matching (RAG)** — a resume→job recommendation pipeline that indexes saved job descriptions into a ChromaDB vector store and generates recommendations with NVIDIA NIM via LangChain.
4. **Career Guidance chatbot** — an AI-powered mentor chat (NVIDIA NIM) backed by persisted conversations.

**Technology stack (from `requirements.txt` and `app/` code):**

| Layer | Technology | Evidence |
|---|---|---|
| Web framework | Flask 3.1.2, Flask-SQLAlchemy 3.1.1, Flask-Migrate 4.1.0, Flask-Login 0.6.3, Flask-WTF 1.2.2 | `requirements.txt:6-11` |
| HTML/templates | Jinja2 (Flask default), Bootstrap 5.3.3 from CDN | `app/templates/base.html:11`, `app/templates/auth/login.html:14` |
| Database | **MySQL (primary, default)** via PyMySQL 1.1.1 + `cryptography` | `app/config.py:24`, `requirements.txt:17-18` |
| ORM migrations | Flask-Migrate/Alembic (5 revisions) | `migrations/versions/*`, `app/config.py:27-33` |
| AI LLM | **NVIDIA NIM** via OpenAI-compatible `POST /v1/chat/completions` using **stdlib `urllib`** (no NVIDIA/OpenAI SDK) | `app/ai/providers/nvidia.py:125-148`, `requirements.txt:21-23` |
| Embeddings / vector store | LangChain, `langchain-chroma` → ChromaDB (persistent), `sentence-transformers/all-MiniLM-L6-v2` | `app/rag/embeddings.py:18`, `app/rag/vector_store.py:19` |
| ML evaluator (separate, Phase 4) | scikit-learn (`TfidfVectorizer` + `LinearSVC`), pandas/numpy/joblib | `app/ml/train.py:29-39`, `requirements.txt:26-30` |
| Testing | pytest 8.4.1 | `requirements.txt:55-56` |

**Key design notes:**

- MySQL is the only database used by the running app; there is deliberately **no SQLite fallback** (`app/config.py:1-7,35-40`). The `interview.db` files at the repo root and `instance/interview.db` are **legacy artifacts** preserved for backup; the one-time data copy is `scripts/copy_sqlite_to_mysql.py`.
- The NVIDIA AI service is **lazy and offline-safe**: when `NVIDIA_API_KEY`/`NVIDIA_CHAT_MODEL` are empty, `AIService` still exists and returns a deterministic fallback message (`app/ai/client.py:207-215, 301-314`).
- RAG is **disabled by default** (`RAG_ENABLED=0`, `app/config.py:119`).
- AI answer evaluation via NVIDIA is on by default (`AI_ANSWER_EVALUATION=1`, `app/config.py:101`) but only functions when the NVIDIA service is configured; otherwise evaluation falls back to the deterministic `baseline_v1` evaluator (`app/services/evaluation_service.py:211-230`).
- ML answer evaluation (Phase 4) is **disabled by default** (`ML_ANSWER_EVALUATION_ENABLED=0`, `app/config.py:108`).

---

## 2. Complete Folder Structure

### 2.1 Root level (`E:\Interv_project\`)

| Path | Purpose |
|---|---|
| `run.py` | Application entry point (creates the Flask app via the factory). |
| `requirements.txt` | Pinned Python dependencies for the app. |
| `app/` | The Flask application package (factory, config, extensions, models, routes, services, ai, rag, ml, nlp, career_guidance, templates, static). |
| `migrations/` | Alembic/Flask-Migrate revision scripts + `alembic.ini` + `env.py`. |
| `instance/` | Runtime instance data; contains `vector_store/` (ChromaDB persistent store). Gitignored. |
| `uploads/` | Resume files (UPLOAD_FOLDER). `uploads/knowledge/` holds RAG documents. |
| `ml_artifacts/` | Trained ML evaluator + experiment artifacts (gitignored via `.gitignore`). |
| `ml_data/` | Mohler ASAG dataset + README for ML evaluation experiments. |
| `docs/` | Project documentation (PRD, RAG walkthrough, system architecture diagrams). |
| `tests/` | pytest suite. |
| `scripts/` | Operational scripts (data copy, ML training/evaluation experiments, RAG smoke tests). |
| `archive/previous_evaluators/` | Older AI/ML evaluator implementations (reference only, never imported by the running app). |
| `interview.db`, `interview.db.bak_20261106_144956` | Legacy SQLite backup files (unused by the app). |
| `intervia-dashboard.html/.png` | Standalone dashboard visual (static design artifact). |
| `PROJECT_DESCRIPTION.md`, `README.md` | Documentation. |
| `pytest.ini` | pytest config (`testpaths = tests`, excludes `archive`). |
| `.env` | Local secrets/config (gitignored; exists in workspace). **Values intentionally not documented here.** |
| `.env.example` | Template with all supported env variables and comments. |
| `.gitignore` | Standard ignore rules (`.env`, `*.db`, `uploads/`, `instance/`, `ml_artifacts/`, etc.). |

### 2.2 `app/` — main package

| Path | Contents |
|---|---|
| `app/__init__.py` | **Application factory** `create_app()` (see §3). |
| `app/config.py` | Flask `Config` class + DB URL resolution + env helpers (`_env_int`, `_env_float`, `is_migration_command`). |
| `app/extensions.py` | Shared SQLAlchemy extension instances: `db`, `migrate`, `login_manager`, `csrf` (see §3). |
| `app/seed.py` | Idempotent question-bank seeding (`seed_questions()`, `SEED` list of 25 questions). |
| `app/models/` | SQLAlchemy models (see §4). |
| `app/routes/` | Flask Blueprints — one per feature area (see §4/§17). |
| `app/services/` | Business logic modules used by routes (see §4). |
| `app/ai/` | NVIDIA AI integration layer (client, providers, prompts, services). |
| `app/rag/` | LangChain/Chroma RAG foundations + resume→job pipeline. |
| `app/ml/` | ML answer-quality evaluator (TF-IDF + LinearSVC). |
| `app/nlp/` | Text preprocessing helpers (`normalize_text`, `clean_text`, `tokenize`, `dedupe_key`) and similarity helpers. |
| `app/career_guidance/` | Chatbot services (chat, context, prompts). |
| `app/templates/` | Jinja2 templates (see §2.12). |
| `app/static/` | CSS, JS, images (see §2.13). |

### 2.3 `app/models/` — database models

10 files, aggregated by `app/models/__init__.py`:

| File | Class(es) | Table |
|---|---|---|
| `app/models/user.py` | `User` | `users` |
| `app/models/profile.py` | `CandidateProfile` | `candidate_profiles` |
| `app/models/resume.py` | `Resume`, `ResumeFact` | `resumes`, `resume_facts` |
| `app/models/job_description.py` | `JobDescription`, `JobRequirement` | `job_descriptions`, `job_requirements` |
| `app/models/question.py` | `Question` | `questions` |
| `app/models/interview.py` | `InterviewSession`, `SessionQuestion`, `CandidateAnswer` | `interview_sessions`, `session_questions`, `candidate_answers` |
| `app/models/evaluation.py` | `AnswerEvaluation` | `answer_evaluations` |
| `app/models/knowledge.py` | `KnowledgeDocument` | `knowledge_documents` |
| `app/models/career_guidance.py` | `CareerConversation`, `CareerMessage` | `career_conversations`, `career_messages` |

### 2.4 `app/routes/` — blueprints (all under `app/routes/`)

| Blueprint name | URL prefix | File | Key routes |
|---|---|---|---|
| `auth` | `/auth` | `app/routes/auth.py` | `GET/POST /auth/register`, `GET/POST /auth/login`, `GET /auth/logout` |
| `profile` | `/profile` | `app/routes/profile.py` | `GET /profile/`, `GET/POST /profile/edit` |
| `resume` | `/resume` | `app/routes/resume.py` | `GET/POST /resume/`, `GET/POST /resume/<id>/review`, `GET /resume/<id>/recommend`, `POST /resume/<id>/delete` |
| `jd` | `/jd` | `app/routes/job_description.py` | `GET/POST /jd/`, `GET/POST /jd/<id>`, `GET /jd/<id>/match`, `POST /jd/<id>/index`, `POST /jd/index-all` |
| `questions` | `/questions` | `app/routes/questions.py` | `GET /questions/` (question bank browse) |
| `interview` | `/interview` | `app/routes/interview.py` | `GET/POST /interview/setup`, `GET/POST /interview/<id>/start`, `GET /interview/<id>`, `POST /interview/<id>/answer`, `POST /interview/<id>/skip`, `POST /interview/<id>/pause`, `POST /interview/<id>/resume`, `POST /interview/<id>/end`, `GET /interview/<id>/finish`, `GET /interview/<id>/report`, `GET /interview/history` |
| `dashboard` | `/dashboard` | `app/routes/dashboard.py` | `GET /dashboard/` |
| `knowledge` | `/knowledge` | `app/routes/knowledge.py` | `GET /knowledge/`, `GET/POST /knowledge/upload`, `GET /knowledge/<id>`, `POST /knowledge/<id>/delete`, `POST /knowledge/<id>/retry`, `GET/POST /knowledge/search`, `POST /knowledge/api/search`, `GET /knowledge/playground`, `POST /knowledge/api/generate` |
| `career_guidance` | `/career-guidance` | `app/routes/career_guidance.py` | `GET /career-guidance/`, `GET/POST/DELETE /career-guidance/conversations`, `GET/DELETE /career-guidance/conversations/<id>`, `POST /career-guidance/conversations/<id>/messages` |
| `errors` | (none) | `app/routes/errors.py` | App-level error handlers (400/401/403/404/409/422/413/500) |

### 2.5 `app/services/`

| File | Responsibility |
|---|---|
| `app/services/resume_service.py` | PDF text extraction (`extract_text_from_pdf` via `pypdf`), SHA-256 `checksum_bytes`, heuristic `extract_basic_facts` (name/email/phone/skills/education/experience), plus `COMMON_SKILLS` vocab. |
| `app/services/jd_service.py` | Rule-based JD requirement extraction (`extract_requirements`) and lexical profile/resume comparison (`compare_with_profile`, `match_percentage`). |
| `app/services/interview_service.py` | Interview session orchestration: question selection from the bank (`pick_questions`), rule-based adaptation (`pick_adaptive_next`), AI question generation (`prepare_ai_first_question`, `prepare_initial_turns`), follow-up/next-question advancement (`advance_ai_interview`, `append_next_ai_question`), agent decision wrapper (`safe_agent_decision`), session scoring (`compute_session_score`). |
| `app/services/evaluation_service.py` | Answer evaluation orchestration: `evaluate_answer` (deterministic `baseline_v1`), `evaluate_submission` (AI `ai_v1` when configured, with fallbacks), plus optional ML prediction (`_attach_ml_prediction`) and RAG feedback (`_attach_rag_feedback`). |
| `app/services/candidate_context.py` | Builds a bounded, user-scoped context dict for AI question generation (profile + resume facts + JD requirements + asked questions). |
| `app/services/knowledge_service.py` | Knowledge base management (`create_document`, `process_document`, `search_knowledge`, `delete_document`, validation). |
| `app/services/__init__.py` | Empty. |

### 2.6 `app/ai/` — NVIDIA AI integration layer

| File | Responsibility |
|---|---|
| `app/ai/__init__.py` | Empty. |
| `app/ai/client.py` | `AIService` — the single entry point to LLMs. Builds `NvidiaProvider` lazily (`from_app`), validates structured JSON output (`validate_structured`), extracts JSON from model output (`extract_json`), returns deterministic fallbacks on provider failure, `playground()` demo helper, and `register_ai_service`/`get_ai_service` app-binding helpers. |
| `app/ai/exceptions.py` | Typed exceptions: `AIProviderError`, `AIConfigurationError`, `AIAuthenticationError`, `AIRateLimitError`, `AITimeoutError`, `AIConnectionError`, `AIInvalidResponseError`, `AIValidationError`, plus `redact()` for secrets. |
| `app/ai/providers/base.py` | `BaseAIProvider` (abstract contract: `chat()`, `complete()`, `health()`), `ChatMessage`, `ChatResult` dataclasses. |
| `app/ai/providers/nvidia.py` | `NvidiaProvider` — live NVIDIA NIM client using stdlib `urllib`, OpenAI-compatible `POST {base_url}/chat/completions`, Bearer auth, retries (`max_retries`) with backoff, timeout handling, strict response parsing, `DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"`, `DOCUMENTED_DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"` (only used when explicitly configured). |
| `app/ai/prompts/registry.py` | Versioned prompt templates (`PromptTemplate` dataclass) in the `PROMPTS` registry + `build_prompt()` helper. All prompts embed `<<<UNTRUSTED_DATA>>>` guards. |
| `app/ai/prompts/__init__.py` | Re-exports of the prompt registry symbols. |
| `app/ai/services/question_gen.py` | `generate_questions` (batch) and `generate_single_question` — prompt assembly + structured call + validation/dedupe via `validate_questions`. |
| `app/ai/services/agent.py` | AI Interview Agent: `decide()` (two-step: action selection then follow-up/clarify message generation), `validate_decision()` (allowed actions `FOLLOW_UP/CLARIFY/NEXT_QUESTION/FINISH`, alias normalization, follow-up cap enforcement), `suggest_difficulty` (adaptive difficulty, safe fallback). |
| `app/ai/services/answer_eval.py` | `evaluate_answer_ai` (NVIDIA evaluation call) + `validate_ai_evaluation` (strict validation of the model's rubric scores) + `to_storage_fields` (maps validated result to `AnswerEvaluation` columns). Rubric weights: correctness 30%, relevance 20%, completeness 25%, clarity 15%, practical_understanding 10%. |
| `app/ai/services/adaptive.py` | Historical Phase 3 import-path shim — now re-exports from `app.ai.services.agent` and `question_gen`. |

### 2.7 `app/rag/` — RAG foundations + resume→job pipeline

| File | Responsibility |
|---|---|
| `app/rag/config.py` | `get_rag_config(app)` — reads RAG settings from app config/env with defaults (`RAG_ENABLED=False`, `RAG_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`, `RAG_TOP_K=5`, `RAG_CHUNK_SIZE=800`, `RAG_CHUNK_OVERLAP=150`, `RAG_SIMILARITY_THRESHOLD=0.35`, `RAG_MAX_CONTEXT_CHARS=6000`, `RAG_COLLECTION_NAME=interview_knowledge`, `RAG_JOB_COLLECTION_NAME=job_descriptions`, `RAG_DISTANCE_METRIC=cosine`). |
| `app/rag/document_loader.py` | `load_documents` (PyPDFLoader for PDF, TextLoader for txt/md, Docx2txtLoader for docx), `load_documents_from_text` (from DB text), `detect_file_type`. |
| `app/rag/text_splitter.py` | `build_splitter` — `RecursiveCharacterTextSplitter` (size/overlap). |
| `app/rag/text_cleaner.py` | Re-export of `app.nlp.preprocessing.clean_text`. |
| `app/rag/embeddings.py` | `get_embeddings` — `HuggingFaceEmbeddings` from LangChain, cached per model name. |
| `app/rag/vector_store.py` | `get_store` — persistent `langchain_chroma.Chroma` store; `where_and` helper; `store_count`. |
| `app/rag/retriever.py` | `retrieve()` — embed query, `similarity_search_with_score`, convert distance→similarity (`app.nlp.similarity`), dedupe, threshold filtering, user isolation via `build_where_filter`. |
| `app/rag/context_builder.py` | `build_context()` — formats retrieved chunks into `[Source N] doc` blocks with a `max_chars` budget, plus a `sources` list. |
| `app/rag/llm_adapter.py` | `NvidiaLangChainAdapter` — LangChain `BaseChatModel` that wraps the existing `AIService` (single NVIDIA client). `get_llm_adapter`. |
| `app/rag/prompts.py` | `JOB_MATCHING_PROMPT` — ChatPromptTemplate (system persona + JSON output contract for the resume→job chain). |
| `app/rag/rag_service.py` | High-level RAG: `retrieve_context`, `grounded_answer`, `rag_interview_question`, `rag_answer_feedback`. |
| `app/rag/job_ingestion.py` | `index_job_description` / `index_all_jobs` / `get_job_store` — indexes saved `JobDescription` rows into the `job_descriptions` Chroma collection (idempotent via delete-then-add). |
| `app/rag/job_recommendation_chain.py` | LCEL chain: `store.as_retriever` → `format_docs` → `RunnablePassthrough.assign(context=...)` → `JOB_MATCHING_PROMPT` → LLM adapter → `StrOutputParser`. |
| `app/rag/job_recommendation_service.py` | `recommend_jobs` — orchestrates: `get_latest_resume` → `build_resume_query` (uses `extract_basic_facts`) → `retrieve_jobs_for_resume_query` → `build_job_matching_chain` → `extract_json` → `normalize_recommendations`. |
| `app/rag/exceptions.py` | `RAGError`, `DocumentIngestionError`, `EmbeddingError`, `VectorStoreError`, `RetrievalError`, `RAGGenerationError`. |
| `app/rag/__init__.py` | Module docstring describing the RAG architecture. |

### 2.8 `app/ml/` — ML answer evaluator (Phase 4, disabled by default)

| File | Responsibility |
|---|---|
| `app/ml/config.py` | Labels (`QUALITY_LABELS = ["Poor","Below Average","Average","Good","Excellent"]`), `score_to_label`, `resolve_path`, `env_flag`. |
| `app/ml/dataset_loader.py` | Loads/validates the Mohler ASAG dataset (`load_and_prepare_dataset`, `split_dataset` — question-group-disjoint splits via `StratifiedGroupKFold`). |
| `app/ml/train.py` | Offline training: `build_pipeline` (TfidfVectorizer + LinearSVC), hyperparameter candidates, `evaluate_predictions`, `train_ml_evaluator` (writes artifacts). |
| `app/ml/model_registry.py` | `load_model_artifact` / `load_metadata` (validates metadata keys + label compatibility) + `artifact_status`. |
| `app/ml/predictor.py` | `MLPredictor.predict` — runtime inference via loaded pipeline; `predict_answer_quality`. |
| `app/ml/evaluate.py` | Offline evaluation on the held-out test split. |
| `app/ml/preprocessing.py` | Backward-compatible re-export of `app.nlp.preprocessing`. |

### 2.9 `app/nlp/`

| File | Responsibility |
|---|---|
| `app/nlp/preprocessing.py` | `normalize_text` (ML/TF-IDF single-line), `clean_text` (RAG-friendly, preserves newlines), `tokenize`, `dedupe_key`, `build_model_text`, `prepare_record`, `is_empty_answer`. |
| `app/nlp/similarity.py` | `distance_to_similarity` (Chroma cosine distance → 0-1 similarity). |

### 2.10 `app/career_guidance/`

| File | Responsibility |
|---|---|
| `app/career_guidance/__init__.py` | 6-line package docstring. |
| `app/career_guidance/services/__init__.py` | Docstring. |
| `app/career_guidance/services/chat_service.py` | `post_user_message`, `create_conversation`, `get_conversation`, `delete_conversation`, `list_conversations`, `ChatError` (typed errors with codes/status). |
| `app/career_guidance/services/context_service.py` | `build_chat_context` — bounded context from user profile/resume/JD (reuses `app.services.candidate_context`), with budget trimming. |
| `app/career_guidance/services/prompt_service.py` | `build_system_prompt` (mentor persona + integrity rules), `build_user_prompt`, `detect_intent` (keyword-based intent detection), `CAPABILITY_INSTRUCTIONS` per intent. |

### 2.11 `app/templates/`

| Template | Page | Jinja2 block extensions |
|---|---|---|
| `app/templates/base.html` | Shared base (sidebar, topbar, toasts) | `title`, `crumb`, `head`, `shell`, `content`, `scripts` |
| `app/templates/landing.html` | Public landing page | standalone |
| `app/templates/auth/login.html`, `app/templates/auth/register.html` | Auth pages | extends base |
| `app/templates/profile/view.html`, `app/templates/profile/edit.html` | Profile view/edit | extends base |
| `app/templates/resume/index.html`, `review.html`, `recommendations.html` | Resume pages | extends base |
| `app/templates/job_description/index.html`, `detail.html`, `match.html` | JD pages | extends base |
| `app/templates/interview/setup.html`, `room.html`, `bank.html`, `report.html`, `history.html` | Interview pages | extends base |
| `app/templates/dashboard/index.html` | Dashboard | extends base |
| `app/templates/knowledge/index.html`, `upload.html`, `detail.html`, `search.html` | Knowledge Base pages | extends base |
| `app/templates/career_guidance/chat.html` | Chat page | extends base |
| `app/templates/errors/error.html` | Error page | extends base |
| `app/templates/components/macros.html` | Jinja2 macros: `score_bar`, `empty_state`, `status_pill` | imported with `{% import %}` |

### 2.12 `app/static/`

- `app/static/css/main.css` (363 lines) — global styles.
- `app/static/css/components.css` (62 lines).
- `app/static/css/career_guidance.css` (434 lines).
- `app/static/css/pages/dashboard.css` (133), `auth.css` (18), `interview.css` (51), `landing.css` (94).
- `app/static/js/main.js` (68 lines) — sidebar toggle, toast auto-dismiss, file-input hint, user-menu dropdown.
- `app/static/js/career_guidance.js` (528 lines) — chat client (fetch/AJAX, markdown rendering, conversation management).
- `app/static/images/hero-prep.svg` — dashboard hero image.

### 2.13 `migrations/`

| File | Purpose |
|---|---|
| `migrations/alembic.ini` | Alembic config. |
| `migrations/README` | "Single-database configuration for Flask." |
| `migrations/env.py` | Standard Flask-Migrate env script (uses `current_app.extensions['migrate'].db`). |
| `migrations/script.py.mako` | Migration file template. |
| `migrations/versions/7d81445e96fa_initial_60pct_schema.py` | Initial schema: `questions`, `users`, `candidate_profiles`, `job_descriptions`, `resumes`, `interview_sessions`, `job_requirements`, `resume_facts`, `session_questions`, `candidate_answers`, `answer_evaluations`. |
| `migrations/versions/b8c2e1a4f3d5_phase2_ai_question_metadata.py` | Phase 2: `interview_sessions.ai_mode`, `ai_model`; `session_questions.source`, `ai_metadata`. |
| `migrations/versions/d91a3c7e2f04_phase2_refinement_modes.py` | Phase 2 refinement: `interview_sessions.ai_interview_type`, `topic`. |
| `migrations/versions/e4a1b2c3d5f6_phase3_ai_evaluation.py` | Phase 3: `answer_evaluations.correctness`, `clarity`, `practical_understanding`, `details`. |
| `migrations/versions/f1a2b3c4d5e6_phase6_knowledge_documents.py` | Phase 6: `knowledge_documents` table. |
| `migrations/versions/a1b2c3d4e5f6_phase7_career_guidance_chat.py` | Phase 7: `career_conversations`, `career_messages`. |

Migration chain: `7d81445e96fa` → `b8c2e1a4f3d5` → `d91a3c7e2f04` → `e4a1b2c3d5f6` → `f1a2b3c4d5e6` → `a1b2c3d4e5f6`.

### 2.14 `instance/`

- `instance/interview.db` — legacy SQLite file (backup).
- `instance/vector_store/chroma.sqlite3` + Chroma data dirs (`72f08f13-...`, `d3b5c380-...`) — persistent ChromaDB store (gitignored).

### 2.15 `scripts/`

| File | Purpose |
|---|---|
| `scripts/copy_sqlite_to_mysql.py` (187 lines) | Copies legacy SQLite data into empty MySQL schema (dry-run by default; FK-safe order). |
| `scripts/train_ml_evaluator.py` (86 lines) | Entry point for training the ML evaluator. |
| `scripts/evaluate_ml_evaluator.py` (60 lines) | Offline evaluation of the saved ML model. |
| `scripts/run_ml_improvement_experiments.py` (594 lines) | ML hyperparameter-search experiment runner. |
| `scripts/run_semantic_evaluation_experiment.py` (526 lines) | SBERT semantic-evaluation experiment runner. |
| `scripts/_download_mohler.py` (37 lines) | Downloader for the Mohler dataset. |
| `scripts/_rag_smoke.py` (88 lines) | RAG smoke-test script. |
| `scripts/_pip_*.log`, `_rag_smoke*.log`, `_download_mohler.log` | Log files. |

### 2.16 `tests/`

21 Python files (plus `__init__.py`): `conftest.py` (fixtures: isolated in-memory SQLite or separate MySQL via `TEST_DATABASE_URL`, `seed_questions()`, client/register/login helpers), and test modules: `test_auth.py`, `test_profile.py`, `test_resume_jd.py`, `test_interview_eval.py`, `test_dashboard`-related tests, `test_nvidia.py` (NVIDIA provider), `test_phase2.py` (dynamic questions/agent), `test_ai_evaluation.py`, `test_career_guidance.py`, `test_job_rag.py`, `test_rag_foundation.py`, `test_ml_*.py` (dataset/train/evaluate/predictor/preprocessing), `test_isolation.py`, and credential-gated live tests (`test_nvidia_live.py`, `test_phase2_live.py`).

### 2.17 `ml_artifacts/` and `ml_data/`

- `ml_artifacts/ml_evaluator/` — `linear_svc_model.joblib`, `model_metadata.json`, `metrics.json`, `classification_report.json`, confusion matrix PNG.
- `ml_artifacts/ml_improvement_experiments/`, `ml_artifacts/semantic_evaluation_experiments/` — experiment outputs (comparison reports, run dirs).
- `ml_data/mohler_asag_raw_open_ended.jsonl` + `ml_data/README.md`.

### 2.18 `docs/`

Existing documentation: `AI_Mock_Interview_Career_Guidance_PRD.md` (PRD), `RAG_TECHNICAL_WALKTHROUGH.md`, system architecture diagrams (`refined_*.mmd/png`). This walkthrough is **added** as `COMPLETE_PROJECT_WALKTHROUGH.md`.

### 2.19 `archive/`

`archive/previous_evaluators/` — older AI/ML evaluators (ANN, SBERT models, training scripts). Reference only; `app/` never imports from `archive/` (confirmed by imports + `pytest.ini` `norecursedirs`).

---

## 3. Application Startup Flow

**Entry point:** `run.py` (PowerShell/bash). It calls `create_app()` from `app/__init__.py`.

```
run.py
  └─ create_app()  [app/__init__.py:39]
```

### Step-by-step (with actual function names):

1. **`run.py`** — imports `from app import create_app`; calls `app = create_app()`; `app.run(host, port, debug)` if `__main__`.
2. **`app/__init__.py:12`** — `load_dotenv()` (loads `.env` at project root via `app/config.py:18` too).
3. **`app/__init__.py:39-42`** — `flask_app = Flask(__name__)`; `flask_app.config.from_object(Config)` where `Config` is `app/config.py:71`. Creates `UPLOAD_FOLDER` and `RAG_UPLOAD_FOLDER` dirs.
4. **`app/config.py`** — Reads `.env` into `os.environ` (line 18). `Config` class attributes:
   - `SECRET_KEY` from env (line 72).
   - `SQLALCHEMY_DATABASE_URI` from `_resolve_database_uri()` (lines 35-40): `DATABASE_URL` env or the default MySQL template (`mysql+pymysql://intervia:CHANGE_ME@localhost:3306/intervia?charset=utf8mb4`).
   - `SQLALCHEMY_ENGINE_OPTIONS` via `_engine_options()` — `pool_pre_ping=True, pool_recycle=280` for MySQL.
   - `SQLALCHEMY_TRACK_MODIFICATIONS = False`.
   - `UPLOAD_FOLDER`, `MAX_CONTENT_LENGTH` (5 MB default), `ALLOWED_RESUME_EXTENSIONS = {"pdf"}`.
   - NVIDIA settings: `NVIDIA_API_KEY`, `NVIDIA_API_BASE_URL`, `NVIDIA_CHAT_MODEL`, `NVIDIA_TIMEOUT_SECONDS`, `NVIDIA_MAX_RETRIES`, `NVIDIA_RETRY_BACKOFF_SECONDS` (lines 85-92).
   - `AI_MAX_FOLLOW_UPS` (line 96), `AI_ANSWER_EVALUATION` (line 101), `ML_ANSWER_EVALUATION_ENABLED` + `ML_MODEL_PATH` + `ML_MODEL_METADATA_PATH` (lines 108-115), RAG settings via `app/rag/config.py` (lines 117-131).
5. **`app/__init__.py:50-54`** — `db.init_app(flask_app)`, `migrate.init_app(flask_app, db)`, `login_manager.init_app(flask_app)`, `csrf.init_app(flask_app)` (from `app/extensions.py`).
6. **`app/__init__.py:54`** — `_check_database_connection(flask_app)`: runs `SELECT 1`; raises `RuntimeError` if MySQL unreachable (unless migration command).
7. **`app/__init__.py:57`** — `import app.models` (registers all models with `db.metadata` for migrations).
8. **`app/__init__.py:59-84`** — `register_ai_service(flask_app)` → `app/ai/client.py:324` builds `AIService.from_app(app)` and stores it in `app.extensions["ai_service"]` (lazy provider, safe when unconfigured).
9. **`app/__init__.py:71-80`** — Registers 10 blueprints: `auth_bp`, `career_guidance_bp`, `profile_bp`, `resume_bp`, `jd_bp`, `questions_bp`, `interview_bp`, `dashboard_bp`, `knowledge_bp`, `errors_bp`.
10. **`app/__init__.py:86-102`** — CSRF error handler (JSON-aware).
11. **`app/__init__.py:104-114`** — `root` route (`/`: redirects authenticated users to `dashboard.index`, else renders `landing.html`) and `health` route (`/health` returns `{"status": "ok", "stack": "flask"}`).
12. **`run.py:7-11`** — `app.run(host=127.0.0.1, port=5000, debug=FLASK_DEBUG)`.

### Mermaid: Startup flow

```mermaid
flowchart TD
  A[run.py] --> B[app/__init__.py: create_app()]
  B --> C[load_dotenv() → app/config.py: Config]
  B --> D[Flask app + config.from_object]
  B --> E[mkdir UPLOAD_FOLDER / RAG_UPLOAD_FOLDER]
  B --> F[db.init_app, migrate.init_app, login_manager.init_app, csrf.init_app]
  B --> G[_check_database_connection: SELECT 1]
  B --> H[import app.models]
  B --> I[register_ai_service → app/ai/client.py: AIService bound to app.extensions]
  B --> J[register 10 blueprints: auth, profile, resume, jd, questions, interview, dashboard, knowledge, career_guidance, errors]
  B --> K[/ + /health routes]
  K --> L[app.run(host, port, debug)]
```

---

## 4. Database Architecture

### 4.1 Model inventory (MySQL)

All models extend `db.Model` (Flask-SQLAlchemy). Integer `id` primary keys everywhere. Timezones use `datetime.now(timezone.utc)` defaults.

#### `User` — `app/models/user.py`
- Table: `users`. PK `id`. `email` (unique, index), `password_hash` (werkzeug), `is_active` (bool), `created_at`, `updated_at`.
- Relationships (all `back_populates`, `cascade="all, delete-orphan"`): `profile` (1:1), `resumes`, `job_descriptions`, `sessions`.
- Methods: `set_password`, `check_password`.
- `@login_manager.user_loader` → `load_user(user_id)` → `db.session.get(User, int(user_id))`.

#### `CandidateProfile` — `app/models/profile.py`
- Table: `candidate_profiles`. PK `id`; `user_id` (FK `users.id`, unique, non-null).
- Fields: `full_name`, `phone`, `education`, `experience_years` (Float), `experience_text`, `skills` (JSON list), `projects`, `certifications`, `preferred_role`, `industry`, `seniority` (default `"entry"`), `preferred_language` (default `"en"`), timestamps.
- Method: `completion_percent()` — computes fill rate of 8 fields.

#### `Resume` + `ResumeFact` — `app/models/resume.py`
- `Resume`: Table `resumes`. PK `id`, `user_id` (FK `users.id`, index), `filename`, `stored_filename`, `file_size`, `mime_type`, `checksum` (SHA-256), `status` (`uploaded|parsed|failed`), `raw_text`, `created_at`.
- `ResumeFact`: Table `resume_facts`. PK `id`, `resume_id` (FK `resumes.id`, index), `field_key` (`name|email|phone|skills|education|experience`), `field_value`, `provenance` (`user_entered|document_extracted|ai_suggested`), `confirmed` (bool).
- `Resume.facts` relationship `cascade="all, delete-orphan"`.

#### `JobDescription` + `JobRequirement` — `app/models/job_description.py`
- `JobDescription`: Table `job_descriptions`. PK `id`, `user_id` (FK, index), `title`, `raw_text` (non-null), timestamps.
- `JobRequirement`: Table `job_requirements`. PK `id`, `job_description_id` (FK, index), `text` (max 512), `kind` (`skill|experience|education|keyword`), `match_status` (`evidenced|partially_evidenced|not_evidenced|unclear`), `evidence`.

#### `Question` — `app/models/question.py`
- Table `questions`. PK `id`; `text` (non-null), `role` (index), `category` (index), `difficulty` (index), `competency`, `keywords` (JSON), `is_active` (bool), `created_at`.
- Constants: `VALID_ROLES` (5 roles), `VALID_CATEGORIES = ["technical","behavioral","hr"]`, `VALID_DIFFICULTY = ["beginner","standard","challenging"]`.

#### `InterviewSession` + `SessionQuestion` + `CandidateAnswer` — `app/models/interview.py`
- `InterviewSession`: Table `interview_sessions`. PK `id`, `user_id` (FK, index), `job_description_id` (FK, nullable), `role`, `category` (technical|behavioral|hr|mixed), `difficulty` (default `"standard"`), `num_questions` (default 5), `language` (default `"en"`), `status` (`created|active|paused|completed|cancelled`, index), `current_index`, `ai_mode` (bool), `ai_model`, `ai_interview_type` (`resume|general`), `topic`, `overall_score`, timestamps. `turns` relationship ordered by `SessionQuestion.sequence`.
- `SessionQuestion` (the "question slot"): Table `session_questions`. PK `id`, `session_id` (FK, index), `question_id` (FK `questions.id`, nullable), `sequence`, `question_text` (non-null), `keywords` (JSON), `is_follow_up` (bool), `source` (`bank|ai_generated|follow_up|bank_fallback`), `ai_metadata` (JSON), timestamps.
- `CandidateAnswer`: Table `candidate_answers`. PK `id`, `turn_id` (FK `session_questions.id`, **unique**), `answer_text`, `skipped`, `idempotency_key` (string), `submitted_at`.

#### `AnswerEvaluation` — `app/models/evaluation.py`
- Table `answer_evaluations`. PK `id`, `answer_id` (FK `candidate_answers.id`, **unique**).
- Scores 0-5: `relevance`, `keyword_coverage`, `completeness` (baseline), plus AI fields `correctness`, `clarity`, `practical_understanding`.
- `overall` (backend-computed), `strengths`, `improvements`, `details` (JSON), `evaluator_version` (`baseline_v1` or `ai_v1`), timestamps.

#### `KnowledgeDocument` — `app/models/knowledge.py`
- Table `knowledge_documents`. PK `id`, `user_id` (FK, index), `filename` (stored), `original_filename`, `file_type`, `file_size`, `mime_type`, `collection`, `processing_status` (`PENDING|PROCESSING|COMPLETED|FAILED`), `total_pages`, `total_chunks`, `embedding_model`, `error_message`, timestamps.

#### `CareerConversation` + `CareerMessage` — `app/models/career_guidance.py`
- `CareerConversation`: Table `career_conversations`. PK `id`, `user_id` (FK `users.id` **ondelete=CASCADE**), `title`, timestamps. Composite index `ix_career_conversations_user_updated` (user_id, updated_at).
- `CareerMessage`: Table `career_messages`. PK `id`, `conversation_id` (FK `career_conversations.id` **ondelete=CASCADE**), `role` (`user|assistant`), `content`, `created_at`. Composite index + `CheckConstraint` on role.

### 4.2 Relationship map (Mermaid)

```mermaid
erDiagram
  users ||--o{ candidate_profiles : "1:1 (uselist=false)"
  users ||--o{ resumes : has
  users ||--o{ job_descriptions : has
  users ||--o{ interview_sessions : has
  users ||--o{ knowledge_documents : has
  users ||--o{ career_conversations : "1:N cascade delete-orphan"
  users ||--o{ resumes ||--o{ resume_facts : has
  users ||--o{ job_descriptions ||--o{ job_requirements : has
  interview_sessions ||--o{ session_questions : turns (ordered by sequence)
  session_questions ||--o{ candidate_answers : "1:1 (turn_id unique)"
  candidate_answers ||--o{ answer_evaluations : "1:1 (answer_id unique)"
  interview_sessions ||--o| job_descriptions : job_description_id (nullable)
  session_questions ||--o{ questions : "question_id (bank link, nullable)"
  career_conversations ||--o{ career_messages : messages
```

### 4.3 Data-flow principle

`User action → Flask route (blueprint) → Service module → SQLAlchemy model → MySQL` — with the AI service as an optional collaborator in interview/evaluate/chat flows. All queries are ownership-scoped (e.g., `filter_by(user_id=current_user.id)`).

---

## 5. Authentication Workflow

**Pages:** `/auth/login`, `/auth/register`, `/auth/logout` (blueprint `app/routes/auth.py`).

### Mermaid: Registration

```mermaid
flowchart LR
  U[Browser user] --> F[POST /auth/register]
  F --> V[Validate: email regex, password min 6, confirm match, dup check]
  F --> N[User(email) + set_password → User(password_hash)]
  F --> C[db.session.flush() → id]
  F --> P[Insert CandidateProfile(user_id)]
  F --> G[db.session.commit()]
  G --> L[login_user(user)]
  L --> R[POST /auth/register → redirect /profile/ + flash success]
```

### Mermaid: Login

```mermaid
flowchart LR
  U[Browser user] --> F[POST /auth/login]
  F --> Q[User.query.filter_by(email).first()]
  F --> V[check_password(password)]
  F --> A[activate? login_user(user); redirect next or /dashboard/]
```

**Key details:**
- Email regex: `^[^@\s]+@[^@\s]+\.[^@\s]+$` (`app/routes/auth.py:12`).
- Passwords: `werkzeug.security.generate_password_hash` / `check_password_hash`.
- Registration creates `User` + `CandidateProfile` (via `db.session.flush()` then add, single commit).
- Flask-Login: `login_manager.user_loader = load_user`; `login_manager.login_view = "auth.login"` (`app/extensions.py:12`).
- CSRF: every state-changing form includes `{{ csrf_token() }}`; Flask-WTF CSRFProtect + error handler for AJAX/JSON.
- Password toggle JS: `app/templates/auth/login.html:37-50` and `register.html:44-57`.

---

## 6. Dashboard Workflow

**Page:** `/dashboard/` → `dashboard.index` (`app/routes/dashboard.py:18-51`), `app/templates/dashboard/index.html`.

**Backend logic:**
- Queries: `InterviewSession.query.filter_by(user_id=current_user.id).order_by(id.desc())`, profile, latest Resume, `JobDescription.count()`, recent 5 sessions.
- Computes: `avg` of completed sessions' `overall_score`, `progress` (avg of resume_ready, profile_pct/100, jd_ready, interview_ready), `skill_bar`, activity counts.
- Renders `dashboard/index.html` with ~20 variables (stats, recent, cards).

**UI sections (from template):**
- Welcome card (name, active count, buttons: Start Mock Interview, View Interview History).
- Stats: Average Score, Completed Interviews, Profile Completion, Saved Job Descriptions.
- Recent Interviews list.
- "Your Preparation" card (progress ring, resume/profile/skills/interview/JD readiness bars).
- "Recommended Next Action" card (context-aware next step).
- Readiness Checklist card.
- Activity Overview (total/active/completed/cancelled).
- Quick Access links.

---

## 7. Resume Management Workflow

**Pages:** `/resume/`, `/resume/<id>/review`, `/resume/<id>/recommend`, `/resume/<id>/delete` (blueprint `app/routes/resume.py`).

### 7.1 Upload & extraction — `POST /resume/` (`resume.index`)
1. `_save_upload(file_storage)` (`app/routes/resume.py:16-41`): secure filename, ext must be in `ALLOWED_RESUME_EXTENSIONS` (pdf), size ≤ 5 MB, starts with `%PDF`. Saves to `UPLOAD_FOLDER/<uuid>.pdf`, creates `Resume` row (status `"uploaded"`, SHA-256 checksum).
2. Immediately parses (synchronous): `extract_text_from_pdf(path)` (pypdf) → `resume.raw_text` (max 20,000 chars), status `"parsed"` or `"failed"`.
3. `extract_basic_facts(text)` → dict of `name/email/phone/skills/education/experience` → inserts `ResumeFact` rows with `provenance=PROVENANCE_DOC`.
4. Redirects to `resume.review?resume_id=...`; GET renders `resume/review.html` with facts keyed by `field_key`.

### 7.2 Review & confirm — `/resume/<id>/review` (GET/POST)
- POST: updates each fact's `field_value` (marks `provenance=PROVENANCE_USER` when changed) and `confirmed` flag.
- GET: renders `resume/review.html` — editable textareas per field with provenance pills, plus a confirm checkbox and Delete form.

### 7.3 Delete — `POST /resume/<id>/delete`
- Removes the stored PDF file (best-effort `os.remove`), deletes the `Resume` row (ORM cascade deletes facts), flash + redirect to `resume.index`.

### 7.4 PDF extraction internals — `app/services/resume_service.py:28-38`
- `extract_text_from_pdf`: `PdfReader(path).pages` → `page.extract_text()` per page, joined with `\n`.
- `extract_basic_facts` (lines 41-69): EMAIL_RE, PHONE_RE; name = first non-empty line (≤80 chars, no `@`); skills = intersection of `COMMON_SKILLS` (40 vocab words) with lowered text, sorted; education = first line matching degree/school keywords (≤500); experience = first line matching "experience|worked|developer|engineer|analyst|intern|years" (≤500).

---

## 8. Job Description / Matching Workflow (rule-based)

**Pages:** `/jd/` (index), `/jd/<id>` (detail/edit), `/jd/<id>/match`, `/jd/<id>/index`, `/jd/index-all` (blueprint `app/routes/job_description.py`).

1. **Save** (`POST /jd/`): reads `title` + `raw_text` (min 50 chars); creates `JobDescription`; `extract_requirements(raw)` → `JobRequirement` rows; `_refresh_match(jd)` runs `compare_with_profile` → stores `match_status`/`evidence`; redirect to `jd.match`.
2. **Compare** (`/jd/<id>/match`): `compare_with_profile` (`app/services/jd_service.py:50-69`) — classifies each requirement as `evidenced` (exact skill in profile/resume skills), `partially_evidenced`, `not_evidenced`, or `unclear`; `match_percentage` computes 1.0/0.5/0 per status (`jd_service.py:72-80`).
3. **Index to RAG** (`/jd/<id>/index` + `/jd/index-all`): `index_job_description` (`app/rag/job_ingestion.py:81-111`) — see RAG §9.3.

---

## 9. RAG & Job-Matching Workflow (Phase 6 — resume → job recommendations)

> **Feature status:** Enabled in code; **disabled by default** (`RAG_ENABLED=0`). Requires `sentence-transformers/all-MiniLM-L6-v2` + Chroma. Controlled by `RAG_ENABLED`, `RAG_EMBEDDING_MODEL`, etc.

### 9.1 Resume → Job pipeline (`GET /resume/<id>/recommend` → `recommend_jobs`)

```mermaid
flowchart TD
  A[User clicks "Find jobs" on resume/index.html] --> B[GET /resume/<id>/recommend]
  B --> C[recommend_jobs() — app/rag/job_recommendation_service.py:92]
  C --> D[get_latest_resume(user_id, resume_id)]
  D --> E[build_resume_query(resume)]
  E --> F["Query string: Name/Skills/Education/Experience from extract_basic_facts(resume.raw_text)"]
  F --> G[retrieve_jobs_for_resume_query(query)]
  G --> H[job_store.as_retriever(k=RAG_TOP_K).invoke(query)]
  H --> I[dedupe_jobs_by_id]
  I --> J[format_docs(documents) — app/rag/job_recommendation_chain.py:29]
  J --> K[build_job_matching_chain(app) — app/rag/job_recommendation_chain.py:72]
  K --> L[LCEL: RunnablePassthrough.assign(context=retriever) | JOB_MATCHING_PROMPT | NvidiaLangChainAdapter | StrOutputParser]
  L --> M[extract_json(raw) — app/ai/client.py:90]
  M --> N[normalize_recommendations(payload)]
  N --> O[render resume/recommendations.html]
```

- If no resume/empty text: `{"ok": True, "no_matches": True, "reason": "no_resume_uploaded"}`.
- If no documents retrieved: `reason: "job_index_empty"`.
- LLM errors → `{"ok": False, "error": ...}` → rendered gracefully by `resume/recommendations.html:10-18`.

### 9.2 RAG foundations (LangChain)

- **Document loading** (`app/rag/document_loader.py`): `PyPDFLoader` (PDF), `TextLoader` (txt/md), `Docx2txtLoader` (docx); returns `list[langchain.schema.Document]` (page_content + metadata).
- **Splitting** (`app/rag/text_splitter.py`): `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)`; empty chunks filtered.
- **Embeddings** (`app/rag/embeddings.py`): `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")`, cached per name.
- **Vector store** (`app/rag/vector_store.py`): persistent `langchain_chroma.Chroma` at `instance/vector_store`; `where_and` helper for multi-conditions; cached per (path, collection).
- **Retriever** (`app/rag/retriever.py`): `retrieve(query, user_id, ...)` → `store.similarity_search_with_score` → dedupe by normalized text → `distance_to_similarity` → threshold filter (0.35) → `{"status", "query", "results", "count", ...}`.
- **Context builder** (`app/rag/context_builder.py`): formats chunks as `[Source N] docname (page) — section` blocks, capped at `RAG_MAX_CONTEXT_CHARS` (6000).

### 9.3 Job ingestion — `app/rag/job_ingestion.py`

- `index_job_description(job, app)` (lines 81-111):
  1. `load_documents_from_text(job.raw_text, source=f"job_description:{job.id}")` → `Document`.
  2. `build_splitter(...)` → chunks (metadata: `job_id`, `job_title`, `company`, `description_snippet` via `extract_job_metadata`).
  3. Per chunk: metadata += `{**meta, "document_id": job.id, "chunk_index": i, "collection": "jobs"}`.
  4. `store.delete(where={"job_id": job.id})` (idempotent), `store.add_documents(chunks, ids=[f"job_{job.id}_{i}"])`.
- `index_all_jobs(app)`: loops `JobDescription.query.all()`, indexes each, returns `{"indexed", "job_ids"}`.
- Routes: `POST /jd/<id>/index` and `POST /jd/index-all` (`app/routes/job_description.py:81-103`).

### 9.4 Job-matching chain — `app/rag/job_recommendation_chain.py`

- `get_job_store(app)` → Chroma on `job_descriptions` collection.
- `retrieve_jobs_for_resume_query(query, app, top_k)` — `store.as_retriever(search_kwargs={"k": top_k}).invoke(query)` → `dedupe_jobs_by_id`.
- `format_docs(documents)` — `[Job i] title — company (job_id: X)` + page_content blocks.
- `build_job_matching_chain(app, llm, top_k)` — LCEL pipe: `RunnablePassthrough.assign(context=RunnableLambda(_retrieve_context)) | JOB_MATCHING_PROMPT | llm | StrOutputParser()`.

### 9.5 Job-matching prompt — `app/rag/prompts.py`

`JOB_MATCHING_PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("user", _USER)])` — a "professional job-matching assistant" system persona (8 rules: only recommend retrieved jobs; explain matches; suggest learning topics; honest gaps) + JSON output contract with `candidate_summary`, `recommendations[]` (`job_title`, `company`, `match_explanation`, `matching_skills`, `missing_skills`, `experience_compatibility`, `suggested_preparation`, `job_id`), `suggested_learning_actions`, `retrieval_sources`, `no_suitable_jobs_found`.

### 9.6 LLM adapter — `app/rag/llm_adapter.py`

`NvidiaLangChainAdapter(BaseChatModel)` — the only NVIDIA client used by the RAG chain: `_generate()` calls `self.service.complete(user, system=system, **kwargs)` → `ChatGeneration(AIMessage(...))` → `ChatResult` with `llm_output={"model", "provider", "usage"}`. `get_llm_adapter(app)` builds from `get_ai_service`.

---

## 10. Mock Interview Workflow (question-bank + AI-powered)

**Blueprint:** `app/routes/interview.py` (prefix `/interview`). **Services:** `app/services/interview_service.py`, `app/services/evaluation_service.py`. **Models:** `InterviewSession`, `SessionQuestion`, `CandidateAnswer`, `AnswerEvaluation`.

### 10.1 Setup — `GET/POST /interview/setup` (`interview.setup`)
- **POST** validates: role ∈ `VALID_ROLES`, category ∈ `VALID_CATEGORIES + ["mixed"]`, difficulty ∈ `VALID_DIFFICULTY (+["adaptive"] if AI)`, question_source ∈ {bank, ai}, `job_description_id` ownership-checked (other users' JDs → `None`).
- **Bank path:** `prepare_initial_turns(session, ai_service)` → `pick_questions(role, category, difficulty, num_questions)` → `SessionQuestion` rows with `source="bank"`.
- **AI path:** `prepare_ai_first_question(session, ai_service)` → one AI question (raises `CandidateAIError` on failure → rollback + flash).
- Both paths insert `SessionQuestion` rows, commit, redirect to `interview.start`.

### 10.2 Session start — `POST /interview/<id>/start` (`interview.start`)
- Sets `status="active"`, `started_at`, commits, redirects to `interview.room`.

### 10.3 The interview room — `GET /interview/<id>` (`interview.room`)
- Fetches session (ownership-checked), redirects to `report` if completed/cancelled.
- Finds the next unanswered turn; for AI mode, may retry question generation on load (gap recovery).
- Computes progress (main_answered, follow_up_count) → renders `interview/room.html` with `turn`, transcript of past answers, and controls (Submit answer, Skip, Pause, End).
- LocalStorage saves/restores the answer textarea by `turn_id`.

### 10.4 Submitting an answer — `POST /interview/<id>/answer` (`interview.answer`)
1. Validation: paused → warn; not active → redirect to report; empty non-skipped answer → error.
2. Creates `CandidateAnswer(turn_id, answer_text, skipped, idempotency_key)`; if `turn.answer` exists → idempotent redirect.
3. Builds context via `build_candidate_context` (`resume_context`, `conversation_context` from recent answered turns).
4. Calls `evaluate_submission(text, keywords, question, category, role, difficulty, resume_context, conversation_context, ai_service)` (see §12).
5. Stores `AnswerEvaluation` row.
6. **Bank sessions:** `pick_adaptive_next` swaps the next unanswered turn's question if a better fit exists (`is_follow_up` set when `overall < 2.5`).
7. **AI sessions:** `advance_ai_interview` → agent decision (`safe_agent_decision`): if `FOLLOW_UP/CLARIFY` → `insert_follow_up` (new turn after current, sequences shifted); else `NEXT_QUESTION` → `_next_main_question` (NVIDIA) appended; `FINISH` → done.
8. Redirect to `interview.room` (or `finish` when all answered).

### 10.5 Skip — `POST /interview/<id>/skip` (`interview.skip`)
- Creates skipped `CandidateAnswer` + zero `AnswerEvaluation`; AI mode: `append_next_ai_question`.

### 10.6 Pause/Resume — `POST /interview/<id>/pause`, `POST /interview/<id>/resume`
- Toggle `status` between `active`/`paused`; flash messages.

### 10.7 End — `POST /interview/<id>/end` (`interview.end`)
- `status="cancelled"`, `completed_at`, `overall_score=compute_session_score(session)` → redirect to `interview.report`.

### 10.8 Finish — `GET /interview/<id>/finish` (`interview.finish`)
- `status="completed"`, `completed_at`, `overall_score=compute_session_score` → redirect to `interview.report`.

### 10.9 Report — `GET /interview/<id>/report` (`interview.report`)
- Aggregates: `avg` of per-answer evaluations, `weak` (<2.5), `strong` (≥4.0) lists → renders `interview/report.html` with per-question expandable breakdowns (scores, strengths, improvements, AI evidence/feedback, ML prediction block, RAG feedback block).

### 10.10 History — `GET /interview/history` (`interview.history`)
- Lists all user sessions ordered desc → `interview/history.html` table.

### Mermaid: Mock interview lifecycle

```mermaid
flowchart TD
  S[Setup: /interview/setup POST] -->|bank| Q1[pick_questions → SessionQuestion rows]
  S -->|ai| Q2[prepare_ai_first_question → 1 NVIDIA question]
  Q1 --> St[start: status=active]
  Q2 --> St
  St --> R[room: find next unanswered turn]
  R --> A[POST /answer → CandidateAnswer → evaluate_submission]
  A -->|bank| N1[pick_adaptive_next swap]
  A -->|ai| N2[safe_agent_decide → FOLLOW_UP/NEXT/FINISH]
  N1 --> R
  N2 --> R
  R -->|all answered| F[finish: status=completed, overall_score]
  F --> Rep[report]
  R -->|user clicks End| C[end: status=cancelled] --> Rep
  R -->|click Pause| P[pause]
```

---

## 11. Resume-Based Interview Workflow

> **Present in code:** Yes — as the `ai_interview_type = "resume"` mode of the AI mock interview (`InterviewSession.MODE_RESUME`).

- Selected at setup when "Resume-based interview" radio is chosen.
- Difference from general mode: the first question is generated via `interview.first.resume` prompt (grounded in `resume_summary`, `skills`, `jd_requirements`); next questions use `interview.next_question` with `mode=resume` hint ("draw the next question from resume evidence when possible").
- Reuses: `InterviewSession` (with `ai_interview_type="resume"`), `prepare_ai_first_question`, `advance_ai_interview`, `SessionQuestion` persistence, answer submission + evaluation, report, history.
- **No separate routes/service/model** — it is one of the two AI interview types on the existing interview workflow.

---

## 12. AI Answer Evaluation Workflow

**Blueprint:** covered by `app/routes/interview.py` (`interview.answer`) + `app/services/evaluation_service.py` + `app/ai/services/answer_eval.py`.

### 12.1 Flow
1. `POST /interview/<id>/answer` → `interview.answer` (§10.4).
2. `use_ai_eval = current_app.config.get("AI_ANSWER_EVALUATION", True)` → `ai_service` passed when enabled.
3. `evaluate_submission(answer_text, keywords, question=..., category=..., role=..., difficulty=..., resume_context=..., conversation_context=..., ai_service=...)`.
4. In `evaluate_submission` (`app/services/evaluation_service.py:185-241`):
   - If AI configured + non-empty answer → `evaluate_answer_ai` (NVIDIA, `app/ai/services/answer_eval.py:224-271`): `ai_service.complete(prompt_name="evaluation.answer_ai", json_mode=True)` → `validate_ai_evaluation` → weighted `overall` (backend computes).
   - Any provider/validation failure → log warning + fall back to `evaluate_answer` (deterministic `baseline_v1`).
   - `_attach_ml_prediction` — if `ML_ANSWER_EVALUATION_ENABLED` and artifact exists: `app.ml.predictor.predict_answer_quality` → `details["ml_evaluation"]` (never replaces primary).
   - `_attach_rag_feedback` — if RAG enabled + AI configured + user context: `app.rag.rag_service.rag_answer_feedback` → `details["rag_feedback"]`.
5. Result dict → `AnswerEvaluation` row created by the route.

### 12.2 Deterministic `baseline_v1` evaluator — `evaluate_answer` (`app/services/evaluation_service.py:26-85`)
- Tokenizes answer (`app.nlp.tokenize`).
- `keyword_coverage`: matched keywords/total × 5.
- `relevance`: coverage×4 + length factor.
- `completeness`: word-count bands (0/1/2/3/4/5).
- `overall` = mean of the three, 2-decimal.
- Strengths/improvements generated from thresholds.

### 12.3 AI `ai_v1` evaluator — `evaluate_answer_ai` + `validate_ai_evaluation`
- Dimensions: `correctness` (30%), `relevance` (20%), `completeness` (25%), `clarity` (15%), `practical_understanding` (10%); backend-computed `overall = sum(weight × score)`, clamped 0-5 (`app/ai/services/answer_eval.py:77-79`).
- Structured output: `overall_assessment`, `scores`, `strengths[]`, `improvements[]`, `missing_concepts[]`, `incorrect_statements[]`, `key_concepts_demonstrated[]`, `evidence[]` (with `_verify_quote` to only include quotes present in the answer), `improved_answer`, `weights`.
- `to_storage_fields` maps to `AnswerEvaluation` columns.

### 12.4 Report display — `app/templates/interview/report.html`
- `baseline_v1`: shows Relevance/Keyword coverage/Completeness/Overall score bars + strengths/improvements.
- `ai_v1`: shows 5 dimension score bars (correctness, relevance, completeness, clarity, practical_understanding) + overall; key concepts demonstrated, missing concepts, incorrect statements, evidence quotes, example of stronger answer, "Overall score is computed by the backend from rubric weights."
- ML prediction panel and RAG feedback panel rendered separately.

---

## 13. Knowledge Base Workflow (RAG documents)

**Blueprint:** `app/routes/knowledge.py` (prefix `/knowledge`); services `app/services/knowledge_service.py`; models `KnowledgeDocument`.

1. **Upload** — `POST /knowledge/upload` (`knowledge.upload`): `create_document(user_id, file, collection)` → `process_document(doc.id, user_id, app)` → redirect to `knowledge.detail`.
   - `create_document` validates (`validate_upload`: allowed types pdf/txt/md, size ≤ MAX_CONTENT_LENGTH, MIME sanity), saves to `RAG_UPLOAD_FOLDER` as `<uuid>_<name>`.
   - `process_document` (`app/services/knowledge_service.py:115-193`): status → PROCESSING; `load_documents` → `clean_text` → `build_splitter` → enrich metadata (user_id, document_id, document_name, collection, chunk_index) → `get_embeddings` → `get_store` → delete old vectors → `store.add_documents` → verify `store_count_documents > 0` → status COMPLETED (with total_pages/total_chunks/embedding_model) or FAILED + error message.
2. **Detail** — `GET /knowledge/<id>`: shows filename, type, collection, status, pages/chunks/embedding model, error message.
3. **Retry** — `POST /knowledge/<id>/retry`: re-runs `process_document`.
4. **Delete** — `POST /knowledge/<id>/delete`: removes vectors from the store + unlinks file + deletes row.
5. **Search** — `GET /knowledge/search` / `POST /knowledge/api/search` → `search_knowledge` → `retrieve`.
6. **Playground** — `GET /knowledge/playground` + `POST /knowledge/api/generate` → `grounded_answer` (needs RAG_ENABLED + configured AI).

---

## 14. Career Guidance Chatbot Workflow

**Blueprint:** `app/routes/career_guidance.py`; services `app/career_guidance/services/`; models `CareerConversation`, `CareerMessage`.

### 14.1 Frontend — `app/templates/career_guidance/chat.html` + `app/static/js/career_guidance.js`
- Vanilla JS (no framework). Chat bubble list, composer textarea (4000-char max, Enter to send), starter buttons, conversation sidebar with open/delete.
- Uses fetch with `X-CSRFToken` header; renders markdown (code, bold, links, lists, code blocks).
- Routes used: `POST /career-guidance/conversations` (new), `GET/DELETE /career-guidance/conversations/<id>`, `GET /career-guidance/conversations/<id>`, `POST /career-guidance/conversations/<id>/messages`, `GET /career-guidance/conversations`, `GET /career-guidance/`.

### 14.2 Backend flow
1. `POST /career-guidance/conversations/<id>/messages` → `post_user_message(user_id, conversation_id, content)` (`app/career_guidance/services/chat_service.py:142-211`).
2. `build_chat_context(user_id, recent_messages=previous)` — bounded (CONTEXT_BUDGET=6000 chars) candidate context (profile fields, skills, resume facts, JD).
3. `detect_intent(text)` — keyword patterns → one of `career_paths`, `skill_gap`, `roadmap`, `projects`, `interview_prep`, `resume_guidance`, `general`.
4. `build_system_prompt(context, intent)` — mentor persona + integrity rules + "CANDIDATE PROFILE (untrusted data)".
5. `build_user_prompt(text, previous)` — recent conversation + current message.
6. `ai_service.complete(user_prompt, system=system_prompt, temperature=0.6, max_tokens=800, use_fallback=False)`.
7. Persist `CareerMessage(role="user")` + `CareerMessage(role="assistant", content=reply)`; return `{conversation, user_message, assistant_message, intent}`.

### Mermaid: Chatbot flow

```mermaid
flowchart TD
  U[User: send message] --> JS[career_guidance.js: sendMessage]
  JS --> F[POST /career-guidance/conversations/<id>/messages {content}]
  F --> R[chat_service.post_user_message]
  R --> V[_validate_content: non-empty, ≤4000]
  R --> C[ensure_owned conversation]
  R --> A[CareerMessage(user, content)]
  A --> B[build_chat_context — profile/resume/JD, ≤6000 chars]
  B --> I[detect_intent — keyword patterns]
  I --> S[build_system_prompt — mentor persona + integrity rules]
  S --> P[build_user_prompt — history + message]
  P --> LL[AIService.complete → NvidiaProvider.chat (NVIDIA NIM)]
  LL --> M[CareerMessage(assistant, reply)]
  M --> Z[return {conversation, user_message, assistant_message, intent}]
  Z --> JS2[renderMessages via DOM API]
```

---

## 15. AI Architecture and NVIDIA Integration

### 15.1 Layered architecture

```mermaid
flowchart TD
  subgraph LLM Layer
    AIS[AIService — app/ai/client.py]
  end
  subgraph Provider
    NP[NvidiaProvider — app/ai/providers/nvidia.py]
    API[NVIDIA NIM: POST {base_url}/chat/completions]
  end
  subgraph Prompts
    PR[PromptTemplate registry — app/ai/prompts/registry.py]
  end
  subgraph AI Services
    QG[question_gen — dynamic questions]
    AG[agent — FOLLOW_UP/CLARIFY/NEXT_QUESTION/FINISH]
    AE[answer_eval — ai_v1 rubric evaluation]
  end
  subgraph Consumers
    IS[interview_service — prepare_ai_first_question, advance_ai_interview]
    CS[career_guidance services — chat_service]
    RS[rag_service — grounded answers]
  end
  IS --> AIS
  CS --> AIS
  RS --> AIS
  AIS --> PR
  PR --> NP
  NP --> API
  QG --> AIS
  AG --> AIS
  AE --> AIS
```

### 15.2 `AIService.complete()` — the shared entry point (`app/ai/client.py:168-252`)
1. If `prompt_name` given: `build_prompt(name, **context)` → `(system, user)` messages (via registry).
2. Build `ChatMessage(system)`, `ChatMessage(user)` lists.
3. If not configured → deterministic fallback (or raise `AIConfigurationError`).
4. `provider.chat(messages, temperature, max_tokens, json_mode)` — NVIDIA call.
5. If `json_mode`: `extract_json(result.content)` + `validate_structured(parsed, schema)`; on parse/validation failure → fallback or raise `AIValidationError`.
6. Returns `ChatResult` (content, model, provider, usage, raw).

### 15.3 `NvidiaProvider.chat()` — HTTP layer (`app/ai/providers/nvidia.py:125-230`)
- `require_configured()` (api_key + model).
- POST `{base_url}/chat/completions` with `{"model", "messages", "temperature", optional "max_tokens", "response_format": {"type": "json_object"}}`.
- Retry loop (`max_retries`, default 2) with `_sleep` backoff (`retry_backoff × attempt`; min 2s for rate-limit errors).
- Error normalization: `_status_to_error` maps 401/403 → `AIAuthenticationError`, 429 → `AIRateLimitError`, 408/504 → `AITimeoutError`, 400 → `AIInvalidResponseError`, retryable codes {408,429,500,502,503,504}.
- Strict response parsing (`_parse_response`): JSON object → `choices[0].message.content`.

### 15.4 Prompt registry highlights (`app/ai/prompts/registry.py`)
- `PROMPTS` dict keyed by name; `build_prompt(name, **ctx)` returns `(system, user)`.
- All structured prompts demand strict JSON (`_STRICT_JSON`) and wrap candidate data in `<<<UNTRUSTED_DATA>>>` (prompt-injection guard).
- Key templates: `interview.first.resume`, `interview.first.general`, `interview.next_question`, `interview.follow_up_generation`, `interview.clarify_generation`, `interview.adaptive_difficulty`, `interview.question_generation`, `interview.agent.technical|behavioral|hr` (+ `interview.agent_action` fallback), `evaluation.answer_ai`, and RAG prompts (`rag.answer_generation`, `rag.interview_question_generation`, `rag.answer_feedback`, `rag.explanation`).

### 15.5 ML evaluator (Phase 4) — separate, disabled
- Uses `TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=2, max_df=0.9, sublinear_tf=True)` + `LinearSVC(class_weight="balanced", random_state=42, max_iter=10000, dual="auto")`.
- Labels: Poor/Below Average/Average/Good/Excellent (from `score_avg` 0-5).
- Runtime: `app/ml/predictor.predict` → `pipeline.predict([text])`. LinearSVC has no calibrated probabilities; `confidence` is None with an explanation.
- **Never integrated by default** — `ML_ANSWER_EVALUATION_ENABLED=0`; attaches only to `details["ml_evaluation"]`.

---

## 16. Frontend-to-Backend Communication

**Styles:** HTML forms (GET/POST), Jinja2 templates rendering with server-side data, vanilla/AJAX fetch (career_guidance.js, knowledge/search.html playground).

### 16.1 Forms (server-side)
- Example trace — **Login**: `auth/login.html` → POST `/auth/login` (form: email/password + CSRF) → `app/routes/auth.py:44-61` → `login_user` → redirect.
- Example trace — **Upload resume**: `resume/index.html` → `enctype=multipart/form-data` → `app/routes/resume.py:44-76` → `_save_upload` + extraction → redirect to `resume.review`.

### 16.2 AJAX (fetch)
- `app/static/js/career_guidance.js:38-59` — `api(path, options)` helper: adds `X-CSRFToken`, JSON content-type, `credentials: 'same-origin'`; throws typed errors from `data.error`.
- Playground in `app/templates/knowledge/search.html:54-80` — `fetch(url_for('knowledge.api_generate'))` POST JSON → renders `#ragGenerateOutput`.

### 16.3 API endpoints summary
- `GET /career-guidance/` — chat page.
- `GET/POST/DELETE /career-guidance/conversations[/<id>]` — conversation management.
- `POST /career-guidance/conversations/<id>/messages` — send message.
- `GET/POST /knowledge/api/search`, `GET /knowledge/playground`, `POST /knowledge/api/generate` — RAG endpoints.

### 16.4 Template rendering + flash messages
- All pages use `{% extends "base.html" %}`; toasts from `get_flashed_messages(with_categories=true)` (`base.html:77-81`).
- `components/macros.html` provides `score_bar`, `empty_state`, `status_pill`.

---

## 17. Complete Application Architecture

```mermaid
flowchart TD
  subgraph Browser[User / Browser]
  end
  subgraph Flask[Flask App — app/__init__.py: create_app()]
    subgraph Blueprints[Blueprints — app/routes/*]
      AUTH[auth], PROF[profile], RES[resume], JD[jd], QB[questions], INT[interview], DG[dashboard], KNOW[knowledge], CG[career_guidance]
    end
    subgraph Services[Services — app/services/*]
      I_S[interview_service], E_S[evaluation_service], R_S[resume_service], J_S[jd_service], K_S[knowledge_service], C_C[candidate_context]
    end
    subgraph AI[AI — app/ai/*]
      AIS[AIService], NP[NvidiaProvider], PG[prompts/registry], QG[question_gen], AG[agent], AE[answer_eval]
    end
    subgraph RAG[RAG — app/rag/*]
      LANG[document_loader / text_splitter / embeddings]
      CHROM[vector_store — langchain_chroma.Chroma]
      RET[retriever], J_I[job_ingestion], J_R[job_recommendation_*]
    end
    subgraph CG2[Career Guidance — app/career_guidance/*]
      CS[chat_service], CT[context_service], PS[prompt_service]
    end
    subgraph M[Models — app/models/*]
      USER[User], PROF2[CandidateProfile], RES2[Resume/ResumeFact], JD2[JobDescription/JobRequirement],
      Q[Question], I2[InterviewSession/SessionQuestion/CandidateAnswer], E2[AnswerEvaluation], K2[KnowledgeDocument], CG3[CareerConversation/CareerMessage]
    end
  end
  subgraph Mysql[MySQL — via SQLAlchemy]
  end
  subgraph Nvidia[NVIDIA NIM — via AIService → NvidiaProvider (urllib)]
  end
  subgraph Chroma[ChromaDB — instance/vector_store (persistent)]
  end
  Browser --> Flask
  Blueprints --> Services --> Models --> Mysql
  Blueprints --> AI --> Nvidia
  Blueprints --> RAG --> Chroma
  Blueprints --> CG2
```

---

## 18. File Dependency Map

### 18.1 Key dependency table

| Module | Imports/uses | Used by | Notes |
|---|---|---|---|
| `app/config.py` | `os`, `dotenv` | `app/__init__.py`, `app/ai/client.py`, `app/rag/*`, tests | Loaded via `load_dotenv` in both `app/__init__.py:12` and `app/config.py:18`. |
| `app/extensions.py` | Flask-SQLAlchemy, Flask-Migrate, Flask-Login, Flask-WTF | `app/*` (models, routes, services) | Shared singletons. |
| `app/models/*` | `app.extensions.db`, `app.extensions.login_manager`, `datetime` | Everything | Imported via `app/models/__init__.py` by factory. |
| `app/ai/client.py` | `app/ai/exceptions`, `app/ai/prompts`, `app/ai/providers/*`, `os` | routes, services | App-bound via `register_ai_service`. |
| `app/ai/providers/nvidia.py` | `app/ai/exceptions`, `app/ai/providers/base`, `urllib`, `json` | `app/ai/client.py` | Live HTTP. |
| `app/ai/prompts/registry.py` | dataclasses | `app/ai/client.py` | Versioned templates. |
| `app/ai/services/question_gen.py` | `app/ai/exceptions`, `app/nlp/preprocessing` | `app/services/interview_service.py` | Structured single/batch question generation. |
| `app/ai/services/agent.py` | `app/ai/exceptions`, `app/nlp/preprocessing` | `app/services/interview_service.py` | Agent decisions. |
| `app/ai/services/answer_eval.py` | `app/ai/client`, `app/ai/exceptions` | `app/services/evaluation_service.py` | AI rubric evaluation. |
| `app/rag/*` | `langchain*`, `app/ai/client`, `app/models/job_description`, `app/services/resume_service`, `app/models/knowledge` | `app/routes/knowledge.py`, `app/routes/job_description.py`, `app/routes/resume.py`, `app/routes/interview.py` | LangChain/Chroma foundation. |
| `app/services/interview_service.py` | `app/ai/*`, `app/models/*`, `app/services/candidate_context` | `app/routes/interview.py` | Orchestration + bank. |
| `app/services/evaluation_service.py` | `app/nlp/preprocessing`, `app/ai/services/answer_eval`, `app/ml/predictor`, `app/rag/rag_service` (lazy) | `app/routes/interview.py` | Primary evaluator + fallbacks. |
| `app/services/resume_service.py` | `hashlib`, `re`, `pypdf` (lazy) | `app/routes/resume.py`, `app/rag/job_recommendation_service.py` | Heuristics. |
| `app/services/jd_service.py` | `app/models/job_description` | `app/routes/job_description.py` | Lexical matching. |
| `app/services/knowledge_service.py` | `app/rag/*`, `app/models/knowledge` | `app/routes/knowledge.py` | Ingest/search. |
| `app/career_guidance/services/*` | `app/ai/client`, `app/models/*`, `app/services/candidate_context` | `app/routes/career_guidance.py` | Chat flow. |
| `app/routes/*` | `app/models/*`, `app/services/*`, `app/extensions`, flask/flask_login, templates | `app/__init__.py` | Blueprints registered there. |
| `tests/*` | `app/*`, `conftest` | pytest | Isolated fixture (SQLite in-memory by default). |

### 18.2 Core/shared files
- `app/config.py` — configuration (shared by all).
- `app/extensions.py` — shared DB/auth/CSRF extensions (used everywhere).
- `app/models/user.py` — `User` (parent of profiles/resumes/JDs/sessions/conversations).
- `app/ai/client.py` — central AI entry (used by interview, evaluation, knowledge/generate, career guidance).
- `app/services/candidate_context.py` — shared context builder (used by interview + career guidance).
- `app/rag/rag_service.py` — RAG entry (used by knowledge routes).
- `app/templates/base.html` — shared layout.

---

## 19. Important Functions and Classes

### Key classes
| Class | File | Purpose |
|---|---|---|
| `AIService` | `app/ai/client.py` | App-facing LLM facade (NVIDIA-backed). |
| `NvidiaProvider` | `app/ai/providers/nvidia.py` | Live NVIDIA NIM client. |
| `PromptTemplate` | `app/ai/prompts/registry.py` | Versioned prompt templates. |
| `Modes/Sessions` | `app/models/interview.py` | `InterviewSession`, `SessionQuestion`, `CandidateAnswer`. |
| `RagService` functions | `app/rag/rag_service.py` | `grounded_answer`, `retrieve_context`. |
| `NvidiaLangChainAdapter` | `app/rag/llm_adapter.py` | LangChain chat model wrapping `AIService`. |
| `User`, `CandidateProfile`, `Resume`, `ResumeFact`, `JobDescription`, `JobRequirement`, `Question`, `AnswerEvaluation`, `KnowerBase`... | `app/models/*` | All ORM models. |

### Key functions
| Function | File | What it does |
|---|---|---|
| `create_app()` | `app/__init__.py` | Factory: creates Flask app, registers blueprints/routes. |
| `register_ai_service(app)` | `app/ai/client.py` | Binds `AIService` to `app.extensions`. |
| `run.py: app.run` | `run.py` | Server entry. |
| `seed_questions()` | `app/seed.py` | Seeds 25 bank questions (idempotent). |
| `pick_questions()` | `app/services/interview_service.py` | Bank question selection for sessions. |
| `prepare_initial_turns()` | `app/services/interview_service.py` | Preloads bank session turns. |
| `prepare_ai_first_question()` | `app/services/interview_service.py` | NVIDIA-generated first question (AI mode). |
| `advance_ai_interview()` | `app/services/interview_service.py` | AI follow-up/next question advancement. |
| `safe_agent_decision()` | `app/services/interview_service.py` | Validated agent decision with safe defaults. |
| `compute_session_score()` | `app/services/interview_service.py` | Average of per-answer `overall`s. |
| `evaluate_submission()` | `app/services/evaluation_service.py` | AI-or-baseline evaluation orchestration. |
| `evaluate_answer()` | `app/services/evaluation_service.py` | Deterministic `baseline_v1` scoring. |
| `evaluate_answer_ai()` | `app/ai/services/answer_eval.py` | NVIDIA `ai_v1` evaluation. |
| `extract_text_from_pdf()` | `app/services/resume_service.py` | pypdf extraction. |
| `extract_basic_facts()` | `app/services/resume_service.py` | Heuristic fact extraction. |
| `extract_requirements()` | `app/services/jd_service.py` | Rule-based JD requirements. |
| `compare_with_profile()` | `app/services/jd_service.py` | Lexical match classification. |
| `build_candidate_context()` | `app/services/candidate_context.py` | Bounded AI context builder. |
| `recommend_jobs()` | `app/rag/job_recommendation_service.py` | Resume→job RAG orchestration. |
| `index_job_description()` | `app/rag/job_ingestion.py` | Jobs → Chroma indexing. |
| `retrieve()` | `app/rag/retriever.py` | Vector search + threshold + user isolation. |
| `build_job_matching_chain()` | `app/rag/job_recommendation_chain.py` | LCEL chain assembly. |
| `post_user_message()` | `app/career_guidance/services/chat_service.py` | Chat message flow. |
| `build_chat_context()` | `app/career_guidance/services/context_service.py` | Bounded career-guidance context. |
| `generate_single_question()` | `app/ai/services/question_gen.py` | NVIDIA single-question generation. |
| `decide()` | `app/ai/services/agent.py` | AI agent decision. |
| `process_document()` | `app/services/knowledge_service.py` | Knowledge doc processing pipeline. |

---

## 20. Project Limitations and Disabled Features

### Confirmed (in code, read-only)
1. **RAG disabled by default** — `RAG_ENABLED=0` (`app/config.py:119`). RAG endpoints return `{"error": {"code": "disabled"}}` unless enabled (`app/routes/knowledge.py:118-120`).
2. **NVIDIA AI disabled by default** — empty `NVIDIA_API_KEY`/`NVIDIA_CHAT_MODEL` → `AIService` returns deterministic fallback; `NvidiaProvider.configured` is False; AI modes flash "AI-powered interviews are not configured right now" (`app/routes/interview.py:126-130`); `candidate_context` checks are wrapped in try/except.
3. **ML answer evaluation disabled** — `ML_ANSWER_EVALUATION_ENABLED=0` (`app/config.py:108`); attaches to `details["ml_evaluation"]` only.
4. **AI answer evaluation enabled but optional** — `AI_ANSWER_EVALUATION=1` default; falls back to `baseline_v1` on failure.
5. **AI interviews are strictly one-at-a-time, no bank fallback** — `CandidateAIError` raised on failure; `generate_single_question` uses `use_fallback=False` (`app/ai/services/question_gen.py:132`).
6. **Batch question generation (`generate_questions`) exists but is unused** by routes (one-at-a-time `generate_single_question` is the live path).
7. **Legacy SQLite files** — `interview.db` at root + `instance/interview.db` preserved backups; not read by the app (`app/config.py:5-7`).
8. **`PROJECT_DESCRIPTION.md` mentions an `/ai/playground` route + `app/routes/ai.py` + `app/templates/ai/playground.html`** — these do **not** exist in the current tree (routes list confirmed). The AIService/provider layer is the current Phase 1 architecture; the older playground UI was refactored out.
9. **`app/ai/services/adaptive.py`** — a docstring says "Historically a FUTURE_SCOPE placeholder... The live implementation now lives in app/ai/services/agent.py" (`app/ai/services/adaptive.py:1-7`).
10. **Archived evaluators** — `archive/previous_evaluators/` (old ANN, SBERT models, training scripts) never imported; `pytest.ini` excludes `archive/`.
11. **`intervia-dashboard.html/.png`** at root — standalone design artifacts (not served by the app).
12. **No separate "repositories/" or "schemas/" layer** — blueprints call services directly (per `PROJECT_DESCRIPTION.md:67`).
13. **Migration chain length 5** — `7d81445e96fa` → `b8c2e1a4f3d5` → `d91a3c7e2f04` → `e4a1b2c3d5f6` → `f1a2b3c4d5e6` → `a1b2c3d4e5f6`.
14. **MySQL-only** — no automatic fallback (`app/config.py:1-7,35-40`).
15. **`instance/` + `uploads/` are gitignored** — runtime data.
16. **Dev server** — `run.py` uses Flask's dev server; debug off by default.
17. **Current date note** — today's environment date is Nov 25 2026; migration dates in files are 2026.

### Possible observations requiring verification (not asserted)
- `CandidateProfile.completion_percent` uses `self.skills` — fine.
- Some routes use `db.session.flush()` + `add` + single `commit()` for parent+child inserts (e.g., `auth.register`, `resume.index`).
- In `interview.room`, `turn = next((t for t in session.turns if t.answer is None), None)` — relies on `turns` ordering by `sequence`.
- `CandidateAnswer.turn_id` unique + `AnswerEvaluation.answer_id` unique — retry-safe by design.
- `Retry-safe AI behavior`: `follow_ups_used_on()` expires answers to see fresh DB state (`app/services/interview_service.py:389-394`).

---

## 21. Technical Interview and Viva Preparation

Key concepts and questions this codebase covers, in presentation order:

### Architecture fundamentals
1. **Layered structure of the app**: entry point (`run.py`) → application factory (`app/__init__.py:create_app`) → extensions (`app/extensions.py`) → models (`app/models/*`) → blueprints/routes (`app/routes/*`) → services (`app/services/*`) → AI (`app/ai/*`) → RAG (`app/rag/*`) → ML (`app/ml/*`).
2. **Flask application factory vs. single-module app**: This uses an app factory with config classes (`app/config.py:Config`), blueprints (10 registered), extensions initialized in the factory.
3. **Database**: MySQL via SQLAlchemy + Alembic migrations (5 revisions). Explain the migration chain (`7d81445e96fa` initial schema → Phase 2/3/6/7 additions).
4. **Why MySQL and not SQLite?** — `app/config.py:1-7` explains: SQLite is preserved only as backup + test fixture; no fallback in production.

### AI integration deep dive
5. **NVIDIA NIM integration**: `app/ai/providers/nvidia.py` uses `urllib` (stdlib), not an SDK. Explain `DEFAULT_BASE_URL`, `chat()`, retries, error normalization.
6. **AIService facade**: why it exists (central entry point; fallback safety; validation of structured JSON; typed errors).
7. **Prompt registry**: versioned, strict-JSON, `<<<UNTRUSTED_DATA>>>` guard — explain the injection-protection convention.
8. **Structured output handling**: `extract_json` + `validate_structured` + tolerance for formatting.
9. **Where the AI is actually used**: dynamic question generation (`question_gen`), agent decisions (`agent`), answer evaluation (`answer_eval`), RAG generation, career guidance. **Where it is NOT used**: deterministic `baseline_v1` scoring; bank sessions (except follow-up swaps).

### RAG deep dive
10. **Why RAG is disabled by default** and how to enable (`RAG_ENABLED=1`, artifact availability).
11. **Pipeline stages**: `document_loader` → `text_splitter` → `embeddings` (sentence-transformers) → `vector_store` (Chroma persistent) → `retriever` (user-isolated, threshold) → `context_builder` → NVIDIA LLM.
12. **Resume→job chain**: `job_ingestion` (indexing), `job_recommendation_chain` (LCEL), `job_recommendation_service` (orchestration), `normalize_recommendations`.
13. **Chroma user isolation** — the `user_id` where-filter; difference from knowledge base (which is user-isolated too via `build_where_filter`).

### Interview deep dive
14. **Two modes**: bank (legacy, `ai_mode=False`) vs AI (`ai_mode=True`) — the `source` field on `SessionQuestion`.
15. **Adaptive behavior**: bank = rule-based swap (`pick_adaptive_next`); AI = agent decisions (`FOLLOW_UP/CLARIFY/NEXT_QUESTION/FINISH`).
16. **Follow-up limits**: `AI_MAX_FOLLOW_UPS=2`, per-main-question enforcement (`follow_ups_used_on`).
17. **Answer scoring rubric**: baseline (keyword coverage, relevance, completeness) + AI (5 dimensions with weights 0.30/0.20/0.25/0.15/0.10).

### Migration/testing story
18. **Alembic**: `migrations/env.py` uses Flask-Migrate; how to run `flask db upgrade`.
19. **Tests**: `tests/conftest.py` fixture — isolated in-memory SQLite by default, MySQL optional via `TEST_DATABASE_URL`.
20. **Scripts**: `copy_sqlite_to_mysql.py` data migration; ML experiment runners.

---

## 22. Final End-to-End Project Summary

**High-level architecture diagram (Mermaid):**

```mermaid
flowchart TD
  subgraph Users[User Actions]
    A[Register/Login] --> B[Dashboard]
    B --> C[Profile]
    B --> D[Resume Upload]
    B --> E[JD + Match]
    B --> F[Practice Interview]
    B --> G[Knowledge Base]
    B --> H[Career Guidance Chat]
  end
  subgraph Flask[Flask App — create_app()]
    BL[Blueprints]
    SV[Services]
    MD[Models — MySQL]
  end
  subgraph AI[AI — NVIDIA NIM via AIService]
    QG[Dynamic questions]
    AG[Agent follow-ups]
    AE[AI answer eval]
    CG[Career chat replies]
    RS[RAG grounded generation]
  end
  subgraph RAG2[RAG — Chroma]
    LOAD[Load/Split/Embed]
    STORE[Chroma store]
  end
  Users --> Flask --> MD
  Flask --> AI
  Flask --> RAG2
```

**One-paragraph summary:** Intervia is a Flask application factory app with 10 blueprints and 9 SQLAlchemy models (MySQL), providing: registration/login (Flask-Login + Werkzeug), a profile editor, PDF resume upload (pypdf + heuristic facts), job descriptions with lexical matching, a seeded question bank, mock interviews (bank + NVIDIA AI-generated), answer evaluation (`baseline_v1` deterministic + optional `ai_v1` NVIDIA), reports/history, dashboard, a knowledge-base RAG subsystem (LangChain + Chroma + sentence-transformers + NVIDIA), and a career-guidance chatbot (NVIDIA + persisted conversations). NVIDIA integration is live via `NvidiaProvider` (stdlib urllib) behind `AIService`; RAG is disabled by default; the ML evaluator (Phase 4) is disabled by default. All AI calls are fail-safe (fallbacks or typed errors); no second AI provider is created anywhere.

**Verification notes for the user:**
- Everything above was derived from reading the actual repository (paths + function names verified).
- No project files were modified; no migrations run; no AI calls made; no secrets read or printed.
- This walkthrough saved as `docs/COMPLETE_PROJECT_WALKTHROUGH.md`.
