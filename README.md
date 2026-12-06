# Intervia — AI Mock Interviewer (Flask)

## Architecture
- **Stack:** Flask, Jinja2, SQLAlchemy, Flask-Migrate/Alembic, Flask-Login, Flask-WTF (CSRF), Bootstrap 5, pypdf, pytest.
- **AI provider:** NVIDIA NIM via OpenAI-compatible HTTP API (`/v1/chat/completions`) using the Python standard library (no NVIDIA/OpenAI SDK). Backend integration remains NVIDIA-based; user-facing UI is branded as Intervia / AI Interviewer.
- **Database:** **MySQL is the primary and default database** for the application. SQLAlchemy connects through PyMySQL; Flask-Migrate/Alembic runs against the same MySQL database. The old SQLite file is preserved only as a backup and as an isolated in-memory test fixture — it is never used by the running application and there is no automatic fallback to it.

## Implemented features (current codebase)
- **Auth & security:** registration/login/logout, hashed passwords, login-protected routes, CSRF protection (Flask-WTF), ownership-scoped queries for user data.
- **Profile & resume:** profile management, PDF resume upload (size/type checks, secure filename), pypdf text extraction, heuristic fact extraction with provenance, review/edit/confirm/delete.
- **Job descriptions:** save/edit JD, rule-based requirement extraction, lexical profile/resume comparison and match summary.
- **Question bank:** seeded DB-backed questions and legacy bank interview flow.
- **Interview sessions:** setup, state machine (created/active/paused/completed/cancelled), answer/skip/pause/resume/end, history and report.
- **Phase 1 (AI integration):** NVIDIA-backed `AIService`/provider, prompt registry with safe error handling.
- **Phase 2 (dynamic AI interviews):** resume-based and general AI interview modes, one-question-at-a-time dynamic generation, validated agent decisions (FOLLOW_UP/CLARIFY/NEXT_QUESTION/FINISH), session persistence, retry-safe behavior, no silent fallback to seeded questions in AI mode; legacy bank interviews remain independent.
- **Phase 3 (AI answer evaluation):** structured evidence-based `ai_v1` evaluation when configured/enabled (backend-weighted rubric: correctness 30%, relevance 20%, completeness 25%, clarity 15%, practical understanding 10%), validation/grounding checks, and safe fallback to deterministic `baseline_v1`. Historical records remain readable.
- **Interview Knowledge Gap Detector:** RAG-powered resume-vs-job-description analysis. PDF/DOCX resume + pasted JD (+ optional supporting documents) → page/section extraction → NLP preprocessing → section-aware chunking → embeddings in Chroma (per-user, per-analysis metadata isolation) → dynamic requirement extraction → hybrid evidence retrieval → evidence-based skill classification → readiness estimate → personalised learning roadmap and targeted interview questions. Reports are persisted, can be re-run and reopened, and weak areas can start an AI practice interview through the existing interview engine.
- **Not implemented:** Phase 4 ML-based answer evaluation (TF-IDF/classifiers, training/evaluation pipeline, model persistence/integration) — `app/ml/` and `app/nlp/` are placeholders.

## Project structure (key paths)
```
app/
  __init__.py, config.py, extensions.py, seed.py
  models/        # User, CandidateProfile, Resume/ResumeFact, JobDescription/JobRequirement,
                 # Question, InterviewSession/SessionQuestion/CandidateAnswer, AnswerEvaluation,
                 # GapAnalysis/GapDocument/GapPage/GapSkill/GapEvidence/GapLearningTopic/GapQuestion
  routes/        # auth, profile, resume, job_description, questions, interview, dashboard, knowledge_gap, errors
  services/      # interview_service, evaluation_service, resume_service, jd_service, candidate_context, skill_extraction
  knowledge_gap/ # extraction, preprocessing, chunking, ingestion, requirement_analyzer,
                 # evidence_retriever, gap_analyzer, roadmap_generator, report_service
  rag/           # LangChain loaders/splitters, embeddings, Chroma store, retriever, job recommendation
  ai/            # client, exceptions, providers/nvidia, prompts/registry, services/question_gen|agent|answer_eval
  templates/, static/
migrations/      # Alembic/Flask-Migrate
tests/           # pytest suite (mocked AI + optional live tests)
run.py, requirements.txt, .env.example
```

## Environment setup

### 1. Create and activate a virtual environment
```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
```bash
# macOS/Linux
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment (`.env`)
```powershell
# Windows
Copy-Item .env.example .env
```
```bash
# macOS/Linux
cp .env.example .env
```
Edit `.env`:
- Set `SECRET_KEY` to a strong random value.
- **Database (required):** MySQL 5.7+/8.0 is the application database. Create the database/user and set `DATABASE_URL` in `.env`:
  ```sql
  CREATE DATABASE intervia CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
  CREATE USER 'intervia'@'localhost' IDENTIFIED BY '<password>';
  GRANT ALL PRIVILEGES ON intervia.* TO 'intervia'@'localhost';
  ```
  `DATABASE_URL=mysql+pymysql://intervia:<password>@localhost:3306/intervia?charset=utf8mb4` (URL-encode special password characters). If the connection fails, the app stops with a clear database error — it does **not** fall back to SQLite.
- **NVIDIA AI (optional but required for live AI features):** set `NVIDIA_API_KEY`, keep `NVIDIA_API_BASE_URL=https://integrate.api.nvidia.com/v1`, and set `NVIDIA_CHAT_MODEL` to a model available to your key (default example: `nvidia/nemotron-3.5-bolt-e4b`). Never commit `.env` or real keys.

### MySQL setup (primary and default database)

MySQL is the database the running application uses: Flask, SQLAlchemy, all
routes/services/models and Flask-Migrate operate against it. The previous
SQLite file is preserved untouched as a backup and as the source for the one-
time data copy.

**Verified on the live MySQL 8.0 server:** all 5 migrations applied; 12 tables
with matching columns, primary keys, foreign keys, indexes and native JSON
types; all 84 rows copied with matching values and zero orphaned foreign keys;
resume files still reachable; ORM reads (including JSON deserialisation) and
HTTP pages work. The full offline test suite (102 tests) also passes against a
separate MySQL test database. See the Testing section.

1. **Requirements:** MySQL 5.7 or 8.0 (needed for the `JSON` columns), and the
   `PyMySQL` driver from `requirements.txt` (already installed here and
   checked for Python 3.13 compatibility).
2. **Create a database and user in MySQL:**
   ```sql
   CREATE DATABASE intervia CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
   CREATE USER 'intervia'@'localhost' IDENTIFIED BY '<password>';
   GRANT ALL PRIVILEGES ON intervia.* TO 'intervia'@'localhost';
   FLUSH PRIVILEGES;
   ```
3. **Set `DATABASE_URL` in `.env`** (URL-encode special password characters):
   ```
   DATABASE_URL=mysql+pymysql://intervia:<password>@localhost:3306/intervia?charset=utf8mb4
   ```
4. **Create the schema** by running the existing migrations unchanged. They
   are additive and work on MySQL:
   ```powershell
   .\.venv\Scripts\python.exe -m flask --app run db upgrade
   ```
5. **Copy the preserved SQLite data.** This was executed and verified against
   the live MySQL database: the script reads SQLite read-only, copies rows in
   foreign-key-safe order, checks row counts, and never drops or deletes
   anything. It is a **dry run by default**; `--apply` is required to write:
   ```powershell
   .\.venv\Scripts\python.exe scripts/copy_sqlite_to_mysql.py --mysql-url "mysql+pymysql://..." --dry-run
   # only after approval:
   .\.venv\Scripts\python.exe scripts/copy_sqlite_to_mysql.py --mysql-url "mysql+pymysql://..." --apply
   ```
6. **The SQLite file is never modified or deleted.** It remains on disk as a
   backup only; the application does not read from it at runtime.

The schema is built from additive migrations. Each table has an integer primary
key named `id`. `users` is the parent table; profiles, resumes, job
descriptions, interview sessions and gap analyses point to a user with a
foreign key. Interviews contain question turns, each turn has one answer, and
each answer has one evaluation. A gap analysis owns its documents, pages,
skills, evidence, learning topics and questions. Foreign keys enforce that a
child row always refers to an existing parent row.

The legacy `knowledge_documents` / `knowledge_pages` tables from the removed
Knowledge Base are intentionally **not dropped**: their data is preserved
untouched and nothing in the application reads it anymore. The Knowledge Gap
Detector uses seven new `gap_*` tables (migration `f7a8b9c0d1e2`).

### 4. Run database migrations (safe, preserves existing data)
```powershell
# Windows (PowerShell)
$env:FLASK_APP = "run.py"
.\.venv\Scripts\python.exe -m flask db upgrade
```
```bash
# macOS/Linux
export FLASK_APP=run.py
flask db upgrade
```
> These commands run against the MySQL database defined by `DATABASE_URL`.
> Do **not** drop tables or reset the database. Migrations are additive in this
> project; `flask db upgrade` applies every pending revision to MySQL
> unchanged. If the connection fails, the app prints a clear database error.

### 5. Seed the question bank (if needed)
```powershell
.\.venv\Scripts\python.exe -c "from app import create_app; from app.extensions import db; from app.seed import seed_questions; app=create_app(); ctx=app.app_context(); ctx.push(); db.create_all(); print('seeded=', seed_questions())"
```

### 6. Start the Flask application
```powershell
# Development server (debug off by default)
$env:FLASK_APP = "run.py"
.\.venv\Scripts\python.exe run.py
# Optional debug: $env:FLASK_DEBUG = "1"
```
```bash
export FLASK_APP=run.py
python run.py
# Optional: FLASK_DEBUG=1 python run.py
```
Open: http://127.0.0.1:5000 (health check: http://127.0.0.1:5000/health)

## Testing
```powershell
# Default offline run (isolated in-memory SQLite fixture — NOT MySQL verification)
.\.venv\Scripts\python.exe -m pytest tests -q -k "not live"

# MySQL-backed test run (set TEST_DATABASE_URL in .env to a SEPARATE, EMPTY database)
.\.venv\Scripts\python.exe -m pytest tests -q -k "not live"
```
- **MySQL verification:** set `TEST_DATABASE_URL` to a separate empty MySQL
  database (the suite creates and drops tables there and refuses to use the
  same database as `DATABASE_URL`). This is configured here with
  `intervia_test`, and the suite passes against real MySQL: **102 passed**.
  Without `TEST_DATABASE_URL`, tests use an in-memory SQLite fixture and are
  **not** MySQL verification.
- One test had to be made MySQL-compatible: it originally inserted a JD with a
  nonexistent `user_id=999`, which SQLite allowed but MySQL correctly rejects.
  It now creates a real second user, preserving the user-isolation check.
- The tests cover registration/login, profile, resume upload/retrieval, JD
  operations, interview creation, question generation (mocked), answer
  submission/evaluation, reports, history and the Interview Knowledge Gap
  Detector (PDF/DOCX extraction, page metadata, preprocessing, section-aware
  chunking, dynamic requirement extraction, evidence classification, readiness
  scoring, roadmap/questions, the real-embedding RAG pipeline, report
  persistence, rerun/delete, user isolation and the UI routes).
- Current offline result: **359 passed** (SQLite fixture, `-k "not live"`).
- Live integration tests are credential/network-gated:
  - `tests/test_nvidia_live.py` (real NVIDIA chat roundtrip)
  - `tests/test_phase2_live.py` (question generation + agent decision)
- To skip live tests explicitly use `-k "not live"`.

## Notes on AI behavior and safety
- AI interview mode generates questions dynamically (no seeded-bank questions in AI mode). If AI generation/agent calls fail, submitted answers are preserved and the UI supports retry without corrupting session state.
- AI answer evaluation uses backend-computed weighted scoring and validates model output; on provider/validation failure it falls back to `baseline_v1`.
- API keys and secrets must never be logged, committed, or exposed in UI/responses.

## Demo journey
Register → Login → Profile → Upload/review resume → Add JD & view match → Interview setup (bank or AI mode) → Answer questions → Report → History → Dashboard.


## Sign in with Google (optional OAuth 2.0 / OpenID Connect)

Adds "Continue with Google" on Sign In + Registration alongside existing email/password. Powered by **Authlib**. Existing login, registration, password hashing, Flask-Login sessions, CSRF, and `@login_required` are unchanged. `pip install authlib` (added to requirements).

### Configuration (environment only; never hardcoded; never in frontend)

```
GOOGLE_CLIENT_ID=...
GOOGLE_CLIENT_SECRET=...
```

If unset, the Google button shows a clear message; existing email/password still works.

### Google Cloud Console setup

1. Create a project -> **APIs & Services -> OAuth consent screen** (External/Internal); add `openid`, `email`, `profile`.
2. **Credentials -> Create Credentials -> OAuth client ID -> Web application.**
3. **Authorized JavaScript origins:** `http://localhost:5000` (dev) and your production origin.
4. **Authorized redirect URIs:** `<base>/auth/google/callback`, e.g. `http://localhost:5000/auth/google/callback` and your production `https://<host>/auth/google/callback`.
5. Copy **Client ID** + **Client secret** into `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET`. No Google password is ever requested; secrets stay server-side; **no Google access/refresh tokens are stored**.

### Flow + security

`/auth/google/login` -> Google account selection (scope `openid email profile`, `prompt=select_account`) -> `/auth/google/callback`. **State + nonce validated; OIDC ID token verified (issuer `https://accounts.google.com`, audience=client id, signature via Google JWKS, expiry);** verified email required. New verified users created (`google_sub`, CandidateProfile, random unusable password); **safe account linking only when Google `email_verified` matches an existing account**; never link unverified; never re-link a different Google account; `login_user`; redirect `dashboard.index`; **cancellation/errors handled**; no open redirect. Added nullable `users.google_sub` (migration `d3e4f5a6b7c8`) for safe linking; nothing else changed. Run `flask db upgrade`.
