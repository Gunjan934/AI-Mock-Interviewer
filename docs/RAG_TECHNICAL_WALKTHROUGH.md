# Intervia — Resume-to-Job Recommendation RAG: Technical Walkthrough

> Learning-friendly walkthrough of the complete LangChain RAG implementation
> in Intervia. Written for you, the learner. Read the real code in the
> repository while following along.

---

## Part 1 — What Does This RAG Feature Actually Do?

### 1.1 What problem does this feature solve?

Your application is **Intervia, an AI Mock Interviewer**. People upload
resumes, get advice for interviews, and compare their profile against job
descriptions.

The new feature answers this question: *"Given a candidate's resume, which
currently-known job descriptions fit that candidate, and why?"*

It solves the problem of **manually comparing a resume against dozens of job
descriptions** (a slow, error-prone process) by automating it:

1. The system **reads** the candidate's resume.
2. It finds **relevant job descriptions** that match the candidate's
   background (semantic search — no keyword luck required).
3. It asks the **AI model** to compare the candidate's skills/education with
   the job requirements and produce **personalized recommendations**,
   including matching skills, missing skills, and preparation suggestions.

### 1.2 Why do we need RAG in this application?

RAG (Retrieval-Augmented Generation) is a pattern where an LLM is given
**relevant documents retrieved from a database at query time** instead of
relying only on its training data.

In Intervia, the jobs that match a resume are stored in a **vector database**
(ChromaDB). A plain LLM, given just a resume, would guess: it doesn't know
which jobs are actually available, it might invent companies, and its answer
would drift each time it runs.

With RAG:

- The system **retrieves the real job descriptions** from ChromaDB.
- The LLM then **compares** the candidate against only the real retrieved
  jobs. It cannot invent jobs because only retrieved jobs are in its context,
  and the prompt explicitly tells it not to invent anything.

So RAG makes the answer **grounded in real data** and **reproducible**.

### 1.3 Why can't we simply ask an LLM to suggest jobs from a resume?

Three problems:

1. **The LLM doesn't know what jobs exist.** Without retrieval, you ask it to
   guess; every time you get different, invented results.
2. **Resumes are long; jobs are numerous.** An LLM given a resume plus 10
   job descriptions fits badly; RAG gives it the best few jobs at a time.
3. **Specificity.** RAG matches "Python + Flask" to a real job description
   because the job text is in the retrieved context. Without RAG, the LLM can
   say "you could be a Flask developer" without linking it to a real posting.

### 1.4 What is the role of the job-description database?

The **job database** (SQL table `job_descriptions`, created by
`app/models/job_description.py`) is the **authority** for what jobs exist.
Intervia has two independent stores:

| Store | Database | Role |
|---|---|---|
| Job descriptions (new) | ChromaDB, collection `job_descriptions` | The searchable vector index of jobs |
| Job descriptions (existing) | SQL (`job_descriptions` table) | The canonical job records (id, title, raw_text) |

The ChromaDB job index is built **from** the SQL rows. Jobs are indexed when
you click **"Index to the job index"** (or **"Index all jobs"**).

### 1.5 What is the role of ChromaDB?

ChromaDB is the **vector database**. It stores:

- Every chunk of a job description as a text.
- A numerical vector ("embedding") for that chunk.
- Metadata (job_id, job_title, company, page number, ...) per chunk.

Its job is to answer: *"Which stored chunks are most similar to this query?"*
That is the **semantic search** engine.

### 1.6 What is the role of embeddings?

An **embedding** is a list of ~384 floating-point numbers (a vector) that
represents the meaning of a text. The model converts text → numbers; similar
texts get similar numbers; ChromaDB compares vectors to find similar texts.

The embedding model used is `sentence-transformers/all-MiniLM-L6-v2`
(configured via `RAG_EMBEDDING_MODEL` in `app/config.py` and
`app/rag/config.py`; verified in `.env`/`Config`).

### 1.7 What is the role of the retriever?

The retriever is the **bridge** between the resume and the vector database.
It takes a query (the prepared resume information) and asks ChromaDB for the
top-k most similar job chunks. In this implementation:

- `store.as_retriever(search_kwargs={"k": top_k})` creates the retriever.
- `retriever.invoke(query)` returns `Document` objects.
- `dedupe_jobs_by_id(documents, top_k)` collapses duplicates by `job_id`.

### 1.8 What is the role of the NVIDIA LLM?

The existing NVIDIA integration (`app/ai/client.py` → `NvidiaProvider`)
generates the final **recommendations** (match explanations, skills, gaps,
suggestions) from the retrieved context. The chain is:

`retriever → prompt → NVIDIA LLM → text`

### 1.9 What is the final output shown to the candidate?

The page `resume/<id>/recommend` renders `resume/recommendations.html` with:

1. **Candidate summary** (from the LLM).
2. **Recommended jobs** — for each: job title, company, match explanation,
   matching skills, missing skills, experience compatibility, suggested
   preparation.
3. **Retrieval sources** — the job ids/titles that were retrieved.
4. **Suggested learning actions** (LLM-generated).
5. **No-match** message if nothing was retrieved or the model found nothing
   suitable.
6. **Error banner** if the LLM/API failed.

---

## Part 2 — Complete RAG Architecture (with Mermaid)

```mermaid
graph TD
    subgraph "Pipeline A — Job document ingestion (DB -> ChromaDB)"
        A1[JobDescription row in SQL<br/>app/models/job_description.py]
        A2[app/rag/job_ingestion.py<br/>index_job_description]
        A3[load_documents_from_text<br/>app/rag/document_loader.py]
        A4[RecursiveCharacterTextSplitter<br/>app/rag/text_splitter.py]
        A5[extract_job_metadata<br/>job_id, title, company...]
        A6[get_job_store().add_documents<br/>app/rag/job_ingestion.py + vector_store.py]
        A7[ChromaDB collection 'job_descriptions'<br/>RAG_VECTOR_STORE_PATH/instance/vector_store]
        A1 --> A2
        A2 --> A3 --> A4 --> A5 --> A6 --> A7
    end

    subgraph "Pipeline B — Resume → Job Recommendation (ChromaDB -> LLM)"
        B1[Upload resume<br/>app/routes/resume.py::index + app/services/resume_service.py]
        B2[extract_basic_facts (existing heuristics)<br/>skills, education, experience]
        B3[build_resume_query<br/>app/rag/job_recommendation_service.py]
        B4[retrieve_jobs_for_resume_query<br/>app/rag/job_recommendation_chain.py]
        B5[get_job_store().as_retriever<br/>app/rag/job_ingestion.py]
        B6[ChromaDB similarity search<br/>top-k job chunks]
        B7[dedupe_jobs_by_id]
        B8[format_docs — readable context block]
        B9[RunnablePassthrough.assign + JOB_MATCHING_PROMPT<br/>app/rag/prompts.py]
        B10[NvidiaLangChainAdapter<br/>app/rag/llm_adapter.py -> app/ai/client.py AIService]
        B11[StrOutputParser]
        B12[extract_json + normalize_recommendations<br/>app/rag/job_recommendation_service.py]
        B13[app/routes/resume.py::recommend -> resume/recommendations.html]
        B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7 --> B8 --> B9 --> B10 --> B11 --> B12 --> B13
    end
```

### A. Job document ingestion pipeline (SQL → ChromaDB)

```mermaid
flowchart LR
    A[JobDescription row (SQL)] --> B[Document parsing: load_documents_from_text]
    B --> C[Text splitting: RecursiveCharacterTextSplitter.split_documents]
    C --> D[Metadata: job_id, job_title, company, description_snippet, document_id]
    D --> E[store.delete(where={"job_id": id}) — remove stale vectors]
    E --> F[store.add_documents(documents, ids) — Chroma embeds via embedding_function]
    F --> G[ChromaDB persistent job collection]
```

### B. Resume-to-job retrieval + generation pipeline

```mermaid
sequenceDiagram
    autonumber
    participant User as Candidate (browser)
    participant R as Route app/routes/resume.py::recommend
    participant S as Service app/rag/job_recommendation_service.py::recommend_jobs
    participant RS as build_resume_query
    participant RL as retrieve_jobs_for_resume_query (app/rag/job_recommendation_chain.py)
    participant RT as Retriever: store.as_retriever(k).invoke(query)
    participant JD as dedupe_jobs_by_id + format_docs
    participant CH as build_job_matching_chain (LCEL chain)
    participant PR as JOB_MATCHING_PROMPT (ChatPromptTemplate)
    participant LLM as NvidiaLangChainAdapter → app/ai/client.py AIService
    participant OP as StrOutputParser + extract_json
    participant T as Template resume/recommendations.html

    User->>R: GET /resume/<id>/recommend
    R->>S: recommend_jobs(user_id, resume_id, app)
    S->>RS: build_resume_query(resume)  (uses extract_basic_facts)
    RS-->>S: "Name: ... Skills: python, flask, sql..."
    S->>RL: retrieve_jobs_for_resume_query(query, app)
    RL->>RT: retriever.invoke(query)
    RT-->>RL: [Document(job_id=1...), Document(job_id=2...)]
    RL->>JD: dedupe_jobs_by_id + format_docs(documents)
    JD-->>RL: "[Job 1] Python Backend Engineer — Acme\nWe need Python and SQL."
    RL-->>S: [Document, ...] (deduped)
    S->>CH: build_job_matching_chain(app, llm)
    CH->>PR: chain.invoke({"resume_summary": ..., "context": ...})
    PR-->>CH: SystemMessage + HumanMessage
    CH->>LLM: _generate() → AIService.complete(user, system)
    LLM-->>CH: AIMessage(content=JSON text)
    CH->>OP: StrOutputParser extracts text
    OP-->>S: raw string
    S->>OP: extract_json(raw) → normalize_recommendations(payload)
    OP-->>S: {"ok": true, "recommendations": [...], "sources": [...]}
    S-->>R: result
    R->>T: render_template("resume/recommendations.html", result=result)
    T-->>User: HTML page with recommendations
```

---

## Part 3 — Explain Every LangChain Component

This implementation uses:

1. `Document` (langchain.schema.Document)
2. `PyPDFLoader`, `Docx2txtLoader`, `TextLoader`
3. `RecursiveCharacterTextSplitter` (langchain_text_splitters)
4. `HuggingFaceEmbeddings` (langchain_huggingface)
5. `Chroma` (langchain_chroma.Chroma)
6. `as_retriever()` + `VectorStoreRetriever`
7. `ChatPromptTemplate` (langchain.prompts)
8. `StrOutputParser`
9. `RunnablePassthrough`, `RunnableLambda`, `RunnableSequence`
10. `BaseChatModel` (langchain_core.language_models.chat_models) — adapter

---

### 3.1 Document Loaders — `app/rag/document_loader.py`

**What is it?** A loader reads a file from disk and returns `Document` objects.

**Why is it required?** RAG always starts with loading raw files — PDFs, DOCX,
TXT — so the rest of the pipeline deals with `Document` objects instead of
raw bytes.

**A `Document`** (`langchain.schema.Document`) is a tiny dataclass with two
important fields:

- `page_content` — the extracted text of the file.
- `metadata` — a dict of context (filename, page number, source id, ...).

**`load()` vs `lazy_load()`:**

- `load()` — reads the whole file and returns all Documents at once. Used
  everywhere in Intervia (small files).
- `lazy_load()` — yields Documents one at a time. Used when streaming very
  large files. Intervia does not use it (not needed for resumes/jobs).

Functions in `app/rag/document_loader.py`:

| Function | Loader used | Purpose |
|---|---|---|
| `load_documents(path, file_type, mime_type)` | `PyPDFLoader` for PDF, `TextLoader` for TXT/MD, `Docx2txtLoader` for DOCX | Returns `list[Document]`; raises `DocumentIngestionError` for missing files or unsupported types |
| `load_documents_from_text(text, source)` | No file needed — builds one `Document(page_content=text, metadata={"source": source})` | Used for `JobDescription.raw_text` |

**Example in `app/services/knowledge_service.py::process_document`:**

```python
loaded = load_documents(path, file_type=doc.file_type, mime_type=doc.mime_type)
```

---

### 3.2 Text Splitter — `app/rag/text_splitter.py`

**What is it?** `RecursiveCharacterTextSplitter` splits long text into smaller
chunks of `chunk_size` characters with `chunk_overlap` between chunks.

**Why is chunking required?**

- A whole resume or job description is usually longer than an LLM can handle
  comfortably.
- Chunking also makes retrieval granular: you can match "Python + Flask" to a
  chunk about Python, not a 10-page resume dumped as one blob.

**`chunk_overlap`:** the tail of one chunk is repeated at the start of the
next, so context around a boundary is not lost.

Configured in `app/rag/config.py`: `RAG_CHUNK_SIZE = 800`, `RAG_CHUNK_OVERLAP = 150`.

```python
def build_splitter(chunk_size=None, chunk_overlap=None) -> RecursiveCharacterTextSplitter:
    cfg = get_rag_config()
    size = int(chunk_size if chunk_size is not None else cfg.get("RAG_CHUNK_SIZE", DEFAULT_CHUNK_SIZE))
    overlap = int(chunk_overlap if chunk_overlap is not None else cfg.get("RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP))
    ...
    return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
```

```python
def split_documents(documents, chunk_size=None, chunk_overlap=None):
    if not documents:
        return []
    splitter = build_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)  # Documents with metadata
    return [c for c in chunks if (c.page_content or "").strip()]
```

Used by: `app/services/knowledge_service.py` and `app/rag/job_ingestion.py`.

---

### 3.3 Embeddings — `app/rag/embeddings.py`

**What are embeddings?** A list of ~384 floating-point numbers that
represents the *meaning* of a text. Similar texts have similar numbers.

**How does text become a vector?** The model (`sentence-transformers/all-MiniLM-L6-v2`)
runs the text through a neural network (a transformer encoder). Each token is
mapped into an embedding space and combined (averaged, weighted by
attention) into one vector per input string. Similarity between two strings is
then measured with cosine similarity.

```python
def get_embeddings(model_name: str | None = None) -> HuggingFaceEmbeddings:
    if model_name is None:
        model_name = get_rag_config().get("RAG_EMBEDDING_MODEL")
    if not model_name:
        raise ValueError("No embedding model name configured (RAG_EMBEDDING_MODEL).")
    model = _embeddings_cache.get(model_name)
    if model is None:
        model = HuggingFaceEmbeddings(model_name=model_name)
        _embeddings_cache[model_name] = model
    return model
```

Note:
- `_embeddings_cache` — the model is loaded once and reused.
- The **same model** is used for indexing and querying (dimensions must match).

Used by: `app/rag/vector_store.py::get_store` (as `embedding_function`),
`app/rag/retriever.py`, `app/rag/job_ingestion.py::get_job_store`.

---

### 3.4 Vector Database (ChromaDB) — `app/rag/vector_store.py`

**What is a vector database?** A specialized database that stores vectors and
answers "which vectors are closest to this query vector?" efficiently.

**`get_store`** returns a `langchain_chroma.Chroma` instance:

```python
def get_store(persist_path, collection_name, embedding_function=None, distance_metric="cosine"):
    path = str(Path(persist_path))
    key = f"{path}::{collection_name}"
    if key in _store_cache:
        return _store_cache[key]
    Path(path).mkdir(parents=True, exist_ok=True)
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=path,            # persistent storage
        collection_metadata={"hnsw:space": distance_metric or "cosine"},
    )
    _store_cache[key] = store
    return store
```

**Collection** — `Chroma(collection_name=...)`: a named set of vectors (jobs
vs knowledge documents are different collections).

**Persistence** — `persist_directory=path` (default `instance/vector_store`):
the Chroma data survives application restarts. `where_and()` helper builds
Chroma `where` filters (multiple conditions need `{"$and": [...]}`).

Used by: `app/rag/job_ingestion.py`, `app/rag/retriever.py`,
`app/services/knowledge_service.py`.

---

### 3.5 Retriever — `as_retriever()`

**What is a retriever?** A component that takes a string (the query) and
returns `Document` objects (the most relevant chunks).

In this implementation, retrieval happens in two places:

1. `retrieve_jobs_for_resume_query(query, app, top_k)` — used by
   `recommend_jobs` for the resume→job pipeline.
2. `store.as_retriever(...)` inside `build_job_matching_chain`.

```python
def retrieve_jobs_for_resume_query(query: str, app=None, top_k=None) -> List[Document]:
    cfg = get_rag_config(app)
    retriever = get_job_store(app).as_retriever(search_kwargs={"k": int(top_k or cfg.get("RAG_TOP_K", 5))})
    return dedupe_jobs_by_id(retriever.invoke(query or ""), top_k=top_k or cfg.get("RAG_TOP_K", 5))
```

**Top-k** — the retriever returns up to `k` results
(`RAG_TOP_K` default 5). This is why you get the "best few" jobs.

**How does similarity search work?**

1. Chroma embeds the query text with `embedding_function`.
2. It compares the query vector to all stored vectors (cosine similarity).
3. It returns the top-k most similar chunks with their metadata.

**`dedupe_jobs_by_id(documents, top_k)`** collapses duplicates by `job_id`:

```python
def dedupe_jobs_by_id(documents, top_k=None):
    seen: set[Any] = set()
    unique: List[Document] = []
    for doc in documents or []:
        meta = dict(doc.metadata or {})
        key = meta.get("job_id") if meta.get("job_id") is not None else f"text::{(doc.page_content or '')[:80]}"
        if key in seen:
            continue          # already have this job — skip
        seen.add(key)
        unique.append(doc)
        if top_k is not None and len(unique) >= int(top_k):
            break
    return unique
```

**Empty collection:** `retriever.invoke()` returns `[]` — the service
returns a no-match result instead of inventing jobs.

---

### 3.6 Prompt Engineering — `app/rag/prompts.py`

**`JOB_MATCHING_PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("user", _USER)])`**

LangChain's `ChatPromptTemplate` assembles **messages** — a system message
(persona) and a user message (data). It is a **template**: it uses
`{resume_summary}` and `{context}` placeholders that the chain fills when the
chain is invoked.

The system message tells the model:

- Be a "professional job-matching assistant for Intervia".
- Only recommend jobs in the retrieved documents.
- Explain matches with shared skills/education/experience.
- Identify missing skills constructively.
- Check experience compatibility honestly.
- Suggest practical next steps.
- Never invent companies/vacancies/salaries.
- Don't assign made-up numeric scores.

The user message asks for a specific JSON shape (candidate_summary,
recommendations[], retrieval_sources, no_suitable_jobs_found).

Used by `build_job_matching_chain`.

---

### 3.7 The LLM — NVIDIA (reused) + LangChain adapter — `app/rag/llm_adapter.py`

The application's LLM integration is `app/ai/client.py::AIService` backed by
`NvidiaProvider` (NVIDIA NIM). The adapter wraps `AIService` into a LangChain
`BaseChatModel` so it can be used inside LCEL chains without a second LLM
client:

```python
class NvidiaLangChainAdapter(BaseChatModel):
    service: Any  # AIService instance (from app/ai/client.py)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system = "\n".join(m.content for m in messages if m.type == "system")
        user = "\n".join(m.content for m in messages if m.type != "system")
        result = self.service.complete(user, system=system, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=result.content))], ...)
```

- `get_llm_adapter(app)` builds it from `get_ai_service(app)`.
- The existing NVIDIA provider/config is reused — **no new LLM client**.

---

### 3.8 Output Parsers — `StrOutputParser` + `extract_json`

This implementation uses:

- `StrOutputParser` (langchain.schema.output_parser) — takes the `AIMessage`
  and returns `.content` as a string.
- `app.ai.client.extract_json` — best-effort JSON extraction from the model
  text (handles fences, trailing commas, surrounding commentary).
- `app/rag/job_recommendation_service.py::normalize_recommendations` —
  validates and coerces the payload to a list of clean dicts.

(`PydanticOutputParser` would be used if the NVIDIA model natively produced
typed JSON; this implementation parses the text — simpler and more tolerant.)

---

### 3.9 LCEL and Runnables — `app/rag/job_recommendation_chain.py`

The chain is built with the **pipe operator** (`|`):

```python
chain = (
    RunnablePassthrough.assign(context=RunnableLambda(_retrieve_context))
    | JOB_MATCHING_PROMPT
    | llm
    | StrOutputParser()
)
```

- `RunnablePassthrough.assign(context=...)` — runs `_retrieve_context` on the
  input dict and adds the result under key `context`.
- `_retrieve_context(d)` — calls `retriever.invoke(d["resume_summary"])` and
  returns `format_docs(documents)`.
- `format_docs` — joins Documents into a readable block, e.g.:
  `"[Job 1] Python Backend Engineer — Acme\nWe need Python and SQL..."`
- `JOB_MATCHING_PROMPT` — turns `{resume_summary, context}` into system + user messages.
- `llm` — the `NvidiaLangChainAdapter`.
- `StrOutputParser` — extracts the text.

Note: `RunnableParallel`/`RunnableBranch` are **not used** here — `assign` +
`RunnableLambda` is simpler and clear enough.

`chain.invoke({"resume_summary": ..., "context": ...})` returns a string.

---

## Part 4 — File-by-File Code Flow (Exact Names)

| File | Responsibility | Main functions/classes | Called by |
|---|---|---|---|
| `app/rag/document_loader.py` | File → Documents | `load_documents`, `load_documents_from_text`, `detect_file_type` | `app/services/knowledge_service.py`, `app/rag/job_ingestion.py` |
| `app/rag/text_splitter.py` | Documents → chunks | `build_splitter`, `split_documents` | `app/services/knowledge_service.py`, `app/rag/job_ingestion.py` |
| `app/rag/embeddings.py` | Text → vectors | `get_embeddings` | `app/rag/vector_store.py`, `app/rag/job_ingestion.py`, `app/rag/retriever.py` |
| `app/rag/vector_store.py` | Persistent Chroma store | `get_store`, `where_and`, `store_count` | `app/rag/job_ingestion.py`, `app/rag/retriever.py`, `app/services/knowledge_service.py` |
| `app/rag/job_ingestion.py` | SQL jobs → Chroma | `get_job_store`, `extract_job_metadata`, `index_job_description`, `index_all_jobs` | `app/routes/job_description.py` |
| `app/rag/job_recommendation_chain.py` | LCEL chain + retrieval | `format_docs`, `dedupe_jobs_by_id`, `retrieve_jobs_for_resume_query`, `build_job_matching_chain` | `app/rag/job_recommendation_service.py` |
| `app/rag/job_recommendation_service.py` | Orchestration | `get_latest_resume`, `build_resume_query`, `recommend_jobs`, `normalize_recommendations` | `app/routes/resume.py` |
| `app/rag/prompts.py` | Prompt template | `JOB_MATCHING_PROMPT` | `app/rag/job_recommendation_chain.py` |
| `app/rag/llm_adapter.py` | NVIDIA → LangChain | `NvidiaLangChainAdapter`, `get_llm_adapter` | `app/rag/job_recommendation_chain.py` |
| `app/rag/retriever.py` | Knowledge-base retrieval | `retrieve`, `build_where_filter` | `app/services/knowledge_service.py`, `app/rag/rag_service.py` |
| `app/rag/config.py` | RAG defaults | `get_rag_config` | everywhere |
| `app/routes/resume.py` | Resume upload + recommend | `_save_upload`, `index`, `recommend`, `review`, `delete` | Browser |
| `app/routes/job_description.py` | Job mgmt + index routes | `index_job`, `index_all`, `detail`, `index`, `match` | Browser |
| `app/templates/resume/recommendations.html` | Recommendations page | Jinja template | `app/routes/resume.py::recommend` |
| `app/templates/resume/index.html` | Resume list + "Find jobs" button | — | Browser |
| `app/templates/job_description/index.html` / `detail.html` | Index buttons | — | Browser |
| `app/services/knowledge_service.py` | Knowledge ingestion/search | `process_document`, `search_knowledge`, `delete_document` | `app/routes/knowledge.py`, `app/rag/rag_service.py` |

### Execution trace (Resume → Jobs)

1. Browser: user clicks **"Find jobs"** on the resume list
   (`app/templates/resume/index.html`) → `GET /resume/<id>/recommend`
   (`app/routes/resume.py::recommend`).
2. Route: `recommend_jobs(user_id=current_user.id, resume_id=resume_id, app=current_app)`
   (`app/rag/job_recommendation_service.py`).
3. Service: `get_latest_resume(user_id, app, resume_id)` → `app/models/resume.py` row.
4. Service: `build_resume_query(resume)` → uses `extract_basic_facts(resume.raw_text)`
   (existing parsing in `app/services/resume_service.py`) → e.g.
   `"Name: Jane Doe\nSkills: python, flask, sql\n..."`.
5. Service: `retrieve_jobs_for_resume_query(query, app, top_k)`
   (`app/rag/job_recommendation_chain.py`).
6. Chain module: `get_job_store(app).as_retriever(search_kwargs={"k": 5}).invoke(query)`
   (`app/rag/job_ingestion.py::get_job_store` → `app/rag/vector_store.py::get_store`).
7. ChromaDB: similarity search returns top-k `Document`s.
8. Chain module: `dedupe_jobs_by_id(...)` → `format_docs(documents)` →
   `"[Job 1] Python Backend Engineer — Acme\nWe need Python and SQL..."`.
9. Service: `build_job_matching_chain(app, llm, top_k)` → LCEL chain
   (`RunnablePassthrough.assign → JOB_MATCHING_PROMPT → NvidiaLangChainAdapter → StrOutputParser`).
10. `chain.invoke({"resume_summary": query, "context": format_docs(documents)})`
    → NVIDIA LLM → JSON text.
11. Service: `extract_json(raw)` → `normalize_recommendations(payload)` →
    recommendations dict.
12. Route: `render_template("resume/recommendations.html", result=result, resume=resume)`.
13. Browser: shows candidate summary, recommended jobs, sources, learning actions.

### Execution trace (Job ingestion — SQL → ChromaDB)

1. Browser: user clicks **"Index to the job index"** (`app/templates/job_description/detail.html`)
   or **"Index all jobs to the job index"** (`app/templates/job_description/index.html`).
2. Route: `index_job(jd_id)` / `index_all()` (`app/routes/job_description.py`).
3. Service: `index_job_description(job, app=current_app)` (`app/rag/job_ingestion.py`).
4. `load_documents_from_text(job.raw_text, source="job_description:<id>")`.
5. `build_splitter(...).split_documents(docs)` → chunks.
6. `extract_job_metadata(job, text)` → job_id, job_title, company, description_snippet.
7. `store.delete(where={"job_id": job.id})` (update-safe).
8. `store.add_documents(documents=chunks, ids=["job_<id>_<i>", ...])`.
9. ChromaDB embeds and persists to `RAG_VECTOR_STORE_PATH`.

---

## Part 5 — Understand the Important Python Code

### 5.1 `app/rag/document_loader.py::load_documents_from_text`

```python
def load_documents_from_text(text: str, source: str = "document") -> list[Document]:
    cleaned = (text or "").strip()
    if not cleaned:
        raise DocumentIngestionError("Document text is empty.")
    return [Document(page_content=cleaned, metadata={"source": source})]
```

- **Why:** Job descriptions live in the SQL table (`JobDescription.raw_text`),
  not in files. This function creates a `Document` from the string so the
  same splitter/store pipeline is used downstream.

### 5.2 `app/rag/job_ingestion.py::index_job_description`

```python
def index_job_description(job: JobDescription, app=None, **kwargs) -> dict[str, Any]:
    app = app or current_app
    cfg = get_rag_config(app)
    store = get_job_store(app)
    text = (job.raw_text or "").strip()
    if not text:
        raise DocumentIngestionError(f"Job description {job.id} has no text to index.")

    docs = load_documents_from_text(text, source=f"job_description:{job.id}")
    chunks = build_splitter(
        chunk_size=int(cfg.get("RAG_CHUNK_SIZE", 800)),
        chunk_overlap=int(cfg.get("RAG_CHUNK_OVERLAP", 150)),
    ).split_documents(docs)
    chunks = [c for c in chunks if (c.page_content or "").strip()]
    if not chunks:
        raise DocumentIngestionError(f"Job description {job.id} has no indexable text.")

    meta = extract_job_metadata(job, text)
    for i, chunk in enumerate(chunks):
        chunk.metadata.update({**meta, "document_id": job.id, "chunk_index": i, "collection": "jobs"})

    # Update: remove stale vectors for this job, then add the new chunks.
    store.delete(where={"job_id": job.id})
    ids = [f"job_{job.id}_{i}" for i in range(len(chunks))]
    store.add_documents(documents=chunks, ids=ids)
    return {"job_id": job.id, "chunks": len(chunks), "ids": ids}
```

- **Duplicate prevention:** `store.delete(where={"job_id": job.id})` removes
  stale vectors before adding — re-indexing never duplicates.
- **Update support:** same mechanism lets you edit a job description.

### 5.3 `app/rag/job_recommendation_service.py::build_resume_query`

```python
def build_resume_query(resume: Resume) -> str:
    facts = extract_basic_facts((resume.raw_text or "").strip())
    parts = []
    for key in ("name", "skills", "education", "experience"):
        value = _as_str(facts.get(key))
        if value:
            parts.append(f"{key.replace('_', ' ').capitalize()}: {value}")
    return "\n".join(parts).strip()
```

- **Reuses existing resume parsing** (`extract_basic_facts` in
  `app/services/resume_service.py`) — this is the "resume information
  preparation" step.

### 5.4 `app/rag/job_recommendation_chain.py::build_job_matching_chain`

```python
def build_job_matching_chain(app=None, llm=None, top_k=None):
    cfg = get_rag_config(app)
    retriever = get_job_store(app).as_retriever(search_kwargs={"k": int(top_k or cfg.get("RAG_TOP_K", 5))})
    llm = llm if llm is not None else get_llm_adapter(app)

    def _retrieve_context(d: dict) -> str:
        return format_docs(retriever.invoke(d.get("resume_summary") or ""))

    chain = (
        RunnablePassthrough.assign(context=RunnableLambda(_retrieve_context))
        | JOB_MATCHING_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain
```

- **LCEL pipe chain:** `RunnablePassthrough.assign(context=...) | prompt | llm | StrOutputParser()`.
- The retriever runs **inside** the chain (as a `RunnableLambda` wrapper
  around `as_retriever().invoke(...)`).

### 5.5 `app/rag/llm_adapter.py::NvidiaLangChainAdapter._generate`

```python
def _generate(self, messages, stop=None, run_manager=None, **kwargs):
    system = "\n".join((m.content or "") for m in messages if m.type == "system")
    user = "\n".join((m.content or "") for m in messages if m.type != "system")
    result = self.service.complete(user, system=system, **kwargs)
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=result.content))], ...)
```

- **Why it exists:** LangChain chains need a `Runnable`/`BaseChatModel`.
  This adapter translates LangChain messages into the existing
  `AIService.complete(prompt, system=...)` call — reusing NVIDIA, no new client.

### 5.6 `app/rag/job_recommendation_service.py::recommend_jobs` (key parts)

```python
def recommend_jobs(user_id, app=None, resume_id=None, top_k=None, llm=None):
    resume = get_latest_resume(user_id, app=app, resume_id=resume_id)
    if resume is None or not (resume.raw_text or "").strip():
        return {"ok": True, "no_matches": True, "reason": "no_resume_uploaded", ...}

    query = build_resume_query(resume)                       # resume → query
    documents = retrieve_jobs_for_resume_query(query, app=app, top_k=top_k)  # retrieval
    if not documents:
        return {"ok": True, "no_matches": True, "reason": "job_index_empty", ...}

    chain = build_job_matching_chain(app=app, llm=llm, top_k=top_k)  # LCEL chain
    raw = chain.invoke({"resume_summary": query, "context": format_docs(documents)})
    payload = extract_json(raw)
    if not isinstance(payload, dict):
        raise RAGGenerationError("Job recommendation model response was not valid JSON.")
    return {"ok": True, "recommendations": normalize_recommendations(payload), "sources": sources, ...}
```

---

## Part 6 — Complete Example with Realistic Data

### Hypothetical Resume (uploaded by a candidate)

```text
Jane Doe
Python Developer
Skills: Python, SQL, Flask, Pandas, NumPy
Education: B.Tech in Computer Science
Experience: Backend development projects, Python automation
```

### Hypothetical Job Collection (3 jobs, assumed indexed in ChromaDB)

1. `job_id=1` — *Python Developer* at Acme Inc:
   "We need Python, Flask, SQL and REST APIs. Docker is a plus."
2. `job_id=2` — *Data Analyst*:
   "We need SQL, Excel, Pandas and Power BI."
3. `job_id=3` — *Machine Learning Engineer*:
   "We need Python, ML, TensorFlow and model deployment."

### Flow

1. **Job ingestion (all three):**
   - `index_job_description(job)` → chunks added with `job_id`, `job_title`,
     `description_snippet`, `document_id`.
   - `store.add_documents(documents=chunks, ids=["job_1_0", ...])`.
2. **Resume upload:** candidate uploads `jane.pdf` via `POST /resume/`
   → `_save_upload` saves the file, `extract_basic_facts` parses skills.
3. **Job matching:** user clicks "Find jobs" → `GET /resume/1/recommend`
   → `recommend_jobs`:
   - `build_resume_query` →
     `"Name: Jane Doe\nSkills: flask, numpy, pandas, python, sql\nEducation: B.Tech in Computer Science\nExperience: Backend development projects, Python automation"`
   - `retrieve_jobs_for_resume_query(query)` → Chroma similarity search →
     `[Document(job_id=1, "Python Developer at Acme Inc: We need Python, Flask, SQL and REST APIs..."),
       Document(job_id=2, "Data Analyst: We need SQL, Excel, Pandas and Power BI."),
       Document(job_id=3, "Machine Learning Engineer: We need Python, ML, TensorFlow...")]`
   - `dedupe_jobs_by_id` → keeps 3 unique jobs.
   - `format_docs` →
     `"[Job 1] Python Developer — Acme Inc (job_id: 1)\nWe need Python, Flask, SQL and REST APIs. Docker is a plus.\n[Job 2] Data Analyst\nWe need SQL, Excel, Pandas and Power BI.\n[Job 3] Machine Learning Engineer\nWe need Python, ML, TensorFlow and model deployment."`
   - LCEL chain → NVIDIA LLM returns JSON:

```json
{
  "candidate_summary": "Jane Doe is a Python developer with SQL, Flask, Pandas and NumPy experience.",
  "recommendations": [
    {
      "job_title": "Python Developer",
      "company": "Acme Inc",
      "match_explanation": "Strong match: Python + Flask + SQL are in her resume; she has experience building backend/automation projects.",
      "matching_skills": ["Python", "Flask", "SQL"],
      "missing_skills": ["REST APIs", "Docker"],
      "experience_compatibility": "Her Python experience fits the role well; REST APIs may need practice.",
      "suggested_preparation": ["Build a small Flask REST API", "Practice designing REST endpoints"]
    },
    {
      "job_title": "Machine Learning Engineer",
      "company": "",
      "match_explanation": "Moderate match: she has Python experience, but the job needs ML and TensorFlow, which are not mentioned.",
      "matching_skills": ["Python"],
      "missing_skills": ["ML", "TensorFlow", "model deployment"],
      "experience_compatibility": "Her experience is in backend, not ML.",
      "suggested_preparation": ["Take an ML course", "Try a small model deployment project"]
    }
  ],
  "suggested_learning_actions": ["Learn FastAPI for REST APIs", "Try SQL optimization exercises"],
  "retrieval_sources": ["job_id 1", "job_id 2", "job_id 3"],
  "no_suitable_jobs_found": false
}
```

4. **Frontend:** `recommendations.html` shows candidate summary, the two
   jobs with explanations/skills, and the retrieval sources.

**Note:** Company/REST APIs etc. come from retrieved job text; missing skills
like "TensorFlow" are derived by the LLM from the *job description* — they
are not verified facts.

---

## Part 7 — How RAG Works Internally (Theory Mapped to Code)

| Theory | Implementation |
|---|---|
| Retrieval-Augmented Generation | `retriever → prompt → LLM` chain in `build_job_matching_chain` |
| Semantic search | Chroma similarity search in `store.as_retriever(...).invoke(query)` |
| Vector embeddings | `HuggingFaceEmbeddings` (`app/rag/embeddings.py`) |
| Cosine similarity | Chroma with `collection_metadata={"hnsw:space": "cosine"}` (`RAG_DISTANCE_METRIC`) |
| Chunking | `RecursiveCharacterTextSplitter` (`app/rag/text_splitter.py`) |
| Context augmentation | `format_docs` → the `{context}` placeholder in `JOB_MATCHING_PROMPT` |
| Grounded generation | System prompt rules + `extract_json` + `normalize_recommendations` |
| Hallucination control | "Only recommend jobs that appear in the retrieved documents" (`app/rag/prompts.py`) |
| Top-k retrieval | `search_kwargs={"k": RAG_TOP_K}` (default 5) |
| Metadata filtering | `where_and(...)` / user_id in knowledge flow; job_id in job flow |
| Persistent storage | `persist_directory=RAG_VECTOR_STORE_PATH` (`instance/vector_store`) |
| Duplicate prevention | `store.delete(where={"job_id": job.id})` before re-add in `index_job_description` |
| Updating | Same `delete(where=...)` + `add_documents` |

Note: distances vs. similarity — in this code, Chroma returns distances;
the knowledge retriever converts them via `app.nlp.similarity.distance_to_similarity`.

---

## Part 8 — RAG vs Normal LLM

| Approach | Example | What the model does |
|---|---|---|
| Normal LLM | `Tell me about jobs for a Python developer.` | Guesses: invents companies, no grounding, varies per run |
| LLM + resume context | `Analyze my resume: ...` | Understands the resume, but still has no job database |
| LLM + retrieved context (RAG, minimal) | `Summarize the jobs below.` + retrieved text | Reads the real jobs, but weak matching |
| RAG (this implementation) | `GET /resume/<id>/recommend` | Retrieves real job docs, builds structured recommendations |

The fourth is better for your app because the jobs **come from the database**
and the LLM can only say things that exist there.

---

## Part 9 — Testing and Debugging (Real Checks You Can Run)

### Quick verification commands (Windows PowerShell)

```powershell
# 9.1 PDF loading
$env:PYTHONPATH="E:\Interv_project"; E:\Interv_project\.venv\Scripts\python.exe -c "
from langchain_community.document_loaders import PyPDFLoader
docs = PyPDFLoader('resume.pdf').load()
print(docs[0].page_content[:200])
print(docs[0].metadata)
"

# 9.2 DOCX loading
E:\Interv_project\.venv\Scripts\python.exe -c "
import docx
doc = docx.Document('resume.docx'); print('\n'.join(p.text for p in doc.paragraphs))
"

# 9.3 Text splitting
E:\Interv_project\.venv\Scripts\python.exe -c "
from langchain.schema import Document
from app.rag.text_splitter import split_documents
chunks = split_documents([Document(page_content='A'*3000)])
print(len(chunks), [len(c.page_content) for c in chunks])
"

# 9.4 Embedding generation
E:\Interv_project\.venv\Scripts\python.exe -c "
from app.rag.embeddings import get_embeddings
v = get_embeddings('sentence-transformers/all-MiniLM-L6-v2').embed_query('python developer')
print('dim:', len(v))
"

# 9.5 Chroma + retrieval + RAG smoke
$env:PYTHONPATH="E:\Interv_project"; E:\Interv_project\.venv\Scripts\python.exe scripts/_rag_smoke.py

# 9.6 Unit + integration tests
E:\Interv_project\.venv\Scripts\python.exe -m pytest tests/test_job_rag.py -q
E:\Interv_project\.venv\Scripts\python.exe -m pytest tests/ -q
```

### Common problems and how to check them

| Problem | Likely cause | Where to look |
|---|---|---|
| Empty text from PDF | No extractable text (scanned image) | `load_documents` raises `DocumentIngestionError`; check PDF text extraction |
| Embedding model download slow/fails | First run downloads `sentence-transformers/all-MiniLM-L6-v2` (network) | `app/rag/embeddings.py` — cached per process |
| Dimension mismatch | Mixing models between indexing and query | Both use `RAG_EMBEDDING_MODEL` — check `app/rag/config.py` |
| Duplicate vectors | Missing delete before add | `index_job_description`: `store.delete(where={"job_id": job.id})` |
| Empty collection | Index never built | Run `/jd/<id>/index` or `/jd/index-all`; check `get_job_store()._collection.count()` |
| Irrelevant retrieval | Threshold/k too strict/loose | `search_kwargs={"k": top_k}`, `RAG_TOP_K` default 5 |
| NVIDIA API failure | Missing key/model, network | `app/ai/client.py::AIService.complete`, `app/ai/exceptions.py` |
| Malformed LLM response | Model returns non-JSON | `extract_json` returns None → route renders error page; `normalize_recommendations` raises `RAGGenerationError` |
| Chroma persistence broken | Using non-persistent client or wrong dir | `app/rag/vector_store.py::get_store` — `persist_directory=RAG_VECTOR_STORE_PATH` |

---

## Part 10 — Interview Preparation Questions

- **Why did you choose RAG?** Because the app needs real job data; a plain LLM would guess.
- **What's the difference between an LLM and RAG?** LLM is a model; RAG adds retrieval from a database + a prompt with retrieved context.
- **Why LangChain?** Loaders/splitters/embeddings/Chroma/prompts/parsers/LCEL are composable, reusable pieces.
- **Why document loaders?** Turn files into `Document` objects uniformly.
- **Why `RecursiveCharacterTextSplitter`?** Splits into manageable chunks with overlap to preserve context.
- **What are embeddings?** Vectors that represent text meaning in a shared space.
- **Why Sentence Transformers?** Runs locally/offline; produces meaningful vectors.
- **What is ChromaDB?** Persistent vector database.
- **What is semantic search?** Similarity search over vectors (cosine similarity).
- **What is a retriever?** Component that returns Documents for a query.
- **What is top-k?** Number of results the retriever returns.
- **How does the LLM get context?** Via `ChatPromptTemplate` user message `{context}`.
- **What is LCEL?** LangChain's pipe-based chain composition.
- **What is prompt engineering?** Designing the system/user messages that guide the model.
- **What is the role of NVIDIA NIM?** The LLM that generates recommendations.
- **How do you avoid hallucinated jobs?** Retrieve real jobs + explicit prompt rules + JSON validation.
- **How do you update jobs?** `index_job_description` deletes by job_id then re-adds.
- **How do you handle duplicates?** `store.delete(where={"job_id": ...})` before `add_documents`.
- **What happens when no jobs match?** `retrieve_jobs_for_resume_query` returns `[]` → service returns `no_matches=True` → template shows "No suitable jobs found".
- **Limitations?** Threshold tuning, prompt quality, LLM cost/latency, retrieval quality needs an eval set, no automatic job scraping.

### Scenario questions

- You uploaded a resume, but recommendations are empty. What do you check? (1) Was the job index built? (2) Is the resume text non-empty? (3) Is Chroma reachable? (4) Did the LLM return JSON?)
- A user reports seeing another user's jobs. How do you ensure isolation? (Job index is shared, but resumes are per-user — verify `build_resume_query` uses the logged-in user's resume.)
- The LLM invents a company. How do you fix it? (Tighten the system prompt: "Only recommend jobs that appear in the retrieved documents.")
- Performance is slow. What would you optimize? (Top-k, chunk size, batch embeddings, cache embeddings, async calls.)

---

## Part 11 — Limitations and Future Improvements

### Current limitations

1. Job index must be built manually (`/jd/<id>/index` or `/jd/index-all`).
2. Resume→job matching quality depends on `RecursiveCharacterTextSplitter` defaults.
3. Prompt quality is the main lever for recommendation quality.
4. LLM calls add latency; results are not cached.
5. `extract_basic_facts` is heuristic — it doesn't use AI parsing of resumes.
6. Company/location in indexed jobs are heuristic extracts; empty when not found.

### Future improvements (not implemented here)

1. **Automated job ingestion** from saved job descriptions (done on save, not manually) — can be done by calling `index_job_description` in `app/routes/job_description.py`.
2. **Better resume parsing** using an AI model (`app/ai` services).
3. **Hybrid search** (keyword + semantic).
4. **MMR/diversity reranking** to show varied jobs.
5. **Caching** of embeddings and LLM responses.
6. **Evaluation dataset** for retrieval quality.
7. **Streaming** of LLM output to the UI.
8. **Async/parallel indexing** with progress tracking.

---

## End of walkthrough

Now read the real files in the repository and follow along. Every name above
was taken from the actual code in this repository at the time of writing.
