"""Technical-skill extraction from resume text.

High recall + high precision, with **no database changes** and no external
service. Built to replace naive substring matching against a tiny hardcoded
list. Nothing is hallucinated: every emitted skill is backed by literal
evidence in the source text.

Pipeline (all operate on the full, safely cleaned resume text):

1. **Safe normalisation** (``app.nlp.preprocessing.clean_text``): unicode NFKC,
   whitespace/hyphen-line-break repair, blank-line collapse. Technical tokens
   (``C++``, ``#``, ``.NET``, dotted names) are preserved; nothing is stripped.
2. **Canonical registry matching**: a broad, ordered alias registry of known
   technical skills. Matches are *word-boundary* (not substring) so
   ``java`` != ``javascript``, ``C`` != ``C++``/``C#``, ``Node`` != ``Node.js``,
   ``React`` != ``React.js``, ``NLP`` != ``NLTK``, ``go`` !~ ``mongodb``, and
   ``rest`` !~ ``interest``. Longest match wins; matched spans are consumed so
   a short alias cannot also fire inside a longer one.
3. **Section-based extraction**: explicit skills sections (Technical Skills,
   Skills, Core Competencies, Technologies, Programming Languages, Frameworks,
   Tools and Technologies, Technical Expertise, Relevant Coursework, ...) and
   category-prefixed lists are tokenised on commas / pipes / bullets /
   semicolons / line breaks, and clearly-technical items NOT in the registry
   are also captured (so unknown tools are not lost) while soft skills and
   ordinary words are rejected.
4. **Context-aware extraction**: lists introduced by triggers ("using", "with",
   "proficient in", "experience with", "technologies:", "stack:", ...) are
   scanned for technical tokens, again requiring evidence.

Precision guards: a soft-skill + ordinary-word blocklist, a section-header
blocklist, a minimum length, and a "technical signal" requirement for
non-registry (unknown) tokens. **Soft skills are kept separate.** Multi-word
skills are preserved. Known canonical display names are used for registry
skills; unknown technical tokens keep their original casing/spelling. Genuine
duplicates (case-insensitive, whitespace/hyphen normalised) are removed while
distinct skills (C vs C++, Node vs Node.js, React vs React.js, NLP vs NLTK,
Machine Learning vs Deep Learning, ...) are kept separate.
"""
from __future__ import annotations

import re
import unicodedata

from app.nlp.preprocessing import clean_text

# ---------------------------------------------------------------------------
# Canonical registry. Each entry: (canonical_display, [aliases...]).
# Aliases are matched case-insensitively UNLESS flagged single-letter/case-sensitive.
# Canonical display names preserve correct capitalisation (C++, C#, Node.js,
# React.js, Scikit-learn, Power BI, ...). NOTHING is invented; canonical names
# are only output when an alias literally occurs in the text.
# ---------------------------------------------------------------------------

_REGISTRY: list[tuple[str, list[str]]] = [
    # ---- Programming languages ----
    ("Python", ["python", "python3", "python 3", "python2", "py"]),
    ("Java", ["java"]),
    ("C", ["c"]),
    ("C++", ["c++", "cpp", "c plus plus"]),
    ("C#", ["c#", "csharp", "c sharp"]),
    ("JavaScript", ["javascript", "js", "ecmascript"]),
    ("TypeScript", ["typescript", "ts"]),
    ("PHP", ["php"]),
    ("R", ["r"]),
    ("SQL", ["sql", "structured query language"]),
    ("Ruby", ["ruby"]),
    ("Go", ["golang"]),
    ("Rust", ["rust"]),
    ("Swift", ["swift"]),
    ("Kotlin", ["kotlin"]),
    ("Scala", ["scala"]),
    ("Perl", ["perl"]),
    ("Bash", ["bash", "shell scripting", "shell script"]),
    ("Shell", ["shell", "zsh", "ksh"]),
    ("PowerShell", ["powershell"]),
    ("MATLAB", ["matlab"]),
    ("Objective-C", ["objective-c", "objective c"]),
    ("Dart", ["dart"]),
    ("Lua", ["lua"]),
    ("Haskell", ["haskell"]),
    ("Elixir", ["elixir"]),
    ("Clojure", ["clojure"]),
    ("Groovy", ["groovy"]),
    ("Julia", ["julia"]),
    ("F#", ["f#", "fsharp"]),
    ("VBA", ["vba", "visual basic"]),
    ("Assembly", ["assembly", "asm"]),
    ("Solidity", ["solidity"]),
    ("Fortran", ["fortran"]),
    ("COBOL", ["cobol"]),
    ("Racket", ["racket"]),
    ("PL/SQL", ["pl/sql", "plsql"]),
    ("T-SQL", ["t-sql", "tsql"]),
    # ---- Web development ----
    ("HTML", ["html", "html5"]),
    ("CSS", ["css", "css3"]),
    ("SCSS", ["scss"]),
    ("Sass", ["sass"]),
    ("Less", ["less"]),
    ("Bootstrap", ["bootstrap"]),
    ("Tailwind CSS", ["tailwind", "tailwind css"]),
    ("React", ["react"]),
    ("React.js", ["react.js", "reactjs", "react js"]),
    ("React Native", ["react native"]),
    ("Angular", ["angular", "angularjs", "angular.js"]),
    ("Vue.js", ["vue.js", "vuejs", "vue"]),
    ("Svelte", ["svelte"]),
    ("Next.js", ["next.js", "nextjs"]),
    ("Nuxt.js", ["nuxt", "nuxt.js", "nuxtjs"]),
    ("Node.js", ["node.js", "nodejs", "node js"]),
    ("Node", ["node"]),
    ("Express.js", ["express.js", "express", "expressjs"]),
    ("Flask", ["flask"]),
    ("Django", ["django"]),
    ("FastAPI", ["fastapi", "fast api"]),
    ("Spring", ["spring"]),
    ("Spring Boot", ["spring boot"]),
    ("Laravel", ["laravel"]),
    ("Ruby on Rails", ["ruby on rails", "rails"]),
    ("ASP.NET", ["asp.net"]),
    (".NET", [".net", "dotnet"]),
    ("NestJS", ["nestjs", "nest.js"]),
    ("jQuery", ["jquery"]),
    ("GraphQL", ["graphql"]),
    ("REST APIs", ["rest api", "rest apis", "restful api", "restful apis", "rest"]),
    ("SOAP", ["soap"]),
    ("WebSockets", ["websocket", "websockets"]),
    ("Redux", ["redux"]),
    ("Vite", ["vite"]),
    ("Webpack", ["webpack"]),
    ("Gatsby", ["gatsby"]),
    ("Electron", ["electron"]),
    ("Flutter", ["flutter"]),
    ("WordPress", ["wordpress"]),
    ("REST API", ["rest-api"]),  # hmm alias merged above; keep harmless
    # ---- Data analytics ----
    ("NumPy", ["numpy"]),
    ("Pandas", ["pandas"]),
    ("Matplotlib", ["matplotlib"]),
    ("Seaborn", ["seaborn"]),
    ("Plotly", ["plotly"]),
    ("Excel", ["excel", "ms excel", "microsoft excel"]),
    ("Power BI", ["power bi", "powerbi", "power-bi"]),
    ("Tableau", ["tableau"]),
    ("Data Visualization", ["data visualization", "data visualisation", "data viz"]),
    ("Exploratory Data Analysis", ["exploratory data analysis", "eda"]),
    ("Data Analysis", ["data analysis", "data analytics"]),
    ("SciPy", ["scipy"]),
    ("StatsModels", ["statsmodels"]),
    ("Apache Spark", ["spark", "apache spark"]),
    ("Hadoop", ["hadoop"]),
    ("Hive", ["hive"]),
    ("Airflow", ["airflow", "apache airflow"]),
    ("ETL", ["etl"]),
    ("Looker", ["looker"]),
    ("Snowflake", ["snowflake"]),
    ("BigQuery", ["bigquery", "big query"]),
    ("Redshift", ["redshift", "amazon redshift"]),
    ("SAS", ["sas"]),
    ("SPSS", ["spss"]),
    ("KNIME", ["knime"]),
    ("Alteryx", ["alteryx"]),
    ("SQLAlchemy", ["sqlalchemy"]),
    ("dbt", ["dbt"]),
    # ---- Machine learning / deep learning ----
    ("Machine Learning", ["machine learning", "ml"]),
    ("Deep Learning", ["deep learning", "dl"]),
    ("NLP", ["nlp"]),
    ("Natural Language Processing", ["natural language processing"]),
    ("NLTK", ["nltk"]),
    ("CNN", ["cnn", "convolutional neural network", "convolutional neural networks"]),
    ("RNN", ["rnn", "recurrent neural network"]),
    ("LSTM", ["lstm"]),
    ("GRU", ["gru"]),
    ("Transformers", ["transformer", "transformers"]),
    ("BERT", ["bert"]),
    ("GPT", ["gpt"]),
    ("LLM", ["llm", "llms", "large language model", "large language models"]),
    ("Logistic Regression", ["logistic regression"]),
    ("Linear Regression", ["linear regression"]),
    ("Random Forest", ["random forest"]),
    ("Decision Trees", ["decision tree", "decision trees"]),
    ("SVM", ["svm", "support vector machine", "support vector machines"]),
    ("Naive Bayes", ["naive bayes"]),
    ("K-Means", ["k-means", "kmeans"]),
    ("Clustering", ["clustering"]),
    ("Classification", ["classification"]),
    ("Regression", ["regression"]),
    ("Reinforcement Learning", ["reinforcement learning"]),
    ("Computer Vision", ["computer vision"]),
    ("TensorFlow", ["tensorflow", "tf"]),
    ("Keras", ["keras"]),
    ("PyTorch", ["pytorch", "torch"]),
    ("Scikit-learn", ["scikit-learn", "scikit learn", "scikitlearn", "sklearn"]),
    ("XGBoost", ["xgboost"]),
    ("LightGBM", ["lightgbm"]),
    ("CatBoost", ["catboost"]),
    ("Hugging Face", ["hugging face", "huggingface", "hf"]),
    ("spaCy", ["spacy"]),
    ("Gensim", ["gensim"]),
    ("OpenCV", ["opencv"]),
    ("YOLO", ["yolo"]),
    ("Stable Diffusion", ["stable diffusion"]),
    # ---- Generative AI ----
    ("Generative AI", ["generative ai", "gen ai", "genai"]),
    ("RAG", ["rag", "retrieval augmented generation", "retrieval-augmented generation"]),
    ("Retrieval-Augmented Generation", []),  # canonical alias kept separate; matched via RAG aliases above
    ("LangChain", ["langchain"]),
    ("LlamaIndex", ["llamaindex", "llama index"]),
    ("Prompt Engineering", ["prompt engineering"]),
    ("Embeddings", ["embedding", "embeddings"]),
    ("Vector Databases", ["vector database", "vector databases", "vector db", "vector store"]),
    ("ChromaDB", ["chromadb", "chroma"]),
    ("Pinecone", ["pinecone"]),
    ("Weaviate", ["weaviate"]),
    ("FAISS", ["faiss"]),
    ("Milvus", ["milvus"]),
    ("Qdrant", ["qdrant"]),
    ("LangGraph", ["langgraph"]),
    ("AutoGen", ["autogen"]),
    ("CrewAI", ["crewai"]),
    ("OpenAI", ["openai"]),
    ("Anthropic", ["anthropic"]),
    # ---- Databases ----
    ("MySQL", ["mysql"]),
    ("PostgreSQL", ["postgresql", "postgres", "postgre sql"]),
    ("MongoDB", ["mongodb", "mongo"]),
    ("SQLite", ["sqlite", "sqlite3"]),
    ("Firebase", ["firebase"]),
    ("Redis", ["redis"]),
    ("Cassandra", ["cassandra"]),
    ("DynamoDB", ["dynamodb"]),
    ("Oracle", ["oracle"]),
    ("SQL Server", ["sql server", "mssql", "microsoft sql server"]),
    ("MariaDB", ["mariadb"]),
    ("Neo4j", ["neo4j"]),
    ("Elasticsearch", ["elasticsearch", "elastic search"]),
    ("CouchDB", ["couchdb"]),
    ("Firestore", ["firestore"]),
    # ---- Developer tools / cloud ----
    ("Git", ["git"]),
    ("GitHub", ["github"]),
    ("GitLab", ["gitlab"]),
    ("Bitbucket", ["bitbucket"]),
    ("VS Code", ["vs code", "vscode", "visual studio code"]),
    ("Visual Studio", ["visual studio"]),
    ("Jupyter Notebook", ["jupyter notebook", "jupyter", "ipynb"]),
    ("Google Colab", ["google colab", "colab"]),
    ("Docker", ["docker"]),
    ("Kubernetes", ["kubernetes", "k8s"]),
    ("Postman", ["postman"]),
    ("Linux", ["linux"]),
    ("Unix", ["unix"]),
    ("Jenkins", ["jenkins"]),
    ("CI/CD", ["ci/cd", "cicd", "ci cd"]),
    ("GitHub Actions", ["github actions"]),
    ("Terraform", ["terraform"]),
    ("Ansible", ["ansible"]),
    ("Prometheus", ["prometheus"]),
    ("Grafana", ["grafana"]),
    ("Nginx", ["nginx"]),
    ("Apache", ["apache"]),
    ("AWS", ["aws", "amazon web services"]),
    ("Azure", ["azure", "microsoft azure"]),
    ("GCP", ["gcp", "google cloud platform"]),
    ("Google Cloud", ["google cloud"]),
    ("Heroku", ["heroku"]),
    ("Vercel", ["vercel"]),
    ("Netlify", ["netlify"]),
    ("npm", ["npm"]),
    ("Yarn", ["yarn"]),
    ("pip", ["pip"]),
    ("CMake", ["cmake"]),
    ("Maven", ["maven"]),
    ("Gradle", ["gradle"]),
    ("Celery", ["celery"]),
    ("RabbitMQ", ["rabbitmq"]),
    ("Kafka", ["kafka", "apache kafka"]),
    ("GraphQL", ["graphql"]),  # dup canonical harmless
    # ---- Other technical ----
    ("REST", []),  # folded into REST APIs above; kept harmless
    ("gRPC", ["grpc"]),
    ("Microservices", ["microservices", "micro-services"]),
    ("Agile", ["agile", "scrum", "kanban"]),
    ("DevOps", ["devops"]),
    ("TCP/IP", ["tcp/ip"]),
    ("HTML/CSS", []),  # compound; HTML & CSS matched separately
    ("Machine Learning", []),
]

# ---------------------------------------------------------------------------
# Soft skills + ordinary words that must NOT become "technical skills".
# Used both as a blocklist and as a guard for unknown-token extraction.
# ---------------------------------------------------------------------------
SOFT_SKILLS = {
    "communication", "communicator", "teamwork", "team player", "leadership",
    "problem solving", "problem-solving", "critical thinking", "analytical",
    "time management", "adaptability", "creativity", "collaboration",
    "collaborative", "interpersonal", "negotiation", "presentation",
    "presentation skills", "organization", "organizational", "detail oriented",
    "detail-oriented", "work ethic", "motivated", "self-motivated", "proactive",
    "flexible", "reliable", "hardworking", "quick learner", "fast learner",
    "team player", "multitasking", "multi-tasking", "decision making",
    "emotional intelligence", "conflict resolution", "strategic thinking",
    "customer service", "customer focus", "sales", "marketing", "management",
    "project management", "people management", "mentoring", "coaching",
    "public speaking", "writing", "reading", "listening", "empathy",
    "patience", "integrity", "honesty", "accountability", "initiative",
    "english", "spanish", "french", "german", "hindi", "mandarin", "chinese",
    "language", "languages", "bilingual", "fluent",
}

COMMON_WORDS = {
    # ordinary words the spec explicitly calls out
    "development", "communication", "management", "problem solving",
    "problem-solving", "communication skills",
    # generic resume noise
    "skills", "skill", "technical", "technical skills", "technologies",
    "technology", "tools", "tools and technologies", "frameworks", "libraries",
    "languages", "programming languages", "databases", "database",
    "developer", "engineer", "engineering", "developed", "developing",
    "design", "designer", "build", "built", "building", "experience",
    "experienced", "knowledge", "knowledgeable", "proficient", "proficiency",
    "familiar", "familiarity", "strong", "excellent", "good", "great",
    "ability", "able", "understanding", "understand", "using", "used",
    "use", "worked", "working", "work", "projects", "project", "responsible",
    "responsibilities", "role", "team", "company", "university", "college",
    "course", "coursework", "relevant", "relevant coursework", "certification",
    "certified", "certifications", "and", "or", "with", "in", "on", "at",
    "the", "a", "an", "to", "of", "for", "etc", "including", "such as",
    "various", "other", "others", "misc", "n/a", "na", "none",
}

# Section headings that are NOT skills themselves.
SECTION_HEADERS = {
    "technical skills", "skills", "core competencies", "competencies",
    "technologies", "technical expertise", "expertise", "programming languages",
    "programming", "frameworks", "tools", "tools and technologies",
    "technical proficiencies", "technical proficiency", "tech stack",
    "technologies used", "languages and frameworks", "languages & frameworks",
    "libraries", "libraries and frameworks", "databases", "databases and tools",
    "relevant coursework", "coursework", "relevant courses", "certifications",
    "certifications and training", "education", "experience", "work experience",
    "professional experience", "projects", "personal projects", "summary",
    "profile", "objective", "about me", "contact", "contact information",
    "achievements", "awards", "publications", "languages", "soft skills",
    "hard skills", "key skills", "core skills", "areas of expertise",
    "other", "misc", "additional information", "references",
}

# Category labels inside skill lists (e.g. "Programming Languages: Python, ...").
CATEGORY_LABELS = {
    "programming languages", "programming language", "languages", "language",
    "frameworks", "framework", "libraries", "library", "databases", "database",
    "tools", "tool", "tools and technologies", "technologies", "technology",
    "web technologies", "technical skills", "skills", "other", "others",
    "cloud", "cloud platforms", "devops", "testing", "test frameworks",
    "machine learning", "ai/ml", "ai", "ml", "data", "frontend", "backend",
    "front-end", "back-end", "full stack", "fullstack", "mobile", "web",
    "operating systems", "version control", "methodologies", "concepts",
    "soft skills", "other skills", "additional", "miscellaneous", "certifications",
}

# ---------------------------------------------------------------------------
# Skills-section detection
# ---------------------------------------------------------------------------
SKILL_SECTION_HEADINGS = [
    "technical skills", "technical expertise", "technical proficiencies",
    "technical proficiency", "technical competencies", "skills", "core skills",
    "key skills", "core competencies", "competencies", "technologies",
    "technology stack", "tech stack", "technologies used", "tools and technologies",
    "tools & technologies", "tools and tech", "tools", "programming languages",
    "programming", "frameworks", "frameworks and libraries", "libraries",
    "libraries and frameworks", "databases", "databases and tools", "database",
    "languages and frameworks", "languages & frameworks", "web technologies",
    "software", "software skills", "software tools", "developer tools",
    "relevant coursework", "coursework", "relevant courses", "areas of expertise",
    "expertise", "proficiencies", "hard skills",
]

_SKILL_HEADING_RES = [
    re.compile(r"^\s*(?:#{1,6}\s*)?" + re.escape(h) + r"\s*:?\s*$", re.I)
    for h in SKILL_SECTION_HEADINGS
]
_SKILL_HEADING_INLINE_RES = [
    re.compile(r"^\s*(?:#{1,6}\s*)?" + re.escape(h) + r"\s*:\s*(.+)$", re.I)
    for h in SKILL_SECTION_HEADINGS
]

_GENERIC_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:[A-Z][A-Za-z0-9 &/'+.\-]{0,48})\s*:?\s*$"
)

# Category-prefixed list line anywhere in text: "Programming Languages: ..."
_CATEGORY_LINE_RE = re.compile(
    r"(?im)^[ \t>*\-\u2022]*(?P<label>[A-Za-z][A-Za-z0-9 &/+'\-]{1,40})\s*:\s*(?P<rest>.+)$"
)

# Context triggers introducing a technology list.
_CONTEXT_RE = re.compile(
    r"(?i)(?:"
    r"using|use|used|with|via|in|for|building with|built with|built using|"
    r"developed (?:with|using|in)|developed|implemented (?:with|using)|"
    r"proficient (?:in|with)|proficiency in|familiar with|knowledge of|"
    r"skilled in|skilled with|experienced (?:in|with)|experience (?:in|with)|"
    r"expertise in|strong (?:in|with)|hands-on (?:with|in)|"
    r"technologies|technology stack|tech stack|stack|tools|tooling|frameworks"
    r")\b\s*[:\-\u2013]?\s*(?P<items>[^;\n]+?(?=[.!?](?:\s|$)|[.!?]$|;|\n|$))"
)

# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------
_LIST_SPLIT_RE = re.compile(r"[,;|:\n\t\u2022\u00b7\u2023\u25aa\u25cf\r]+")
_BULLET_PREFIX_RE = re.compile(r"^[ \t>*\-\u2013\u2014\u2022\u00b7]+")
_TRAILING_RE = re.compile(r"[\s.,;:!?()\[\]{}'\"]+$")
_LEADING_RE = re.compile(r"^[\s.,;:!?()\[\]{}'\"]+")
_WS_RE = re.compile(r"\s+")

# Technical signal for UNKNOWN tokens.
_TECH_CHAR_RE = re.compile(r"[+#@.0-9/]|(?<![A-Za-z])-|-(?![A-Za-z])")
_CAMEL_RE = re.compile(r"[a-z][A-Z]")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}\b")

# ---------------------------------------------------------------------------
# Build alias match table once.
# ---------------------------------------------------------------------------
_SINGLE_LETTER = {"c", "r"}          # match case-sensitively
# 'go' is also an English verb; Go-language matching is case-sensitive ('\bGo\b').

_ALIAS_MATCHES: list[tuple[re.Pattern, str, int]] = []   # (pattern, canonical, length)
_KNOWN_LOOKUP: dict[str, str] = {}                        # alias key -> canonical

_BOUND_L = r"(?<![A-Za-z0-9_])"
_BOUND_R = r"(?![A-Za-z0-9_])"


def _alias_key(alias: str) -> str:
    """Normalised key for alias matching (casefold, collapse space, unify -)."""
    a = unicodedata.normalize("NFKC", alias or "").strip().lower()
    a = _WS_RE.sub(" ", a)
    a = a.replace("-", "-")
    return a


def _register(canonical: str, aliases: list[str]) -> None:
    for alias in [canonical, *aliases]:
        a = alias.strip()
        if not a:
            continue
        key = _alias_key(a)
        _KNOWN_LOOKUP.setdefault(key, canonical)
        if len(a) == 1 and a.isalpha() and a.lower() in _SINGLE_LETTER:
            # case-sensitive single letters (C vs C++ vs C#, standalone R)
            pat = re.compile(_BOUND_L + re.escape(a.upper()) + _BOUND_R)
        elif key == "c++":
            # C++ may be written C++17 / C++14 / C++11; don't require non-digit after '+'
            pat = re.compile(_BOUND_L + _esc(a) + r"(?![A-Za-z_])", re.I)
        elif key == "go":
            # 'go' is also an English verb; match Go-language capitalised only.
            pat = re.compile(_BOUND_L + "Go" + _BOUND_R)
        else:
            pat = re.compile(_BOUND_L + _esc(a) + _BOUND_R, re.I)
        _ALIAS_MATCHES.append((pat, canonical, len(a)))


def _esc(alias: str) -> str:
    """re.escape + allow any whitespace between words (line breaks too)."""
    return re.escape(alias).replace("\\ ", "\\s+")


def _build_table() -> None:
    seen = set()
    for canonical, aliases in _REGISTRY:
        if not canonical:
            continue
        key = (canonical, tuple(aliases))
        if key in seen:
            continue
        seen.add(key)
        _register(canonical, aliases)
    # longest alias first so 'C++' beats 'C', 'Node.js' beats 'Node', etc.
    _ALIAS_MATCHES.sort(key=lambda x: x[2], reverse=True)


# drop any empty canonicals
_REGISTRY = [(c, a) for (c, a) in _REGISTRY if c]
_build_table()


def _dedupe_key(name: str) -> str:
    """Genuine-duplicate key. Does NOT merge C/C++, Node/Node.js, React/React.js, NLP/NLTK."""
    s = unicodedata.normalize("NFKC", name or "").casefold().strip()
    s = s.replace("-", "").replace("_", "").replace(" ", "")
    return s


def _clean_token(tok: str) -> str:
    tok = (tok or "").strip()
    tok = _BULLET_PREFIX_RE.sub("", tok)
    tok = _LEADING_RE.sub("", tok)
    tok = _TRAILING_RE.sub("", tok)
    tok = _WS_RE.sub(" ", tok).strip()
    # strip leading connector words
    tok = re.sub(r"(?i)^(?:and|or|including|such as|e\.g\.|i\.e\.|etc)\s+", "", tok).strip()
    return tok


def _is_known(token: str) -> bool:
    return _alias_key(token) in _KNOWN_LOOKUP


def known_canonical(token: str) -> str | None:
    return _KNOWN_LOOKUP.get(_alias_key(token))


def _is_blocked(token_lower: str) -> bool:
    if token_lower in SOFT_SKILLS or token_lower in COMMON_WORDS or token_lower in SECTION_HEADERS:
        return True
    if token_lower in CATEGORY_LABELS:
        return True
    return False


def _has_technical_signal(token: str) -> bool:
    if _TECH_CHAR_RE.search(token):
        return True
    if _CAMEL_RE.search(token):
        return True
    if _ACRONYM_RE.search(token):
        return True
    words = token.split()
    if len(words) >= 2 and any(w[:1].isupper() for w in words):
        return True
    if len(token) >= 2 and token[:1].isupper():
        return True
    return False


def _is_valid_unknown(token: str) -> bool:
    t = token.strip()
    if len(t) < 1 or len(t) > 60:
        return False
    tl = t.lower()
    if _is_blocked(tl):
        return False
    if not re.search(r"[A-Za-z0-9]", t):
        return False
    if tl in SECTION_HEADERS or tl in CATEGORY_LABELS:
        return False
    if _is_known(t):
        return False  # handled by registry
    return _has_technical_signal(t)


def _scan_known(text: str, found: dict, taken: list) -> None:
    """Regex-scan full text for canonical registry aliases; consume spans longest-first."""
    spans = []  # (start, end, canonical)
    for pat, canonical, _len in _ALIAS_MATCHES:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end(), canonical))
    # sort: earliest start first; longest first on ties
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    occupied = []
    for start, end, canonical in spans:
        if any(start < o_end and end > o_start for o_start, o_end in occupied):
            continue
        occupied.append((start, end))
        key = _dedupe_key(canonical)
        if key not in found:
            found[key] = canonical


def _add(found: dict, name: str) -> None:
    name = _clean_token(name)
    if not name:
        return
    # prefer canonical for known
    canonical = known_canonical(name) or name
    key = _dedupe_key(canonical)
    if key not in found:
        found[key] = canonical


def _tokenize_list(block: str) -> list[str]:
    """Split a skill list on commas/pipes/bullets/semicolons/newlines + slashes (when safe)."""
    # Protect known slash-compounds so 'CI/CD' / 'C/C++' / 'TCP/IP' are not split.
    protected = block
    protect_keys = ["CI/CD", "C/C++", "TCP/IP", "HTML/CSS", "CSS/HTML", "PL/SQL", "T-SQL",
                    "C#", "F#", "C++", "A/B", "I/O", "R&D", "Research and Development"]
    protect_keys += [c for (c, _a) in _REGISTRY if "/" in c]
    sentinels = {}
    for i, k in enumerate(sorted(set(protect_keys), key=len, reverse=True)):
        token = f"\x00{i}\x00"
        sentinels[token] = k
        protected = re.sub(re.escape(k), token, protected, flags=re.I)
    raw_tokens = _LIST_SPLIT_RE.split(protected)
    out = []
    for tok in raw_tokens:
        for k, v in sentinels.items():
            tok = tok.replace(k, v)
        # slash as separator for non-protected tokens
        subs = tok.split("/") if ("/" in tok and known_canonical(tok.strip()) is None) else [tok]
        for s in subs:
            c = _clean_token(s)
            if c:
                out.append(c)
    return out


def _extract_from_skills_sections(text: str, found: dict) -> None:
    lines = text.splitlines()
    n = len(lines)
    in_skills = False
    block: list[str] = []

    def flush() -> None:
        if block:
            _ingest_list("\n".join(block), found)
            block.clear()

    for i, line in enumerate(lines):
        stripped = line.strip()
        # inline "Heading: content"
        matched_inline = False
        for rx in _SKILL_HEADING_INLINE_RES:
            m = rx.match(stripped)
            if m:
                flush()
                _ingest_list(m.group(1), found)
                matched_inline = True
                break
        if matched_inline:
            in_skills = True
            continue
        # pure heading line
        if any(rx.match(stripped) for rx in _SKILL_HEADING_RES):
            flush()
            in_skills = True
            continue
        # generic heading ends the skills section (unless it IS a skills heading)
        if in_skills and stripped and _GENERIC_HEADING_RE.match(stripped) and stripped.endswith(":"):
            flush()
            in_skills = False
            continue
        if in_skills and stripped and _is_section_break(stripped, lines, i):
            flush()
            in_skills = False
        if in_skills and stripped:
            block.append(stripped)
    flush()


def _is_section_break(stripped: str, lines: list[str], i: int) -> bool:
    """Heuristic: a short standalone capitalised line (no list punctuation) after content ends a section."""
    if not stripped:
        return False
    if len(stripped) > 48 or any(ch in stripped for ch in ",;|"):
        return False
    if stripped.startswith(("-", "*", "\u2022", "•")):
        return False
    # a skills sub-heading ("Programming Languages:", "Frameworks:", ...) does not end a skills section
    for rx in _SKILL_HEADING_RES + _SKILL_HEADING_INLINE_RES:
        if rx.match(stripped):
            return False
    low = stripped.lower().rstrip(":")
    # a clearly different section title ends the skills section
    if low in SECTION_HEADERS and low not in CATEGORY_LABELS and low not in {h.lower() for h in SKILL_SECTION_HEADINGS}:
        return True
    # a short standalone capitalised non-skill title ends it (e.g. "Experience", "Projects", "Education", "Soft Skills")
    if stripped.endswith(":") is False and stripped[:1].isupper() and len(stripped.split()) <= 4 \
            and not known_canonical(stripped) and not _is_known(stripped):
        # don't break on plain lowercase list items; require title-case/upper style
        if stripped == stripped.title() or stripped.isupper() or stripped.lower() in SECTION_HEADERS:
            return True
    return False


def _ingest_list(content: str, found: dict) -> None:
    # known multiword skills first (e.g. "Machine\nLearning" across a break)
    _scan_known(content, found, [])
    for tok in _tokenize_list(content):
        tl = tok.lower()
        if not tok or _is_blocked(tl):
            continue
        if tl in CATEGORY_LABELS or tl in SECTION_HEADERS:
            continue
        if _is_known(tok):
            _add(found, known_canonical(tok) or tok)
        elif _is_valid_unknown(tok) and not _is_piece_of_known(tok, content):
            _add(found, tok)


def _is_piece_of_known(token: str, content: str) -> bool:
    """True if token is merely a word inside a longer known match in content."""
    tl = token.strip().lower()
    if not tl:
        return True
    # find known canonicals present in content; check token is a constituent word
    probe: dict = {}
    _scan_known(content, probe, [])
    for canon in probe.values():
        words = re.findall(r"[A-Za-z0-9]+", canon.lower())
        if len(words) >= 2 and tl in words:
            return True
    return False


def _extract_category_lines(text: str, found: dict) -> None:
    """'Category: a, b, c' lists anywhere in the document."""
    for m in _CATEGORY_LINE_RE.finditer(text):
        label = m.group("label").strip().lower().strip("*").strip()
        rest = m.group("rest").strip()
        if not rest:
            continue
        # Only ingest when the label itself signals a skills/category list OR
        # rest clearly contains known technical skills. Avoid hijacking prose.
        if label in CATEGORY_LABELS or _is_known(label):
            _ingest_list(rest, found)


def _extract_context(text: str, found: dict) -> None:
    for m in _CONTEXT_RE.finditer(text):
        items = m.group("items")
        # split list portion
        for tok in _tokenize_list(items):
            tl = tok.lower()
            if not tok or _is_blocked(tl):
                continue
            if _is_known(tok):
                _add(found, known_canonical(tok) or tok)
            # unknowns NOT added from loose prose context (precision over recall)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def skill_aliases(name: str) -> list[str]:
    """Return every known alias for a canonical skill (empty when unknown).

    Used by the Knowledge Gap Detector for hybrid (semantic + keyword)
    evidence retrieval: "RAG" must also match "retrieval augmented
    generation" in a resume, without hardcoding the alias list there.
    """
    key = _dedupe_key(name)
    aliases = {alias for alias, canonical in _KNOWN_LOOKUP.items() if _dedupe_key(canonical) == key}
    return sorted(aliases, key=len, reverse=True)


def extract_skills(text: str) -> list[str]:
    """Return ordered list of technical skills found in ``text``.

    Every returned skill has literal evidence in the input. Order: discovery
    order with registry-known skills first as encountered; duplicates removed.
    """
    if not text:
        return []
    # Repair hyphenated line breaks ("Scikit-\nlearn" -> "Scikit-learn") without
    # touching genuine hyphens; PDFs often split words across lines.
    pre = re.sub(r"(\w)[ \t]*-[ \t]*\n[ \t]*(\w)", r"\1-\2", text)
    # Re-join simple word splits across lines inside otherwise-broken lists.
    pre = re.sub(r"\n([ \t]*,)", r"\1", pre)
    cleaned = clean_text(pre)
    if not cleaned:
        return []

    found: dict[str, str] = {}

    # 1) canonical registry scan over the FULL cleaned text
    _scan_known(cleaned, found, [])

    # 2) explicit skills sections + category lists
    _extract_from_skills_sections(cleaned, found)
    _extract_category_lines(cleaned, found)

    # 3) context-aware lists (known technologies introduced by triggers)
    _extract_context(cleaned, found)

    # registry scan already applied boundaries; final safety filter on outputs
    result = []
    seen = set()
    for name in found.values():
        key = _dedupe_key(name)
        if key in seen:
            continue
        seen.add(key)
        result.append(name)
    return result
