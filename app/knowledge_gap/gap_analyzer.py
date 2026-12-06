"""Evidence-based skill classification and readiness scoring.

The status of every requirement is derived from what the retrieved passages
actually show, never from assumptions:

* **Strong evidence** - the skill appears in a practical context: a project,
  work experience, implementation or clearly described application.
* **Partial evidence** - the skill is listed or mentioned, but no concrete
  implementation was retrieved (or only ecosystem support was found).
* **Needs verification** - only related material was found; the skill itself
  is not explicitly demonstrated.
* **Not demonstrated** - nothing relevant was found in the available
  documents. This deliberately does NOT mean the candidate lacks the skill;
  the UI says it is "not demonstrated in the available documents" and invites
  additional evidence.

A skill that is explicitly listed can never be classified as "not
demonstrated" just because a detailed explanation was not retrieved. Every
evidence summary is built from the retrieved text (short, section-aware
sentences) - never from invented project details. Header/contact material is
excluded upstream at chunking time.

When the LLM is configured it refines the human-readable explanation fields
(and may adjust a status within the evidence-backed bounds). It can never mark
a skill as strong when no direct evidence was retrieved.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from app.knowledge_gap.evidence_retriever import EvidenceHit
from app.knowledge_gap.llm import ai_configured, llm_json
from app.knowledge_gap.preprocessing import (
    aliases_for_skill,
    contains_alias,
    normalize_skill,
    split_sentences,
)
from app.knowledge_gap.requirement_analyzer import Requirement
from app.models.knowledge_gap import (
    IMPORTANCE_REQUIRED,
    SKILL_STATUSES,
    STATUS_LABELS,
    STATUS_NEEDS_VERIFICATION,
    STATUS_NOT_DEMONSTRATED,
    STATUS_PARTIAL,
    STATUS_STRONG,
)

_PRACTICAL_SECTIONS = {
    "experience", "projects", "project", "implementation", "achievements",
    "responsibilities", "work experience", "employment", "technical implementation",
}
_LIST_SECTIONS = {"skills", "technical skills", "tools", "technologies", "competencies"}

_ACTION_VERBS = re.compile(
    r"\b(built|build|developed|implemented|designed|created|trained|deployed|"
    r"evaluated|optimised|optimized|engineered|led|improved|automated|integrated|"
    r"migrated|analy[sz]ed|modell?ed|fine-tuned|architected|maintained|scaled|"
    r"building|shipped|wrote|written|used|using|leveraged|applied)\b",
    re.I,
)

# Well-known language -> library/framework relationships. Used ONLY to recognise
# supporting practical evidence for a language that is merely listed (e.g.
# Flask backend work supports Python). It never creates evidence on its own:
# the supporting technology must appear in a retrieved passage.
_ECOSYSTEM = {
    "python": ["flask", "django", "fastapi", "pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "keras", "sqlalchemy", "streamlit"],
    "javascript": ["react", "node.js", "express.js", "vue.js", "angular", "next.js", "jquery"],
    "typescript": ["react", "angular", "next.js", "nestjs"],
    "java": ["spring", "spring boot", "hibernate", "maven", "gradle"],
    "c#": [".net", "asp.net", "entity framework"],
    "php": ["laravel", "symfony"],
    "ruby": ["ruby on rails"],
    "go": ["gin", "gorm"],
}

# Concept -> core methods/technologies that demonstrate it. Unlike a language's
# frameworks, these ARE the concept: a project that trains classifiers and
# evaluates precision/recall genuinely demonstrates machine learning even when
# the umbrella term is not written. Only practical passages count.
_CONCEPT_SUPPORT = {
    "machine learning": ["scikit-learn", "classification", "regression", "random forest", "xgboost", "svm", "clustering", "cross-validation", "precision", "recall", "f1-score", "model evaluation", "train_test_split"],
    "deep learning": ["neural network", "pytorch", "tensorflow", "keras", "cnn", "rnn", "lstm", "transformer", "backpropagation", "epoch"],
    "rag": ["retrieval", "chunking", "embedding", "vector database", "hybrid search", "chromadb", "langchain", "retriever"],
    "embeddings": ["sentence-transformers", "vector", "semantic search"],
    "vector databases": ["chromadb", "faiss", "pinecone", "qdrant", "weaviate", "milvus"],
    "natural language processing": ["nltk", "spacy", "tokenization", "text classification"],
    "rest apis": ["endpoint", "http method", "json response", "api route"],
}

_CONTACT_RE = re.compile(
    r"(@\S+\.\w{2,}|https?://\S+|www\.\S+|linkedin\.com\S*|github\.com\S*|\+?\d[\d\s\-().]{7,}\d)",
    re.I,
)
_BULLET_RE = re.compile(r"^[\s>*\-–—•·▪]+")

_STATUS_SCORE = {
    STATUS_STRONG: 1.0,
    STATUS_PARTIAL: 0.55,
    STATUS_NEEDS_VERIFICATION: 0.3,
    STATUS_NOT_DEMONSTRATED: 0.0,
}

_SUMMARY_MAX_WORDS = 35


@dataclass
class SkillAssessment:
    requirement: Requirement
    status: str
    score: float
    evidence: list[EvidenceHit] = field(default_factory=list)
    evidence_summary: str = ""
    gap_reason: str = ""
    why_it_matters: str = ""
    learn_recommendation: str = ""

    @property
    def skill(self) -> str:
        return self.requirement.skill

    @property
    def label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    @property
    def is_gap(self) -> bool:
        return self.status != STATUS_STRONG

    def source_refs(self, limit: int = 2) -> list[dict]:
        """Small, de-duplicated source references (document + page)."""
        refs: list[dict] = []
        seen: set[tuple] = set()
        for hit in self.evidence:
            key = (hit.document_id, hit.document_name, hit.page_number)
            if key in seen:
                continue
            seen.add(key)
            refs.append({
                "document_id": hit.document_id,
                "document_name": _short_doc_name(hit.document_name),
                "document_type": hit.document_type,
                "page_number": hit.page_number,
            })
            if len(refs) >= limit:
                break
        return refs


def assess_skills(
    requirements: list[Requirement],
    evidence_map: dict[str, list[EvidenceHit]],
    *,
    ai_service=None,
    role_title: str = "",
    jd_text: str = "",
) -> list[SkillAssessment]:
    assessments = [_assess_one(req, evidence_map.get(req.key(), []), role_title=role_title) for req in requirements]
    if ai_configured(ai_service) and assessments:
        _llm_refine(ai_service, assessments, role_title=role_title, jd_text=jd_text)
    return assessments


def readiness_score(assessments: list[SkillAssessment]) -> float:
    """Weighted 0-100 estimate from evidence statuses (not a hiring probability)."""
    weighted = 0.0
    total = 0.0
    for a in assessments:
        weight = 1.0 if a.requirement.importance == IMPORTANCE_REQUIRED else 0.5
        weighted += weight * _STATUS_SCORE.get(a.status, 0.0)
        total += weight
    if total <= 0:
        return 0.0
    return round(100.0 * weighted / total, 1)


def status_counts(assessments: list[SkillAssessment]) -> dict[str, int]:
    counts = {status: 0 for status in SKILL_STATUSES}
    for a in assessments:
        counts[a.status] = counts.get(a.status, 0) + 1
    return counts


def priority_learning_areas(assessments: list[SkillAssessment], limit: int = 5) -> list[SkillAssessment]:
    gaps = [a for a in assessments if a.is_gap]
    gaps.sort(key=lambda a: (
        0 if a.requirement.importance == IMPORTANCE_REQUIRED else 1,
        _STATUS_SCORE.get(a.status, 0.0),
        a.skill.casefold(),
    ))
    return gaps[:limit]


# ---------------------------------------------------------------------------
# Deterministic classification
# ---------------------------------------------------------------------------
@dataclass
class _HitContext:
    hit: EvidenceHit
    sentence: str
    practical: bool
    listed: bool


def _assess_one(req: Requirement, hits: list[EvidenceHit], *, role_title: str) -> SkillAssessment:
    hits = sorted(hits, key=lambda h: h.similarity, reverse=True)
    max_sim = max((h.similarity for h in hits), default=0.0)

    contexts = [_context(req, hit) for hit in hits]
    direct = [c for c in contexts if _direct_mention(req, c.hit.text)]
    practical = [c for c in direct if c.practical]
    listed = [c for c in direct if not c.practical]
    if practical:
        concept_practical, concept_listed = [], []
    else:
        concept_practical = _support_terms(req, contexts, _CONCEPT_SUPPORT, practical_only=True)
        concept_listed = concept_practical or _support_terms(req, contexts, _CONCEPT_SUPPORT)
    concept_support = concept_practical or concept_listed
    ecosystem = _support_terms(req, contexts, _ECOSYSTEM) if direct and not practical and not concept_support else []

    if not hits:
        status = STATUS_NOT_DEMONSTRATED
    elif practical:
        status = STATUS_STRONG
    elif direct:
        status = STATUS_PARTIAL
    elif concept_practical:
        # Practical use of the concept's core methods (e.g. classifiers +
        # precision/recall) is real evidence even without the umbrella term.
        status = STATUS_STRONG
    elif concept_listed:
        status = STATUS_PARTIAL
    elif max_sim >= 0.35:
        status = STATUS_NEEDS_VERIFICATION
    else:
        status = STATUS_NOT_DEMONSTRATED

    evidence_summary = _evidence_summary(
        req, status, practical=practical, listed=listed,
        concept_support=concept_support, supporting=ecosystem,
    )
    assessment = SkillAssessment(
        requirement=req,
        status=status,
        score=_STATUS_SCORE.get(status, 0.0),
        evidence=hits,
        evidence_summary=evidence_summary,
        gap_reason=_gap_reason(req, status, max_sim),
        why_it_matters=req.why_it_matters or _default_why(req, role_title),
        learn_recommendation=_learn_recommendation(req, status),
    )
    return assessment


def _context(req: Requirement, hit: EvidenceHit) -> _HitContext:
    aliases = aliases_for_skill(req.skill) if req.kind in {"skill", "soft"} else []
    sentence = _best_sentence(hit.text, aliases)
    section = (hit.section or "").lower()
    practical = section in _PRACTICAL_SECTIONS or bool(_ACTION_VERBS.search(sentence))
    listed = section in _LIST_SECTIONS or _looks_like_list(sentence)
    return _HitContext(hit=hit, sentence=sentence, practical=practical, listed=listed)


def _best_sentence(text: str, aliases: list[str]) -> str:
    """Return the most informative sentence of *text* (mention first)."""
    sentences = [s for s in split_sentences(text) if s.strip()]
    if not sentences:
        return ""
    scored: list[tuple[float, str]] = []
    for sentence in sentences:
        clean = _clean_sentence(sentence)
        if len(clean) < 12:
            continue
        score = 0.0
        if aliases and contains_alias(clean, aliases):
            score += 3.0
        if _ACTION_VERBS.search(clean):
            score += 1.5
        if re.search(r"\b(project|internship|experience|developed|implemented|built)\b", clean, re.I):
            score += 1.0
        # Long raw paragraphs are less useful than focused sentences.
        score -= max(0.0, (len(clean) - 220) / 220.0)
        scored.append((score, clean))
    if not scored:
        return _clean_sentence(sentences[0])[:220]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def _clean_sentence(sentence: str) -> str:
    text = _BULLET_RE.sub("", (sentence or "").strip())
    text = _CONTACT_RE.sub("", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" -–—:;")


def _looks_like_list(sentence: str) -> bool:
    if not sentence:
        return False
    if len(sentence.split()) > 18:
        return False
    return sentence.count(",") >= 2


def _direct_mention(req: Requirement, text: str) -> bool:
    if req.kind in {"skill", "soft"}:
        return contains_alias(text, aliases_for_skill(req.skill))
    return bool(re.search(r"(?:years?|degree|bachelor|master|internship|university)", text or "", re.I))


def _support_terms(req: Requirement, contexts: list[_HitContext], mapping: dict[str, list[str]],
                   *, practical_only: bool = False) -> list[str]:
    """Find supporting technologies for *req* from a taxonomy map."""
    if req.kind != "skill":
        return []
    related: list[str] = []
    for key, terms in mapping.items():
        if contains_alias(req.skill, [key]):
            related.extend(t for t in terms if t not in related)
    if not related:
        return []
    found: list[str] = []
    # Practical passages first so a list mention cannot outrank real use.
    ordered = sorted(contexts, key=lambda c: c.practical, reverse=True)
    for ctx in ordered:
        if practical_only and not ctx.practical:
            continue
        low = ctx.hit.text.lower()
        for tech in related:
            if tech not in found and contains_alias(low, [tech]):
                found.append(tech)
    return found[:3]


# ---------------------------------------------------------------------------
# Short evidence summaries (20-35 words, grounded in retrieved text)
# ---------------------------------------------------------------------------
def _evidence_summary(
    req: Requirement,
    status: str,
    *,
    practical: list[_HitContext],
    listed: list[_HitContext],
    concept_support: list[str],
    supporting: list[str],
) -> str:
    skill = req.skill
    if status == STATUS_NOT_DEMONSTRATED:
        return "No relevant evidence was found in the uploaded documents."
    if status == STATUS_NEEDS_VERIFICATION:
        return _trim_words(
            f"{skill} is not explicitly mentioned. Related material was found, but it does not "
            "clearly demonstrate the skill, so it needs verification.",
        )
    parts: list[str] = []
    if listed and req.kind not in {"experience", "education"}:
        where = _section_label(listed[0].hit.section)
        parts.append(f"{skill} is listed in {where}." if where else f"{skill} is listed as a skill.")
    if practical:
        phrase = _verb_phrase(practical[0].sentence, skill)
        if phrase:
            parts.append(f"Practical evidence: {phrase}.")
    elif req.kind in {"experience", "education"} and listed:
        where = _section_label(listed[0].hit.section)
        parts.append(f"Mentioned in the {where} section." if where else "Mentioned in the uploaded documents.")
    if supporting:
        parts.append(f"{_join_terms(supporting)} experience provides supporting practical evidence.")
    if concept_support:
        parts.append(f"Project evidence covers {_join_terms(concept_support)}.")
    if not practical and not supporting and not concept_support:
        parts.append("No concrete implementation was retrieved.")
    summary = " ".join(parts) or f"{skill} is mentioned in the uploaded documents."
    return _trim_words(summary, _SUMMARY_MAX_WORDS)


def _join_terms(terms: list[str]) -> str:
    cleaned = [normalize_skill(t) for t in terms if t]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    return ", ".join(cleaned[:-1]) + " and " + cleaned[-1]


def _verb_phrase(sentence: str, skill: str) -> str:
    """Turn a résumé bullet into a short grounded phrase (no invention)."""
    text = _clean_sentence(sentence)
    if not text:
        return ""
    # Drop a leading document/company heading such as "Acme Corp | " or
    # "Acme Corp - " (a spaced dash only: "sentence-transformers" is a word).
    text = re.sub(r"^[A-Z][\w&.,' ]{2,40}\s*(?:\||[-–—]\s+)\s*", "", text)
    words = text.split()
    # A bare title/list ("RAG Document Assistant") is quoted as a reference.
    if len(words) <= 8 and not _ACTION_VERBS.search(text):
        return f"“{text.rstrip(' .;:')}”"
    if len(words) > 16:
        text = " ".join(words[:16]).rstrip(",;:.") + "…"
    text = text.rstrip(" .;:,")
    if not text:
        return ""
    # Only lowercase a leading action verb ("Built ..." -> "built ...");
    # noun phrases keep their original casing ("Python developer ...").
    first = text.split(" ", 1)[0]
    if re.fullmatch(
        r"(?i)(built|developed|implemented|designed|created|trained|deployed|"
        r"evaluated|optimis\w*|optimiz\w*|engineered|led|improved|automated|"
        r"integrated|migrated|analy[sz]ed|modell?ed|fine-tuned|architected|"
        r"maintained|scaled|containeris\w*|containeriz\w*|wrote|written|used|leveraged|applied)",
        first,
    ):
        text = first.lower() + text[len(first):]
    return text


def _section_label(section: str | None) -> str:
    if not section:
        return ""
    return section.replace("_", " ").strip()


def _trim_words(text: str, limit: int = _SUMMARY_MAX_WORDS) -> str:
    words = (text or "").split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]).rstrip(",;:.") + "…"


def _short_doc_name(name: str) -> str:
    base = (name or "Document").rsplit("/", 1)[-1]
    return base if len(base) <= 42 else base[:39] + "…"


# ---------------------------------------------------------------------------
# Gap narrative
# ---------------------------------------------------------------------------
def _gap_reason(req: Requirement, status: str, max_sim: float) -> str:
    if status == STATUS_STRONG:
        return f"{req.skill} is demonstrated by the retrieved evidence."
    if status == STATUS_PARTIAL:
        return (
            f"{req.skill} is mentioned, but there is no retrieved example showing how deeply it was applied. "
            "Prepare a concrete example with the problem, your implementation and the outcome."
        )
    if status == STATUS_NEEDS_VERIFICATION:
        return (
            f"Only related material was found for {req.skill} (similarity {max_sim:.2f}). "
            "There is no explicit example of using it, so it needs verification."
        )
    return (
        f"{req.skill} was not found in the available documents. This does not necessarily mean you do not know it - "
        "it is simply not demonstrated by the uploaded material. Add a project report or note as supporting evidence "
        "if you have used it."
    )


def _default_why(req: Requirement, role_title: str) -> str:
    role = role_title or "the target role"
    if req.importance == IMPORTANCE_REQUIRED:
        return f"The job description lists {req.skill} as a required capability for {role}."
    return f"The job description lists {req.skill} as a preferred capability for {role}."


def _learn_recommendation(req: Requirement, status: str) -> str:
    if status == STATUS_STRONG:
        return f"Keep {req.skill} fresh: be ready to explain trade-offs and a concrete project."
    if status == STATUS_PARTIAL:
        return f"Deepen {req.skill}: build one small concrete example and be ready to explain design decisions."
    if status == STATUS_NEEDS_VERIFICATION:
        return f"Make {req.skill} explicit: prepare a concrete example, its outcome and the concepts behind it."
    return f"Learn the fundamentals of {req.skill}, then apply them in a small project you can discuss."


# ---------------------------------------------------------------------------
# LLM refinement (narratives only; status stays evidence-bounded)
# ---------------------------------------------------------------------------
_EVIDENCE_BATCH = 10
_EVIDENCE_MAX_PARALLEL = 3


def _llm_refine(ai_service, assessments: list[SkillAssessment], *, role_title: str, jd_text: str) -> None:
    """Refine explanations with the LLM in a few parallel, bounded batches."""
    if not assessments:
        return
    batches = [assessments[i:i + _EVIDENCE_BATCH] for i in range(0, len(assessments), _EVIDENCE_BATCH)]
    if len(batches) == 1:
        _refine_batch(ai_service, batches[0], role_title=role_title, jd_text=jd_text)
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(_EVIDENCE_MAX_PARALLEL, len(batches))) as pool:
        list(pool.map(
            lambda batch: _refine_batch(ai_service, batch, role_title=role_title, jd_text=jd_text),
            batches,
        ))


def _refine_batch(ai_service, batch: list[SkillAssessment], *, role_title: str, jd_text: str) -> None:
    payload = llm_json(ai_service, "gap.evidence_analysis", {
        "role_title": role_title or "(not provided)",
        "job_description_excerpt": (jd_text or "")[:2500],
        "items": json.dumps(_items_context(batch), ensure_ascii=False),
    }, temperature=0.1, max_tokens=1800)
    if not payload:
        return
    items = payload.get("assessments")
    if not isinstance(items, list):
        return
    by_key = {a.requirement.key(): a for a in batch}
    for item in items:
        if not isinstance(item, dict):
            continue
        key = normalize_skill(str(item.get("skill") or "")).casefold()
        assessment = by_key.get(key)
        if assessment is None:
            continue
        has_direct = any(_direct_mention(assessment.requirement, h.text) for h in assessment.evidence)
        has_any = bool(assessment.evidence)
        status = str(item.get("status") or "").strip().lower()
        if status in SKILL_STATUSES and has_direct and status != STATUS_STRONG:
            # Downgrades/refinements are allowed; "strong" requires direct evidence.
            assessment.status = status
            assessment.score = _STATUS_SCORE.get(status, assessment.score)
        elif status == STATUS_STRONG and assessment.status == STATUS_STRONG:
            pass
        elif not has_any:
            assessment.status = STATUS_NOT_DEMONSTRATED
            assessment.score = 0.0
        for field_name in ("gap_reason", "why_it_matters", "learn_recommendation"):
            value = str(item.get(field_name) or "").strip()
            if value:
                setattr(assessment, field_name, value[:2000])


def _items_context(batch: list[SkillAssessment]) -> list[dict]:
    out = []
    for a in batch:
        out.append({
            "skill": a.skill,
            "category": a.requirement.category,
            "importance": a.requirement.importance,
            "kind": a.requirement.kind,
            "status": a.status,
            "evidence": [
                {
                    "document": h.document_name,
                    "page": h.page_number,
                    "section": h.section,
                    "similarity": round(float(h.similarity or 0), 3),
                    "text": re.sub(r"\s+", " ", h.text)[:500],
                }
                for h in a.evidence[:4]
            ],
        })
    return out
