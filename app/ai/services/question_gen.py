"""Dynamic AI interview question generation (Phase 2).

``generate_questions`` asks NVIDIA NIM for a JSON array of questions,
validates/dedupes the result, and returns normalised question dicts.
The orchestration layer (``app.services.interview_service``) owns
persistence and the question-bank fallback; this module owns only the
AI contract: prompt assembly, structured call, and validation.

**Job-description specificity.** The orchestration layer builds a
JD-primary context (see ``app.services.candidate_context``); this module
forwards it unchanged. Validation never strips role information and never
invents any. Coding/LeetCode-style questions are first-class: they keep
problem title, statement, input/output description, constraints, examples,
expected approach and difficulty, both rendered into ``question`` and kept
as a structured ``coding_problem`` object — the original schema keys are
preserved and all returned questions are still validated and deduped.

The existing structured response format expected by the application is
unchanged: ``question, category, difficulty, skill, expected_concepts,
reason, question_type, evaluation_focus`` (plus optional extra keys which
older callers simply ignore).
"""
from __future__ import annotations

import logging

from app.ai.exceptions import AIProviderError, AIValidationError

logger = logging.getLogger(__name__)

QUESTION_TYPES = [
    # original vocabulary (preserved)
    "conceptual", "applied", "scenario", "behavioral", "hr",
    "practical", "problem_solving",
    # JD-specific / technical additions (backward compatible: callers that
    # validate against the original list ignore unknown extras; nothing
    # previously emitted by the app changes)
    "coding", "leetcode", "complexity_analysis", "system_design",
    "sql", "database", "debugging", "case_study", "design", "oop",
    "os", "networking", "api", "testing", "domain_specific",
]
_DIFFICULTY_MAP = {
    "easy": "beginner", "beginner": "beginner", "junior": "beginner",
    "medium": "standard", "standard": "standard", "normal": "standard", "intermediate": "standard",
    "hard": "challenging", "challenging": "challenging", "difficult": "challenging",
    "advanced": "challenging",
}
# Coding-problem difficulty labels (LeetCode-style), kept separate from the
# interview-track difficulty mapping above.
_CODING_DIFFICULTY_MAP = {
    "easy": "Easy", "beginner": "Easy", "junior": "Easy",
    "medium": "Medium", "standard": "Medium", "intermediate": "Medium", "normal": "Medium",
    "hard": "Hard", "challenging": "Hard", "advanced": "Hard", "difficult": "Hard",
}
_VALID_DIFFICULTY = {"beginner", "standard", "challenging"}
_VALID_CATEGORIES = {"technical", "behavioral", "hr", "mixed"}
_MAX_QUESTION_CHARS = 4000  # raised from 500: coding problems need room
_MAX_ITEMS_FROM_MODEL = 20
_MAX_FIELD_CHARS = 1500

# question_type aliases -> canonical (harmless formatting differences)
_QUESTION_TYPE_ALIASES = {
    "coding_problem": "coding",
    "code": "coding",
    "programming": "coding",
    "leetcode_style": "leetcode",
    "leetcode-style": "leetcode",
    "algorithm": "problem_solving",
    "algorithms": "problem_solving",
    "dsa": "problem_solving",
    "complexity": "complexity_analysis",
    "time_complexity": "complexity_analysis",
    "space_complexity": "complexity_analysis",
    "oop": "oop",
    "object_oriented": "oop",
    "sql_query": "sql",
    "query": "sql",
    "rest": "api",
    "api_design": "api",
    "system-design": "system_design",
    "design_case_study": "case_study",
}
# question_types that represent an actual coding problem.
CODING_QUESTION_TYPES = {"coding", "leetcode"}


from app.nlp.preprocessing import dedupe_key as normalize_text  # compatibility alias


def _as_str_list(value) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def _clean_field(value, limit: int = _MAX_FIELD_CHARS) -> str:
    return str(value or "").strip()[:limit]


def _looks_like_single_question(item: dict) -> bool:
    """True when a bare object is a question rather than a wrapper."""
    q = item.get("question")
    q_text = (q or "").strip() if isinstance(q, str) else q
    return bool(
        q_text
        or item.get("problem_statement")
        or item.get("problem_title")
        or item.get("coding_problem")
    )


def _norm_question_type(qtype, cat: str) -> str:
    q = str(qtype or "").strip().lower().replace(" ", "_").replace("-", "_")
    q = _QUESTION_TYPE_ALIASES.get(q, q)
    if q not in QUESTION_TYPES:
        # original fallback preserved: applied for technical, else the track
        q = "applied" if cat == "technical" else cat
    return q


def _extract_coding_problem(item: dict, question: str, difficulty_level: str) -> dict | None:
    """Build a structured coding-problem object from model output (nothing invented).

    Accepts either a nested ``coding_problem`` object or flat optional keys
    (``problem_title``, ``problem_statement``, ``input_description``,
    ``output_description``, ``constraints``, ``examples``,
    ``expected_approach``, ``difficulty_level``). Only fields the model
    actually returned are included; missing pieces are not fabricated.
    """
    src = item.get("coding_problem") if isinstance(item.get("coding_problem"), dict) else {}

    def pick(*keys, default=""):
        for k in keys:
            v = src.get(k, item.get(k))
            if v is not None and (not isinstance(v, str) or v.strip()):
                return v
        return default

    title = _clean_field(pick("problem_title", "title", "name"), 200)
    statement = _clean_field(pick("problem_statement", "statement", "description", "problem", default=question))
    input_desc = _clean_field(pick("input_description", "input", "inputs"), 800)
    output_desc = _clean_field(pick("output_description", "output", "outputs", "expected_output"), 800)
    constraints = _as_str_list(pick("constraints", default=[])) or (
        [_clean_field(pick("constraints_text", "constraints_text_raw"), 800)] if pick("constraints_text", "constraints_text_raw") else []
    )
    constraints = [c[:500] for c in constraints][:12]
    examples_raw = pick("examples", default=[])
    examples: list[dict] = []
    if isinstance(examples_raw, list):
        for ex in examples_raw[:8]:
            if isinstance(ex, dict):
                examples.append({
                    "input": _clean_field(ex.get("input"), 400),
                    "output": _clean_field(ex.get("output"), 400),
                    "explanation": _clean_field(ex.get("explanation", ex.get("note")), 400),
                })
            elif isinstance(ex, str) and ex.strip():
                examples.append({"input": "", "output": "", "explanation": ex.strip()[:400]})
    elif isinstance(examples_raw, str) and examples_raw.strip():
        examples.append({"input": "", "output": "", "explanation": examples_raw.strip()[:400]})
    approach = _clean_field(pick("expected_approach", "approach", "concepts_tested", "concepts"), 800)
    concepts = _as_str_list(pick("concepts", default=[]))[:10]
    lvl_raw = str(pick("difficulty_level", "difficulty", default=difficulty_level) or difficulty_level).strip().lower()
    lvl = _CODING_DIFFICULTY_MAP.get(lvl_raw, difficulty_level if difficulty_level in ("Easy", "Medium", "Hard") else "Medium")

    problem = {
        "problem_title": title,
        "problem_statement": statement,
        "input_description": input_desc,
        "output_description": output_desc,
        "constraints": constraints,
        "examples": examples,
        "expected_approach": approach,
        "difficulty_level": lvl,
    }
    if concepts:
        problem["concepts"] = concepts
    # Only treat as a structured coding problem when we have at least a
    # statement; the plain `question` string remains valid regardless.
    if not problem["problem_statement"]:
        problem["problem_statement"] = question
    return problem


def _render_coding_question(problem: dict) -> str:
    """Render a structured coding problem into readable question text."""
    lines: list[str] = []
    if problem.get("problem_title"):
        lines.append(str(problem["problem_title"]))
        lines.append("")
    if problem.get("difficulty_level"):
        lines.append(f"Difficulty: {problem['difficulty_level']}")
        lines.append("")
    if problem.get("problem_statement"):
        lines.append("Problem:")
        lines.append(str(problem["problem_statement"]))
        lines.append("")
    if problem.get("input_description"):
        lines.append("Input:")
        lines.append(str(problem["input_description"]))
        lines.append("")
    if problem.get("output_description"):
        lines.append("Output:")
        lines.append(str(problem["output_description"]))
        lines.append("")
    if problem.get("constraints"):
        lines.append("Constraints:")
        for c in problem["constraints"]:
            lines.append(f"- {c}")
        lines.append("")
    if problem.get("examples"):
        lines.append("Examples:")
        for i, ex in enumerate(problem["examples"], 1):
            bits = []
            if ex.get("input"):
                bits.append(f"Input: {ex['input']}")
            if ex.get("output"):
                bits.append(f"Output: {ex['output']}")
            line = "; ".join(bits) if bits else ""
            if ex.get("explanation"):
                line = (line + (" — " if line else "") + ex["explanation"]).strip()
            lines.append(f"{i}. {line}" if line else f"{i}. (see problem statement)")
        lines.append("")
    if problem.get("expected_approach"):
        lines.append("Expected approach / concepts tested:")
        lines.append(str(problem["expected_approach"]))
    return "\n".join(lines).strip()


def validate_questions(raw, *, count: int, category: str, difficulty: str,
                       asked: list[str]) -> list[dict]:
    """Validate/dedupe a model-produced payload; return normalised dicts.

    Accepts a list, or ``{"questions": [...]}``. Anything else (or empty)
    raises :class:`AIValidationError` so the caller falls back to the bank.
    The original schema keys are preserved; optional coding-problem fields
    are validated when present and rendered into ``question`` when the model
    did not embed them. Nothing is invented.
    """
    if isinstance(raw, dict):
        if isinstance(raw.get("questions"), list):
            raw = raw["questions"]  # {"questions": [...]} wrapper
        elif _looks_like_single_question(raw):
            raw = [raw]  # tolerate a single question object instead of an array
        else:
            raw = None
    if not isinstance(raw, list) or not raw:
        raise AIValidationError("Model response was not a non-empty question array.")
    raw = raw[:_MAX_ITEMS_FROM_MODEL]

    seen = {normalize_text(q) for q in asked}
    out: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "") or "").strip()
        # Compose `question` from structured coding fields when needed.
        qtype_probe = _norm_question_type(item.get("question_type", ""), "technical")
        coding_problem = None
        if qtype_probe in CODING_QUESTION_TYPES or item.get("coding_problem") or item.get("problem_statement"):
            coding_problem = _extract_coding_problem(item, question, "Medium")
            rendered = _render_coding_question(coding_problem)
            # Prefer the fully-rendered structured problem when it is richer
            # than the plain `question` string.
            if rendered and (not question or len(rendered) >= len(question)):
                question = rendered
            elif rendered and question:
                # keep model `question` + append any rendered detail it lacked
                if rendered.strip() != question.strip():
                    question = rendered
        if not question:
            continue
        if len(question) > _MAX_QUESTION_CHARS:
            # truncate rather than drop a (possibly verbose coding) question
            question = question[:_MAX_QUESTION_CHARS].rstrip()
        key = normalize_text(question)
        if key in seen:  # duplicate within batch or vs already-asked
            continue
        # Duplicate-title check for coding problems too.
        if coding_problem and coding_problem.get("problem_title"):
            title_key = normalize_text(coding_problem["problem_title"])
            if title_key and title_key in seen:
                continue
            seen.add(title_key)
        seen.add(key)

        cat = str(item.get("category", category) or category).strip().lower()
        if category != "mixed" and category != cat:
            # Model ignored the requested track: trust the request for the
            # stored category, but only when the session is track-specific.
            cat = category
        if cat not in _VALID_CATEGORIES:
            cat = category if category in _VALID_CATEGORIES else "technical"

        diff_raw = str(item.get("difficulty", difficulty) or difficulty).strip().lower()
        diff = _DIFFICULTY_MAP.get(diff_raw, difficulty if difficulty in _VALID_DIFFICULTY else "standard")
        if diff not in _VALID_DIFFICULTY:
            diff = "standard"

        qtype = _norm_question_type(item.get("question_type", ""), cat)
        # A structured coding problem is a coding question even if the model
        # forgot to tag it; keep explicit `leetcode` when the model said so.
        if coding_problem is not None and qtype not in CODING_QUESTION_TYPES:
            qtype = "coding"
        # LeetCode-style problems stay `coding`; preserve `leetcode` if asked.
        is_coding = qtype in CODING_QUESTION_TYPES
        if coding_problem and is_coding:
            # recompute difficulty level with interview difficulty fallback
            lvl_raw = str(item.get("difficulty_level")
                          or (item.get("coding_problem") or {}).get("difficulty_level")
                          or _DIFFICULTY_MAP.get(diff_raw, "standard")).strip().lower()
            coding_problem["difficulty_level"] = _CODING_DIFFICULTY_MAP.get(lvl_raw, coding_problem.get("difficulty_level", "Medium"))

        entry = {
            "question": question,
            "category": cat,
            "difficulty": diff,
            "competency": str(item.get("competency", "") or "").strip()[:128],
            "skill": str(item.get("skill", "") or "").strip()[:128],
            "expected_concepts": _as_str_list(item.get("expected_concepts"))[:10],
            "reason": str(item.get("reason", "") or "").strip()[:500],
            "question_type": qtype,
            "evaluation_focus": str(item.get("evaluation_focus", "") or "").strip()[:200],
            # JD-specificity annotations (optional; default empty)
            "jd_topic": str(item.get("jd_topic", item.get("topic", "")) or "").strip()[:128],
            "role_family": str(item.get("role_family", "") or "").strip()[:64],
        }
        if coding_problem is not None:
            entry["coding_problem"] = coding_problem
        out.append(entry)
        if len(out) >= count:
            break
    return out


# Permissive structured-schema: strict validation happens in validate_questions
# (accepts a top-level array OR {"questions": [...]}). Previously this was
# {"type": "array"} which rejected a wrapped {"questions": [...]} before
# validate_questions could tolerate it. Strictness is preserved downstream.
QUESTION_GEN_SCHEMA = {}
# Permissive by design: the single-question prompts ask for one JSON object,
# but some models return a one-element array instead. generate_single_question
# normalises both shapes below, so the schema must not reject arrays.
SINGLE_QUESTION_SCHEMA = {}
FOLLOW_UP_SCHEMA = {
    "type": "object",
    "required": ["question"],
    "keys": {"question": {"type": "string"}},
}


def generate_single_question(ai_service, context: dict, *, prompt_name: str,
                             category: str, difficulty: str,
                             asked: list[str]) -> tuple[dict, str | None]:
    """Generate exactly ONE question via *prompt_name*.

    Validates a single question object (dedupe vs *asked*, difficulty
    normalisation, field caps). Raises AIProviderError/AIValidationError
    on failure — AI interview mode never substitutes bank questions.
    """
    try:
        raw = ai_service.structured(
            "",
            prompt_name=prompt_name,
            prompt_context=context,
            schema=SINGLE_QUESTION_SCHEMA,
            temperature=0.4,
            max_tokens=1600,
            use_fallback=False,
        )
    except AIProviderError:
        raise
    except AIValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize unexpected failures
        logger.warning("Single-question generation failed unexpectedly: %s", exc)
        raise AIValidationError("AI question generation failed due to an unexpected response or service error.") from exc
    try:
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        if not isinstance(raw, dict):
            raise AIValidationError("Model response was not a question object.")
        questions = validate_questions(
            [raw], count=1, category=category,
            difficulty=difficulty, asked=asked,
        )
    except AIProviderError:
        raise
    except AIValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize unexpected failures
        logger.warning("Single-question validation failed unexpectedly: %s", exc)
        raise AIValidationError("AI question generation returned an invalid response.") from exc
    if not questions:
        raise AIValidationError("Model returned no usable question.")
    model = getattr(getattr(ai_service, "provider", None), "model", None) or None
    logger.info("single question generated prompt=%s model=%s", prompt_name, model)
    return questions[0], model


def generate_questions(ai_service, context: dict, *, count: int,
                       category: str, difficulty: str) -> tuple[list[dict], str | None]:
    """Ask the AI service for *count* dynamic questions.

    Returns ``(questions, model)`` where *questions* may be shorter than
    *count* (caller tops up from the bank). Raises :class:`AIProviderError`
    / :class:`AIValidationError` on failure for the caller to fall back.
    """
    prompt_context = {
        **context,
        "num_questions": str(count),
        "question_types": ", ".join(QUESTION_TYPES),
        "exclude_questions": (
            "/// ".join(context.get("asked_questions") or []) or "(none)"
        ),
    }
    try:
        raw = ai_service.structured(
            "",
            prompt_name="interview.question_generation",
            prompt_context=prompt_context,
            schema=QUESTION_GEN_SCHEMA,
            temperature=0.4,
            max_tokens=4000,
            use_fallback=False,
        )
        questions = validate_questions(
            raw, count=count, category=category,
            difficulty=difficulty, asked=context.get("asked_questions") or [],
        )
    except AIProviderError:
        raise
    except AIValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize unexpected failures
        logger.warning("Batch question generation failed unexpectedly: %s", exc)
        raise AIValidationError("AI question generation failed due to an unexpected response or service error.") from exc
    if not questions:
        raise AIValidationError("Model returned no usable questions.")
    model = getattr(getattr(ai_service, "provider", None), "model", None) or None
    logger.info("question generation requested=%s generated=%s model=%s", count, len(questions), model)
    return questions, model
