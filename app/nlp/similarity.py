"""Similarity helpers.

ChromaDB cosine-distance conversion (``distance_to_similarity``) plus
text-similarity helpers used for interview-integrity checks.

IMPORTANT LIMITATION (see task requirements): text similarity cannot prove
copying. A similar correct technical explanation is NOT automatically
plagiarism; a pasted answer and a genuinely written answer can be identical.
These helpers only produce evidence for review together with other signals
(paste events, interaction, follow-up understanding checks). A single
similarity score must never, on its own, accuse a candidate of cheating or
lower a score for an otherwise correct answer.

Similarity is computed ONLY against reliable reference material that was
actually supplied (question text, expected concepts, candidate's own prior
answers in the same interview, provided reference documents). It is never
computed against scraped internet content.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z0-9+#.]+")
_WS_RE = re.compile(r"\s+")

# Words so common they carry little topical signal for crude lexical
# similarity. Kept small and language-specific; we never strip technical terms.
_STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have
he her his i in is it its me my no not of on or our so than that the their
them then there these they this to was we were what when which who will with
you your
""".split())


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", (text or "")).strip().lower()


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in _STOPWORDS and len(t) > 1]


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def normalized_edit_ratio(a: str, b: str) -> float:
    """1 - normalized Levenshtein distance over normalized strings (0-1).

    Used for near-verbatim matching. Pure stdlib; O(len(a)*len(b)).
    """
    a = _norm(a)
    b = _norm(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # bound cost for very long texts
    a = a[:4000]
    b = b[:4000]
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    dist = prev[lb]
    return 1.0 - dist / max(la, lb)


def token_cosine(a: str, b: str) -> float:
    """Cosine similarity over raw word counts (0-1). No IDF; stdlib only."""
    ta = Counter(_tokens(a))
    tb = Counter(_tokens(b))
    if not ta or not tb:
        return 0.0
    common = set(ta) & set(tb)
    dot = sum(ta[t] * tb[t] for t in common)
    na = math.sqrt(sum(v * v for v in ta.values()))
    nb = math.sqrt(sum(v * v for v in tb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def tfidf_cosine(a: str, b: str) -> float:
    """TF-IDF cosine over a 2-document corpus (0-1), pure-Python.

    A small pure-Python TF-IDF keeps per-answer latency low (no heavyweight
    import) while remaining a genuine NLP similarity technique. Returns 0 when
    either side has no content tokens.
    """
    if not _norm(a) or not _norm(b):
        return 0.0
    return _pure_python_tfidf_cosine(a, b)


def _pure_python_tfidf_cosine(a: str, b: str) -> float:
    docs = [_content_tokens(a), _content_tokens(b)]
    if not docs[0] or not docs[1]:
        return 0.0
    n = 2
    df: Counter = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1

    def vec(d):
        c = Counter(d)
        total = len(d) or 1
        v = {}
        for t, f in c.items():
            idf = math.log((n + 1) / (df[t] + 1)) + 1.0
            v[t] = (f / total) * idf
        return v

    va, vb = vec(docs[0]), vec(docs[1])
    dot = sum(va[t] * vb[t] for t in set(va) & set(vb))
    na = math.sqrt(sum(x * x for x in va.values()))
    nb = math.sqrt(sum(x * x for x in vb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def ngram_overlap(a: str, b: str, n: int = 5) -> float:
    """Containment of a's n-grams in b (0-1). Strong near-verbatim signal."""
    ta = _tokens(a)
    tb = _tokens(b)
    grams_a = _ngrams(ta, n)
    grams_b = _ngrams(tb, n)
    if not grams_a:
        # short answer: fall back to 1-gram containment
        if not ta or not tb:
            return 0.0
        sb = set(tb)
        return sum(1 for t in ta if t in sb) / len(ta)
    if not grams_b:
        return 0.0
    return len(grams_a & grams_b) / len(grams_a)


def longest_common_substring_ratio(a: str, b: str) -> float:
    """Length of the longest shared token substring / len(a tokens) (0-1)."""
    ta = _tokens(a)
    tb = _tokens(b)
    if not ta or not tb:
        return 0.0
    best = 0
    # classic DP, bounded
    n, m = len(ta), len(tb)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        for j in range(1, m + 1):
            if ta[i - 1] == tb[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best / n


def text_similarity(a: str, b: str) -> dict[str, float]:
    """A small bundle of complementary lexical similarity scores (all 0-1).

    NONE of these alone prove plagiarism; combine with other evidence.
    """
    return {
        "tfidf_cosine": round(tfidf_cosine(a, b), 4),
        "token_cosine": round(token_cosine(a, b), 4),
        "ngram_overlap": round(ngram_overlap(a, b), 4),
        "longest_match_ratio": round(longest_common_substring_ratio(a, b), 4),
        "edit_ratio": round(normalized_edit_ratio(a, b), 4),
    }


def best_reference_similarity(answer: str, references: list[str]) -> dict[str, object]:
    """Best similarity of *answer* against each reliable reference string.

    Returns ``{"available": bool, "best": {...}, "reference_count": int,
    "per_reference": [...]}``. ``available`` is False when no non-empty
    reliable reference was supplied.
    """
    refs = [r for r in (references or []) if _norm(r)]
    if not refs or not _norm(answer):
        return {"available": False, "best": None, "reference_count": len(refs), "per_reference": []}
    scored = []
    for r in refs:
        m = text_similarity(answer, r)
        score = max(m["tfidf_cosine"], m["ngram_overlap"], m["edit_ratio"])
        scored.append({**m, "composite": round(score, 4), "reference_preview": _norm(r)[:160]})
    scored.sort(key=lambda x: x["composite"], reverse=True)
    return {
        "available": True,
        "best": scored[0],
        "reference_count": len(refs),
        "per_reference": scored[:5],
    }


def distance_to_similarity(distance: float | None, metric: str = "cosine") -> float | None:
    """Convert a vector-store distance into a similarity score.

    Chroma cosine space returns distance = 1 - cosine_similarity, so the
    conversion is ``1 - distance``. Other metrics use a safe inverse score.
    Behaviour is unchanged from ``app.rag.retriever``.
    """
    if distance is None:
        return None
    try:
        d = float(distance)
    except Exception:
        return None
    if metric == "cosine":
        return max(0.0, min(1.0, 1.0 - d))
    return 1.0 / (1.0 + max(0.0, d))
