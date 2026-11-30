"""Speech-delivery (audio) analysis — separate from CONTENT evaluation.

Honest scope:
- Computes constructive *delivery* signals from the transcript + measured
  timing + (optional) browser-provided pause/speech-segment timing +
  transcription confidence. NOT a second scoring system; does NOT change
  existing answer scores; camera/monitoring events NEVER reduce correctness.
- No actual audio DSP when no decoder is available; `measured_signals`
  reports exactly what was measured. We do NOT claim pronunciation accuracy,
  emotion, confidence-of-person, honesty, intelligence, or personality.
- Speaking pace, pauses, filler/repeated words, duration are estimates.

Filler words are delivery observations, not judgments of answer quality.
"""
from __future__ import annotations

import re

from app.services.speech_transcription_service import FILLER_WORDS, word_count

# speaking pace reference bands (words per minute) — constructive, not a score
WPM_VERY_SLOW = 90
WPM_SLOW = 110
WPM_FAST = 175
WPM_VERY_FAST = 210

LONG_PAUSE_SECONDS = 2.0

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "")]


def count_fillers(text: str) -> tuple[int, list[str]]:
    lowered = " " + re.sub(r"\s+", " ", (text or "").lower()) + " "
    count = 0
    examples: list[str] = []
    for filler in FILLER_WORDS:
        if " " in filler:
            occurrences = lowered.count(" " + filler + " ")
        else:
            occurrences = len(re.findall(r"\b" + re.escape(filler) + r"\b", lowered))
        if occurrences:
            count += occurrences
            examples.append(filler)
    return count, sorted(set(examples))


def count_repeated_words(text: str) -> tuple[int, list[str]]:
    tokens = _tokens(text)
    repeated_immediate = 0
    examples: set[str] = set()
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1] and len(tokens[i]) > 1:
            repeated_immediate += 1
            examples.add(tokens[i])
    # repeated bigrams (e.g. "the the", phrase restarts)
    bigram_counts: dict[str, int] = {}
    for i in range(len(tokens) - 1):
        bg = tokens[i] + " " + tokens[i + 1]
        bigram_counts[bg] = bigram_counts.get(bg, 0) + 1
    repeated_bigrams = {bg: c for bg, c in bigram_counts.items() if c > 1}
    examples.update(repeated_bigrams.keys())
    return repeated_immediate + sum(repeated_bigrams.values()), sorted(examples)


def analyze_pauses(segments: list | None, total_duration: float | None) -> dict:
    """Detect long pauses from speech segments (start/end seconds).

    `segments`: list of {start, end} speech spans. If absent, pauses are
    reported as not measured (honest).
    """
    if not segments:
        return {"measured": False, "long_pause_count": 0, "total_pause_seconds": 0.0,
                "pauses": [], "note": "Pause timing not available from transcription."}
    spans = []
    for s in segments:
        if not isinstance(s, dict):
            continue
        try:
            st = float(s.get("start", s.get("start_seconds", 0.0)))
            en = float(s.get("end", s.get("end_seconds", st)))
        except (TypeError, ValueError):
            continue
        if en >= st:
            spans.append((st, en))
    spans.sort()
    pauses = []
    speaking = 0.0
    prev_end = None
    for st, en in spans:
        speaking += max(0.0, en - st)
        if prev_end is not None and st - prev_end >= LONG_PAUSE_SECONDS:
            pauses.append({"start_seconds": round(prev_end, 3), "end_seconds": round(st, 3),
                           "duration_seconds": round(st - prev_end, 3)})
        prev_end = en if prev_end is None else max(prev_end, en)
    total_pause = round(sum(p["duration_seconds"] for p in pauses), 3)
    return {"measured": True, "long_pause_count": len(pauses), "total_pause_seconds": total_pause,
            "pauses": pauses[:50], "speaking_seconds_from_segments": round(speaking, 3)}


def analyze_answer_audio(
    *,
    transcript_text: str,
    answer_duration_seconds: float | None = None,
    speaking_duration_seconds: float | None = None,
    segments: list | None = None,
    transcription_confidence: float | None = None,
    audio_metrics: dict | None = None,
) -> dict:
    """Produce a structured speech-delivery result (never a correctness score)."""
    transcript_text = transcript_text or ""
    wc = word_count(transcript_text)
    pauses = analyze_pauses(segments, answer_duration_seconds)

    # speaking duration preference: explicit > segments-derived > answer duration
    if speaking_duration_seconds is not None:
        speak_secs = float(speaking_duration_seconds)
    elif pauses.get("measured") and pauses.get("speaking_seconds_from_segments") is not None:
        speak_secs = float(pauses["speaking_seconds_from_segments"])
    elif answer_duration_seconds is not None:
        speak_secs = max(0.0, float(answer_duration_seconds) - float(pauses.get("total_pause_seconds", 0.0)))
    else:
        speak_secs = None

    wpm = None
    if wc > 0 and speak_secs and speak_secs > 0.5:
        wpm = round(wc / (speak_secs / 60.0), 1)

    filler_count, filler_examples = count_fillers(transcript_text)
    repeated_count, repeated_examples = count_repeated_words(transcript_text)

    # honest clarity signal from transcription confidence if provided
    clarity_parts = []
    measured_signals = {
        "speaking_pace": wpm is not None,
        "duration": answer_duration_seconds is not None,
        "long_pauses": pauses.get("measured", False),
        "filler_words": True, "repeated_words": True,
        "transcription_confidence": transcription_confidence is not None,
        "audio_signal_analysis": bool(audio_metrics),
        "pronunciation": False,  # only claim if a reliable backend provides it
    }
    if transcription_confidence is not None:
        if transcription_confidence >= 0.85:
            clarity_parts.append("Speech was clearly transcribed.")
        elif transcription_confidence >= 0.6:
            clarity_parts.append("Most speech was transcribed; a few parts may be unclear.")
        else:
            clarity_parts.append("Transcription confidence was low; check wording against your recording.")
    else:
        clarity_parts.append("Clarity inferred from transcript readability; no reliable audio-confidence signal.")
    clarity_feedback = " ".join(clarity_parts)

    # constructive delivery feedback
    fb = []
    if wpm is not None:
        if wpm >= WPM_VERY_FAST:
            fb.append("The speaking pace was very fast; consider slowing down.")
        elif wpm >= WPM_FAST:
            fb.append("The speaking pace was fast; a slightly slower pace can aid clarity.")
        elif wpm <= WPM_VERY_SLOW:
            fb.append("The speaking pace was very slow; consider tightening your answer.")
        elif wpm <= WPM_SLOW:
            fb.append("The speaking pace was a little slow.")
        else:
            fb.append("The speaking pace was in a comfortable range.")
    if pauses.get("long_pause_count"):
        fb.append(f"There were {pauses['long_pause_count']} long pause(s) between explanations.")
    if filler_count:
        fb.append(f"Several filler words were detected ({filler_count}); consider reducing them.")
    if repeated_count:
        fb.append(f"Repeated words were detected ({repeated_count}); vary phrasing.")
    if wc and wc < 15:
        fb.append("The answer was very brief; add structure and a concrete example.")
    if not fb:
        fb.append("The answer was understandable.")

    areas = []
    if wpm is not None and wpm >= WPM_FAST:
        areas.append("Slow your speaking pace slightly.")
    if pauses.get("long_pause_count"):
        areas.append("Reduce long pauses; organize your thoughts before speaking.")
    if filler_count:
        areas.append("Reduce filler words.")
    if repeated_count:
        areas.append("Avoid repeating words.")
    if wc and wc < 15:
        areas.append("Give a more complete, structured answer.")

    result = {
        "analysis_status": "completed" if wc else "empty",
        "answer_duration_seconds": round(float(answer_duration_seconds), 3) if answer_duration_seconds is not None else None,
        "speaking_duration_seconds": round(speak_secs, 3) if speak_secs is not None else None,
        "speaking_pace_wpm": wpm, "word_count": wc,
        "pause_information": pauses,
        "filler_word_count": filler_count, "filler_word_examples": filler_examples,
        "repeated_word_count": repeated_count, "repeated_word_examples": repeated_examples,
        "clarity_feedback": clarity_feedback,
        "delivery_feedback": " ".join(fb),
        "areas_for_improvement": areas,
        "measured_signals": measured_signals,
        "note": ("Speech-delivery feedback is constructive and separate from answer-content scoring. "
                 "It does not measure emotion, confidence, honesty, intelligence, or personality, and "
                 "camera/screen monitoring never reduces technical correctness."),
    }
    if audio_metrics and isinstance(audio_metrics, dict):
        result["audio_metrics_supplied"] = sorted(audio_metrics.keys())[:20]
    return result
