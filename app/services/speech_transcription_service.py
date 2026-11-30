"""Speech-to-text transcription service (isolated, testable).

Architecture honesty:
- The existing NVIDIA integration is an OpenAI-compatible *chat/completions*
  endpoint. It does NOT transcribe audio. We do NOT assume a NVIDIA speech
  model exists, do NOT create a second NVIDIA client, and do NOT send audio
  to the chat model pretending it can transcribe.
- Primary transcription in the browser uses the Web Speech API
  (`window.SpeechRecognition` / `webkitSpeechRecognition`) when supported,
  with `interimResults` for partial text and a typed fallback. Browser support
  and accuracy vary.
- This service NORMALIZES + VALIDATES transcripts, applies a safe fallback
  contract, and shapes DB-ready data. It is deliberately storage-agnostic
  (callers persist). A pluggable server backend hook exists for deployments
  that provide a real ASR service; by default `server_transcribe` is a no-op
  returning a clear `unsupported` result rather than fabricating text.
- Transcription failure NEVER silently discards an answer: callers keep the
  typed answer + original recording; transcription_status reflects reality.

No emotion, identity, or sensitive-characteristic inference.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# statuses mirror app.models.interview_transcript
STATUS_PENDING = "pending"
STATUS_PARTIAL = "partial"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_UNSUPPORTED = "unsupported"
STATUS_EMPTY = "empty"

SOURCE_BROWSER_SPEECH = "browser_speech"
SOURCE_MANUAL = "manual_typed"
SOURCE_SERVER_SPEECH = "server_speech"
SOURCE_MIXED = "mixed"

_MAX_TRANSCRIPT_CHARS = 20000

# Conservative filler-word lexicon (speech delivery only; NOT a judgment of
# answer quality/emotion). Multiword entries checked on normalized text.
FILLER_WORDS = [
    "um", "uh", "erm", "er", "ah", "hmm", "mm", "like", "you know", "i mean",
    "sort of", "kind of", "kinda", "sorta", "basically", "actually", "literally",
    "so", "right", "okay", "ok", "well", "anyway", "anyways", "just", "really",
    "very", "stuff", "things", "kind of like", "as if", "you see",
]


def normalize_transcript(text: str | None) -> str:
    if not text:
        return ""
    text = str(text).replace("\u00a0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:_MAX_TRANSCRIPT_CHARS]


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text or ""))


@dataclass
class TranscriptResult:
    transcript_text: str = ""
    transcription_status: str = STATUS_EMPTY
    transcription_source: str = SOURCE_MANUAL
    transcription_confidence: float | None = None
    segments: list = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "transcript_text": self.transcript_text,
            "transcription_status": self.transcription_status,
            "transcription_source": self.transcription_source,
            "transcription_confidence": self.transcription_confidence,
            "segments": self.segments, "note": self.note,
        }


def finalize_transcript(
    *,
    transcript_text: str | None,
    typed_fallback_text: str | None = None,
    source: str = SOURCE_BROWSER_SPEECH,
    confidence: float | None = None,
    segments: list | None = None,
    transcription_failed: bool = False,
    transcription_unsupported: bool = False,
) -> TranscriptResult:
    """Produce a safe transcript result without ever discarding user input.

    - If speech transcript is empty but a typed answer exists, use it
      (source=mixed/manual); status reflects what happened.
    - On failure/unsupported, status=failed/unsupported BUT answer text
      (from speech partial or typing) is preserved.
    """
    speech = normalize_transcript(transcript_text)
    typed = normalize_transcript(typed_fallback_text)

    if transcription_unsupported:
        status = STATUS_UNSUPPORTED
    elif transcription_failed:
        status = STATUS_FAILED
    elif not speech and not typed:
        status = STATUS_EMPTY
    elif speech and typed and speech != typed:
        status = STATUS_COMPLETED
    else:
        status = STATUS_COMPLETED

    # choose final text, never discard
    if speech and typed and speech != typed:
        final = speech  # prefer spoken transcript; caller can edit
        eff_source = SOURCE_MIXED
    elif speech:
        final = speech
        eff_source = source
    elif typed:
        final = typed
        eff_source = SOURCE_MANUAL if status != STATUS_UNSUPPORTED else SOURCE_MANUAL
    else:
        final = ""
        eff_source = source

    if status in (STATUS_FAILED, STATUS_UNSUPPORTED) and final:
        # keep whatever text we have; status still honest
        pass

    note = ""
    if status == STATUS_UNSUPPORTED:
        note = "Speech recognition is not supported in this browser; typed answer preserved."
    elif status == STATUS_FAILED:
        note = "Transcription failed; typed/partial answer preserved and original recording retained."
    elif status == STATUS_EMPTY:
        note = "No speech detected; you can type your answer. Original recording is retained."

    return TranscriptResult(
        transcript_text=final, transcription_status=status,
        transcription_source=eff_source,
        transcription_confidence=(max(0.0, min(1.0, float(confidence))) if confidence is not None else None),
        segments=segments or [], note=note,
    )


def server_transcribe(audio_bytes: bytes, mime_type: str | None = None) -> TranscriptResult:
    """Pluggable server-side ASR hook.

    Returns `unsupported` by default — we do NOT fabricate transcripts or
    assume the NVIDIA chat endpoint can transcribe audio. Deployments can
    subclass / wire a real ASR provider.
    """
    return TranscriptResult(
        transcription_status=STATUS_UNSUPPORTED,
        transcription_source=SOURCE_SERVER_SPEECH,
        note="No server-side speech-to-text backend is configured; browser transcript or typed input is used.",
    )


def browser_api_supported_hint() -> dict:
    """What the frontend should check (documented contract, not a server claim)."""
    return {
        "requires": "window.SpeechRecognition || window.webkitSpeechRecognition",
        "fallback": "typed answer + retained recording + manual review",
        "microphone_permission": "explicit getUserMedia({audio:true})",
        "partial_results": "interimResults=true when supported",
        "note": "Browser Web Speech support/accuracy vary; not guaranteed.",
    }
