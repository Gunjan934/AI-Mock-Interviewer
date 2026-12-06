import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone

from flask import Blueprint, Response, current_app, flash, jsonify, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required

from app.extensions import db
from app.models.evaluation import AnswerEvaluation
from app.models.interview import (
    STATUS_ACTIVE,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_CREATED,
    STATUS_PAUSED,
    CandidateAnswer,
    InterviewSession,
    SessionQuestion,
)
from app.models.interview_recording import (
    ANALYSIS_ANALYZING,
    ANALYSIS_COMPLETED,
    ANALYSIS_FAILED,
    ANALYSIS_PENDING,
    ANALYSIS_UNSUPPORTED,
    RECORDING_COMPLETED,
    RECORDING_FAILED,
    RECORDING_IN_PROGRESS,
    RECORDING_INCOMPLETE,
    RECORDING_PAUSED,
    RECORDING_PENDING,
    InterviewRecording,
)
from app.models.job_description import JobDescription
from app.models.question import VALID_CATEGORIES, VALID_DIFFICULTY, VALID_ROLES
from app.services.evaluation_service import evaluate_submission
from app.services.interview_service import (
    CandidateAIError,
    advance_ai_interview,
    append_next_ai_question,
    compute_session_score,
    pick_adaptive_next,
    prepare_ai_first_question,
    prepare_initial_turns,
)

logger = logging.getLogger(__name__)

bp = Blueprint("interview", __name__, url_prefix="/interview")


@bp.route("/setup", methods=["GET", "POST"])
@login_required
def setup():
    jds = JobDescription.query.filter_by(user_id=current_user.id).order_by(JobDescription.id.desc()).all()
    if request.method == "POST":
        role = (request.form.get("role") or "").strip()
        category = (request.form.get("category") or "").strip()
        difficulty = (request.form.get("difficulty") or "standard").strip()
        try:
            num = max(1, min(10, int(request.form.get("num_questions") or 5)))
        except ValueError:
            num = 5
        jd_id = request.form.get("job_description_id") or None
        question_source = (request.form.get("question_source") or "bank").strip().lower()
        ai_type = (request.form.get("ai_interview_type") or "general").strip().lower()
        topic = (request.form.get("topic") or "").strip()[:128]
        if jd_id:
            # Ownership check: a JD from another user must never leak in.
            owned = JobDescription.query.filter_by(id=int(jd_id), user_id=current_user.id).first()
            if owned is None:
                jd_id = None
        is_ai = question_source == "ai"
        allowed_difficulty = list(VALID_DIFFICULTY) + (["adaptive"] if is_ai else [])
        if role not in VALID_ROLES:
            flash("Select a valid role.", "danger")
        elif category not in VALID_CATEGORIES + ["mixed"]:
            flash("Select a valid interview type.", "danger")
        elif difficulty not in allowed_difficulty:
            flash("Select a valid difficulty.", "danger")
        elif question_source not in ("bank", "ai"):
            flash("Select a valid question source.", "danger")
        elif is_ai and ai_type not in InterviewSession.VALID_MODES:
            flash("Select a valid AI interview mode.", "danger")
        else:
            session = InterviewSession(
                user_id=current_user.id,
                job_description_id=int(jd_id) if jd_id else None,
                role=role, category=category, difficulty=difficulty,
                num_questions=num, status=STATUS_CREATED,
                ai_mode=is_ai,
                ai_interview_type=ai_type if is_ai else None,
                topic=topic if is_ai else "",
            )
            db.session.add(session)
            db.session.flush()

            from app.ai.client import get_ai_service

            ai_service = get_ai_service(current_app._get_current_object())
            if is_ai:
                # Independent one-at-a-time AI generation — never reads the bank.
                try:
                    specs = prepare_ai_first_question(session, ai_service)
                except CandidateAIError as exc:
                    db.session.rollback()
                    flash(f"Could not start the AI interview: {exc.message} "
                          f"No session was created. Please try again, or choose a standard question-bank interview.", "danger")
                    specs = None
                if specs is not None:
                    for i, spec in enumerate(specs):
                        db.session.add(SessionQuestion(
                            session_id=session.id, sequence=i,
                            question_id=spec.get("question_id"),
                            question_text=spec["question_text"],
                            keywords=spec.get("keywords") or [],
                            source=spec.get("source", SessionQuestion.SOURCE_AI),
                            ai_metadata=spec.get("ai_metadata"),
                        ))
                    if not session.turns:
                        db.session.rollback()
                        flash("AI could not generate a first question. Please try again.", "danger")
                    else:
                        db.session.commit()
                        return redirect(url_for("interview.start", session_id=session.id))
            else:
                specs = prepare_initial_turns(session, ai_service)
                for i, spec in enumerate(specs):
                    db.session.add(SessionQuestion(
                        session_id=session.id, sequence=i,
                        question_id=spec.get("question_id"),
                        question_text=spec["question_text"],
                        keywords=spec.get("keywords") or [],
                        source=spec.get("source", SessionQuestion.SOURCE_BANK),
                        ai_metadata=spec.get("ai_metadata"),
                    ))
                if not session.turns:
                    db.session.rollback()
                    flash("No questions available for this selection yet.", "danger")
                else:
                    db.session.commit()
                    return redirect(url_for("interview.start", session_id=session.id))
    from app.ai.client import get_ai_service
    try:
        ai_configured = get_ai_service(current_app._get_current_object()).configured
    except Exception:
        ai_configured = False
    try:
        from app.models.resume import Resume
        has_resume = Resume.query.filter_by(user_id=current_user.id).count() > 0
    except Exception:
        has_resume = False
    return render_template(
        "interview/setup.html", roles=VALID_ROLES,
        categories=VALID_CATEGORIES + ["mixed"], difficulties=VALID_DIFFICULTY + ["adaptive"], jds=jds,
        ai_configured=ai_configured, has_resume=has_resume,
    )


@bp.route("/<int:session_id>/start", methods=["GET", "POST"])
@login_required
def start(session_id: int):
    """Start the interview.

    CAMERA IS MANDATORY. A plain GET (e.g. setup redirect) does NOT activate
    the session; it lands on the camera/consent check. The session is only
    activated on POST after the client confirms:
      - a live camera MediaStream is available (camera_ready=1), AND
      - interview consent is accepted (consent=1).

    The server cannot itself inspect a browser MediaStream; it validates the
    required interview STATE (explicit confirmation + consent + not already
    started) and records it server-side. The answer route then requires
    STATUS_ACTIVE, so the requirement can't be bypassed by editing frontend
    state alone. Microphone and screen sharing remain OPTIONAL (existing
    consent/permission requirements preserved).
    """
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    if request.method == "POST":
        data = _request_json_or_form()
        wants_json = request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" \
            or (request.accept_mimetypes.best or "") == "application/json"
        camera_ready = _as_bool(data.get("camera_ready")) or _as_bool(data.get("cameraReady"))
        consent = _as_bool(data.get("consent")) or _as_bool(data.get("camera_consent")) or _as_bool(data.get("consent_accepted"))
        camera_stream_ok = _as_bool(data.get("camera_stream_ok", data.get("cameraStreamOk", True)))
        pending = []
        if not camera_ready:
            pending.append("Enable your camera (a live video stream is required).")
        if not camera_stream_ok:
            pending.append("A valid camera stream is unavailable; reconnect your camera.")
        if not consent:
            pending.append("Accept the interview consent and rules.")
        if pending:
            # Cannot start without camera + consent.
            if wants_json:
                return jsonify({"ok": False, "error": "; ".join(pending),
                                "pending_requirements": pending, "code": "camera_or_consent_required"}), 400
            for p in pending:
                flash(p, "danger")
            return redirect(url_for("interview.room", session_id=session.id))
        if session.status == STATUS_CREATED:
            session.status = STATUS_ACTIVE
            session.started_at = datetime.now(timezone.utc)
            # persist server-side that required device-check + consent passed
            try:
                session.camera_verified_at = datetime.now(timezone.utc)
                session.consent_accepted_at = datetime.now(timezone.utc)
                session.mic_ready = _as_bool(data.get("mic_ready") or data.get("micReady"))
                session.screen_sharing = _as_bool(data.get("screen_sharing") or data.get("screenSharing"))
            except Exception:
                pass
            db.session.commit()
        if wants_json:
            return jsonify({"ok": True, "session_id": session.id,
                            "redirect": url_for("interview.room", session_id=session.id)})
        return redirect(url_for("interview.room", session_id=session.id))
    # GET: show the camera/consent check; do not activate here.
    return redirect(url_for("interview.room", session_id=session.id))


@bp.route("/<int:session_id>", methods=["GET"])
@login_required
def room(session_id: int):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    if session.status in (STATUS_COMPLETED, STATUS_CANCELLED):
        return redirect(url_for("interview.report", session_id=session.id))
    turn = next((t for t in session.turns if t.answer is None), None)
    ai_error = None
    if turn is None and getattr(session, "ai_mode", False):
        main_answered_pre = sum(1 for t in session.turns if t.answer is not None and not t.is_follow_up)
        if main_answered_pre < (session.num_questions or 0):
            # Gap recovery: a prior answer was saved but the next AI question
            # could not be generated. Retry generation on load so the
            # interview can continue instead of finishing prematurely.
            try:
                from app.ai.client import get_ai_service
                ai_service = get_ai_service(current_app._get_current_object())
                answered_turns = [t for t in session.turns if t.answer is not None]
                last = answered_turns[-1] if answered_turns else None
                last_text = last.answer.answer_text if last and last.answer else ""
                last_overall = 0.0
                if last and last.answer and last.answer.evaluation:
                    last_overall = last.answer.evaluation.overall or 0.0
                turn = append_next_ai_question(
                    session, ai_service, reference_turn=last,
                    last_answer=last_text, overall=last_overall,
                )
                db.session.commit()
            except CandidateAIError as exc:
                ai_error = f"{exc.message} (code: {exc.code})"
    if turn is None and ai_error is None:
        return redirect(url_for("interview.finish", session_id=session.id))
    if getattr(session, "ai_mode", False):
        main_total = session.num_questions or 1
        main_answered = sum(1 for t in session.turns if t.answer is not None and not t.is_follow_up)
        progress = main_answered
        total = main_total
        current_main = main_answered + (1 if turn and not turn.is_follow_up else 0)
        current_main = max(1, min(current_main, main_total))
    else:
        progress = sum(1 for t in session.turns if t.answer is not None)
        total = len(session.turns)
        main_total = total
        main_answered = progress
        current_main = progress + 1
    follow_up_count = sum(1 for t in session.turns if t.is_follow_up)
    return render_template("interview/room.html", session=session, turn=turn,
                           progress=progress, total=total, main_total=main_total,
                           main_answered=main_answered, current_main=current_main,
                           follow_up_count=follow_up_count, ai_error=ai_error)


def _env_float_safe(value, default: float) -> float:
    try:
        return float(value) if value not in (None, "") else float(default)
    except (TypeError, ValueError):
        return float(default)


def _parse_interaction_signals(form) -> dict:
    """Extract non-invasive integrity signals sent by the client.

    We never read clipboard CONTENTS. Only event metadata (counts/timestamps)
    is accepted. Treat as evidence, never proof of cheating.
    """
    signals: dict = {}
    raw = form.get("integrity_json") or form.get("interaction_signals_json")
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                signals.update(parsed)
        except (ValueError, TypeError):
            pass
    # flat fields
    for key in ("paste_count", "answer_duration_seconds", "typing_detected",
                "speech_to_text_used", "edited_after_paste", "screen_sharing_active"):
        if key in form:
            signals[key] = form.get(key)
    paste_events = signals.get("paste_events")
    if isinstance(paste_events, list):
        # strip any accidentally-included content fields; keep timestamps only
        cleaned = []
        for ev in paste_events:
            if isinstance(ev, dict):
                cleaned.append({
                    "timestamp_ms": ev.get("timestamp_ms") or ev.get("at"),
                    "source": str(ev.get("source") or "answer_field")[:32],
                })
        signals["paste_events"] = cleaned
        signals["paste_count"] = len(cleaned)
    # never accept clipboard contents
    signals.pop("clipboard", None)
    signals.pop("clipboard_text", None)
    return signals


def _record_monitoring(session, event_type: str, *, label=None, meta=None, source="browser",
                       turn=None, timestamp_seconds=None) -> None:
    """Insert an InterviewMonitoringEvent (recording not required)."""
    try:
        from app.models.interview_monitoring_event import InterviewMonitoringEvent

        db.session.add(InterviewMonitoringEvent(
            user_id=current_user.id, interview_session_id=session.id,
            event_type=str(event_type)[:64], label=str(label or event_type)[:128],
            source=str(source or "browser")[:32], timestamp_seconds=timestamp_seconds,
            meta=meta or None,
        ))
    except Exception as exc:  # noqa: BLE001 - monitoring never breaks answering
        logger.warning("monitoring insert failed (non-fatal): %s", exc)


def _record_paste_events(session, turn, signals: dict) -> None:
    """Record paste attempts (never clipboard contents)."""
    paste_events = signals.get("paste_events") or []
    count = signals.get("paste_count")
    if not paste_events and count:
        try:
            paste_events = [{} for _ in range(int(count))]
        except (TypeError, ValueError):
            paste_events = [{}]
    if not paste_events and signals.get("paste_attempted"):
        paste_events = [{}]
    for ev in paste_events:
        _record_monitoring(
            session, "answer_paste", label="Candidate pasted into answer field",
            meta={"turn_id": turn.id, "timestamp_ms": (ev or {}).get("timestamp_ms"),
                  "note": "Paste recorded as evidence; not proof of cheating."},
            source="browser", turn=turn,
        )
    if signals.get("screen_sharing_active"):
        _record_monitoring(session, "screen_sharing_active_during_answer", label="Screen sharing active while answering",
                           meta={"turn_id": turn.id, "note": "Evidence only; not proof; cannot verify what is visible on the shared screen."}, source="screen")
    if paste_events:
        _record_monitoring(
            session, "answer_paste_blocked", label="Paste restricted/monitored per interview rules",
            meta={"turn_id": turn.id, "count": len(paste_events)}, source="browser", turn=turn,
        )


@bp.route("/<int:session_id>/answer", methods=["POST"])
@login_required
def answer(session_id: int):
    _t_started = time.perf_counter()
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    if session.status == STATUS_PAUSED:
        flash("Interview is paused. Resume to continue.", "warning")
        return redirect(url_for("interview.room", session_id=session.id))
    if session.status != STATUS_ACTIVE:
        flash("This interview is not active.", "warning")
        return redirect(url_for("interview.report", session_id=session.id))
    turn_id = int(request.form.get("turn_id") or 0)
    text = (request.form.get("answer_text") or "").strip()
    # Spoken answers: if typed answer_text is empty, fall back to the speech
    # transcript. Content scoring input is unchanged; transcript is never
    # silently discarded when transcription is imperfect.
    if not text:
        text = (request.form.get("transcript_text") or "").strip()
    skipped = bool(request.form.get("skipped"))
    idem = (request.form.get("idempotency_key") or "").strip() or uuid.uuid4().hex
    turn = SessionQuestion.query.filter_by(id=turn_id, session_id=session.id).first_or_404()
    if turn.answer:  # idempotent retry (duplicate submission)
        return redirect(url_for("interview.room", session_id=session.id))
    # Idempotency-key de-dup (covers double-click + retry racing the first
    # request): an already-recorded answer with this key is a no-op.
    if idem:
        dup = (CandidateAnswer.query.filter_by(idempotency_key=idem).first())
        if dup is not None:
            # confirm it belongs to this session before no-op
            owned_turn = SessionQuestion.query.filter_by(id=dup.turn_id, session_id=session.id).first()
            if owned_turn is not None:
                return redirect(url_for("interview.room", session_id=session.id))
    if not skipped and len(text) < 1:
        flash("Write an answer or press Skip.", "danger")
        return redirect(url_for("interview.room", session_id=session.id))

    # --- interview-integrity signals (non-invasive; evidence, not proof) ---
    interaction_signals = _parse_interaction_signals(request.form)
    _record_paste_events(session, turn, interaction_signals)

    try:
        ans = CandidateAnswer(turn_id=turn.id, answer_text=text, skipped=skipped, idempotency_key=idem)
        db.session.add(ans)
        db.session.flush()
    except Exception:  # DB uniqueness / race => treat as duplicate, never 500
        db.session.rollback()
        return redirect(url_for("interview.room", session_id=session.id))
    from app.ai.client import get_ai_service

    ai_service = get_ai_service(current_app._get_current_object())
    # Build candidate context ONCE per request (user-scoped; no cross-candidate
    # reuse) and reuse for evaluation + agent + question generation.
    ctx = {}
    resume_context = ""
    try:
        from app.services.candidate_context import build_candidate_context
        ctx = build_candidate_context(
            current_user.id, role=session.role, category=session.category,
            difficulty=session.difficulty, job_description_id=session.job_description_id,
        )
        resume_context = "; ".join(filter(None, [ctx.get("resume_summary",""), ctx.get("skills",""), ctx.get("experience","")])).strip()
    except Exception:
        ctx = {}
        resume_context = ""
    if skipped:
        result = {"relevance": 0.0, "keyword_coverage": 0.0, "completeness": 0.0,
                  "correctness": 0.0, "clarity": 0.0, "practical_understanding": 0.0,
                  "overall": 0.0, "strengths": "Question skipped.",
                  "improvements": "Attempt the question next time.",
                  "evaluator_version": "baseline_v1", "word_count": 0, "matched_keywords": [], "details": None}
    else:
        recent = [t for t in session.turns if t.answer is not None and t.id != turn.id][-2:]
        conv = " | ".join(f"Q: {t.question_text[:120]} A: {(t.answer.answer_text or '')[:160]}" for t in recent)
        use_ai_eval = bool(current_app.config.get("AI_ANSWER_EVALUATION", True))
        # appropriate request timeout so a slow provider can't hang the request
        _ai_timeout = _env_float_safe(current_app.config.get("AI_CALL_TIMEOUT_SECONDS"), 45.0)
        result = evaluate_submission(
            text, turn.keywords or [], question=turn.question_text,
            category=session.category, role=session.role, difficulty=session.difficulty,
            resume_context=resume_context, conversation_context=conv,
            ai_service=ai_service if use_ai_eval else None,
            user_id=current_user.id,
            reference_material="",
            interaction_signals=interaction_signals,
            timeout=_ai_timeout,
        )
        # normalize AI result to storage fields if needed
        if result.get("scores") and "evaluator_version" in result and result.get("evaluator_version", "").startswith("ai"):
            from app.ai.services.answer_eval import to_storage_fields
            ml_eval = (result.get("details") or {}).get("ml_evaluation") if isinstance(result.get("details"), dict) else None
            result = {**to_storage_fields(result), "word_count": len((text or "").split()), "matched_keywords": []}
            if ml_eval is not None:
                details = result.get("details") if isinstance(result.get("details"), dict) else {}
                details = dict(details)
                details["ml_evaluation"] = ml_eval
                result["details"] = details


    db.session.add(AnswerEvaluation(
        answer_id=ans.id,
        relevance=result.get("relevance", 0.0),
        keyword_coverage=result.get("keyword_coverage", 0.0),
        completeness=result.get("completeness", 0.0),
        correctness=result.get("correctness", 0.0),
        clarity=result.get("clarity", 0.0),
        practical_understanding=result.get("practical_understanding", 0.0),
        overall=result.get("overall", 0.0),
        strengths=result.get("strengths", "") or "",
        improvements=result.get("improvements", "") or "",
        details=result.get("details"),
        evaluator_version=result.get("evaluator_version", "baseline_v1"),
    ))
    session.current_index = len([t for t in session.turns if t.answer is not None]) + 1
    if getattr(session, "ai_mode", False):
        if skipped:
            # No agent follow-up for skips — generate the next main directly
            # unless the target count is already reached.
            main_done = sum(1 for t in session.turns if t.answer is not None and not t.is_follow_up)
            if main_done < (session.num_questions or 0):
                try:
                    append_next_ai_question(
                        session, ai_service, reference_turn=turn,
                        last_answer="", overall=0.0, candidate_context=ctx or None,
                    )
                except CandidateAIError as exc:
                    flash(f"AI unavailable: {exc.message} (code: {exc.code}). Your answer is saved; the next question will be retried when you reload.", "danger")
        else:
            try:
                _ev_details = result.get("details") if isinstance(result.get("details"), dict) else {}
                _integrity = _ev_details.get("integrity") if isinstance(_ev_details.get("integrity"), dict) else {}
                _verify = bool(
                    _ev_details.get("follow_up_needed")
                    or result.get("follow_up_needed")
                    or _integrity.get("suspicious")
                    or _integrity.get("confirmed_matching_content")
                    or _ev_details.get("generic_or_memorized")
                )
                _hint = str(_ev_details.get("follow_up_reason") or _integrity.get("reason") or "").strip()
                outcome = advance_ai_interview(
                    session, ai_service, current_turn=turn, answer_text=text, overall=result["overall"],
                    candidate_context=ctx or None,
                    verification_hint=_hint, verify_understanding=_verify,
                )
                if outcome.get("kind") == "follow_up":
                    flash("One follow-up before we move on.", "info")
            except CandidateAIError as exc:
                # Answer + evaluation are already flushed; no new turn was
                # appended (advance_ai_interview appends only on success).
                # Commit the answer alone; room() will retry generation.
                flash(f"AI unavailable: {exc.message} (code: {exc.code}). Your answer is saved; the next question will be retried when you reload.", "danger")
    else:
        # Basic adaptive follow-up: if questions remain unplanned and bank has better fit, swap next
        remaining = [t for t in session.turns if t.answer is None and t.id != turn.id]
        if remaining and not skipped:
            nxt = pick_adaptive_next(session, result["overall"], exclude_ids=set())
            if nxt and all(t.question_id != nxt.id for t in session.turns):
                target = remaining[0]
                target.question_id = nxt.id
                target.question_text = nxt.text
                target.keywords = nxt.keywords or []
                target.is_follow_up = result["overall"] < 2.5
                target.source = SessionQuestion.SOURCE_BANK
    try:
        db.session.commit()
    except Exception as exc:  # noqa: BLE001 - never corrupt session on commit race
        db.session.rollback()
        logger.warning("answer commit failed (non-fatal): %s", exc)
        return redirect(url_for("interview.room", session_id=session.id))
    flash(f"Answer scored: {result['overall']}/5.", "success" if not skipped else "info")
    logger.info("answer processed session=%s turn=%s elapsed_ms=%.1f",
                session.id, turn.id, (time.perf_counter() - _t_started) * 1000.0)
    if getattr(session, "ai_mode", False):
        main_done = sum(1 for t in session.turns if t.answer is not None and not t.is_follow_up)
        unanswered = any(t.answer is None for t in session.turns)
        if not unanswered and main_done >= (session.num_questions or 0):
            return redirect(url_for("interview.finish", session_id=session.id))
        return redirect(url_for("interview.room", session_id=session.id))
    if all(t.answer is not None for t in session.turns):
        return redirect(url_for("interview.finish", session_id=session.id))
    return redirect(url_for("interview.room", session_id=session.id))


@bp.route("/<int:session_id>/skip", methods=["POST"])
@login_required
def skip(session_id: int):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    turn = next((t for t in session.turns if t.answer is None), None)
    if turn is None:
        return redirect(url_for("interview.finish", session_id=session.id))
    ans = CandidateAnswer(turn_id=turn.id, answer_text="", skipped=True,
                          idempotency_key=uuid.uuid4().hex)
    db.session.add(ans)
    db.session.flush()
    db.session.add(AnswerEvaluation(
        answer_id=ans.id, relevance=0.0, keyword_coverage=0.0, completeness=0.0,
        correctness=0.0, clarity=0.0, practical_understanding=0.0, overall=0.0,
        strengths="Question skipped.",
        improvements="Attempt the question next time.",
        evaluator_version="baseline_v1",
    ))
    if getattr(session, "ai_mode", False):
        main_done = sum(1 for t in session.turns if t.answer is not None and not t.is_follow_up)
        if main_done < (session.num_questions or 0):
            try:
                from app.ai.client import get_ai_service
                ai_service = get_ai_service(current_app._get_current_object())
                append_next_ai_question(
                    session, ai_service, reference_turn=turn,
                    last_answer="", overall=0.0,
                )
            except CandidateAIError as exc:
                flash(f"AI unavailable: {exc.message} (code: {exc.code}). The skip was saved; the next question will be retried when you reload.", "danger")
    db.session.commit()
    return redirect(url_for("interview.room", session_id=session.id))


@bp.route("/<int:session_id>/pause", methods=["POST"])
@login_required
def pause(session_id: int):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    if session.status == STATUS_ACTIVE:
        session.status = STATUS_PAUSED
        db.session.commit()
        flash("Interview paused.", "info")
    return redirect(url_for("interview.room", session_id=session.id))


@bp.route("/<int:session_id>/resume", methods=["POST"])
@login_required
def resume(session_id: int):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    if session.status == STATUS_PAUSED:
        session.status = STATUS_ACTIVE
        db.session.commit()
        flash("Interview resumed.", "success")
    return redirect(url_for("interview.room", session_id=session.id))


@bp.route("/<int:session_id>/end", methods=["POST"])
@login_required
def end(session_id: int):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    session.status = STATUS_CANCELLED
    session.completed_at = datetime.now(timezone.utc)
    session.overall_score = compute_session_score(session)
    db.session.commit()
    return redirect(url_for("interview.report", session_id=session.id))


@bp.route("/<int:session_id>/finish", methods=["GET", "POST"])
@login_required
def finish(session_id: int):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    session.status = STATUS_COMPLETED
    session.completed_at = datetime.now(timezone.utc)
    session.overall_score = compute_session_score(session)
    db.session.commit()
    return redirect(url_for("interview.report", session_id=session.id))


@bp.route("/<int:session_id>/report", methods=["GET"])
@login_required
def report(session_id: int):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    answered = [t for t in session.turns if t.answer and not t.answer.skipped]
    scores = [t.answer.evaluation.overall for t in answered if t.answer.evaluation]
    avg = round(sum(scores) / len(scores), 2) if scores else 0.0
    weak = [t for t in answered if t.answer.evaluation and t.answer.evaluation.overall < 2.5]
    strong = [t for t in answered if t.answer.evaluation and t.answer.evaluation.overall >= 4.0]
    # Optional camera recording + monitoring (does not affect scores/feedback).
    recording = (
        InterviewRecording.query.filter_by(
            interview_session_id=session.id, user_id=current_user.id
        ).first()
    )
    # Speech transcripts + speech-delivery analysis + screen recording + events.
    from app.models.interview_transcript import InterviewTranscript
    from app.models.interview_audio_analysis import InterviewAudioAnalysis
    from app.models.interview_screen_recording import InterviewScreenRecording
    from app.models.interview_monitoring_event import InterviewMonitoringEvent
    transcripts = (InterviewTranscript.query.filter_by(interview_session_id=session.id, user_id=current_user.id)
                   .order_by(InterviewTranscript.id).all())
    audio_analyses = (InterviewAudioAnalysis.query.filter_by(interview_session_id=session.id, user_id=current_user.id)
                      .order_by(InterviewAudioAnalysis.id).all())
    screen_recording = (InterviewScreenRecording.query.filter_by(interview_session_id=session.id, user_id=current_user.id)
                        .first())
    monitoring_events = (InterviewMonitoringEvent.query.filter_by(interview_session_id=session.id, user_id=current_user.id)
                         .order_by(InterviewMonitoringEvent.id).all())
    transcripts_by_q = {t.question_id: t for t in transcripts}
    audio_by_q = {a.question_id: a for a in audio_analyses}
    return render_template("interview/report.html", session=session, avg=avg,
                           answered=answered, weak=weak, strong=strong,
                           recording=recording, transcripts=transcripts,
                           transcripts_by_q=transcripts_by_q, audio_analyses=audio_analyses,
                           audio_by_q=audio_by_q, screen_recording=screen_recording,
                           monitoring_events=monitoring_events)


@bp.route("/history", methods=["GET"])
@login_required
def history():
    sessions = InterviewSession.query.filter_by(user_id=current_user.id).order_by(
        InterviewSession.id.desc()).all()
    # Build a safe, fully-populated view model so incomplete sessions and
    # optional data never crash rendering. Only current-user sessions are read.
    items = [_history_view(s) for s in sessions]
    return render_template("interview/history.html", sessions=sessions, items=items)


def _history_view(s: InterviewSession) -> dict:
    """Null-safe presentation data for one interview history card."""
    def _safe(fn, default=""):
        try:
            v = fn()
            return v if v is not None else default
        except Exception:
            return default

    role = _safe(lambda: s.role, "")
    title = _safe(lambda: s.title, "") or role or "Untitled interview"
    turns = _safe(lambda: list(s.turns), []) or []
    answered = [t for t in turns if _safe(lambda t=t: bool(t.answer and not t.answer.skipped), False)]
    score = _safe(lambda: s.overall_score, None)
    created = _safe(lambda: s.created_at, None)
    if score is not None:
        try:
            score = round(float(score), 2)
        except (TypeError, ValueError):
            score = None
    mode = "Question bank"
    if _safe(lambda: bool(s.ai_mode), False):
        mode = {"resume": "Resume-based", "general": "General AI"}.get(_safe(lambda: s.ai_interview_type, ""), "AI-powered")
    return {
        "id": s.id,
        "title": title,
        "role": role,
        "category": _safe(lambda: s.category, "") or "",
        "difficulty": _safe(lambda: s.difficulty, "") or "",
        "topic": _safe(lambda: s.topic, "") or "",
        "status": _safe(lambda: s.status, "") or "unknown",
        "mode": mode,
        "score": score,
        "num_questions": len(turns),
        "answered": len(answered),
        "created": created,
        "created_display": created.strftime("%b %d, %Y") if hasattr(created, "strftime") else "",
        "report_url": url_for("interview.report", session_id=s.id),
        "download_url": url_for("interview.report_download", session_id=s.id),
        "rename_url": url_for("interview.rename", session_id=s.id),
        "delete_url": url_for("interview.delete", session_id=s.id),
        "has_report": bool(answered) or score is not None,
    }


@bp.route("/<int:session_id>/rename", methods=["POST"])
@login_required
def rename(session_id: int):
    """Rename a session's display title only. Never touches role/answers/etc."""
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    data = request.get_json(silent=True) or {}
    new_title = (data.get("title") if request.is_json else request.form.get("title"))
    new_title = (new_title or "").strip()
    if not new_title:
        if request.is_json:
            return jsonify({"ok": False, "error": "Please enter a title."}), 400
        flash("Please enter a title.", "danger")
        return redirect(url_for("interview.history"))
    if len(new_title) > 255:
        new_title = new_title[:255]
    session.title = new_title
    db.session.commit()
    if request.is_json or request.accept_mimetypes.best == "application/json" or request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": True, "title": session.title})
    flash("Interview renamed.", "success")
    return redirect(url_for("interview.history"))


def _delete_session_cascade(session: InterviewSession, app_config: dict) -> list:
    """Delete a session + ALL related records safely, in FK-safe order.

    Returns list of stored media keys to remove after DB commit.
    Never deletes shared `questions` (question bank) or `job_descriptions`.
    Caller verifies ownership. `app_config` used to resolve private media.
    """
    from app.models.interview_audio_analysis import InterviewAudioAnalysis
    from app.models.interview_monitoring_event import InterviewMonitoringEvent
    from app.models.interview_recording import InterviewRecording
    from app.models.interview_screen_recording import InterviewScreenRecording
    from app.models.interview_transcript import InterviewTranscript

    sid = session.id
    media_keys = []
    rec = InterviewRecording.query.filter_by(interview_session_id=sid).first()
    scr = InterviewScreenRecording.query.filter_by(interview_session_id=sid).first()
    if rec is not None and rec.video_path:
        media_keys.append(("recording", rec.video_path))
    if scr is not None and scr.screen_video_path:
        media_keys.append(("screen", scr.screen_video_path))

    # Children referencing recordings/transcripts first.
    InterviewAudioAnalysis.query.filter_by(interview_session_id=sid).delete(synchronize_session=False)
    InterviewMonitoringEvent.query.filter_by(interview_session_id=sid).delete(synchronize_session=False)
    InterviewTranscript.query.filter_by(interview_session_id=sid).delete(synchronize_session=False)
    InterviewScreenRecording.query.filter_by(interview_session_id=sid).delete(synchronize_session=False)
    InterviewRecording.query.filter_by(interview_session_id=sid).delete(synchronize_session=False)
    # Session-owned questions + answers + evaluations (cascade also applies).
    for turn in list(session.turns):
        answer = turn.answer
        if answer is not None:
            db.session.delete(answer)  # cascade removes AnswerEvaluation
        db.session.delete(turn)
    db.session.delete(session)
    return media_keys


def _remove_media(app_config: dict, media_keys: list) -> None:
    """Best-effort remove private media files after commit; never raise."""
    from app.services.camera_storage_service import resolve_within, storage_root
    root = storage_root(app_config)
    for _kind, key in media_keys:
        try:
            if not key:
                continue
            # don't remove a file still referenced by another record
            from app.models.interview_recording import InterviewRecording
            from app.models.interview_screen_recording import InterviewScreenRecording
            if InterviewRecording.query.filter_by(video_path=key).count() or \
               InterviewScreenRecording.query.filter_by(screen_video_path=key).count():
                continue
            path = resolve_within(root, key)
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            logging.getLogger(__name__).warning("media cleanup failed", exc_info=True)


@bp.route("/<int:session_id>/delete", methods=["POST"])
@login_required
def delete(session_id: int):
    """Delete one of the current user's interviews + all related records."""
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    label = session.title or session.role or f"interview #{session.id}"
    media_keys = _delete_session_cascade(session, current_app.config)
    db.session.commit()
    _remove_media(current_app.config, media_keys)
    if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or \
       (request.accept_mimetypes.best or "") == "application/json":
        return jsonify({"ok": True, "deleted": session_id})
    flash(f"Deleted {label}.", "info")
    return redirect(url_for("interview.history"))


@bp.route("/<int:session_id>/report/download", methods=["GET"])
@login_required
def report_download(session_id: int):
    """Save As: download a self-contained report for this session.

    No PDF library in the project; reuses existing report data as a printable
    standalone report. No fake scores/feedback. Does not modify the record.
    """
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    body = _render_report_text(session)
    title = (session.title or session.role or f"interview-{session.id}").strip().replace(" ", "_")
    filename = f"interview_{session.id}_{title}.txt"
    return Response(
        body,
        mimetype="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _render_report_text(session: InterviewSession) -> str:
    """Plain-text rendering of real interview report data (nothing invented)."""
    lines = []
    lines.append(f"Interview Report: {session.title or session.role or 'Untitled interview'}")
    lines.append(f"Role: {session.role or ''}")
    lines.append(f"Category: {session.category or ''}")
    lines.append(f"Difficulty: {session.difficulty or ''}")
    lines.append(f"Status: {session.status or ''}")
    lines.append(f"Date: {session.created_at.strftime('%Y-%m-%d %H:%M') if session.created_at else ''}")
    if session.overall_score is not None:
        lines.append(f"Overall score: {round(float(session.overall_score), 2)} / 5")
    else:
        lines.append("Overall score: not available")
    lines.append("")
    turns = sorted(session.turns, key=lambda t: t.sequence or 0)
    answered = [t for t in turns if t.answer and not t.answer.skipped]
    lines.append(f"Questions: {len(turns)} | Answered: {len(answered)}")
    lines.append("=" * 60)
    for t in turns:
        lines.append("")
        lines.append(f"Q{t.sequence}. {t.question_text or ''}")
        ans = t.answer
        if ans and not ans.skipped:
            lines.append(f"Answer: {ans.answer_text or ''}")
            ev = ans.evaluation
            if ev is not None:
                lines.append(f"Score: {round(float(ev.overall), 2) if ev.overall is not None else 'n/a'} / 5")
                if ev.strengths:
                    lines.append(f"Strengths: {ev.strengths}")
                if ev.improvements:
                    lines.append(f"Improvements: {ev.improvements}")
        else:
            lines.append("Answer: (skipped / not answered)")
    return "\n".join(lines).strip() + "\n"


# ===========================================================================
# Camera recording & monitoring
# ---------------------------------------------------------------------------
# Private webcam recordings. Every route requires authentication; every
# recording is owned by current_user and tied to an owned interview session;
# ownership is verified on EVERY access. State-changing routes rely on the
# app-wide Flask-WTF CSRFProtect (form `csrf_token` or `X-CSRFToken` header).
# Files live outside `static/`; stored names are server-generated; no internal
# filesystem paths or sensitive error details are exposed to clients.
# ===========================================================================

_MAX_MONITORING_EVENTS = 5000


def _recording_error(message: str, code: int = 400, **extra):
    payload = {"ok": False, "error": message}
    payload.update(extra)
    return jsonify(payload), code


def _get_owned_session(session_id: int) -> InterviewSession:
    return InterviewSession.query.filter_by(
        id=session_id, user_id=current_user.id
    ).first_or_404()


def _get_owned_recording(recording_id: int) -> InterviewRecording:
    """Fetch a recording owned by current_user (404 otherwise, no leakage)."""
    rec = InterviewRecording.query.filter_by(
        id=recording_id, user_id=current_user.id
    ).first_or_404()
    # Defense in depth: the owning session must also belong to current_user.
    _get_owned_session(rec.interview_session_id)
    return rec


def _recording_root() -> str:
    from app.services.camera_storage_service import storage_root
    return storage_root(current_app.config)


def _recording_abs_path(rec: InterviewRecording) -> str | None:
    from app.services.camera_storage_service import resolve_within
    if not rec.video_path:
        return None
    try:
        return resolve_within(_recording_root(), rec.video_path)
    except Exception:
        logger.warning("Unsafe recording storage key rejected for recording %s", rec.id)
        return None


def _part_abs_path(rec: InterviewRecording) -> str | None:
    from app.services.camera_storage_service import part_path_for, resolve_within
    key = rec.video_path or _provisional_key(rec)
    try:
        return part_path_for(resolve_within(_recording_root(), key))
    except Exception:
        return None


def _provisional_key(rec: InterviewRecording) -> str:
    return os.path.join(str(rec.user_id), f"rec_{rec.id}.part-video.webm")


def _as_bool(value) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _safe_float(value, default=None):
    try:
        if value is None or value == "":
            return default
        f = float(value)
        return f if f == f else default
    except (TypeError, ValueError):
        return default


def _request_json_or_form():
    if request.is_json:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}
    return {k: v for k, v in request.form.items()}


def _append_events(rec: InterviewRecording, new_events) -> None:
    if not isinstance(new_events, list):
        return
    events = list(rec.monitoring_events or [])
    for ev in new_events:
        if not isinstance(ev, dict):
            continue
        events.append(ev)
    rec.monitoring_events = events[-_MAX_MONITORING_EVENTS:]
    _persist_event_rows(rec, new_events)


def _persist_event_rows(rec: InterviewRecording, events, *,
                        source="browser", recording_id=None, screen_recording_id=None) -> None:
    """Also store each event as an InterviewMonitoringEvent row (timestamps + duration)."""
    from app.models.interview_monitoring_event import InterviewMonitoringEvent
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        etype = str(ev.get("type") or "event")[:64]
        meta = {k: v for k, v in ev.items()
                if k not in {"type", "label", "timestamp_seconds", "duration_seconds",
                             "wall_clock", "source", "at", "end_seconds"}}
        db.session.add(InterviewMonitoringEvent(
            user_id=rec.user_id,
            interview_session_id=rec.interview_session_id,
            event_type=etype,
            label=str(ev.get("label") or etype)[:128],
            timestamp_seconds=_safe_float(ev.get("timestamp_seconds", ev.get("at")), None),
            duration_seconds=_safe_float(ev.get("duration_seconds"), None),
            source=str(ev.get("source") or source)[:32],
            recording_id=recording_id if recording_id is not None else rec.id,
            screen_recording_id=screen_recording_id,
            meta=meta or None,
        ))


@bp.route("/<int:session_id>/recording/start", methods=["POST"])
@login_required
def recording_start(session_id: int):
    """Create a recording row. Requires explicit candidate consent + CSRF.

    Recording is never started implicitly; the browser only calls this after
    the candidate grants camera permission and clicks to start the interview.
    """
    session = _get_owned_session(session_id)
    data = _request_json_or_form()

    if not _as_bool(data.get("consent")):
        return _recording_error(
            "Explicit recording consent is required before starting.", 400
        )

    from app.services import camera_storage_service as storage

    mime_type = storage.normalize_mime(str(data.get("mime_type") or "video/webm"))
    if not storage.is_allowed_mime(mime_type) and mime_type != "application/octet-stream":
        mime_type = "video/webm"
    original_filename = storage.safe_original_filename(str(data.get("original_filename") or "recording.webm"))

    max_chunks_hint = _safe_float(data.get("max_chunks"), None)
    duration_hint = _safe_float(data.get("duration_hint_seconds"), None)

    rec = InterviewRecording(
        user_id=current_user.id,
        interview_session_id=session.id,
        video_path=None,
        original_filename=original_filename,
        mime_type=mime_type,
        recording_status=RECORDING_IN_PROGRESS,
        analysis_status=ANALYSIS_PENDING,
        monitoring_events=[],
        chunks_received=0,
        file_size=0,
    )
    db.session.add(rec)
    db.session.flush()

    provisional_ext = "webm" if mime_type != "video/mp4" else "mp4"
    rel_key = storage.generate_stored_name(current_user.id, provisional_ext)
    rec.video_path = rel_key
    try:
        part = _part_abs_path(rec)
        if part:
            os.makedirs(os.path.dirname(part), exist_ok=True)
            with open(part, "wb"):
                pass
    except OSError:
        db.session.rollback()
        return _recording_error("Could not initialize recording storage.", 500)

    _append_events(rec, data.get("events"))
    db.session.commit()

    return jsonify({
        "ok": True,
        "recording": rec.to_dict(),
        "recording_id": rec.id,
        "chunk_seconds": int(current_app.config.get("RECORDING_CHUNK_SECONDS", 5)),
        "max_recording_size_mb": int(current_app.config.get("MAX_RECORDING_SIZE_MB", 500)),
        "max_recording_duration_seconds": int(current_app.config.get("MAX_RECORDING_DURATION_SECONDS", 14400)),
        "max_chunks_hint": max_chunks_hint,
        "duration_hint_seconds": duration_hint,
    }), 201


@bp.route("/recordings/<int:recording_id>/chunk", methods=["POST"])
@login_required
def recording_chunk(recording_id: int):
    """Append one ordered binary chunk. Chunked so no huge single request.

    `chunk_index` must equal the number of chunks already received; each chunk
    is size-capped; total size is size-capped. CSRF required.
    """
    rec = _get_owned_recording(recording_id)
    if rec.recording_status not in (RECORDING_IN_PROGRESS, RECORDING_PAUSED, RECORDING_PENDING):
        return _recording_error("Recording is not accepting chunks.", 409)

    try:
        chunk_index = int(request.args.get("chunk_index") or request.form.get("chunk_index") or -1)
    except (TypeError, ValueError):
        return _recording_error("Invalid chunk_index.", 400)

    if chunk_index != rec.chunks_received:
        return _recording_error(
            "Chunk out of order.", 409,
            expected_chunk_index=rec.chunks_received, received_chunk_index=chunk_index,
        )

    upload = request.files.get("chunk")
    if upload is not None:
        data = upload.read()
    else:
        data = request.get_data(cache=False) or b""

    if not data:
        return _recording_error("Empty chunk.", 400)

    chunk_max = int(current_app.config.get("RECORDING_CHUNK_MAX_MB", 4)) * 1024 * 1024
    if len(data) > chunk_max:
        return _recording_error("Chunk too large.", 413)

    max_total = int(current_app.config.get("MAX_RECORDING_SIZE_MB", 500)) * 1024 * 1024
    new_size = int(rec.file_size or 0) + len(data)
    if new_size > max_total:
        rec.recording_status = RECORDING_INCOMPLETE
        _append_events(rec, [{"type": "recording_incomplete",
                              "detail": "max_recording_size_exceeded",
                              "timestamp_seconds": _safe_float(request.args.get("t"), 0.0)}])
        db.session.commit()
        return _recording_error("Recording size limit exceeded.", 413)

    part = _part_abs_path(rec)
    if not part:
        return _recording_error("Storage unavailable.", 500)
    try:
        os.makedirs(os.path.dirname(part), exist_ok=True)
        with open(part, "ab") as fh:
            fh.write(data)
    except OSError:
        return _recording_error("Could not store chunk.", 500)

    rec.chunks_received = rec.chunks_received + 1
    rec.file_size = new_size
    db.session.commit()

    return jsonify({"ok": True, "chunks_received": rec.chunks_received, "file_size": rec.file_size})


@bp.route("/recordings/<int:recording_id>/events", methods=["POST"])
@login_required
def recording_events(recording_id: int):
    """Record browser monitoring events (visibility/focus/camera) + timestamps."""
    rec = _get_owned_recording(recording_id)
    data = _request_json_or_form()
    events = data.get("events")
    if isinstance(events, str):
        try:
            events = json.loads(events)
        except (ValueError, TypeError):
            events = None
    _append_events(rec, events if isinstance(events, list) else [])
    db.session.commit()
    return jsonify({"ok": True, "events_recorded": len(rec.monitoring_events or [])})


@bp.route("/recordings/<int:recording_id>/complete", methods=["POST"])
@login_required
def recording_complete(recording_id: int):
    """Finalize an upload: validate real content, store, analyse with OpenCV."""
    rec = _get_owned_recording(recording_id)
    data = _request_json_or_form()

    events = data.get("events")
    if isinstance(events, str):
        try:
            events = json.loads(events)
        except (ValueError, TypeError):
            events = None
    _append_events(rec, events if isinstance(events, list) else [])

    part = _part_abs_path(rec)
    if not part or not os.path.isfile(part) or os.path.getsize(part) <= 0:
        rec.recording_status = RECORDING_FAILED
        rec.analysis_status = ANALYSIS_FAILED
        db.session.commit()
        return _recording_error("No recording data was received.", 400)

    max_total = int(current_app.config.get("MAX_RECORDING_SIZE_MB", 500)) * 1024 * 1024
    if os.path.getsize(part) > max_total:
        rec.recording_status = RECORDING_INCOMPLETE
        rec.analysis_status = ANALYSIS_UNSUPPORTED
        db.session.commit()
        return _recording_error("Recording size limit exceeded.", 413)

    from app.services import camera_monitoring_service as monitoring
    from app.services import camera_storage_service as storage

    ok, reason = storage.sniff_and_validate_video(part)
    if not ok:
        rec.recording_status = RECORDING_FAILED
        rec.analysis_status = ANALYSIS_FAILED
        _append_events(rec, [{"type": "recording_incomplete", "detail": "invalid_content",
                              "timestamp_seconds": 0.0}])
        db.session.commit()
        logger.info("Recording %s rejected: %s", rec.id, reason)
        return _recording_error("Uploaded file is not a readable video.", 400)

    root = _recording_root()
    old_key = rec.video_path
    container = monitoring.sniff_video_container(part)
    ext = storage.extension_for_container(container, rec.original_filename)
    new_key = storage.generate_stored_name(current_user.id, ext)
    try:
        final_abs = storage.resolve_within(root, new_key)
        os.makedirs(os.path.dirname(final_abs), exist_ok=True)
        os.replace(part, final_abs)
    except OSError:
        rec.recording_status = RECORDING_FAILED
        rec.analysis_status = ANALYSIS_FAILED
        db.session.commit()
        return _recording_error("Could not finalize recording storage.", 500)

    rec.video_path = new_key
    if old_key and old_key != new_key:
        try:
            stale = storage.resolve_within(root, old_key)
            if os.path.isfile(stale + ".part"):
                os.remove(stale + ".part")
        except Exception:
            pass

    rec.file_size = os.path.getsize(final_abs)
    rec.mime_type = storage.mime_for_extension(ext)
    try:
        rec.checksum = storage.sha256_file(final_abs)
    except OSError:
        rec.checksum = None

    probe = monitoring.probe_video(final_abs)
    probed_duration = probe.get("duration_seconds")
    client_duration = _safe_float(data.get("duration_seconds"), None)
    duration = probed_duration if probed_duration is not None else client_duration
    rec.duration_seconds = round(float(duration), 3) if duration is not None else client_duration

    max_duration = int(current_app.config.get("MAX_RECORDING_DURATION_SECONDS", 4 * 60 * 60))
    over_duration = duration is not None and duration > max_duration

    rec.analysis_status = ANALYSIS_ANALYZING
    db.session.flush()
    summary = monitoring.analyze_recording(
        final_abs,
        sample_seconds=float(current_app.config.get("CAMERA_MONITORING_SAMPLE_SECONDS", 0.5)),
        max_frames=int(current_app.config.get("CAMERA_MONITORING_MAX_FRAMES", 4000)),
        face_min_size=int(current_app.config.get("CAMERA_FACE_MIN_SIZE", 60)),
        face_absence_min_seconds=float(current_app.config.get("CAMERA_FACE_ABSENCE_MIN_SECONDS", 1.0)),
        extended_absence_seconds=float(current_app.config.get("CAMERA_EXTENDED_ABSENCE_SECONDS", 5.0)),
        attention_min_seconds=float(current_app.config.get("CAMERA_ATTENTION_MIN_SECONDS", 1.5)),
        multiple_face_min_seconds=float(current_app.config.get("CAMERA_MULTIPLE_FACE_MIN_SECONDS", 0.5)),
        client_events=list(rec.monitoring_events or []),
    )
    summary["recording_id"] = rec.id
    summary["recording_status"] = RECORDING_INCOMPLETE if over_duration else RECORDING_COMPLETED
    if not monitoring.opencv_available():
        rec.analysis_status = ANALYSIS_UNSUPPORTED
    elif summary.get("analysis_status") == "completed":
        rec.analysis_status = ANALYSIS_COMPLETED
    else:
        rec.analysis_status = ANALYSIS_FAILED
    rec.monitoring_summary = summary
    rec.recording_status = RECORDING_INCOMPLETE if over_duration else RECORDING_COMPLETED
    # Persist OpenCV camera events as InterviewMonitoringEvent rows too.
    _persist_event_rows(rec, summary.get("events", []), source="video", recording_id=rec.id)

    # Monitoring NEVER changes interview scoring.
    db.session.commit()

    return jsonify({
        "ok": not over_duration,
        "recording": rec.to_dict(),
        "monitoring_summary": rec.monitoring_summary,
        "warning": "duration_limit_exceeded" if over_duration else None,
    })


@bp.route("/recordings/<int:recording_id>/incomplete", methods=["POST"])
@login_required
def recording_incomplete(recording_id: int):
    """Mark an interrupted recording incomplete (never claim it was saved)."""
    rec = _get_owned_recording(recording_id)
    data = _request_json_or_form()
    reason = str(data.get("reason") or "interrupted")[:200]
    _append_events(rec, [{"type": "recording_incomplete", "detail": reason,
                          "timestamp_seconds": _safe_float(data.get("timestamp_seconds"), 0.0)}])
    rec.recording_status = RECORDING_INCOMPLETE
    if rec.analysis_status == ANALYSIS_PENDING:
        rec.analysis_status = ANALYSIS_UNSUPPORTED
    db.session.commit()
    return jsonify({"ok": True, "recording": rec.to_dict()})


@bp.route("/recordings/<int:recording_id>/recover", methods=["POST"])
@login_required
def recording_recover(recording_id: int):
    """Recover a safe partial recording after interruption, if data exists."""
    rec = _get_owned_recording(recording_id)
    part = _part_abs_path(rec)
    candidate = None
    if part and os.path.isfile(part) and os.path.getsize(part) > 0:
        candidate = part
    else:
        abs_final = _recording_abs_path(rec)
        if abs_final and os.path.isfile(abs_final) and os.path.getsize(abs_final) > 0:
            candidate = abs_final
    if not candidate:
        return _recording_error("No recoverable recording data.", 400)

    from app.services import camera_monitoring_service as monitoring
    from app.services import camera_storage_service as storage

    ok, reason = storage.sniff_and_validate_video(candidate)
    if not ok:
        rec.recording_status = RECORDING_INCOMPLETE
        db.session.commit()
        return _recording_error("Partial recording is not fully readable.", 400)

    root = _recording_root()
    if candidate.endswith(".part"):
        container = monitoring.sniff_video_container(candidate)
        ext = storage.extension_for_container(container, rec.original_filename)
        new_key = storage.generate_stored_name(current_user.id, ext)
        final_abs = storage.resolve_within(root, new_key)
        os.makedirs(os.path.dirname(final_abs), exist_ok=True)
        os.replace(candidate, final_abs)
        rec.video_path = new_key
        rec.mime_type = storage.mime_for_extension(ext)
    else:
        final_abs = candidate

    rec.file_size = os.path.getsize(final_abs)
    try:
        rec.checksum = storage.sha256_file(final_abs)
    except OSError:
        pass
    probe = monitoring.probe_video(final_abs)
    rec.duration_seconds = round(float(probe["duration_seconds"]), 3) if probe.get("duration_seconds") else rec.duration_seconds
    rec.recording_status = RECORDING_INCOMPLETE
    summary = monitoring.analyze_recording(
        final_abs,
        sample_seconds=float(current_app.config.get("CAMERA_MONITORING_SAMPLE_SECONDS", 0.5)),
        max_frames=int(current_app.config.get("CAMERA_MONITORING_MAX_FRAMES", 4000)),
        client_events=list(rec.monitoring_events or []),
    )
    summary["recording_status"] = RECORDING_INCOMPLETE
    summary["recovered_partial"] = True
    rec.monitoring_summary = summary
    rec.analysis_status = ANALYSIS_COMPLETED if summary.get("analysis_status") == "completed" else ANALYSIS_FAILED
    _append_events(rec, [{"type": "recording_incomplete", "detail": "recovered_partial", "timestamp_seconds": 0.0}])
    db.session.commit()
    return jsonify({"ok": True, "recording": rec.to_dict(), "monitoring_summary": rec.monitoring_summary})


@bp.route("/<int:session_id>/recording/active", methods=["GET"])
@login_required
def recording_active(session_id: int):
    """Return current/incomplete recording info for this owned session."""
    session = _get_owned_session(session_id)
    rec = (
        InterviewRecording.query.filter_by(
            interview_session_id=session.id, user_id=current_user.id
        ).order_by(InterviewRecording.id.desc()).first()
    )
    if not rec:
        return jsonify({"ok": True, "recording": None})
    incomplete = None
    if rec.recording_status in (RECORDING_IN_PROGRESS, RECORDING_PAUSED, RECORDING_INCOMPLETE, RECORDING_FAILED):
        incomplete = rec.to_dict()
    return jsonify({"ok": True, "recording": rec.to_dict(), "incomplete": incomplete})


@bp.route("/recordings/<int:recording_id>", methods=["GET"])
@login_required
def recording_detail(recording_id: int):
    rec = _get_owned_recording(recording_id)
    return jsonify({"ok": True, "recording": rec.to_dict()})


@bp.route("/recordings/<int:recording_id>/stream", methods=["GET"])
@login_required
def recording_stream(recording_id: int):
    """Authenticated secure streaming/playback. Range requests supported."""
    rec = _get_owned_recording(recording_id)
    abs_path = _recording_abs_path(rec)
    if not abs_path or not os.path.isfile(abs_path):
        return _recording_error("Recording file is not available.", 404)
    if rec.recording_status not in (RECORDING_COMPLETED, RECORDING_INCOMPLETE):
        return _recording_error("Recording is not ready.", 409)

    mimetype = rec.mime_type or "application/octet-stream"
    resp = send_file(
        abs_path,
        mimetype=mimetype,
        as_attachment=False,
        download_name=rec.original_filename or "recording",
        conditional=True,
        etag=True,
        max_age=0,
    )
    resp.headers["Cache-Control"] = "no-store, private"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers.pop("X-Accel-Redirect", None)
    return resp


@bp.route("/recordings/<int:recording_id>/monitoring", methods=["GET"])
@login_required
def recording_monitoring(recording_id: int):
    """Retrieve OpenCV monitoring results + merged event timeline."""
    rec = _get_owned_recording(recording_id)
    return jsonify({
        "ok": True,
        "analysis_status": rec.analysis_status,
        "monitoring_summary": rec.monitoring_summary,
        "events": (rec.monitoring_summary or {}).get("timeline")
                  or (rec.monitoring_summary or {}).get("events", []),
    })


@bp.route("/recordings/<int:recording_id>/delete", methods=["POST"])
@login_required
def recording_delete(recording_id: int):
    """Delete recording metadata + private file. CSRF-protected; owner-only."""
    rec = _get_owned_recording(recording_id)
    abs_path = _recording_abs_path(rec)
    part = _part_abs_path(rec)
    for p in {abs_path, part}:
        try:
            if p and os.path.isfile(p):
                os.remove(p)
        except OSError:
            logger.warning("Could not remove recording file for recording %s", rec.id)
    # Clear FK references so deletion is safe; transcripts are retained unlinked.
    from app.models.interview_monitoring_event import InterviewMonitoringEvent
    from app.models.interview_transcript import InterviewTranscript
    from app.models.interview_screen_recording import InterviewScreenRecording
    InterviewMonitoringEvent.query.filter_by(recording_id=rec.id).update({"recording_id": None})
    InterviewTranscript.query.filter_by(recording_id=rec.id).update({"recording_id": None})
    InterviewScreenRecording.query.filter_by(linked_recording_id=rec.id).update({"linked_recording_id": None})
    db.session.delete(rec)
    db.session.commit()
    if request.is_json or (request.headers.get("X-Requested-With") == "XMLHttpRequest"):
        return jsonify({"ok": True})
    flash("Recording deleted.", "info")
    return redirect(request.referrer or url_for("profile.view"))


# ===========================================================================
# Speech transcripts + audio analysis + screen sharing
# ===========================================================================

def _owned_session(session_id: int) -> InterviewSession:
    return InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()


def _parse_dt(value):
    if not value:
        return None
    try:
        from datetime import datetime as _dt
        v = str(value).strip()
        if v.endswith("Z"):
            v = v[:-1] + "+00:00"
        return _dt.fromisoformat(v)
    except (TypeError, ValueError):
        return None


@bp.route("/<int:session_id>/transcript", methods=["POST"])
@login_required
def transcript_save(session_id: int):
    """Save a per-question speech transcript + speech-delivery analysis.

    Content scoring is NOT touched here (existing AnswerEvaluation owns it).
    Never silently discards input: typed fallback + original recording retained.
    """
    session = _owned_session(session_id)
    data = _request_json_or_form()

    from app.models.interview_transcript import InterviewTranscript
    from app.models.interview_audio_analysis import InterviewAudioAnalysis
    from app.services import audio_analysis_service as audio_svc
    from app.services import speech_transcription_service as speech_svc

    turn_id_raw = data.get("question_id", data.get("turn_id"))
    try:
        turn_id = int(turn_id_raw) if turn_id_raw not in (None, "", "null") else None
    except (TypeError, ValueError):
        turn_id = None

    question_text = None
    if turn_id is not None:
        turn = SessionQuestion.query.filter_by(id=turn_id, session_id=session.id).first()
        if turn is not None:
            question_text = turn.question_text
        else:
            turn_id = None

    transcription_failed = _as_bool(data.get("transcription_failed"))
    transcription_unsupported = _as_bool(data.get("transcription_unsupported"))
    confidence = _safe_float(data.get("transcription_confidence"), None)

    result = speech_svc.finalize_transcript(
        transcript_text=data.get("transcript_text"),
        typed_fallback_text=data.get("typed_fallback_text") or data.get("answer_text"),
        source=str(data.get("transcription_source") or speech_svc.SOURCE_BROWSER_SPEECH),
        confidence=confidence,
        segments=data.get("segments") if isinstance(data.get("segments"), list) else None,
        transcription_failed=transcription_failed,
        transcription_unsupported=transcription_unsupported,
    )

    # Candidate can edit; prefer explicit transcript_text if provided verbatim
    final_text = speech_svc.normalize_transcript(
        data.get("transcript_text_override") or result.transcript_text
    )

    duration = _safe_float(data.get("answer_duration_seconds"), None)
    speaking = _safe_float(data.get("speaking_duration_seconds"), None)
    started = _parse_dt(data.get("answer_started_at"))
    ended = _parse_dt(data.get("answer_ended_at"))
    if duration is None and started and ended:
        duration = max(0.0, (ended - started).total_seconds())

    transcript = InterviewTranscript(
        user_id=current_user.id, interview_session_id=session.id, question_id=turn_id,
        question_text=question_text, transcript_text=final_text,
        transcription_status=str(data.get("transcription_status") or result.transcription_status)[:32],
        transcription_source=result.transcription_source,
        transcription_confidence=result.transcription_confidence,
        answer_started_at=started, answer_ended_at=ended, answer_duration_seconds=duration,
        recording_id=(int(data["recording_id"]) if str(data.get("recording_id") or "").isdigit() else None),
        recording_offset_seconds=_safe_float(data.get("recording_offset_seconds"), None),
        segments=result.segments or None, meta=None,
    )
    db.session.add(transcript)
    db.session.flush()

    audio_metrics = data.get("audio_metrics") if isinstance(data.get("audio_metrics"), dict) else None
    analysis = audio_svc.analyze_answer_audio(
        transcript_text=final_text,
        answer_duration_seconds=duration,
        speaking_duration_seconds=speaking,
        segments=result.segments or None,
        transcription_confidence=result.transcription_confidence,
        audio_metrics=audio_metrics,
    )
    audio_row = InterviewAudioAnalysis(
        user_id=current_user.id, interview_session_id=session.id, question_id=turn_id,
        transcript_id=transcript.id, answer_duration_seconds=analysis["answer_duration_seconds"],
        speaking_duration_seconds=analysis["speaking_duration_seconds"],
        speaking_pace_wpm=analysis["speaking_pace_wpm"], word_count=analysis["word_count"],
        pause_information=analysis["pause_information"], filler_word_count=analysis["filler_word_count"],
        filler_word_examples=analysis["filler_word_examples"], repeated_word_count=analysis["repeated_word_count"],
        repeated_word_examples=analysis["repeated_word_examples"], clarity_feedback=analysis["clarity_feedback"],
        delivery_feedback=analysis["delivery_feedback"], areas_for_improvement=analysis["areas_for_improvement"],
        analysis_status=analysis["analysis_status"], measured_signals=analysis["measured_signals"],
    )
    db.session.add(audio_row)
    db.session.commit()

    return jsonify({
        "ok": True, "transcript": transcript.to_dict(), "audio_analysis": audio_row.to_dict(),
        "transcription_note": result.note,
    }), 201


@bp.route("/<int:session_id>/transcripts", methods=["GET"])
@login_required
def transcripts_list(session_id: int):
    session = _owned_session(session_id)
    from app.models.interview_transcript import InterviewTranscript
    rows = (InterviewTranscript.query.filter_by(interview_session_id=session.id, user_id=current_user.id)
            .order_by(InterviewTranscript.id).all())
    return jsonify({"ok": True, "transcripts": [t.to_dict() for t in rows]})


@bp.route("/<int:session_id>/answer-report", methods=["GET"])
@login_required
def answer_report(session_id: int):
    """Combined per-answer content + speech report (scores unchanged)."""
    session = _owned_session(session_id)
    from app.models.interview_audio_analysis import InterviewAudioAnalysis
    from app.models.interview_transcript import InterviewTranscript
    from app.services.evaluation_service import combined_answer_report

    transcripts = {t.question_id: t for t in
                   InterviewTranscript.query.filter_by(interview_session_id=session.id, user_id=current_user.id).all()}
    audios: dict = {}
    for a in InterviewAudioAnalysis.query.filter_by(interview_session_id=session.id, user_id=current_user.id).all():
        audios.setdefault(a.question_id, a.to_dict())

    reports = []
    for turn in session.turns:
        ev = turn.answer.evaluation if turn.answer else None
        content = None
        if ev is not None:
            content = {
                "relevance": ev.relevance, "keyword_coverage": ev.keyword_coverage,
                "completeness": ev.completeness, "correctness": ev.correctness, "clarity": ev.clarity,
                "practical_understanding": ev.practical_understanding, "overall": ev.overall,
                "strengths": ev.strengths, "improvements": ev.improvements, "details": ev.details,
                "evaluator_version": ev.evaluator_version,
            }
        tr = transcripts.get(turn.id)
        combined = combined_answer_report(
            content_evaluation=content, audio_analysis=audios.get(turn.id),
            transcript_text=(tr.transcript_text if tr else (turn.answer.answer_text if turn.answer else None)),
        )
        combined["question_id"] = turn.id
        combined["question_text"] = turn.question_text
        combined["transcription_status"] = tr.transcription_status if tr else None
        reports.append(combined)

    return jsonify({"ok": True, "answer_reports": reports})


@bp.route("/<int:session_id>/monitoring-events", methods=["GET"])
@login_required
def monitoring_events_list(session_id: int):
    session = _owned_session(session_id)
    from app.models.interview_monitoring_event import InterviewMonitoringEvent
    rows = (InterviewMonitoringEvent.query.filter_by(interview_session_id=session.id, user_id=current_user.id)
            .order_by(InterviewMonitoringEvent.id).all())
    return jsonify({"ok": True, "events": [e.to_dict() for e in rows]})


# ----------------------------- Screen sharing recording -----------------------------

def _owned_screen(screen_id: int):
    from app.models.interview_screen_recording import InterviewScreenRecording
    rec = InterviewScreenRecording.query.filter_by(id=screen_id, user_id=current_user.id).first_or_404()
    _owned_session(rec.interview_session_id)
    return rec


def _screen_part(rec) -> str | None:
    from app.services.camera_storage_service import part_path_for, resolve_within
    key = rec.screen_video_path or os.path.join(str(rec.user_id), f"screen_{rec.id}.webm")
    try:
        return part_path_for(resolve_within(_recording_root(), key))
    except Exception:
        return None


def _screen_abs(rec) -> str | None:
    from app.services.camera_storage_service import resolve_within
    if not rec.screen_video_path:
        return None
    try:
        return resolve_within(_recording_root(), rec.screen_video_path)
    except Exception:
        return None


@bp.route("/<int:session_id>/screen/start", methods=["POST"])
@login_required
def screen_start(session_id: int):
    """Start a separate screen-sharing recording. Requires explicit consent."""
    session = _owned_session(session_id)
    data = _request_json_or_form()
    if not _as_bool(data.get("consent")):
        return _recording_error("Explicit screen-sharing consent is required.", 400)

    from app.models.interview_screen_recording import InterviewScreenRecording
    from app.services import camera_storage_service as storage

    rec = InterviewScreenRecording(
        user_id=current_user.id, interview_session_id=session.id,
        consent_given=True, recording_status="recording", sharing_events=[],
        original_filename=storage.safe_original_filename(str(data.get("original_filename") or "screen.webm")),
        mime_type=storage.normalize_mime(str(data.get("mime_type") or "video/webm")),
        started_at_offset_seconds=_safe_float(data.get("started_at_offset_seconds"), None),
        linked_recording_id=(int(data["linked_recording_id"]) if str(data.get("linked_recording_id") or "").isdigit() else None),
    )
    db.session.add(rec)
    db.session.flush()
    key = storage.generate_stored_name(current_user.id, "webm" if rec.mime_type != "video/mp4" else "mp4")
    rec.screen_video_path = os.path.join("screen", key)
    try:
        part = _screen_part(rec)
        if part:
            os.makedirs(os.path.dirname(part), exist_ok=True)
            with open(part, "wb"):
                pass
    except OSError:
        db.session.rollback()
        return _recording_error("Could not initialize screen storage.", 500)

    _screen_event(rec, "screen_sharing_started", "Screen sharing started", 0.0)
    db.session.commit()
    return jsonify({"ok": True, "screen_recording_id": rec.id, "screen_recording": rec.to_dict()}), 201


def _screen_event(rec, etype, label, ts, duration=None, meta=None, source="screen"):
    from app.models.interview_monitoring_event import InterviewMonitoringEvent
    evs = list(rec.sharing_events or [])
    evs.append({"type": etype, "label": label, "timestamp_seconds": ts, "duration_seconds": duration})
    rec.sharing_events = evs[-_MAX_MONITORING_EVENTS:]
    db.session.add(InterviewMonitoringEvent(
        user_id=rec.user_id, interview_session_id=rec.interview_session_id,
        event_type=etype, label=label, timestamp_seconds=ts, duration_seconds=duration,
        source=source, screen_recording_id=rec.id, meta=meta or None,
    ))


@bp.route("/screen/<int:screen_id>/chunk", methods=["POST"])
@login_required
def screen_chunk(screen_id: int):
    rec = _owned_screen(screen_id)
    if rec.recording_status not in ("recording", "paused"):
        return _recording_error("Screen recording is not accepting chunks.", 409)
    try:
        chunk_index = int(request.args.get("chunk_index") or -1)
    except (TypeError, ValueError):
        return _recording_error("Invalid chunk_index.", 400)
    if chunk_index != rec.chunks_received:
        return _recording_error("Chunk out of order.", 409, expected_chunk_index=rec.chunks_received)
    upload = request.files.get("chunk")
    data = upload.read() if upload is not None else (request.get_data(cache=False) or b"")
    if not data:
        return _recording_error("Empty chunk.", 400)
    chunk_max = int(current_app.config.get("RECORDING_CHUNK_MAX_MB", 4)) * 1024 * 1024
    if len(data) > chunk_max:
        return _recording_error("Chunk too large.", 413)
    max_total = int(current_app.config.get("MAX_RECORDING_SIZE_MB", 500)) * 1024 * 1024
    new_size = int(rec.file_size or 0) + len(data)
    if new_size > max_total:
        rec.recording_status = "incomplete"
        db.session.commit()
        return _recording_error("Screen recording size limit exceeded.", 413)
    part = _screen_part(rec)
    if not part:
        return _recording_error("Storage unavailable.", 500)
    try:
        os.makedirs(os.path.dirname(part), exist_ok=True)
        with open(part, "ab") as fh:
            fh.write(data)
    except OSError:
        return _recording_error("Could not store chunk.", 500)
    rec.chunks_received += 1
    rec.file_size = new_size
    db.session.commit()
    return jsonify({"ok": True, "chunks_received": rec.chunks_received, "file_size": rec.file_size})


@bp.route("/screen/<int:screen_id>/event", methods=["POST"])
@login_required
def screen_event(screen_id: int):
    rec = _owned_screen(screen_id)
    data = _request_json_or_form()
    etype = str(data.get("type") or "screen_sharing_interrupted")[:64]
    _screen_event(rec, etype, str(data.get("label") or etype)[:128],
                  _safe_float(data.get("timestamp_seconds"), None),
                  duration=_safe_float(data.get("duration_seconds"), None),
                  meta={k: v for k, v in data.items() if k not in {"type", "label"}})
    db.session.commit()
    return jsonify({"ok": True})


@bp.route("/screen/<int:screen_id>/complete", methods=["POST"])
@login_required
def screen_complete(screen_id: int):
    rec = _owned_screen(screen_id)
    data = _request_json_or_form()
    part = _screen_part(rec)
    if not part or not os.path.isfile(part) or os.path.getsize(part) <= 0:
        rec.recording_status = "failed"
        db.session.commit()
        return _recording_error("No screen recording data was received.", 400)

    from app.services import camera_monitoring_service as monitoring
    from app.services import camera_storage_service as storage

    ok, reason = storage.sniff_and_validate_video(part)
    if not ok:
        rec.recording_status = "failed"
        db.session.commit()
        return _recording_error("Screen recording is not a readable video.", 400)

    root = _recording_root()
    container = monitoring.sniff_video_container(part)
    ext = storage.extension_for_container(container, rec.original_filename)
    new_key = os.path.join("screen", storage.generate_stored_name(current_user.id, ext))
    final_abs = storage.resolve_within(root, new_key)
    os.makedirs(os.path.dirname(final_abs), exist_ok=True)
    os.replace(part, final_abs)
    rec.screen_video_path = new_key
    rec.mime_type = storage.mime_for_extension(ext)
    rec.file_size = os.path.getsize(final_abs)
    try:
        rec.checksum = storage.sha256_file(final_abs)
    except OSError:
        rec.checksum = None
    probe = monitoring.probe_video(final_abs)
    rec.duration_seconds = round(float(probe["duration_seconds"]), 3) if probe.get("duration_seconds") else _safe_float(data.get("duration_seconds"), None)
    rec.recording_status = "completed"
    _screen_event(rec, "screen_sharing_stopped", "Screen sharing stopped",
                  _safe_float(data.get("timestamp_seconds"), None))
    db.session.commit()
    return jsonify({"ok": True, "screen_recording": rec.to_dict()})


@bp.route("/screen/<int:screen_id>/stopped", methods=["POST"])
@login_required
def screen_stopped(screen_id: int):
    """Candidate stopped sharing or browser interrupted it."""
    rec = _owned_screen(screen_id)
    data = _request_json_or_form()
    etype = "screen_sharing_interrupted" if _as_bool(data.get("interrupted")) else "screen_sharing_stopped"
    _screen_event(rec, etype, "Screen sharing interrupted" if etype.endswith("interrupted") else "Screen sharing stopped",
                  _safe_float(data.get("timestamp_seconds"), None))
    if rec.recording_status in ("recording", "paused"):
        rec.recording_status = "incomplete"
    db.session.commit()
    return jsonify({"ok": True})


@bp.route("/screen/<int:screen_id>/stream", methods=["GET"])
@login_required
def screen_stream(screen_id: int):
    rec = _owned_screen(screen_id)
    abs_path = _screen_abs(rec)
    if not abs_path or not os.path.isfile(abs_path):
        return _recording_error("Screen recording not available.", 404)
    if rec.recording_status not in ("completed", "incomplete"):
        return _recording_error("Screen recording not ready.", 409)
    resp = send_file(abs_path, mimetype=rec.mime_type or "application/octet-stream",
                     as_attachment=False, download_name=rec.original_filename or "screen",
                     conditional=True, etag=True, max_age=0)
    resp.headers["Cache-Control"] = "no-store, private"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@bp.route("/screen/<int:screen_id>/delete", methods=["POST"])
@login_required
def screen_delete(screen_id: int):
    rec = _owned_screen(screen_id)
    abs_path = _screen_abs(rec)
    part = _screen_part(rec)
    for p in {abs_path, part}:
        try:
            if p and os.path.isfile(p):
                os.remove(p)
        except OSError:
            pass
    from app.models.interview_monitoring_event import InterviewMonitoringEvent
    InterviewMonitoringEvent.query.filter_by(screen_recording_id=rec.id).update({"screen_recording_id": None})
    db.session.delete(rec)
    db.session.commit()
    if request.is_json or (request.headers.get("X-Requested-With") == "XMLHttpRequest"):
        return jsonify({"ok": True})
    flash("Screen recording deleted.", "info")
    return redirect(request.referrer or url_for("profile.view"))
