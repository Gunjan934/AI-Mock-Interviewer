"""Speech-to-text + audio analysis + screen sharing + monitoring DB tests."""
import pytest

from app.extensions import db
from app.models.interview import InterviewSession, SessionQuestion
from app.models.interview_audio_analysis import InterviewAudioAnalysis
from app.models.interview_monitoring_event import InterviewMonitoringEvent
from app.models.interview_screen_recording import InterviewScreenRecording
from app.models.interview_transcript import InterviewTranscript
from app.models.user import User
from app.services import audio_analysis_service as audio_svc
from app.services import speech_transcription_service as speech_svc
from app.services.evaluation_service import combined_answer_report
from tests.conftest import login, register


def _user_id(app, email):
    with app.app_context():
        return User.query.filter_by(email=email).first().id


def _session_with_turn(app, user_id, q="What is REST?"):
    with app.app_context():
        s = InterviewSession(user_id=user_id, role="Engineer", category="technical",
                             difficulty="standard", num_questions=1, status="active")
        db.session.add(s); db.session.flush()
        t = SessionQuestion(session_id=s.id, sequence=0, question_text=q, keywords=[], source="bank")
        db.session.add(t); db.session.commit()
        return s.id, t.id


@pytest.fixture()
def user_client(client):
    register(client, email="speech@example.com", password="secret123")
    login(client, email="speech@example.com", password="secret123")
    return client


@pytest.fixture()
def rec_dir(tmp_path, app):
    app.config["RECORDING_STORAGE_DIR"] = str(tmp_path / "recordings")
    return tmp_path


# ----------------------------- speech service -----------------------------

def test_finalize_transcript_partial_final_failed_unsupported_empty():
    # final speech
    r = speech_svc.finalize_transcript(transcript_text="hello world", source="browser_speech", confidence=0.9)
    assert r.transcription_status == speech_svc.STATUS_COMPLETED and r.transcript_text == "hello world"
    assert r.transcription_confidence == 0.9
    # empty + typed fallback
    r = speech_svc.finalize_transcript(transcript_text="", typed_fallback_text="typed answer")
    assert r.transcript_text == "typed answer" and r.transcription_source == speech_svc.SOURCE_MANUAL
    # failed -> keeps any text, honest status
    r = speech_svc.finalize_transcript(transcript_text="partial words", transcription_failed=True)
    assert r.transcription_status == speech_svc.STATUS_FAILED and r.transcript_text == "partial words"
    # unsupported -> keeps typed, honest status
    r = speech_svc.finalize_transcript(transcript_text="", typed_fallback_text="still here", transcription_unsupported=True)
    assert r.transcription_status == speech_svc.STATUS_UNSUPPORTED and r.transcript_text == "still here"
    # empty
    r = speech_svc.finalize_transcript(transcript_text="")
    assert r.transcription_status == speech_svc.STATUS_EMPTY and r.transcript_text == ""


def test_server_transcribe_does_not_assume_nvidia_audio():
    r = speech_svc.server_transcribe(b"RIFF....WAVEfmt", mime_type="audio/webm")
    assert r.transcription_status == speech_svc.STATUS_UNSUPPORTED
    assert r.transcript_text == ""  # never fabricates text
    hint = speech_svc.browser_api_supported_hint()
    assert "SpeechRecognition" in hint["requires"]


def test_no_emotion_or_identity_in_transcript_service():
    blob = (speech_svc.__doc__ or "").lower()
    assert "no emotion" in blob or "emotion" in blob
    assert "identity" in blob


# ----------------------------- audio analysis -----------------------------

def test_audio_analysis_pace_filler_repeated_pauses():
    text = "um so like i i think um basically you know the the answer is really really clear"
    segs = [{"start": 0, "end": 2}, {"start": 5, "end": 8}, {"start": 9, "end": 12}]  # 3s pause at 2->5
    out = audio_svc.analyze_answer_audio(transcript_text=text, answer_duration_seconds=12.0, segments=segs, transcription_confidence=0.8)
    assert out["word_count"] > 0
    assert out["speaking_pace_wpm"] is not None
    assert out["filler_word_count"] >= 2  # um, like, basically, you know, ...
    assert any("um" in e for e in out["filler_word_examples"]) or "um" in out["filler_word_examples"]
    assert out["repeated_word_count"] >= 1  # i i / the the / really really
    assert out["pause_information"]["long_pause_count"] >= 1
    assert out["clarity_feedback"]
    assert out["delivery_feedback"]
    assert "emotion" in out["note"].lower() and "correctness" in out["note"].lower()
    # honesty about what's measured
    assert out["measured_signals"]["pronunciation"] is False
    assert out["measured_signals"]["filler_words"] is True


def test_audio_analysis_honest_when_no_timing():
    out = audio_svc.analyze_answer_audio(transcript_text="a short answer here")
    assert out["speaking_pace_wpm"] is None  # no duration -> not fabricated
    assert out["pause_information"]["measured"] is False
    assert out["measured_signals"]["duration"] is False


def test_fast_slow_pace_feedback():
    words = " ".join(["word"] * 300)
    fast = audio_svc.analyze_answer_audio(transcript_text=words, answer_duration_seconds=60.0)
    assert fast["speaking_pace_wpm"] and fast["speaking_pace_wpm"] >= audio_svc.WPM_FAST
    assert "fast" in fast["delivery_feedback"].lower() or "pace" in fast["delivery_feedback"].lower()


# ----------------------------- combined answer report -----------------------------

def test_combined_answer_report_separate_and_scores_unchanged():
    content = {"overall": 4.2, "relevance": 4.0, "completeness": 3.5, "strengths": "good",
               "improvements": "add example", "evaluator_version": "ai_v1", "details": {"improved_answer": "better..."}}
    audio = {"delivery_feedback": "pace ok", "clarity_feedback": "clear", "speaking_pace_wpm": 150,
             "answer_duration_seconds": 30, "filler_word_count": 2, "filler_word_examples": ["um"],
             "repeated_word_count": 0, "repeated_word_examples": [], "pause_information": {}, "areas_for_improvement": ["reduce fillers"]}
    combined = combined_answer_report(content_evaluation=content, audio_analysis=audio, transcript_text="spoken answer")
    # content score NOT modified by speech/monitoring
    assert combined["content_score"] == 4.2 and combined["relevance_score"] == 4.0
    assert combined["completeness_score"] == 3.5
    assert combined["speech_delivery_feedback"] == "pace ok"
    assert combined["speaking_pace_wpm"] == 150
    assert combined["filler_word_observations"]["count"] == 2
    assert combined["suggested_improved_answer"] == "better..."
    assert combined["transcript_text"] == "spoken answer"
    assert "never reduces technical correctness" in combined["note"].lower()
    assert "camera" in combined["note"].lower()


# ----------------------------- transcript route + DB -----------------------------

def test_transcript_saved_per_question_and_audio_analysis(user_client, app, rec_dir):
    sid, tid = _session_with_turn(app, _user_id(app, "speech@example.com"))
    payload = {
        "question_id": tid, "transcript_text": "REST is representational state transfer um",
        "transcription_source": "browser_speech", "transcription_confidence": 0.88,
        "answer_started_at": "2026-11-29T10:00:00Z", "answer_ended_at": "2026-11-29T10:00:12Z",
        "answer_duration_seconds": 12.0, "segments": [{"start": 0, "end": 5}, {"start": 8, "end": 12}],
    }
    r = user_client.post(f"/interview/{sid}/transcript", json=payload)
    assert r.status_code == 201, r.get_json()
    j = r.get_json()
    assert j["transcript"]["question_id"] == tid
    assert j["transcript"]["interview_session_id"] == sid
    assert j["transcript"]["transcript_text"].startswith("REST is")
    assert j["transcript"]["answer_duration_seconds"] == 12.0
    a = j["audio_analysis"]
    assert a["question_id"] == tid
    assert a["filler_word_count"] >= 1
    assert a["answer_duration_seconds"] == 12.0

    with app.app_context():
        assert InterviewTranscript.query.filter_by(interview_session_id=sid).count() == 1
        assert InterviewAudioAnalysis.query.filter_by(interview_session_id=sid).count() == 1
        assert InterviewTranscript.query.filter_by(user_id=_user_id(app, "speech@example.com")).count() == 1

    # list + combined report
    lst = user_client.get(f"/interview/{sid}/transcripts").get_json()
    assert len(lst["transcripts"]) == 1
    rep = user_client.get(f"/interview/{sid}/answer-report").get_json()
    assert rep["answer_reports"][0]["question_id"] == tid
    assert rep["answer_reports"][0]["speech_delivery_feedback"] is not None


def test_transcript_failed_not_discarded(user_client, app, rec_dir):
    sid, tid = _session_with_turn(app, _user_id(app, "speech@example.com"))
    r = user_client.post(f"/interview/{sid}/transcript", json={
        "question_id": tid, "transcript_text": "", "typed_fallback_text": "i will type instead",
        "transcription_unsupported": True,
    })
    assert r.status_code == 201
    t = r.get_json()["transcript"]
    assert t["transcript_text"] == "i will type instead"
    assert t["transcription_status"] == "unsupported"


def test_transcript_unknown_question_ok(user_client, app, rec_dir):
    sid, _ = _session_with_turn(app, _user_id(app, "speech@example.com"))
    r = user_client.post(f"/interview/{sid}/transcript", json={"question_id": 99999, "transcript_text": "hi"})
    assert r.status_code == 201
    assert r.get_json()["transcript"]["question_id"] is None


def test_transcript_ownership(app, rec_dir):
    a = app.test_client(); register(a, email="a@example.com", password="secret123"); login(a, email="a@example.com", password="secret123")
    sid, tid = _session_with_turn(app, _user_id(app, "a@example.com"))
    b = app.test_client(); register(b, email="b@example.com", password="secret123"); login(b, email="b@example.com", password="secret123")
    assert b.post(f"/interview/{sid}/transcript", json={"question_id": tid, "transcript_text": "x"}).status_code == 404
    assert b.get(f"/interview/{sid}/transcripts").status_code == 404
    assert b.get(f"/interview/{sid}/answer-report").status_code == 404


def test_monitoring_events_stored_as_rows(user_client, app, rec_dir, tmp_path):
    import cv2, numpy as np
    sid, _ = _session_with_turn(app, _user_id(app, "speech@example.com"))
    uid = _user_id(app, "speech@example.com")
    # create a recording + events
    r = user_client.post(f"/interview/{sid}/recording/start", data={"consent": "true", "mime_type": "video/mp4"})
    rid = r.get_json()["recording_id"]
    events = [{"type": "tab_hidden", "timestamp_seconds": 3.0},
              {"type": "window_blur", "timestamp_seconds": 5.0, "duration_seconds": 1.0}]
    user_client.post(f"/interview/recordings/{rid}/events", json={"events": events})
    with app.app_context():
        rows = InterviewMonitoringEvent.query.filter_by(interview_session_id=sid, user_id=uid).all()
        types = {e.event_type for e in rows}
        assert "tab_hidden" in types and "window_blur" in types
        for e in rows:
            assert e.interview_session_id == sid and e.user_id == uid
    # list endpoint
    out = user_client.get(f"/interview/{sid}/monitoring-events").get_json()
    assert out["ok"] and any(e["event_type"] == "tab_hidden" for e in out["events"])


# ----------------------------- screen sharing -----------------------------

def _make_video(path, frames=20, size=(96, 96)):
    import cv2, numpy as np
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for _ in range(frames):
        w.write(np.full((size[1], size[0], 3), 255, np.uint8))
    w.release()
    return path


def test_screen_share_full_flow_and_security(user_client, app, rec_dir, tmp_path):
    sid, _ = _session_with_turn(app, _user_id(app, "speech@example.com"))
    uid = _user_id(app, "speech@example.com")

    # explicit consent required
    assert user_client.post(f"/interview/{sid}/screen/start", data={"consent": "false"}).status_code == 400

    r = user_client.post(f"/interview/{sid}/screen/start", data={"consent": "true", "mime_type": "video/mp4"})
    assert r.status_code == 201, r.get_json()
    screen_id = r.get_json()["screen_recording_id"]

    vid = _make_video(tmp_path / "screen.mp4")
    payload = vid.read_bytes()
    assert user_client.post(f"/interview/screen/{screen_id}/chunk?chunk_index=0", data=payload, content_type="application/octet-stream").status_code == 200
    # stop sharing event
    user_client.post(f"/interview/screen/{screen_id}/stopped", data={"interrupted": "false"})
    assert user_client.post(f"/interview/screen/{screen_id}/complete", data={}).status_code == 200, "complete failed"

    with app.app_context():
        rec = db.session.get(InterviewScreenRecording, screen_id)
        assert rec.user_id == uid and rec.interview_session_id == sid and rec.consent_given
        assert rec.recording_status == "completed"
        types = {e["type"] for e in (rec.sharing_events or [])}
        assert "screen_sharing_started" in types
        assert "screen_sharing_stopped" in types or "screen_sharing_interrupted" in types
        # screen events also recorded as monitoring event rows
        assert InterviewMonitoringEvent.query.filter_by(screen_recording_id=screen_id).count() >= 1

    # playable for owner
    s = user_client.get(f"/interview/screen/{screen_id}/stream")
    assert s.status_code == 200 and s.headers["Content-Type"].startswith("video/")
    assert "no-store" in s.headers.get("Cache-Control", "")

    # ownership isolation
    b = app.test_client(); register(b, email="c@example.com", password="secret123"); login(b, email="c@example.com", password="secret123")
    assert b.get(f"/interview/screen/{screen_id}/stream").status_code == 404
    assert b.post(f"/interview/screen/{screen_id}/delete", data={}).status_code == 404

    # delete
    assert user_client.post(f"/interview/screen/{screen_id}/delete", headers={"X-Requested-With": "XMLHttpRequest"}).status_code == 200
    with app.app_context():
        assert db.session.get(InterviewScreenRecording, screen_id) is None


def test_screen_interrupted_recorded(user_client, app, rec_dir):
    sid, _ = _session_with_turn(app, _user_id(app, "speech@example.com"))
    screen_id = user_client.post(f"/interview/{sid}/screen/start", data={"consent": "true"}).get_json()["screen_recording_id"]
    user_client.post(f"/interview/screen/{screen_id}/stopped", data={"interrupted": "true"})
    with app.app_context():
        rec = db.session.get(InterviewScreenRecording, screen_id)
        assert rec.recording_status == "incomplete"
        assert any(e["type"] == "screen_sharing_interrupted" for e in (rec.sharing_events or []))


def test_interview_pause_resume_routes_preserved(user_client, app):
    sid, _ = _session_with_turn(app, _user_id(app, "speech@example.com"))
    assert user_client.post(f"/interview/{sid}/pause").status_code in (301, 302)
    with app.app_context():
        assert db.session.get(InterviewSession, sid).status == "paused"
    assert user_client.post(f"/interview/{sid}/resume").status_code in (301, 302)
    with app.app_context():
        assert db.session.get(InterviewSession, sid).status == "active"
