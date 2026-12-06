"""Camera recording + OpenCV monitoring tests.

Covers the new InterviewRecording model, secure chunked upload, ownership
isolation, CSRF, incomplete/recovery states, secure streaming, monitoring
event storage, OpenCV readability, and that the existing interview workflow
is unaffected. Runs on the isolated test database (see conftest).
"""
import json

import pytest

from app.extensions import db
from app.models.interview import InterviewSession
from app.models.interview_recording import InterviewRecording
from app.models.user import User
from app.services import camera_monitoring_service as monitoring
from app.services import camera_storage_service as storage
from tests.conftest import login, register


# ----------------------------- helpers -----------------------------

def make_video(path, frames=30, fps=10, size=(96, 96), color=(255, 255, 255)):
    import cv2
    import numpy as np
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened()
    for _ in range(frames):
        img = np.full((size[1], size[0], 3), color, np.uint8)
        w.write(img)
    w.release()
    return path


def make_session(app, user_id, role="Software Engineer", status="active"):
    with app.app_context():
        s = InterviewSession(
            user_id=user_id, role=role, category="technical",
            difficulty="standard", num_questions=1, status=status,
        )
        db.session.add(s)
        db.session.commit()
        return s.id


def get_user_id(app, email):
    with app.app_context():
        return User.query.filter_by(email=email).first().id


@pytest.fixture()
def user_client(client):
    register(client, email="cam@example.com", password="secret123")
    login(client, email="cam@example.com", password="secret123")
    return client


@pytest.fixture()
def rec_dir(tmp_path, app):
    d = tmp_path / "recordings"
    app.config["RECORDING_STORAGE_DIR"] = str(d)
    return d


def _start_recording(client, session_id, consent="true", mime="video/mp4"):
    return client.post(
        f"/interview/{session_id}/recording/start",
        data={"consent": consent, "mime_type": mime, "original_filename": "clip.mp4"},
    )


# ----------------------------- auth + consent -----------------------------

def test_recording_routes_require_authentication(client, app):
    # not logged in -> redirected to login (never 200)
    r = client.post("/interview/1/recording/start", data={"consent": "true"})
    assert r.status_code in (301, 302, 401)
    assert r.status_code != 200
    assert client.get("/interview/recordings/1/stream").status_code in (301, 302, 401)
    assert client.post("/interview/recordings/1/delete").status_code in (301, 302, 401)


def test_cannot_access_another_users_session(client, app):
    register(client, email="a@example.com", password="secret123")
    login(client, email="a@example.com", password="secret123")
    a_id = get_user_id(app, "a@example.com")
    sid = make_session(app, user_id=a_id)
    # user B
    client.get("/auth/logout")
    register(client, email="b@example.com", password="secret123")
    login(client, email="b@example.com", password="secret123")
    assert _start_recording(client, sid).status_code == 404


def test_recording_start_requires_explicit_consent(user_client, app, rec_dir):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    r = _start_recording(user_client, sid, consent="false")
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_csrf_protected_when_enabled(app, tmp_path):
    app.config["WTF_CSRF_ENABLED"] = True
    app.config["RECORDING_STORAGE_DIR"] = str(tmp_path)
    with app.app_context():
        u = User(email="csrf@example.com")
        u.set_password("secret123")
        db.session.add(u)
        db.session.commit()
        uid = u.id
        sid = make_session(app, user_id=uid)
    c = app.test_client()
    c.post("/auth/login", data={"email": "csrf@example.com", "password": "secret123"})
    # No CSRF token -> rejected
    r = c.post(f"/interview/{sid}/recording/start", data={"consent": "true"})
    assert r.status_code == 400


# ----------------------------- chunked upload + OpenCV -----------------------------

def test_chunked_upload_completes_and_opencv_reads(user_client, app, rec_dir, tmp_path):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    # build synthetic video
    vid = make_video(tmp_path / "src.mp4")
    payload = vid.read_bytes()

    r = _start_recording(user_client, sid)
    assert r.status_code == 201, r.get_json()
    rid = r.get_json()["recording_id"]
    # response must NOT leak internal path
    assert "video_path" not in r.get_json()["recording"]

    # split into 3 ordered chunks
    n = len(payload)
    pieces = [payload[: n // 3], payload[n // 3: 2 * n // 3], payload[2 * n // 3:]]
    for i, piece in enumerate(pieces):
        resp = user_client.post(
            f"/interview/recordings/{rid}/chunk?chunk_index={i}",
            data=piece, content_type="application/octet-stream",
        )
        assert resp.status_code == 200, resp.get_json()
        assert resp.get_json()["chunks_received"] == i + 1

    resp = user_client.post(
        f"/interview/recordings/{rid}/complete",
        data={"duration_seconds": 3.0, "mime_type": "video/mp4"},
    )
    assert resp.status_code == 200, resp.get_json()
    body = resp.get_json()
    assert body["ok"] is True
    rec = body["recording"]
    assert rec["recording_status"] == "completed"
    assert rec["analysis_status"] == "completed"
    assert rec["interview_session_id"] == sid
    assert "video_path" not in rec  # no internal paths

    summary = body["monitoring_summary"]
    assert summary["analysis_status"] == "completed"
    assert summary["frames_sampled"] >= 1
    assert summary["notice"]
    assert "misconduct" in summary["notice"].lower()

    # recording associated with correct session + user
    with app.app_context():
        dbrec = db.session.get(InterviewRecording, rid)
        assert dbrec.user_id == get_user_id(app, "cam@example.com")
        assert dbrec.interview_session_id == sid
        assert dbrec.video_path  # server-generated key
        assert ".." not in dbrec.video_path
        abs_path = storage.resolve_within(str(rec_dir), dbrec.video_path)
        assert abs_path.startswith(str(rec_dir.resolve()))
        assert not abs_path.startswith(str((app.static_folder or "").encode() and (app.static_folder)))
        # OpenCV can read the saved recording
        probe = monitoring.probe_video(abs_path)
        assert probe["readable"] is True
        assert probe["frames"] >= 1

    # owner can stream
    s = user_client.get(f"/interview/recordings/{rid}/stream")
    assert s.status_code == 200
    assert s.headers["Content-Type"].startswith("video/")
    assert "no-store" in s.headers.get("Cache-Control", "")
    assert str(rec_dir).encode() not in s.get_data()  # no fs path leakage in body

    # monitoring retrieval
    m = user_client.get(f"/interview/recordings/{rid}/monitoring")
    assert m.status_code == 200
    assert m.get_json()["monitoring_summary"]["analysis_status"] == "completed"

    # metadata retrieval
    d = user_client.get(f"/interview/recordings/{rid}")
    assert d.status_code == 200
    assert "video_path" not in d.get_json()["recording"]


def test_blank_video_yields_face_not_detected_events(user_client, app, rec_dir, tmp_path):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    vid = make_video(tmp_path / "blank.mp4", frames=40, color=(0, 0, 0))
    payload = vid.read_bytes()
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=payload, content_type="application/octet-stream")
    resp = user_client.post(f"/interview/recordings/{rid}/complete", data={"duration_seconds": 4.0})
    assert resp.status_code == 200, resp.get_json()
    counts = resp.get_json()["monitoring_summary"]["counts"]
    assert counts["face_not_detected_count"] >= 1


def test_out_of_order_chunk_rejected(user_client, app, rec_dir, tmp_path):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    r = user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=1", data=b"abc", content_type="application/octet-stream")
    assert r.status_code == 409
    assert r.get_json()["expected_chunk_index"] == 0


def test_empty_chunk_rejected(user_client, app, rec_dir):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    r = user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=b"", content_type="application/octet-stream")
    assert r.status_code == 400


def test_invalid_content_rejected_and_not_claimed_saved(user_client, app, rec_dir):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=b"this is not a video at all" * 50, content_type="application/octet-stream")
    resp = user_client.post(f"/interview/recordings/{rid}/complete", data={"duration_seconds": 1.0})
    assert resp.status_code == 400
    with app.app_context():
        rec = db.session.get(InterviewRecording, rid)
        assert rec.recording_status == "failed"
        assert rec.analysis_status == "failed"
    # not streamable
    assert user_client.get(f"/interview/recordings/{rid}/stream").status_code in (404, 409)


def test_complete_with_no_chunks_fails(user_client, app, rec_dir):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    resp = user_client.post(f"/interview/recordings/{rid}/complete", data={})
    assert resp.status_code == 400
    with app.app_context():
        assert db.session.get(InterviewRecording, rid).recording_status == "failed"


# ----------------------------- events / visibility / focus -----------------------------

def test_monitoring_events_recorded_and_merged(user_client, app, rec_dir, tmp_path):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]

    events = [
        {"type": "tab_hidden", "timestamp_seconds": 5.0, "wall_clock": "2026-11-29T00:00:05Z"},
        {"type": "tab_visible", "timestamp_seconds": 7.0, "duration_seconds": 2.0},
        {"type": "window_blur", "timestamp_seconds": 9.0},
        {"type": "window_focus", "timestamp_seconds": 11.0, "duration_seconds": 2.0},
        {"type": "camera_disconnected", "timestamp_seconds": 12.0},
    ]
    r = user_client.post(f"/interview/recordings/{rid}/events", json={"events": events})
    assert r.status_code == 200
    assert r.get_json()["events_recorded"] == 5

    with app.app_context():
        rec = db.session.get(InterviewRecording, rid)
        assert len(rec.monitoring_events) == 5

    vid = make_video(tmp_path / "v.mp4", frames=20)
    payload = vid.read_bytes()
    user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=payload, content_type="application/octet-stream")
    resp = user_client.post(f"/interview/recordings/{rid}/complete", json={"duration_seconds": 2.0, "events": []})
    summary = resp.get_json()["monitoring_summary"]
    counts = summary["counts"]
    assert counts["tab_visibility_change_count"] == 2
    assert counts["tab_hidden_count"] == 1
    assert counts["window_focus_loss_count"] == 1
    assert counts["camera_disconnected_count"] == 1
    # totals mirror counts
    assert summary["total_tab_visibility_changes"] == 2
    assert summary["total_window_focus_loss_events"] == 1
    # timestamps preserved in timeline
    tl = summary["timeline"]
    assert any(e.get("timestamp_seconds") == 5.0 and e.get("source") == "browser" for e in tl)
    assert any(e.get("duration_seconds") == 2.0 for e in tl)


def test_event_unknown_types_are_ignored():
    out = monitoring._normalize_client_events([
        {"type": "tab_hidden", "timestamp_seconds": 1},
        {"type": "emotion_happy", "timestamp_seconds": 2},  # not allowed -> dropped
        {"type": "identity_match", "timestamp_seconds": 3},  # not allowed -> dropped
        "junk",
    ])
    types = {e["type"] for e in out}
    assert types == {"tab_hidden"}


def test_finalize_counts_neutral_labels():
    events = [
        {"type": "face_not_detected", "label": "Face not detected", "timestamp_seconds": 1.0, "duration_seconds": 1.5},
        {"type": "multiple_faces_detected", "label": "Multiple faces detected", "timestamp_seconds": 3.0, "duration_seconds": 1.0},
        {"type": "possible_attention_change", "label": "Possible attention change", "timestamp_seconds": 5.0, "duration_seconds": 2.0},
        {"type": "extended_camera_absence", "label": "Extended camera absence", "timestamp_seconds": 6.0, "duration_seconds": 5.0},
    ]
    summary = {"analysis_status": "completed", "events": events, "client_events": [
        {"type": "tab_hidden", "timestamp_seconds": 2.0},
        {"type": "window_blur", "timestamp_seconds": 4.0},
    ], "notice": monitoring.DISCLAIMER}
    out = monitoring._finalize(summary)
    c = out["counts"]
    assert c["face_not_detected_count"] == 1
    assert c["multiple_faces_detected_count"] == 1
    assert c["possible_attention_change_count"] == 1
    assert c["extended_camera_absence_count"] == 1
    assert c["tab_visibility_change_count"] == 1
    assert c["window_focus_loss_count"] == 1
    labels = {e["label"] for e in events}
    assert "Face not detected" in labels and "Multiple faces detected" in labels
    # neutral wording, never "cheating"
    assert "cheating" not in json.dumps(out["events"]).lower()


# ----------------------------- OpenCV unit tests -----------------------------

def test_probe_video_readable_and_unreadable(tmp_path):
    vid = make_video(tmp_path / "ok.mp4", frames=15)
    p = monitoring.probe_video(str(vid))
    assert p["readable"] is True and p["frames"] >= 1 and p["fps"] > 0
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    assert monitoring.probe_video(str(bad))["readable"] is False
    assert monitoring.probe_video(str(tmp_path / "missing.mp4"))["readable"] is False


def test_analyze_recording_sampled_frames(tmp_path):
    vid = make_video(tmp_path / "blank.mp4", frames=100, fps=10, color=(0, 0, 0))
    out = monitoring.analyze_recording(str(vid), sample_seconds=0.5)
    assert out["analysis_status"] == "completed"
    assert out["frames_sampled"] >= 1
    # sampled, not every frame
    assert out["frames_sampled"] < 100
    assert out["counts"]["face_not_detected_count"] >= 1
    assert any(e["type"] == "face_not_detected" for e in out["events"])
    assert all("timestamp_seconds" in e for e in out["events"])


def test_analyze_recording_face_and_multiple_face_pipeline(tmp_path, monkeypatch):
    """Face-detection pipeline + event storage using a stubbed cascade."""
    import numpy as np
    vid = make_video(tmp_path / "f.mp4", frames=40, fps=10, color=(200, 200, 200))

    class FakeCascade:
        def __init__(self, kind):
            self.kind = kind
        def empty(self):
            return False
        def detectMultiScale(self, gray, **kwargs):
            if self.kind == "face":
                # two overlapping frontal faces -> multiple faces detected
                h, w = gray.shape[:2]
                return np.array([[2, 2, w // 2, h // 2], [4, 4, w // 2, h // 2]])
            return np.array([])  # eye cascade: nothing

    real = monitoring._cv2()
    monkeypatch.setattr(real, "CascadeClassifier", lambda path: FakeCascade("face" if "frontalface" in str(path) else "eye"))

    out = monitoring.analyze_recording(str(vid), sample_seconds=0.2, face_min_size=10)
    assert out["analysis_status"] == "completed"
    assert out["frames_with_face"] >= 1
    assert out["counts"]["multiple_faces_detected_count"] >= 1
    assert any(e["type"] == "multiple_faces_detected" for e in out["events"])
    assert out["counts"]["face_not_detected_count"] == 0


def test_analyze_recording_unreadable(tmp_path):
    bad = tmp_path / "x.webm"
    bad.write_bytes(b"\x1a\x45\xdf\xa3 not really webm")
    out = monitoring.analyze_recording(str(bad))
    assert out["analysis_status"] in ("failed", "unsupported")
    assert out["counts"]["face_not_detected_count"] == 0


# ----------------------------- incomplete + recovery -----------------------------

def test_incomplete_and_recover_partial(user_client, app, rec_dir, tmp_path):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    vid = make_video(tmp_path / "v.mp4", frames=30)
    payload = vid.read_bytes()
    # upload a full valid video but DON'T call complete (interrupted)
    user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=payload, content_type="application/octet-stream")

    r = user_client.post(f"/interview/recordings/{rid}/incomplete", data={"reason": "unexpected_navigation"})
    assert r.status_code == 200
    assert r.get_json()["recording"]["recording_status"] == "incomplete"

    # active endpoint surfaces incomplete
    a = user_client.get(f"/interview/{sid}/recording/active").get_json()
    assert a["incomplete"]["recording_status"] == "incomplete"

    # recover partial
    rec = user_client.post(f"/interview/recordings/{rid}/recover", data={})
    assert rec.status_code == 200, rec.get_json()
    assert rec.get_json()["recording"]["recording_status"] == "incomplete"
    assert rec.get_json()["recording"]["recording_status"] != "completed"  # clearly not claimed full
    # now streamable
    assert user_client.get(f"/interview/recordings/{rid}/stream").status_code == 200


def test_incomplete_when_upload_interrupted(user_client, app, rec_dir):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=b"\x1a\x45\xdf\xa3" + b"x" * 100, content_type="application/octet-stream")
    user_client.post(f"/interview/recordings/{rid}/incomplete", data={"reason": "network"})
    with app.app_context():
        assert db.session.get(InterviewRecording, rid).recording_status == "incomplete"


# ----------------------------- ownership isolation -----------------------------

def test_ownership_isolation_between_users(app, rec_dir, tmp_path):
    # user A creates + saves a recording
    a = app.test_client()
    register(a, email="owner@example.com", password="secret123")
    login(a, email="owner@example.com", password="secret123")
    a_id = get_user_id(app, "owner@example.com")
    sid = make_session(app, user_id=a_id)
    rid = _start_recording(a, sid).get_json()["recording_id"]
    vid = make_video(tmp_path / "v.mp4", frames=20)
    a.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=vid.read_bytes(), content_type="application/octet-stream")
    assert a.post(f"/interview/recordings/{rid}/complete", data={}).status_code == 200

    # user B cannot access anything
    b = app.test_client()
    register(b, email="attacker@example.com", password="secret123")
    login(b, email="attacker@example.com", password="secret123")
    assert b.get(f"/interview/recordings/{rid}").status_code == 404
    assert b.get(f"/interview/recordings/{rid}/stream").status_code == 404
    assert b.get(f"/interview/recordings/{rid}/monitoring").status_code == 404
    assert b.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=b"x", content_type="application/octet-stream").status_code == 404
    assert b.post(f"/interview/recordings/{rid}/events", json={"events": []}).status_code == 404
    assert b.post(f"/interview/recordings/{rid}/complete", data={}).status_code == 404
    assert b.post(f"/interview/recordings/{rid}/recover", data={}).status_code == 404
    assert b.post(f"/interview/recordings/{rid}/delete", data={}).status_code == 404
    assert b.get(f"/interview/{sid}/recording/active").status_code == 404
    # recording still exists for owner
    assert a.get(f"/interview/recordings/{rid}").status_code == 200


def test_tampered_video_path_cannot_escape_storage(app, rec_dir, user_client, tmp_path):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    vid = make_video(tmp_path / "v.mp4", frames=10)
    user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=vid.read_bytes(), content_type="application/octet-stream")
    assert user_client.post(f"/interview/recordings/{rid}/complete", data={}).status_code == 200
    # attacker tampers DB value
    with app.app_context():
        rec = db.session.get(InterviewRecording, rid)
        rec.video_path = "../../../../etc/passwd"
        db.session.commit()
    assert user_client.get(f"/interview/recordings/{rid}/stream").status_code == 404


def test_resolve_within_blocks_traversal(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(storage.StorageError):
        storage.resolve_within(str(root), "../secret")
    with pytest.raises(storage.StorageError):
        storage.resolve_within(str(root), "..\\secret")
    with pytest.raises(storage.StorageError):
        storage.resolve_within(str(root), "/etc/passwd")
    ok = storage.resolve_within(str(root), "1/abc.webm")
    assert ok.startswith(str(root.resolve()))


def test_safe_original_filename():
    assert storage.safe_original_filename("../../evil.mp4") == "evil.mp4"
    assert storage.safe_original_filename("a\\b\\c.webm") == "c.webm"
    assert storage.safe_original_filename("") == "recording"
    assert "/" not in storage.safe_original_filename("x/y.mp4")


# ----------------------------- delete -----------------------------

def test_delete_recording(user_client, app, rec_dir, tmp_path):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"))
    rid = _start_recording(user_client, sid).get_json()["recording_id"]
    vid = make_video(tmp_path / "v.mp4", frames=10)
    user_client.post(f"/interview/recordings/{rid}/chunk?chunk_index=0", data=vid.read_bytes(), content_type="application/octet-stream")
    assert user_client.post(f"/interview/recordings/{rid}/complete", data={}).status_code == 200

    with app.app_context():
        rec = db.session.get(InterviewRecording, rid)
        abs_path = storage.resolve_within(str(rec_dir), rec.video_path)
    assert abs_path and __import__("os").path.isfile(abs_path)

    r = user_client.post(f"/interview/recordings/{rid}/delete", headers={"X-Requested-With": "XMLHttpRequest"})
    assert r.status_code == 200 and r.get_json()["ok"] is True
    with app.app_context():
        assert db.session.get(InterviewRecording, rid) is None
    assert not __import__("os").path.isfile(abs_path)
    assert user_client.get(f"/interview/recordings/{rid}/stream").status_code == 404


# ----------------------------- existing workflow preserved -----------------------------

def test_existing_interview_workflow_still_works(user_client, app):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"), status="created")
    # need a turn; create one
    with app.app_context():
        from app.models.interview import SessionQuestion
        t = SessionQuestion(session_id=sid, sequence=0, question_text="Q1", keywords=[], source="bank")
        db.session.add(t)
        db.session.commit()
        tid = t.id
    # start
    r = user_client.post(f"/interview/{sid}/start", follow_redirects=False)
    assert r.status_code in (301, 302)
    # room renders + camera section present, original answer form intact
    room = user_client.get(f"/interview/{sid}")
    assert room.status_code == 200
    body = room.get_data(as_text=True)
    assert 'name="answer_text"' in body
    assert 'name="csrf_token"' in body
    assert 'name="turn_id"' in body
    assert 'name="idempotency_key"' in body
    assert "cameraSetup" in body
    assert "cameraConsent" in body
    assert 'id="answerForm"' in body
    # answer submission still works
    resp = user_client.post(f"/interview/{sid}/answer", data={"turn_id": tid, "answer_text": "My answer", "csrf_token": "x"}, follow_redirects=False)
    assert resp.status_code in (301, 302, 200)
    # report renders (recording section present, empty)
    rep = user_client.get(f"/interview/{sid}/report")
    assert rep.status_code == 200
    assert "No webcam recording was saved" in rep.get_data(as_text=True)
    # history renders
    assert user_client.get("/interview/history").status_code == 200
    # profile renders with My Interview Recordings
    prof = user_client.get("/profile/")
    assert prof.status_code == 200
    assert "My Interview Recordings" in prof.get_data(as_text=True)


def test_finish_accepts_get_and_post(user_client, app):
    sid = make_session(app, user_id=get_user_id(app, "cam@example.com"), status="active")
    g = user_client.get(f"/interview/{sid}/finish", follow_redirects=False)
    assert g.status_code in (301, 302)
    sid2 = make_session(app, user_id=get_user_id(app, "cam@example.com"), status="active")
    p = user_client.post(f"/interview/{sid2}/finish", data={"csrf_token": "x"}, follow_redirects=False)
    assert p.status_code in (301, 302)
