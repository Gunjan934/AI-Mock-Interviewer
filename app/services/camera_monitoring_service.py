"""Camera monitoring service — OpenCV-based analysis of interview recordings.

Isolated, side-effect-free: it reads a video file from a trusted private path
and returns a structured summary. It does NOT touch the database, the network,
or Flask globals; callers persist results. `cv2` is imported lazily so the rest
of the app keeps working when OpenCV is unavailable (analysis_status=failed).

Honesty / fairness constraints (by design):
- Face detection proves only that a face is (or isn't) visible in a sampled
  frame. It does NOT prove cheating, identity, emotion, attention, or intent.
- No emotion recognition, no identity recognition, no biometric claims.
- Labels are neutral ("Face not detected", "Multiple faces detected",
  "Possible attention change", "Extended camera absence"). Events are
  *potential monitoring signals*, not confirmed violations.
- Head-direction / attention detection is a conservative, best-effort proxy
  (face presence + eye visibility + face position) and is labelled accordingly.
- Sampled frames are processed (not every frame); timestamps are recorded.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Neutral event labels (never "cheating"/"violation").
LABEL_FACE_NOT_DETECTED = "Face not detected"
LABEL_MULTIPLE_FACES = "Multiple faces detected"
LABEL_ATTENTION_CHANGE = "Possible attention change"
LABEL_EXTENDED_ABSENCE = "Extended camera absence"
LABEL_TAB_VISIBILITY = "Tab visibility change"
LABEL_WINDOW_FOCUS_LOSS = "Window focus loss"
LABEL_CAMERA_DISCONNECTED = "Camera disconnected"

# Event type identifiers stored in monitoring_events.
EVENT_FACE_NOT_DETECTED = "face_not_detected"
EVENT_MULTIPLE_FACES = "multiple_faces_detected"
EVENT_ATTENTION_CHANGE = "possible_attention_change"
EVENT_EXTENDED_ABSENCE = "extended_camera_absence"
EVENT_TAB_HIDDEN = "tab_hidden"
EVENT_TAB_VISIBLE = "tab_visible"
EVENT_WINDOW_BLUR = "window_blur"
EVENT_WINDOW_FOCUS = "window_focus"
EVENT_CAMERA_DISCONNECTED = "camera_disconnected"
EVENT_CAMERA_RECONNECTED = "camera_reconnected"
EVENT_RECORDING_ERROR = "recording_error"
EVENT_RECORDING_INCOMPLETE = "recording_incomplete"
EVENT_PAGE_UNLOADED = "page_unloaded"

DISCLAIMER = (
    "Monitoring events are automatically derived signals from sampled video "
    "frames and browser activity. They are not proof of misconduct or cheating. "
    "A candidate may use other physical devices or resources that the browser "
    "cannot observe, and normal movement, lighting, or camera adjustments can "
    "also produce events. These events never affect interview scores."
)

# Which client-side event types count as "tab visibility" / "window focus".
TAB_VISIBILITY_TYPES = {EVENT_TAB_HIDDEN, EVENT_TAB_VISIBLE}
WINDOW_FOCUS_TYPES = {EVENT_WINDOW_BLUR, EVENT_WINDOW_FOCUS}
WINDOW_FOCUS_LOSS_TYPES = {EVENT_WINDOW_BLUR}
TAB_HIDDEN_TYPES = {EVENT_TAB_HIDDEN}


class CameraMonitoringError(Exception):
    """Raised for unexpected OpenCV failures (never leaks internals to users)."""


def _cv2():
    """Lazily import cv2; return None when OpenCV is not installed."""
    try:
        import cv2  # noqa: WPS433 (intentional lazy import)
        return cv2
    except Exception:  # pragma: no cover - environment dependent
        logger.warning("OpenCV (cv2) is not available; camera analysis disabled.")
        return None


def opencv_available() -> bool:
    return _cv2() is not None


def _sniff_video_container(path: str) -> str | None:
    """Best-effort magic-byte check of the actual file content.

    Returns a normalized container hint ('webm', 'mp4', 'avi', 'mkv', 'mov')
    or None. This does not replace full decoding validation (probe_video).
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
    except OSError:
        return None
    if len(head) < 4:
        return None
    # EBML header (WebM + Matroska share it)
    if head[0:4] == b"\x1a\x45\xdf\xa3":
        # crude WebM vs MKV distinction via DocType string in first bytes
        if b"webm" in head.lower():
            return "webm"
        if b"matroska" in head.lower():
            return "mkv"
        return "webm"
    # ISO BMFF (MP4 / MOV / M4V): 'ftyp' box at offset 4
    if head[4:8] == b"ftyp":
        brand = head[8:12].lower()
        if brand in (b"qt  ", b"mov "):
            return "mov"
        return "mp4"
    # RIFF AVI
    if head[0:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    return None


def sniff_video_container(path: str) -> str | None:
    return _sniff_video_container(path)


def probe_video(video_path: str) -> dict:
    """Verify OpenCV can actually open + decode the recording.

    Returns metadata; `readable` is False when cv2 is missing, the file is
    empty/corrupt, or no frame can be decoded. Never raises for bad input.
    """
    result = {
        "readable": False, "frames": 0, "fps": 0.0,
        "width": 0, "height": 0, "duration_seconds": None,
        "container_hint": _sniff_video_container(video_path),
        "error": None,
    }
    cv2 = _cv2()
    if cv2 is None:
        result["error"] = "opencv_unavailable"
        return result
    if not video_path or not os.path.isfile(video_path):
        result["error"] = "file_missing"
        return result
    if os.path.getsize(video_path) <= 0:
        result["error"] = "empty_file"
        return result
    cap = None
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            result["error"] = "cannot_open"
            return result
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (fps > 0.0) or fps != fps:  # NaN / zero guard
            fps = 0.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        # Must decode at least one real frame.
        ok, frame = cap.read()
        decoded = bool(ok and frame is not None)
        if not decoded:
            # Some streams need a seek; try once more from the start.
            cap.set(cv2.CAP_PROP_POS_MSEC, 0)
            ok, frame = cap.read()
            decoded = bool(ok and frame is not None)
        result.update({
            "readable": decoded,
            "frames": max(frame_count, 1 if decoded else 0),
            "fps": fps,
            "width": width, "height": height,
            "duration_seconds": (frame_count / fps) if (fps > 0 and frame_count > 0) else None,
            "error": None if decoded else "no_decodable_frame",
        })
    except Exception as exc:  # noqa: BLE001 - never propagate OpenCV internals
        logger.warning("probe_video failed for %s: %s", os.path.basename(video_path), exc)
        result["error"] = "decode_error"
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    return result


@dataclass
class _Period:
    """An in-progress (or closed) event period being tracked."""
    type: str
    label: str
    start: float
    end: float | None = None
    count: int = 1
    detail: dict = field(default_factory=dict)

    def close(self, end: float) -> dict:
        self.end = end
        return {
            "type": self.type, "label": self.label,
            "timestamp_seconds": round(self.start, 3),
            "end_seconds": round(end, 3),
            "duration_seconds": round(max(0.0, end - self.start), 3),
            "samples": self.count, **self.detail,
        }


def analyze_recording(
    video_path: str,
    *,
    sample_seconds: float = 0.5,
    max_frames: int = 4000,
    face_min_size: int = 60,
    face_absence_min_seconds: float = 1.0,
    extended_absence_seconds: float = 5.0,
    attention_min_seconds: float = 1.5,
    multiple_face_min_seconds: float = 0.5,
    client_events: list | None = None,
    face_cascade_path: str | None = None,
    eye_cascade_path: str | None = None,
) -> dict:
    """Analyse a recorded video with OpenCV on sampled frames.

    Returns a monitoring summary (see module docstring). Never raises for
    unreadable input; sets `analysis_status` accordingly.
    """
    summary = _empty_summary()
    summary["client_events"] = _normalize_client_events(client_events or [])

    cv2 = _cv2()
    if cv2 is None:
        summary["analysis_status"] = "unsupported"
        summary["error"] = "opencv_unavailable"
        return _finalize(summary)

    if not video_path or not os.path.isfile(video_path) or os.path.getsize(video_path) <= 0:
        summary["analysis_status"] = "failed"
        summary["error"] = "file_missing_or_empty"
        return _finalize(summary)

    # Locate bundled Haar cascades shipped with opencv-python-headless.
    cascade_root = getattr(cv2.data, "haarcascades", "")
    face_cascade_file = face_cascade_path or os.path.join(cascade_root, "haarcascade_frontalface_default.xml")
    eye_cascade_file = eye_cascade_path or os.path.join(cascade_root, "haarcascade_eye.xml")

    try:
        face_cascade = cv2.CascadeClassifier(face_cascade_file)
        eye_cascade = cv2.CascadeClassifier(eye_cascade_file)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load Haar cascades: %s", exc)
        summary["analysis_status"] = "failed"
        summary["error"] = "cascade_load_failed"
        return _finalize(summary)

    if face_cascade.empty():
        summary["analysis_status"] = "failed"
        summary["error"] = "cascade_load_failed"
        return _finalize(summary)

    cap = None
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            summary["analysis_status"] = "failed"
            summary["error"] = "cannot_open"
            return _finalize(summary)

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (fps > 0.0) or fps != fps:
            fps = 25.0  # sane default when container metadata is missing
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else None
        summary["video"] = {
            "fps": round(fps, 3), "frames_total": frame_count,
            "duration_seconds": round(duration, 3) if duration else None,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        }

        sample_seconds = max(0.1, float(sample_seconds or 0.5))
        # Sample roughly every `sample_seconds`; `step` frames between samples.
        step = max(1, int(round(fps * sample_seconds)))
        min_face = max(20, int(face_min_size))

        events: list[dict] = []
        frames_sampled = 0
        frames_with_face = 0
        frames_multiple = 0

        # Period trackers
        absence: _Period | None = None        # face not detected
        multiple: _Period | None = None       # multiple faces
        attention: _Period | None = None      # possible attention change
        absence_closed_emitted_extended = False

        prev_cx = prev_cy = None
        frame_idx = 0
        last_ts = 0.0

        while True:
            if frames_sampled >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            # Only process every `step`-th frame; skip decode work otherwise.
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            ts = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts = (ts / 1000.0) if (ts and ts == ts) else (frame_idx / fps)
            last_ts = ts
            frames_sampled += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # equalizeHist improves robustness to lighting variation.
            gray = cv2.equalizeHist(gray)
            h, w = gray.shape[:2]

            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5,
                minSize=(min_face, min_face), flags=cv2.CASCADE_SCALE_IMAGE,
            )
            faces = list(faces) if faces is not None else []
            n_faces = len(faces)

            face_present = n_faces >= 1
            if face_present:
                frames_with_face += 1
            if n_faces >= 2:
                frames_multiple += 1

            # --- face-not-detected periods ---------------------------------
            if not face_present:
                if absence is None:
                    absence = _Period(EVENT_FACE_NOT_DETECTED, LABEL_FACE_NOT_DETECTED, ts)
                    absence_closed_emitted_extended = False
                else:
                    absence.count += 1
            else:
                if absence is not None:
                    period_len = ts - absence.start
                    closed = absence.close(ts)
                    if period_len >= face_absence_min_seconds:
                        events.append(closed)
                        # Extended camera absence is emitted once per period.
                        if period_len >= extended_absence_seconds and not absence_closed_emitted_extended:
                            events.append({
                                "type": EVENT_EXTENDED_ABSENCE, "label": LABEL_EXTENDED_ABSENCE,
                                "timestamp_seconds": round(absence.start, 3),
                                "end_seconds": round(ts, 3),
                                "duration_seconds": round(period_len, 3),
                            })
                    absence = None

            # --- multiple-faces periods ------------------------------------
            if n_faces >= 2:
                if multiple is None:
                    multiple = _Period(EVENT_MULTIPLE_FACES, LABEL_MULTIPLE_FACES, ts)
                else:
                    multiple.count += 1
            else:
                if multiple is not None:
                    period_len = ts - multiple.start
                    closed = multiple.close(ts)
                    if period_len >= multiple_face_min_seconds:
                        events.append(closed)
                    multiple = None

            # --- possible attention change (best-effort proxy) -------------
            looking_away = False
            if face_present:
                # Use the largest face.
                (fx, fy, fw, fh) = max(faces, key=lambda r: r[2] * r[3])
                cx = (fx + fw / 2.0) / float(w or 1)
                cy = (fy + fh / 2.0) / float(h or 1)

                eyes = 0
                if not eye_cascade.empty():
                    roi = gray[int(fy):int(fy + fh), int(fx):int(fx + fw)]
                    if roi.size:
                        found_eyes = eye_cascade.detectMultiScale(
                            roi, scaleFactor=1.1, minNeighbors=5,
                            minSize=(max(10, min_face // 4), max(10, min_face // 4)),
                        )
                        eyes = len(found_eyes) if found_eyes is not None else 0

                off_center = abs(cx - 0.5) > 0.20 or abs(cy - 0.5) > 0.25
                # significant position drift vs previous sample
                drift = False
                if prev_cx is not None and prev_cy is not None:
                    drift = abs(cx - prev_cx) > 0.18 or abs(cy - prev_cy) > 0.18
                prev_cx, prev_cy = cx, cy

                # Conservative proxy; never claims gaze/emotion certainty.
                looking_away = (eyes == 0) or off_center or drift

            if looking_away:
                if attention is None:
                    attention = _Period(EVENT_ATTENTION_CHANGE, LABEL_ATTENTION_CHANGE, ts)
                else:
                    attention.count += 1
            else:
                if attention is not None:
                    period_len = ts - attention.start
                    closed = attention.close(ts)
                    if period_len >= attention_min_seconds:
                        events.append(closed)
                    attention = None

        # ---- close any open periods at end of video -----------------------
        end_ts = last_ts
        if absence is not None:
            period_len = end_ts - absence.start
            if period_len >= face_absence_min_seconds:
                events.append(absence.close(end_ts))
                if period_len >= extended_absence_seconds:
                    events.append({
                        "type": EVENT_EXTENDED_ABSENCE, "label": LABEL_EXTENDED_ABSENCE,
                        "timestamp_seconds": round(absence.start, 3),
                        "end_seconds": round(end_ts, 3),
                        "duration_seconds": round(period_len, 3),
                    })
        if multiple is not None and (end_ts - multiple.start) >= multiple_face_min_seconds:
            events.append(multiple.close(end_ts))
        if attention is not None and (end_ts - attention.start) >= attention_min_seconds:
            events.append(attention.close(end_ts))

        events.sort(key=lambda e: e.get("timestamp_seconds", 0.0))

        summary.update({
            "analysis_status": "completed",
            "frames_sampled": frames_sampled,
            "sample_seconds": sample_seconds,
            "frames_with_face": frames_with_face,
            "frames_multiple_faces": frames_multiple,
            "events": events,
        })
        if frames_sampled == 0:
            summary["analysis_status"] = "failed"
            summary["error"] = "no_frames_decoded"
    except Exception as exc:  # noqa: BLE001 - never propagate OpenCV internals
        logger.warning("analyze_recording failed for %s: %s", os.path.basename(video_path), exc)
        summary["analysis_status"] = "failed"
        summary["error"] = "analysis_error"
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    return _finalize(summary)


def _empty_summary() -> dict:
    return {
        "analysis_status": "pending",
        "frames_sampled": 0,
        "sample_seconds": None,
        "frames_with_face": 0,
        "frames_multiple_faces": 0,
        "video": {},
        "events": [],
        "client_events": [],
        "counts": {},
        "notice": DISCLAIMER,
        "error": None,
    }


def _normalize_client_events(raw: list) -> list[dict]:
    """Sanitize client-supplied events (browser visibility/focus/camera)."""
    out = []
    allowed = {
        EVENT_TAB_HIDDEN, EVENT_TAB_VISIBLE, EVENT_WINDOW_BLUR, EVENT_WINDOW_FOCUS,
        EVENT_CAMERA_DISCONNECTED, EVENT_CAMERA_RECONNECTED, EVENT_RECORDING_ERROR,
        EVENT_RECORDING_INCOMPLETE, EVENT_PAGE_UNLOADED, "recording_paused", "recording_resumed",
        "microphone_disconnected", "screen_sharing_started", "screen_sharing_stopped", "screen_sharing_interrupted",
    }
    for item in raw:
        if not isinstance(item, dict):
            continue
        etype = str(item.get("type") or "").strip()[:64]
        if etype not in allowed:
            continue
        ev = {
            "type": etype,
            "label": _client_label(etype),
            "timestamp_seconds": _safe_float(item.get("timestamp_seconds", item.get("at")), 0.0),
            "wall_clock": _safe_str(item.get("wall_clock"), 64),
            "detail": _safe_str(item.get("detail"), 200),
        }
        dur = _safe_float(item.get("duration_seconds"), None)
        if dur is not None:
            ev["duration_seconds"] = round(max(0.0, dur), 3)
        out.append(ev)
    out.sort(key=lambda e: e.get("timestamp_seconds", 0.0))
    return out


def _client_label(etype: str) -> str:
    return {
        EVENT_TAB_HIDDEN: LABEL_TAB_VISIBILITY, EVENT_TAB_VISIBLE: LABEL_TAB_VISIBILITY,
        EVENT_WINDOW_BLUR: LABEL_WINDOW_FOCUS_LOSS, EVENT_WINDOW_FOCUS: LABEL_WINDOW_FOCUS_LOSS,
        EVENT_CAMERA_DISCONNECTED: LABEL_CAMERA_DISCONNECTED,
        EVENT_CAMERA_RECONNECTED: "Camera reconnected",
        EVENT_RECORDING_ERROR: "Recording error", EVENT_RECORDING_INCOMPLETE: "Recording incomplete",
        EVENT_PAGE_UNLOADED: "Page unloaded", "recording_paused": "Recording paused",
        "recording_resumed": "Recording resumed",
    }.get(etype, etype)


def _safe_float(value, default):
    try:
        if value is None:
            return default
        f = float(value)
        return f if f == f else default  # NaN guard
    except (TypeError, ValueError):
        return default


def _safe_str(value, maxlen: int) -> str:
    if value is None:
        return ""
    return str(value)[:maxlen]


def _finalize(summary: dict) -> dict:
    """Compute neutral counts + merged event timeline."""
    events = summary.get("events", [])
    client = summary.get("client_events", [])

    def count(pred):
        return sum(1 for e in events if pred(e))

    client_types = [c.get("type") for c in client]

    tab_visibility_change_count = sum(1 for t in client_types if t in TAB_VISIBILITY_TYPES)
    tab_hidden_count = sum(1 for t in client_types if t in TAB_HIDDEN_TYPES)
    window_focus_loss_count = sum(1 for t in client_types if t in WINDOW_FOCUS_LOSS_TYPES)
    window_event_count = sum(1 for t in client_types if t in WINDOW_FOCUS_TYPES)

    counts = {
        "face_not_detected_count": count(lambda e: e["type"] == EVENT_FACE_NOT_DETECTED),
        "multiple_faces_detected_count": count(lambda e: e["type"] == EVENT_MULTIPLE_FACES),
        "possible_attention_change_count": count(lambda e: e["type"] == EVENT_ATTENTION_CHANGE),
        "extended_camera_absence_count": count(lambda e: e["type"] == EVENT_EXTENDED_ABSENCE),
        "tab_visibility_change_count": tab_visibility_change_count,
        "tab_hidden_count": tab_hidden_count,
        "window_focus_loss_count": window_focus_loss_count,
        "window_focus_event_count": window_event_count,
        "camera_disconnected_count": sum(1 for t in client_types if t == EVENT_CAMERA_DISCONNECTED),
    }
    summary["counts"] = counts
    summary["total_face_not_detected_events"] = counts["face_not_detected_count"]
    summary["total_multiple_face_events"] = counts["multiple_faces_detected_count"]
    summary["total_possible_attention_change_events"] = counts["possible_attention_change_count"]
    summary["total_tab_visibility_changes"] = counts["tab_visibility_change_count"]
    summary["total_window_focus_loss_events"] = counts["window_focus_loss_count"]
    # Combined timeline (video-derived + browser-derived), sorted by time.
    timeline = [dict(e, source="video") for e in events] + [dict(c, source="browser") for c in client]
    timeline.sort(key=lambda e: e.get("timestamp_seconds", 0.0))
    summary["timeline"] = timeline
    summary["notice"] = DISCLAIMER
    return summary
