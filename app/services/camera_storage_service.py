"""Secure private storage for interview webcam recordings.

- Files live OUTSIDE `static/`, in a configurable private directory.
- Stored names are server-generated (`uuid4` + allow-listed extension); the
  client's original filename is never used for a path.
- Path traversal is prevented by resolving + verifying containment under the
  storage root before any read/write/delete.
- Actual file content is validated (magic bytes + OpenCV decode probe).
- No internal filesystem paths are ever returned to callers for templates.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import uuid

logger = logging.getLogger(__name__)

# Allowed stored extensions (subset the browser can produce + OpenCV can read).
ALLOWED_RECORDING_EXTENSIONS = {"webm", "mp4", "mov", "m4v", "mkv", "avi"}
# Canonical extension per normalized container.
_CONTAINER_TO_EXT = {"webm": "webm", "mkv": "mkv", "mp4": "mp4", "mov": "mov", "avi": "avi"}

# Allowed MIME types for the *recording* itself (not per-chunk).
ALLOWED_RECORDING_MIME_TYPES = {
    "video/webm", "video/mp4", "video/quicktime", "video/x-matroska",
    "video/x-msvideo", "video/avi", "video/m4v", "video/mpeg",
}

_SAFE_EXT_RE = re.compile(r"^[a-z0-9]{1,5}$")


class StorageError(Exception):
    """Raised for unsafe paths or invalid recordings (message is user-safe)."""


def storage_root(app_config: dict) -> str:
    root = app_config.get("RECORDING_STORAGE_DIR") or os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
        "instance", "interview_recordings",
    )
    root = os.path.abspath(root)
    os.makedirs(root, exist_ok=True)
    return root


def _safe_extension(original_filename: str | None, fallback: str = "webm") -> str:
    name = (original_filename or "").replace("\\", "/").split("/")[-1]
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext and _SAFE_EXT_RE.match(ext) and ext in ALLOWED_RECORDING_EXTENSIONS:
        return ext
    return fallback


def safe_original_filename(original_filename: str | None, maxlen: int = 255) -> str:
    """Sanitized display-only original filename (never used for storage path)."""
    name = (original_filename or "").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    name = name.replace("..", ".")
    return (name or "recording")[:maxlen]


def generate_stored_name(user_id: int, extension: str) -> str:
    """Return a server-generated relative storage key with a safe name."""
    ext = extension.lower() if extension.lower() in ALLOWED_RECORDING_EXTENSIONS else "webm"
    per_user = str(int(user_id))
    return os.path.join(per_user, f"{uuid.uuid4().hex}.{ext}")


def resolve_within(root: str, rel_key: str) -> str:
    """Resolve `rel_key` under `root`, guaranteeing containment (no traversal)."""
    if not rel_key or "\x00" in rel_key:
        raise StorageError("Invalid storage key.")
    # Reject absolute paths outright (POSIX + Windows + UNC).
    if os.path.isabs(rel_key) or rel_key.startswith(("\\\\", "//", "\\", "/")):
        raise StorageError("Absolute paths are not allowed.")
    # Normalize and reject absolute/escaping paths.
    rel_norm = os.path.normpath(rel_key).lstrip("\\/")
    root_abs = os.path.abspath(root)
    target = os.path.abspath(os.path.join(root_abs, rel_norm))
    # commonpath check — must be strictly inside root.
    if os.path.commonpath([root_abs, target]) != root_abs:
        raise StorageError("Path escapes storage root.")
    if target == root_abs:
        raise StorageError("Refusing to operate on storage root.")
    return target


def sniff_and_validate_video(path: str) -> tuple[bool, str]:
    """Validate actual content; returns (ok, reason)."""
    from app.services.camera_monitoring_service import probe_video, sniff_video_container

    if not os.path.isfile(path):
        return False, "file_missing"
    if os.path.getsize(path) <= 0:
        return False, "empty_file"
    container = sniff_video_container(path)
    if container is None:
        return False, "unrecognized_container"
    probe = probe_video(path)
    if not probe.get("readable"):
        return False, probe.get("error") or "not_decodable"
    return True, container


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def part_path_for(abs_path: str) -> str:
    return abs_path + ".part"


def extension_for_container(container: str | None, original_filename: str | None) -> str:
    if container in _CONTAINER_TO_EXT:
        return _CONTAINER_TO_EXT[container]
    return _safe_extension(original_filename, "webm")


def normalize_mime(mime: str | None) -> str:
    m = (mime or "").strip().lower().split(";")[0].strip()
    # Normalize a few common aliases.
    aliases = {
        "video/x-matroska": "video/x-matroska", "video/mkv": "video/x-matroska",
        "video/x-msvideo": "video/x-msvideo", "video/avi": "video/avi",
        "video/quicktime": "video/quicktime", "video/mov": "video/quicktime",
    }
    return aliases.get(m, m)


def is_allowed_mime(mime: str | None) -> bool:
    return normalize_mime(mime) in ALLOWED_RECORDING_MIME_TYPES


def mime_for_extension(ext: str) -> str:
    return {
        "webm": "video/webm", "mp4": "video/mp4", "m4v": "video/mp4",
        "mov": "video/quicktime", "mkv": "video/x-matroska", "avi": "video/x-msvideo",
    }.get(ext.lower(), "application/octet-stream")
