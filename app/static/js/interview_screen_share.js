/* Intervia optional screen sharing.
 *
 * EXPLICIT: nothing is captured without the candidate clicking "Enable Screen
 * Sharing" AND granting the browser's native permission prompt. Screen sharing
 * permission is SEPARATE from camera + microphone permission. Uses the native
 * `navigator.mediaDevices.getDisplayMedia()` API so the browser shows its own
 * screen/window/tab selection dialog. Separate screen MediaRecorder (not mixed
 * with webcam), separate consent, private secure storage, timestamps
 * synchronized with the interview clock. Detects stop / interruption (incl.
 * the browser's own "Stop sharing" control). No bypassing browser permissions;
 * no secret capture; no auto-start. Screen sharing cannot see second devices,
 * hidden notes, unshared displays; it never guarantees cheating prevention.
 *
 * Clear states: Not enabled | Waiting for permission | Screen sharing active |
 * Permission denied | Screen sharing stopped (+ unsupported / insecure).
 */
(function () {
  "use strict";

  var CFG = window.INTERVIA_CAMERA || {};

  // Screen-sharing states (clear, honest; never claim active without a stream).
  var SS_NOT_ENABLED = "not_enabled";
  var SS_PENDING = "pending";
  var SS_SHARING = "sharing";
  var SS_DENIED = "denied";
  var SS_STOPPED = "stopped";
  var SS_UNSUPPORTED = "unsupported";
  var SS_INSECURE = "insecure";
  var SS_ERROR = "error";
  var STATE_TEXT = {};
  STATE_TEXT[SS_NOT_ENABLED] = "Not enabled";
  STATE_TEXT[SS_PENDING] = "Waiting for permission";
  STATE_TEXT[SS_SHARING] = "Screen sharing active";
  STATE_TEXT[SS_DENIED] = "Permission denied";
  STATE_TEXT[SS_STOPPED] = "Screen sharing stopped";
  STATE_TEXT[SS_UNSUPPORTED] = "Screen sharing not supported";
  STATE_TEXT[SS_INSECURE] = "Screen sharing requires a secure (HTTPS) connection";
  STATE_TEXT[SS_ERROR] = "Screen sharing error";

  var SCREEN = {
    stream: null, recorder: null, screenId: null, chunkIndex: 0, queue: Promise.resolve(),
    sharing: false, startedAt: null, uploadFailed: false, state: SS_NOT_ENABLED,
  };

  function $(id) { return document.getElementById(id); }
  function csrf() { return CFG.csrfToken || (document.querySelector('input[name="csrf_token"]') || {}).value || ""; }
  function base() { return (CFG.urls && CFG.urls.screenBase) || ("/interview/" + CFG.sessionId + "/screen"); }
  function recUrl(t, id) { return String(t).replace(/\/0$/, "/" + id); }

  function secureContextOK() { return window.isSecureContext !== false; }
  function displayMediaSupported() {
    return !!(navigator.mediaDevices && typeof navigator.mediaDevices.getDisplayMedia === "function");
  }
  function streamActive(stream) {
    if (!stream || !stream.getVideoTracks) return false;
    var tracks = stream.getVideoTracks();
    return tracks.length > 0 && tracks.some(function (t) { return t.readyState === "live"; });
  }

  /* Single source of truth for status; never claim sharing without a live stream. */
  function setScreenState(state, textOverride) {
    if (state === SS_SHARING && !streamActive(SCREEN.stream)) state = SS_STOPPED;
    SCREEN.state = state;
    SCREEN.sharing = (state === SS_SHARING);
    var label = textOverride || STATE_TEXT[state] || state;
    var el = $("screenStatus"); if (el) el.setAttribute("data-state", state);
    var t = $("screenStatusText"); if (t) t.textContent = label;
    var btn = $("shareScreenBtn");
    if (btn) {
      btn.textContent = SCREEN.sharing ? "Stop sharing" : "Enable Screen Sharing";
      btn.setAttribute("aria-pressed", SCREEN.sharing ? "true" : "false");
    }
    // reflect screen-sharing status in the monitoring panel
    var mon = $("monScreen");
    if (mon) {
      var val = mon.querySelector(".mon-value");
      var on = SCREEN.sharing;
      var monLabel = on ? "On" : (state === SS_PENDING ? "Waiting" : "Off");
      if (val) val.textContent = monLabel; else mon.textContent = monLabel;
      mon.classList.toggle("is-active", on); mon.setAttribute("data-active", on ? "true" : "false");
    }
  }

  // Backwards-compatible alias (older callers used setStatus(state,text)).
  function setStatus(state, text) {
    var map = { idle: SS_NOT_ENABLED, pending: SS_PENDING, sharing: SS_SHARING, denied: SS_DENIED, unsupported: SS_UNSUPPORTED, error: SS_ERROR };
    setScreenState(map[state] || state, text);
  }

  function pickMime() {
    if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) return null;
    var c = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
    for (var i = 0; i < c.length; i++) { try { if (MediaRecorder.isTypeSupported(c[i])) return c[i]; } catch (e) {} }
    return null;
  }
  function baseMime(m) { return (m || "").split(";")[0].trim() || "video/webm"; }

  function postJson(url, obj) {
    return fetch(url, { method: "POST", headers: { "Content-Type": "application/json", "X-CSRFToken": csrf(), "X-Requested-With": "XMLHttpRequest" }, body: JSON.stringify(obj || {}), credentials: "same-origin" })
      .then(function (r) { return r.json().catch(function () { return { ok: false }; }); }).catch(function () { return { ok: false }; });
  }

  function sendEvent(type, extra) {
    if (!SCREEN.screenId) return;
    var ts = SCREEN.startedAt ? (Date.now() - SCREEN.startedAt) / 1000 : 0;
    var payload = Object.assign({ type: type, timestamp_seconds: Math.round(ts * 1000) / 1000 }, extra || {});
    // screen-sharing events also recorded server-side
    postJson(recUrl((CFG.urls && CFG.urls.screenEventT) || (base() + "/0/event"), SCREEN.screenId), payload);
  }

  function offsetSeconds() {
    try {
      var snap = window.InterviaCamera && window.InterviaCamera.snapshot && window.InterviaCamera.snapshot();
      if (snap && snap.recordingStartedAtMs) return Math.max(0, (Date.now() - snap.recordingStartedAtMs) / 1000);
    } catch (e) {}
    return null;
  }

  /* Surface a clear message in the screen-sharing status area. */
  function notifyScreen(msg) {
    var el = $("screenStatus"); // status pill already shows text; keep honest
    try { console.log("[screen-share]", msg); } catch (e) {}
  }

  /* Called ONLY from an explicit click. Requests native permission.
     Uses navigator.mediaDevices.getDisplayMedia() so the browser shows its
     native screen/window/tab dialog. Screen-sharing permission is SEPARATE
     from camera + microphone. Never pretends active without a live stream. */
  async function startScreenShare() {
    if (SCREEN.sharing) { stopScreenShare(false); return; }

    // Unsupported browser (navigator.mediaDevices / getDisplayMedia missing).
    if (typeof navigator === "undefined" || !navigator.mediaDevices ||
        typeof navigator.mediaDevices.getDisplayMedia !== "function") {
      setScreenState(SS_UNSUPPORTED, "Screen sharing is not supported in this browser.");
      notifyScreen("getDisplayMedia unsupported");
      return;
    }
    // Insecure origin (HTTPS or localhost required).
    if (!secureContextOK()) {
      setScreenState(SS_INSECURE, "Screen sharing requires a secure (HTTPS or localhost) connection.");
      notifyScreen("insecure context");
      return;
    }

    // Waiting for permission; browser shows its native dialog next.
    setScreenState(SS_PENDING, "Waiting for permission");
    var stream = null;
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
    } catch (err) {
      // Some platforms can't capture audio; retry video-only once (separate perm).
      var nm = err && err.name ? err.name : "error";
      if (nm === "NotFoundError" || nm === "OverconstrainedError" || nm === "NotReadableError" || nm === "TypeError") {
        try { stream = await navigator.mediaDevices.getDisplayMedia({ video: true }); }
        catch (err2) { stream = null; err = err2; }
      }
      if (!stream) { handleShareError(err); return; }
    }

    if (!stream || !streamActive(stream)) {
      try { if (stream && stream.getTracks) stream.getTracks().forEach(function (t) { t.stop(); }); } catch (e) {}
      setScreenState(SS_ERROR, "No screen could be captured. Please try again.");
      SCREEN.sharing = false; SCREEN.stream = null;
      return;
    }

    SCREEN.stream = stream;
    var preview = $("screenPreview"); if (preview) { preview.srcObject = stream; preview.hidden = false; try { preview.play(); } catch (e) {} }
    // candidate stops sharing via browser UI ("Stop sharing")
    stream.getVideoTracks().forEach(function (track) {
      track.onended = function () { onScreenStopped(true); };
      track.onmute = function () { if (!streamActive(stream)) onScreenStopped(true); };
    });
    if (stream.addEventListener) {
      stream.addEventListener("removetrack", function () { if (!streamActive(stream)) onScreenStopped(true); });
      stream.addEventListener("inactive", function () { onScreenStopped(true); });
    }

    // Do NOT pretend sharing active until a real live stream exists.
    setScreenState(SS_SHARING, "Screen sharing active");

    // Screen recording only starts now, after user interaction + permission.
    startScreenRecording(stream, baseMime(pickMime() || "video/webm"));
  }

  function handleShareError(err) {
    var name = err && err.name ? err.name : "error";
    var denied = (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError");
    var noDevice = (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "NotReadableError" || name === "OverconstrainedError");
    SCREEN.sharing = false; SCREEN.stream = null;
    if (denied) setScreenState(SS_DENIED, name === "SecurityError" ? "Screen sharing blocked by a security restriction." : "Permission denied");
    else if (noDevice) setScreenState(SS_ERROR, "No shareable screen/window/tab is available.");
    else if (name === "AbortError") setScreenState(SS_STOPPED, "Screen sharing cancelled.");
    else setScreenState(SS_DENIED, "Screen sharing permission denied.");
    notifyScreen("share error " + name);
    sendEvent("screen_sharing_interrupted", { reason: name });
  }

  function startScreenRecording(stream, mimeBase) {
    var mime = pickMime();
    var rec;
    try { rec = new MediaRecorder(stream, mime ? { mimeType: mime } : {}); }
    catch (e1) { try { rec = new MediaRecorder(stream); } catch (e2) { return onScreenError(e2); } }
    SCREEN.recorder = rec;
    SCREEN.chunkIndex = 0; SCREEN.queue = Promise.resolve(); SCREEN.uploadFailed = false;

    postJson(base() + "/start", {
      consent: true, mime_type: mimeBase,
      original_filename: "screen-" + CFG.sessionId + "." + (mimeBase === "video/mp4" ? "mp4" : "webm"),
      started_at_offset_seconds: offsetSeconds(),
    }).then(function (resp) {
      if (!resp || !resp.ok || !resp.screen_recording_id) { onScreenError(new Error("start_failed")); return; }
      SCREEN.screenId = resp.screen_recording_id;
      SCREEN.startedAt = Date.now();
      rec.ondataavailable = function (ev) { if (ev.data && ev.data.size > 0) enqueue(ev.data); };
      rec.onerror = function (e) { onScreenError(e.error || e); };
      try { rec.start(5000); } catch (e3) { try { rec.start(); } catch (e4) { return onScreenError(e4); } }
      sendEvent("screen_sharing_started", {});
    });
  }

  function enqueue(blob) {
    var index = SCREEN.chunkIndex++;
    var id = SCREEN.screenId;
    SCREEN.queue = SCREEN.queue.then(function () {
      return fetch(recUrl((CFG.urls && CFG.urls.screenChunkT) || (base() + "/0/chunk"), id) + "?chunk_index=" + index, {
        method: "POST", headers: { "Content-Type": "application/octet-stream", "X-CSRFToken": csrf(), "X-Requested-With": "XMLHttpRequest" },
        body: blob, credentials: "same-origin",
      }).then(function (r) { if (!r.ok) SCREEN.uploadFailed = true; }).catch(function () { SCREEN.uploadFailed = true; });
    });
  }

  function onScreenStopped(interrupted) {
    // browser UI stop / track ended / cancelled
    sendEvent(interrupted ? "screen_sharing_interrupted" : "screen_sharing_stopped", {});
    postJson(recUrl((CFG.urls && CFG.urls.screenStoppedT) || (base() + "/0/stopped"), SCREEN.screenId || 0), { interrupted: !!interrupted });
    stopScreenShare(interrupted);
  }

  function stopScreenShare(interrupted) {
    var rec = SCREEN.recorder;
    var id = SCREEN.screenId;
    SCREEN.sharing = false;
    var stream = SCREEN.stream; SCREEN.stream = null;
    setScreenState(SS_STOPPED, "Screen sharing stopped");
    var flush = new Promise(function (resolve) {
      if (!rec || rec.state === "inactive") { resolve(); return; }
      var done = false; var fin = function () { if (!done) { done = true; resolve(); } };
      rec.onstop = fin; try { rec.stop(); } catch (e) { fin(); } setTimeout(fin, 1500);
    });
    flush.then(function () { return SCREEN.queue; }).then(function () {
      if (id) postJson(recUrl((CFG.urls && CFG.urls.screenCompleteT) || (base() + "/0/complete"), id), {});
      if (stream) { stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) {} }); }
      var preview = $("screenPreview"); if (preview) { preview.srcObject = null; }
    });
  }

  function onScreenError(err) {
    SCREEN.uploadFailed = true;
    setScreenState(SS_ERROR, "Screen recording error; it will not be reported as fully saved.");
    sendEvent("screen_sharing_interrupted", { reason: (err && err.name) || "error" });
    stopScreenShare(true);
  }

  function init() {
    var btn = $("shareScreenBtn");
    if (btn) btn.addEventListener("click", function (ev) { ev.preventDefault(); startScreenShare(); });
    setScreenState(SS_NOT_ENABLED, "Not enabled");
    // cleanup on leaving the page
    window.addEventListener("pagehide", function () { if (SCREEN.sharing) stopScreenShare(true); });
    window.addEventListener("beforeunload", function () { if (SCREEN.sharing) stopScreenShare(true); });
  }

  window.InterviaScreenShare = {
    start: startScreenShare, stop: function () { onScreenStopped(false); },
    snapshot: function () { return { sharing: SCREEN.sharing, screenId: SCREEN.screenId, state: SCREEN.state, active: streamActive(SCREEN.stream) }; },
    // read-only status labels
    STATES: STATE_TEXT,
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
