/* Intervia optional screen sharing.
 *
 * EXPLICIT: nothing is captured without the candidate clicking "Share Screen"
 * AND granting the browser's native permission prompt. Separate screen
 * MediaRecorder (not mixed with webcam), separate consent, private secure
 * storage, timestamps synchronized with the interview clock. Detects stop /
 * interruption. No bypassing browser permissions; no secret capture.
 * Screen sharing cannot see second devices, hidden notes, unshared displays;
 * it never guarantees cheating prevention.
 */
(function () {
  "use strict";

  var CFG = window.INTERVIA_CAMERA || {};
  var SCREEN = {
    stream: null, recorder: null, screenId: null, chunkIndex: 0, queue: Promise.resolve(),
    sharing: false, startedAt: null, uploadFailed: false,
  };

  function $(id) { return document.getElementById(id); }
  function csrf() { return CFG.csrfToken || (document.querySelector('input[name="csrf_token"]') || {}).value || ""; }
  function base() { return (CFG.urls && CFG.urls.screenBase) || ("/interview/" + CFG.sessionId + "/screen"); }
  function recUrl(t, id) { return String(t).replace(/\/0$/, "/" + id); }

  function setStatus(state, text) {
    var el = $("screenStatus"); if (el) el.setAttribute("data-state", state);
    var t = $("screenStatusText"); if (t) t.textContent = text;
    var btn = $("shareScreenBtn"); if (btn) btn.textContent = SCREEN.sharing ? "Stop sharing" : "Share Screen";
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

  function startScreenShare() {
    if (SCREEN.sharing) { stopScreenShare(false); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      setStatus("unsupported", "Screen sharing is not supported in this browser.");
      return;
    }
    // explicit separate consent for screen sharing
    var consent = $("screenConsent");
    if (consent && !consent.checked) { setStatus("denied", "Accept screen-sharing consent first."); return; }

    setStatus("pending", "Requesting screen sharing…");
    navigator.mediaDevices.getDisplayMedia({ video: true, audio: true }).then(function (stream) {
      SCREEN.stream = stream;
      var preview = $("screenPreview"); if (preview) { preview.srcObject = stream; try { preview.play(); } catch (e) {} }
      // candidate stops sharing via browser UI
      stream.getVideoTracks().forEach(function (track) {
        track.onended = function () { onScreenStopped(true); };
      });

      var mime = pickMime();
      var rec;
      try { rec = new MediaRecorder(stream, mime ? { mimeType: mime } : {}); }
      catch (e1) { try { rec = new MediaRecorder(stream); } catch (e2) { return onScreenError(e2); } }
      SCREEN.recorder = rec;
      SCREEN.chunkIndex = 0; SCREEN.queue = Promise.resolve(); SCREEN.uploadFailed = false;

      postJson(base() + "/start", {
        consent: true, mime_type: baseMime(mime || "video/webm"),
        original_filename: "screen-" + CFG.sessionId + "." + (baseMime(mime) === "video/mp4" ? "mp4" : "webm"),
        started_at_offset_seconds: offsetSeconds(),
      }).then(function (resp) {
        if (!resp || !resp.ok || !resp.screen_recording_id) { onScreenError(new Error("start_failed")); return; }
        SCREEN.screenId = resp.screen_recording_id;
        SCREEN.sharing = true;
        SCREEN.startedAt = Date.now();
        rec.ondataavailable = function (ev) { if (ev.data && ev.data.size > 0) enqueue(ev.data); };
        rec.onerror = function (e) { onScreenError(e.error || e); };
        try { rec.start(5000); } catch (e3) { try { rec.start(); } catch (e4) { return onScreenError(e4); } }
        setStatus("sharing", "Screen sharing active");
        sendEvent("screen_sharing_started", {});
      });
    }).catch(function (err) {
      var name = err && err.name ? err.name : "error";
      // permission denied / user cancelled / unsupported
      setStatus("denied", name === "NotAllowedError" ? "Screen sharing permission denied." : "Screen sharing cancelled.");
      sendEvent("screen_sharing_interrupted", { reason: name });
      SCREEN.sharing = false;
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
    setStatus("idle", "Screen sharing stopped");
    var flush = new Promise(function (resolve) {
      if (!rec || rec.state === "inactive") { resolve(); return; }
      var done = false; var fin = function () { if (!done) { done = true; resolve(); } };
      rec.onstop = fin; try { rec.stop(); } catch (e) { fin(); } setTimeout(fin, 1500);
    });
    flush.then(function () { return SCREEN.queue; }).then(function () {
      if (id) postJson(recUrl((CFG.urls && CFG.urls.screenCompleteT) || (base() + "/0/complete"), id), {});
      if (SCREEN.stream) { SCREEN.stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) {} }); SCREEN.stream = null; }
      var preview = $("screenPreview"); if (preview) preview.srcObject = null;
    });
  }

  function onScreenError(err) {
    SCREEN.uploadFailed = true;
    setStatus("error", "Screen recording error; it will not be reported as fully saved.");
    sendEvent("screen_sharing_interrupted", { reason: (err && err.name) || "error" });
    stopScreenShare(true);
  }

  function init() {
    var btn = $("shareScreenBtn"); if (btn) btn.addEventListener("click", startScreenShare);
  }

  window.InterviaScreenShare = {
    start: startScreenShare, stop: function () { onScreenStopped(false); },
    snapshot: function () { return { sharing: SCREEN.sharing, screenId: SCREEN.screenId }; },
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
