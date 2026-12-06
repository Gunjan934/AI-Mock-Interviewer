/* Intervia camera recording + monitoring module.
 *
 * Integrated into the existing interview room. No framework. Preserves the
 * existing question/answer form names, CSRF tokens, routes and pause/end
 * behavior. Recording NEVER starts silently: it requires camera permission +
 * explicit consent + an explicit "Start interview & begin recording" action.
 *
 * Recording is kept alive across questions by submitting the existing answer
 * and pause/resume forms via fetch (same routes, same fields, same CSRF) and
 * updating the interview area in place — so MediaRecorder is not destroyed by
 * a full page reload. A non-camera fallback leaves normal form submission
 * completely untouched. Chunked upload (MediaRecorder timeslice) sends ordered
 * pieces; nothing is claimed saved until the server validates it.
 */
(function () {
  "use strict";

  var CFG = window.INTERVIA_CAMERA || null;
  if (!CFG) return;

  var STATE = {
    stream: null,           // recording stream (combined when possible)
    cameraStream: null,     // video-only stream (camera permission independent)
    micStream: null,        // audio-only stream (microphone permission independent)
    micReady: false,        // microphone granted + live (separate from camera)
    recorder: null,
    recordingId: null,
    state: "idle",          // idle | ready | recording | paused | stopped | error
    cameraReady: false,
    cameraActive: false,    // recording active => intercept forms + AJAX
    pendingEvents: [],
    chunkQueue: Promise.resolve(),
    nextChunkIndex: 0,
    uploadFailed: false,
    stopping: false,
    elapsedMs: 0,
    segmentStartedAt: 0,
    timer: null,
    hiddenSince: null,
    blurredSince: null,
    mimeType: null,
    recordingStartedAt: null,
    incompleteHandled: false,
    incompleteRecordingId: null,
    pageUnloading: false,
  };

  /* ----------------------------- DOM helpers ----------------------------- */
  function $(id) { return document.getElementById(id); }
  function show(el, yes) { if (el) el.hidden = !yes; }

  var els = {};
  function bindEls() {
    els.setup = $("cameraSetup");
    els.preview = $("cameraPreview");
    els.placeholder = $("cameraPreviewPlaceholder");
    els.status = $("cameraStatus");
    els.statusText = $("cameraStatusText");
    els.enableBtn = $("cameraEnableBtn");
    els.testBtn = $("cameraTestBtn");
    els.testResult = $("cameraTestResult");
    els.help = $("cameraPermissionHelp");
    els.retryBtn = $("cameraRetryBtn");
    els.continueWithoutBtn = null; // removed: camera is mandatory
    els.consent = $("cameraConsent");
    els.startBtn = $("cameraStartBtn");
    els.gateHint = $("cameraGateHint");
    els.content = $("interviewContent");
    els.indicator = $("recordingIndicator");
    els.recTime = $("recTime");
    els.recState = $("recState");
    els.recLabel = $("recLabel");
    els.leaveNotice = $("leaveNotice");
    els.incomplete = $("incompleteNotice");
    els.incompleteText = $("incompleteText");
    els.recoverBtn = $("recoverRecordingBtn");
    els.dismissIncompleteBtn = $("dismissIncompleteBtn");
    els.shell = $("roomShell");
  }

  /* ----------------------------- CSRF + HTTP ----------------------------- */
  function csrfToken() {
    var cfg = CFG.csrfToken;
    if (cfg) return cfg;
    var meta = document.querySelector('meta[name="csrf-token"]');
    if (meta) return meta.getAttribute("content");
    var inp = document.querySelector('input[name="csrf_token"]');
    return inp ? inp.value : "";
  }

  function jsonHeaders() {
    return {
      "Content-Type": "application/json",
      "X-CSRFToken": csrfToken(),
      "X-Requested-With": "XMLHttpRequest",
      "Accept": "application/json",
    };
  }

  function postJson(url, obj) {
    return fetch(url, { method: "POST", headers: jsonHeaders(), body: JSON.stringify(obj || {}), credentials: "same-origin" })
      .then(function (r) { return r.json().catch(function () { return { ok: false }; }); })
      .catch(function () { return { ok: false, error: "network" }; });
  }

  function recUrl(template, id) {
    return String(template).replace(/\/0$/, "/" + id);
  }

  /* ----------------------------- Status ----------------------------- */
  function setCameraStatus(state, text) {
    if (!els.status) return;
    els.status.setAttribute("data-state", state);
    if (els.statusText) els.statusText.textContent = text;
  }

  function setMonValue(id, text, active) {
    var el = document.getElementById(id); if (!el) return;
    var val = el.querySelector(".mon-value");
    if (val) { val.textContent = text; } else { el.textContent = text; }
    el.classList.toggle("is-active", !!active);
    el.setAttribute("data-active", active ? "true" : "false");
  }

  /* AUDIO-RECORDING status (separate from mic-permission + speech recognition).
     Show Active/Paused ONLY when MediaRecorder is actually recording a live
     audio track; never infer it from speech recognition. */
  function hasLiveAudioTrack() {
    var s = STATE.stream;
    if (!s || !s.getAudioTracks) return false;
    return s.getAudioTracks().some(function (t) { return t.readyState === "live" && !t.muted && t.enabled !== false; });
  }
  function updateAudioRecordingStatus(state) {
    var hasAudio = hasLiveAudioTrack();
    if (state === "recording") setMonValue("monMic", hasAudio ? "Active" : "Inactive", hasAudio);
    else if (state === "paused") setMonValue("monMic", hasAudio ? "Paused" : "Inactive", hasAudio);
    else if (state === "error") setMonValue("monMic", "Error", false);
    else setMonValue("monMic", "Inactive", false); // not started / stopped
  }

  function setRecordingState(state) {
    STATE.state = state;
    // reflect audio-recording status in the monitoring panel (accurate; not tied to speech recognition)
    updateAudioRecordingStatus(state === "recording" ? "recording" : (state === "paused" ? "paused" : (state === "error" ? "error" : "inactive")));
    if (!els.indicator) return;
    if (state === "recording" || state === "paused") {
      show(els.indicator, true);
      els.indicator.classList.toggle("is-paused", state === "paused");
      if (els.recState) els.recState.textContent = state === "paused" ? "Paused" : "";
      if (els.recLabel) els.recLabel.textContent = state === "paused" ? "Recording paused" : "Recording";
    } else if (state === "stopped") {
      show(els.indicator, false);
    }
  }

  /* ----------------------------- Elapsed time ----------------------------- */
  function currentElapsedMs() {
    if (STATE.state === "recording") return STATE.elapsedMs + (Date.now() - STATE.segmentStartedAt);
    return STATE.elapsedMs;
  }
  function fmt(ms) {
    var total = Math.floor(ms / 1000);
    var h = Math.floor(total / 3600);
    var m = Math.floor((total % 3600) / 60);
    var s = total % 60;
    var mm = (m < 10 ? "0" : "") + m;
    var ss = (s < 10 ? "0" : "") + s;
    return h > 0 ? (h + ":" + mm + ":" + ss) : (mm + ":" + ss);
  }
  function tick() { if (els.recTime) els.recTime.textContent = fmt(currentElapsedMs()); }

  /* ----------------------------- Monitoring events ----------------------------- */
  function recordEvent(type, detail, extra) {
    var ev = {
      type: type,
      timestamp_seconds: Math.round((currentElapsedMs() / 1000) * 1000) / 1000,
      wall_clock: new Date().toISOString(),
      detail: detail || "",
    };
    if (extra) { for (var k in extra) { if (Object.prototype.hasOwnProperty.call(extra, k)) ev[k] = extra[k]; } }
    STATE.pendingEvents.push(ev);
    // Best-effort immediate persistence for leave/loss events.
    if (STATE.recordingId && (type === "tab_hidden" || type === "window_blur" || type === "camera_disconnected" || type === "page_unloaded")) {
      flushEvents(true);
    }
  }

  function flushEvents(useBeacon) {
    if (!STATE.recordingId || STATE.pendingEvents.length === 0) return;
    var events = STATE.pendingEvents.slice();
    STATE.pendingEvents = [];
    var url = recUrl(CFG.urls.events, STATE.recordingId);
    if (useBeacon && navigator.sendBeacon) {
      try {
        var fd = new FormData();
        fd.append("csrf_token", csrfToken());
        fd.append("events", JSON.stringify(events));
        navigator.sendBeacon(url, fd);
        return;
      } catch (e) { /* fall through to fetch */ }
    }
    postJson(url, { events: events }).then(function () {});
  }

  /* ----------------------------- MediaRecorder ----------------------------- */
  function pickMimeType() {
    if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) return null;
    var candidates = [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp8,opus",
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
      "video/mp4",
    ];
    for (var i = 0; i < candidates.length; i++) {
      try { if (MediaRecorder.isTypeSupported(candidates[i])) return candidates[i]; } catch (e) {}
    }
    return null; // let browser choose default
  }

  function baseMime(mime) { return (mime || "").split(";")[0].trim() || "video/webm"; }

  /* ----------------------------- Chunked upload ----------------------------- */
  function enqueueChunk(blob) {
    if (!STATE.recordingId || !blob || blob.size === 0) return;
    var index = STATE.nextChunkIndex++;
    STATE.chunkQueue = STATE.chunkQueue.then(function () { return uploadChunk(blob, index, 0); });
  }

  function uploadChunk(blob, index, attempt) {
    if (!STATE.recordingId) return Promise.resolve();
    var url = recUrl(CFG.urls.chunk, STATE.recordingId) + "?chunk_index=" + index;
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-CSRFToken": csrfToken(), "X-Requested-With": "XMLHttpRequest" },
      body: blob, credentials: "same-origin",
    }).then(function (r) {
      if (r.ok) return r.json().catch(function () { return {}; });
      return r.json().catch(function () { return {}; }).then(function (j) {
        // Strict ordering: resync to server's expected index once.
        if (r.status === 409 && typeof j.expected_chunk_index === "number" && attempt < 2) {
          STATE.nextChunkIndex = j.expected_chunk_index + 1;
          return uploadChunk(blob, j.expected_chunk_index, attempt + 1);
        }
        if (r.status === 413) { STATE.uploadFailed = true; throw new Error("size"); }
        throw new Error("chunk_failed");
      });
    }).catch(function (err) {
      // Retry a couple times with backoff; a failure marks incomplete, never "saved".
      if (attempt < 2 && (!err || err.message !== "size")) {
        return new Promise(function (res) { setTimeout(res, 400 * (attempt + 1)); })
          .then(function () { return uploadChunk(blob, index, attempt + 1); });
      }
      STATE.uploadFailed = true;
      return null;
    });
  }

  /* ----------------------------- Recording lifecycle ----------------------------- */
  function startRecording() {
    if (!STATE.stream || STATE.state === "recording") return;
    // Preserve existing MediaRecorder audio capture: ensure a mic track exists,
    // requested independently + explicitly here; recording still proceeds video-only if mic is blocked.
    ensureAudioForRecording().then(function () { _beginRecording(); });
  }

  function ensureAudioForRecording() {
    if (STATE.stream && STATE.stream.getAudioTracks && STATE.stream.getAudioTracks().length) return Promise.resolve();
    if (STATE.micStream && STATE.micStream.getAudioTracks && STATE.micStream.getAudioTracks().length) { rebuildStream(); return Promise.resolve(); }
    return requestMic().then(function () { rebuildStream(); }); // requestMic never rejects; video-only fallback
  }

  function _beginRecording() {
    if (!STATE.stream || STATE.state === "recording") return;
    var mime = pickMimeType();
    STATE.mimeType = mime || null;
    var opts = {};
    if (mime) opts.mimeType = mime;
    // suggest modest bitrates to keep files reasonable; not required
    opts.videoBitsPerSecond = 1500000;
    opts.audioBitsPerSecond = 96000;

    var recorder;
    try { recorder = new MediaRecorder(STATE.stream, opts); }
    catch (e1) {
      try { recorder = new MediaRecorder(STATE.stream); } catch (e2) { return onRecordingError(e2); }
    }
    STATE.recorder = recorder;
    STATE.nextChunkIndex = 0;
    STATE.uploadFailed = false;
    STATE.elapsedMs = 0;
    STATE.segmentStartedAt = Date.now();
    STATE.recordingStartedAt = Date.now();
    STATE.stopping = false;

    // CSRF + explicit consent already verified before this is called.
    postJson(CFG.urls.start, {
      consent: true,
      mime_type: baseMime(STATE.mimeType || "video/webm"),
      original_filename: "interview-" + CFG.sessionId + "." + (baseMime(STATE.mimeType) === "video/mp4" ? "mp4" : "webm"),
      duration_hint_seconds: 0,
    }).then(function (resp) {
      if (!resp || !resp.ok || !resp.recording_id) {
        // Could not register; do NOT start recording silently.
        setCameraStatus("error", "Camera unavailable");
        onRecordingError(new Error("start_failed"));
        return;
      }
      STATE.recordingId = resp.recording_id;
      recorder.ondataavailable = function (ev) { if (ev.data && ev.data.size > 0) enqueueChunk(ev.data); };
      recorder.onerror = function (e) { onRecordingError(e.error || e); };
      recorder.onstop = function () { /* finalize handled in stopAndUploadFinal */ };
      var timesliceMs = (resp.chunk_seconds || CFG.chunkSeconds || 5) * 1000;
      try { recorder.start(timesliceMs); } catch (e3) { try { recorder.start(); } catch (e4) { return onRecordingError(e4); } }
      setRecordingState("recording");
      STATE.cameraActive = true;
      hideCameraSetup();
      startTimer();
      recordEvent("recording_started", "");
      flushEvents(false);
    });
  }

  function onRecordingError(err) {
    STATE.uploadFailed = true;
    setRecordingState("error");
    setCameraStatus("error", "Camera unavailable");
    recordEvent("recording_error", (err && err.name) || "recorder_error");
    flushEvents(true);
    notify("Recording stopped due to a camera or browser error. Your recording will not be reported as fully saved.", "warning");
    // We are still in an active interview; allow it to continue.
    STATE.cameraActive = STATE.state === "recording" || STATE.state === "paused" || STATE.cameraActive;
    hideCameraSetup();
  }

  function pauseRecording() {
    if (STATE.state !== "recording" || !STATE.recorder) return;
    try { STATE.recorder.pause(); } catch (e) {}
    STATE.elapsedMs = currentElapsedMs();
    STATE.state = "paused";
    setRecordingState("paused");
    recordEvent("recording_paused", "");
    flushEvents(false);
    tick();
  }

  function resumeRecording() {
    if (STATE.state !== "paused" || !STATE.recorder) return;
    try { STATE.recorder.resume(); } catch (e) {}
    STATE.segmentStartedAt = Date.now();
    setRecordingState("recording");
    recordEvent("recording_resumed", "");
    flushEvents(false);
    tick();
  }

  function startTimer() {
    stopTimer();
    STATE.timer = window.setInterval(tick, 250);
    tick();
  }
  function stopTimer() { if (STATE.timer) { window.clearInterval(STATE.timer); STATE.timer = null; } }

  function stopAndUploadFinal(reason) {
    if (STATE.stopping) return STATE.chunkQueue;
    STATE.stopping = true;
    stopTimer();
    var durationSeconds = currentElapsedMs() / 1000;
    var recorder = STATE.recorder;
    var wasActive = STATE.state === "recording" || STATE.state === "paused";
    STATE.state = "stopped";
    show(els.indicator, false);

    var flush = new Promise(function (resolve) {
      if (!recorder || recorder.state === "inactive") { resolve(); return; }
      var done = false;
      var finish = function () { if (!done) { done = true; resolve(); } };
      recorder.onstop = finish;
      try { recorder.stop(); } catch (e) { finish(); }
      // safety timeout
      setTimeout(finish, 1500);
    });

    return flush.then(function () {
      return STATE.chunkQueue;
    }).then(function () {
      flushEvents(false);
      if (!STATE.recordingId) return null;
      var events = STATE.pendingEvents.slice();
      STATE.pendingEvents = [];
      var completeUrl = recUrl(CFG.urls.complete, STATE.recordingId);
      if (STATE.uploadFailed || !wasActive) {
        // Don't claim success; mark incomplete (keeps partial data server-side).
        return postJson(recUrl(CFG.urls.incomplete, STATE.recordingId), {
          reason: STATE.uploadFailed ? "upload_failed" : (reason || "stopped"),
          timestamp_seconds: Math.round(durationSeconds * 1000) / 1000,
        }).then(function (r) { return r; });
      }
      return postJson(completeUrl, {
        duration_seconds: Math.round(durationSeconds * 1000) / 1000,
        mime_type: baseMime(STATE.mimeType || "video/webm"),
        events: events,
      }).then(function (r) {
        if (r && r.ok === false) {
          // server rejected (e.g. invalid content / size): mark incomplete
          return postJson(recUrl(CFG.urls.incomplete, STATE.recordingId), {
            reason: "completion_rejected", timestamp_seconds: Math.round(durationSeconds * 1000) / 1000,
          }).then(function () { return r; });
        }
        return r;
      });
    }).then(function (result) {
      STATE.cameraActive = false;
      return result;
    });
  }

  /* ----------------------------- Camera acquisition ----------------------------- */
  /* Camera and microphone are requested INDEPENDENTLY. A microphone problem
     must never mark the camera denied, and vice versa. Permission is only
     requested on an explicit user action (never on page load). Permission
     state is only updated AFTER an actual getUserMedia result; an unsupported
     Permissions API is never treated as "denied". Nothing is hardcoded. */

  /* Camera/mic require a secure context (HTTPS or localhost). */
  function secureContextOK() {
    // window.isSecureContext === false means insecure; undefined (old engines) => can't prove insecure.
    return window.isSecureContext !== false;
  }

  function mediaSupported() {
    return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  }

  /* Map a DOMException name to an accurate, kind-specific message. */
  function mediaErrorMessage(name, kind) { // kind: "camera" | "microphone"
    var device = kind === "microphone" ? "microphone" : "camera";
    var Device = kind === "microphone" ? "Microphone" : "Camera";
    var tail = kind === "microphone" ? "" : ", or continue without camera";
    switch (name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return Device + " permission is blocked. Please allow " + device + " access for this site in your browser settings (and your operating system privacy settings), then retry" + tail + ".";
      case "SecurityError":
        return Device + " access is blocked by a security restriction. Make sure you are on a secure (HTTPS or localhost) page with no restrictive iframe permissions, then retry" + tail + ".";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No " + device + " was detected. Please connect a " + device + " and retry" + tail + ".";
      case "NotReadableError":
      case "TrackStartError":
        return "The " + device + " is unavailable or already being used by another application. Close other apps using it and retry" + tail + ".";
      case "OverconstrainedError":
        return "The requested " + device + " settings are not supported by your device. Retrying with simpler settings" + tail + ".";
      case "AbortError":
        return "Accessing the " + device + " was interrupted. Please retry" + tail + ".";
      default:
        return Device + " access could not be started (" + (name || "error") + "). Please retry" + tail + ".";
    }
  }

  /* Build the recording stream from already-granted tracks. No extra
     getUserMedia call; no duplicate streams. Falls back to the video-only
     stream if MediaStream construction is unavailable. */
  function rebuildStream() {
    var tracks = [];
    if (STATE.cameraStream && STATE.cameraStream.getVideoTracks) tracks = tracks.concat(STATE.cameraStream.getVideoTracks());
    if (STATE.micStream && STATE.micStream.getAudioTracks) tracks = tracks.concat(STATE.micStream.getAudioTracks());
    if (typeof MediaStream !== "undefined" && tracks.length) {
      try { STATE.stream = new MediaStream(tracks); return; } catch (e) { /* fall through */ }
    }
    STATE.stream = STATE.cameraStream || null; // video-only fallback preserves preview + recording
  }

  /* Stop + release any previously held stream before replacing it. */
  function stopCameraStream() {
    if (STATE.cameraStream) { STATE.cameraStream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) {} }); }
    STATE.cameraStream = null;
  }

  function requestCamera() {
    if (!mediaSupported()) {
      STATE.cameraReady = false;
      setCameraStatus("error", "Camera unavailable");
      showHelp(secureContextOK()
        ? "This browser does not support camera access (navigator.mediaDevices.getUserMedia). You can continue without camera."
        : "Camera access requires a secure context. Open this page over HTTPS or on localhost. You can continue without camera.", true);
      updateStartEnabled();
      return Promise.resolve(false);
    }
    setCameraStatus("pending", "Requesting camera…");
    // CAMERA ONLY — microphone permission is requested separately and cannot block the camera.
    return navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    }).catch(function (err) {
      // OverconstrainedError: retry with simplest possible video-only constraints.
      if (err && err.name === "OverconstrainedError") return navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      throw err;
    }).then(function (cam) {
      stopCameraStream();          // release any old camera tracks first
      STATE.cameraStream = cam;
      STATE.cameraReady = true;
      rebuildStream();
      if (els.preview) { els.preview.srcObject = cam; try { els.preview.play(); } catch (e) {} }
      show(els.placeholder, false);
      setCameraStatus("connected", "Camera enabled");  // only after a real video stream
      show(els.retryBtn, false);
      show(els.help, false);
      if (els.testBtn) els.testBtn.disabled = false;
      wireTracks(STATE.stream || cam);
      updateStartEnabled();
      return true;
    }).catch(function (err) {
      STATE.cameraReady = false;
      setCameraStatus("error", "Camera unavailable");  // error (not falsely "granted"); mic state untouched
      show(els.placeholder, true);
      show(els.retryBtn, true);
      var name = err && err.name ? err.name : "error";
      showHelp(mediaErrorMessage(name, "camera"), true);
      updateStartEnabled();
      return false;
    });
  }

  /* Independent microphone permission request (explicit user action). */
  function requestMic() {
    if (!mediaSupported()) { STATE.micReady = false; return Promise.resolve(false); }
    // MICROPHONE ONLY — independent of camera; its result never affects camera state.
    return navigator.mediaDevices.getUserMedia({ audio: true }).then(function (mic) {
      if (STATE.micStream) STATE.micStream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) {} }); // stop old mic first
      STATE.micStream = mic;
      STATE.micReady = !!(mic.getAudioTracks && mic.getAudioTracks().length);
      rebuildStream();
      wireAudio(mic);
      setMicPrep(STATE.micReady ? "granted" : "unavailable", STATE.micReady ? "Microphone enabled" : "No microphone track available");
      wireMicLevel(mic);  // small visual audio-input indicator (where supported)
      return STATE.micReady;
    }).catch(function () { STATE.micReady = false; setMicPrep("denied", "Microphone permission denied or no microphone; you can still type."); stopMicLevel(); return false; }); // mic failure does NOT touch camera
  }

  var _deviceChangeWired = false;
  function wireTracks(stream) {
    if (!stream) return;
    if (stream.getVideoTracks) stream.getVideoTracks().forEach(function (track) {
      track.onended = function () { onCameraDisconnected("camera_track_ended"); updateStartEnabled(); };
      track.onmute = function () { onCameraDisconnected("camera_muted"); updateStartEnabled(); };
      track.onunmute = function () { setCameraStatus("connected", "Camera enabled"); STATE.cameraReady = hasLiveCamera(); updateStartEnabled(); };
    });
    // microphone disconnection (separate from camera)
    wireAudio(stream);
    if (!_deviceChangeWired && navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      _deviceChangeWired = true; // no duplicate listeners
      navigator.mediaDevices.addEventListener("devicechange", function () { checkDevices(); });
    }
  }

  function wireAudio(stream) {
    if (!stream || !stream.getAudioTracks) return;
    stream.getAudioTracks().forEach(function (track) {
      track.onended = function () { STATE.micReady = false; recordEvent("microphone_disconnected", ""); flushEvents(true); };
    });
  }

  function checkDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    navigator.mediaDevices.enumerateDevices().then(function (devices) {
      var hasVideo = devices.some(function (d) { return d.kind === "videoinput"; });
      if (!hasVideo && STATE.cameraReady) onCameraDisconnected("camera_removed");
    }).catch(function () {});
  }

  function onCameraDisconnected(detail) {
    STATE.cameraReady = false;
    updateStartEnabled();
    setCameraStatus("error", "Camera unavailable");
    setMonValue("monCamera", "Off", false);
    recordEvent("camera_disconnected", detail || "");
    notify("Camera disconnected. Reconnect your camera; recording may not include video while it is unavailable.", "warning");
    flushEvents(true);
  }

  function showHelp(msg, showRetry) {
    if (els.help) { els.help.textContent = msg; show(els.help, true); }
    show(els.retryBtn, !!showRetry);
  }

  /* CAMERA IS MANDATORY. Only a valid, live camera MediaStream + consent
     enables Start. Never a bypass. Show exactly which requirement is pending. */
  function hasLiveCamera() {
    var s = STATE.cameraStream || STATE.stream;
    if (!s || !s.getVideoTracks) return false;
    var tracks = s.getVideoTracks();
    return tracks.length > 0 && tracks.some(function (t) { return t.readyState === "live"; });
  }

  function updateStartEnabled() {
    if (!els.startBtn) return;
    var consent = !!(els.consent && els.consent.checked);
    var cameraOk = STATE.cameraReady && hasLiveCamera();
    STATE.cameraReady = cameraOk;
    var pending = [];
    if (!cameraOk) pending.push("enable your camera");
    if (!consent) pending.push("accept consent and the interview rules");
    els.startBtn.disabled = !(cameraOk && consent);
    if (els.gateHint) {
      els.gateHint.textContent = pending.length
        ? ("Pending: " + pending.join(" and ") + ".")
        : "All requirements met. You can start the interview.";
    }
    setCameraStatus(cameraOk ? "connected" : (STATE.cameraReady ? "unknown" : els.status && els.status.getAttribute("data-state") === "error" ? "error" : "unknown"),
                    cameraOk ? "Camera enabled" : (els.statusText ? els.statusText.textContent : "Camera not checked"));
  }

  function setMicPrep(state, text) {
    var el = document.getElementById("micPrepStatus");
    if (el) { el.setAttribute("data-state", state); el.textContent = text; }
    var mic = document.getElementById("micStatus");
    if (mic) { mic.setAttribute("data-state", state); }
    var mt = document.getElementById("micStatusText"); if (mt) mt.textContent = text;
  }

  /* Small visual indicator that reacts to audio input (where supported).
     Never shows active unless a real audio track is available. */
  var _audioCtx = null; var _analyser = null; var _micRaf = null;
  function wireMicLevel(stream) {
    try {
      var hasAudio = stream && stream.getAudioTracks && stream.getAudioTracks().length;
      if (!hasAudio) { setMicLevel(0); return; }
      var Ctor = window.AudioContext || window.webkitAudioContext;
      if (!Ctor) { setMicLevel(0); return; }
      stopMicLevel();
      _audioCtx = new Ctor();
      var src = _audioCtx.createMediaStreamSource(stream);
      _analyser = _audioCtx.createAnalyser(); _analyser.fftSize = 512;
      src.connect(_analyser);
      var data = new Uint8Array(_analyser.frequencyBinCount);
      var tick = function () {
        if (!_analyser) return;
        _analyser.getByteTimeDomainData(data);
        var sum = 0; for (var i = 0; i < data.length; i++) { var v = (data[i] - 128) / 128; sum += v * v; }
        var rms = Math.sqrt(sum / data.length);
        setMicLevel(Math.min(1, rms * 3));
        _micRaf = requestAnimationFrame(tick);
      };
      _micRaf = requestAnimationFrame(tick);
    } catch (e) { setMicLevel(0); }
  }
  function setMicLevel(level) {
    var bar = document.getElementById("micLevelBar"); if (bar) bar.style.width = Math.round((level || 0) * 100) + "%";
  }
  function stopMicLevel() {
    if (_micRaf) { try { cancelAnimationFrame(_micRaf); } catch (e) {} _micRaf = null; }
    _analyser = null;
    if (_audioCtx) { try { _audioCtx.close(); } catch (e) {} _audioCtx = null; }
    setMicLevel(0);
  }

  /* Backend re-validation: cannot start without a live camera + consent.
     Server cannot inspect the MediaStream; it validates explicit confirmation
     + consent + state, then activates the session. */
  function startInterviewBackend() {
    if (!(STATE.cameraReady && hasLiveCamera() && els.consent && els.consent.checked)) { updateStartEnabled(); return; }
    var url = (CFG.urls && CFG.urls.startInterview) || ("/interview/" + CFG.sessionId + "/start");
    if (els.startBtn) { els.startBtn.disabled = true; els.startBtn.setAttribute("aria-busy", "true"); }
    var body = new URLSearchParams();
    body.append("camera_ready", "1");
    body.append("camera_stream_ok", hasLiveCamera() ? "1" : "0");
    body.append("consent", "1");
    body.append("mic_ready", STATE.micReady ? "1" : "0");
    body.append("screen_sharing", (window.InterviaScreenShare && window.InterviaScreenShare.snapshot().sharing) ? "1" : "0");
    fetch(url, { method: "POST", headers: { "X-CSRFToken": csrfToken(), "X-Requested-With": "XMLHttpRequest" }, credentials: "same-origin", body: body })
      .then(function (r) { return r.json().catch(function () { return { ok: r.ok }; }).then(function (j) { return { r: r, j: j }; }); })
      .then(function (out) {
        if (!out.r.ok || !(out.j && out.j.ok)) {
          notify((out.j && out.j.error) || "Could not start; a working camera and consent are required.", "warning");
          if (els.startBtn) { els.startBtn.disabled = false; els.startBtn.removeAttribute("aria-busy"); }
          updateStartEnabled();
          return;
        }
        hideCameraSetup();
        startRecording();  // camera already verified; recording consent passed
      })
      .catch(function () {
        notify("Could not reach the server. Please check your connection and retry.", "warning");
        if (els.startBtn) { els.startBtn.disabled = false; els.startBtn.removeAttribute("aria-busy"); }
        updateStartEnabled();
      });
  }

  function hideCameraSetup() {
    show(els.setup, false); show(els.content, true);
    // Interview-monitoring card is NOT shown on the prepare page; reveal it
    // only once the interview has started. UI-only; monitoring still runs.
    if (els.shell) els.shell.classList.add("interview-started");
    var panel = document.getElementById("cameraPanel"); show(panel, true);
    var active = document.getElementById("cameraPreviewActive");
    if (active && STATE.stream) { active.srcObject = STATE.stream; try { active.play(); } catch (e) {} }
    setMonValue("monCamera", STATE.stream ? "On" : "Off", !!STATE.stream);
  }

  /* ----------------------------- Camera test ----------------------------- */
  function cameraTest() {
    if (!els.preview || !STATE.stream) { if (els.testResult) els.testResult.textContent = "Camera not ready."; return; }
    var video = els.preview;
    var ok = video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0;
    var track = STATE.stream.getVideoTracks()[0];
    var live = track && track.readyState === "live";
    if (ok && live) {
      // capture a frame to prove decode works
      try {
        var canvas = document.createElement("canvas");
        canvas.width = video.videoWidth; canvas.height = video.videoHeight;
        canvas.getContext("2d").drawImage(video, 0, 0);
        canvas.toDataURL("image/png");
      } catch (e) {}
      if (els.testResult) els.testResult.textContent = "Camera test passed — video is streaming at " + video.videoWidth + "×" + video.videoHeight + ".";
      setCameraStatus("connected", "Camera enabled");
    } else {
      if (els.testResult) els.testResult.textContent = "Camera test failed — no video frames. Check your camera and retry.";
      setCameraStatus("error", "Camera unavailable");
    }
  }

  /* ----------------------------- Form interception (preserve workflow) ----------------------------- */
  function isOurForm(form) {
    if (!form) return null;
    var action = form.getAttribute("action") || "";
    if (/\/answer(\/|$|\?)/.test(action)) return "answer";
    if (/\/skip(\/|$|\?)/.test(action)) return "skip";
    if (/\/pause(\/|$|\?)/.test(action)) return "pause";
    if (/\/resume(\/|$|\?)/.test(action)) return "resume";
    if (/\/end(\/|$|\?)/.test(action)) return "end";
    if (/\/finish(\/|$|\?)/.test(action)) return "finish";
    return null;
  }

  function onSubmit(event) {
    if (!STATE.cameraActive) return; // non-recording: untouched original behavior
    var form = event.target;
    if (!(form instanceof HTMLFormElement)) return;
    var kind = isOurForm(form);
    if (!kind) return;
    event.preventDefault();

    if (kind === "answer" || kind === "skip") { ajaxAnswer(form); return; }
    if (kind === "pause") { ajaxPauseResume(form, "pause"); return; }
    if (kind === "resume") { ajaxPauseResume(form, "resume"); return; }
    if (kind === "end" || kind === "finish") { endRecordingThenSubmit(form); return; }
  }

  var ANSWER_SUBMIT_TIMEOUT_MS = 120000; // appropriate request timeout
  function ajaxAnswer(form) {
    // Duplicate-submission prevention: ignore if already processing.
    if (form._answerSubmitting) return;
    form._answerSubmitting = true;
    var data = new FormData(form);
    var action = form.action;
    // disable to avoid double-submit + professional loading
    var btn = form.querySelector('[type="submit"]');
    if (btn) { btn.disabled = true; btn.setAttribute("aria-busy", "true"); btn.innerHTML = '<span class="spinner-border spinner-border-sm" aria-hidden="true"></span> Evaluating your answer...'; }
    var loading = document.getElementById("aiLoading"); if (loading) { loading.hidden = false; loading.textContent = "Evaluating your answer..."; }
    var ansEl = document.getElementById("answerStatus"); if (ansEl) ansEl.textContent = "Evaluating your answer...";

    var controller = (typeof AbortController !== "undefined") ? new AbortController() : null;
    var timer = controller ? window.setTimeout(function () { try { controller.abort(); } catch (e) {} }, ANSWER_SUBMIT_TIMEOUT_MS) : null;
    var finish = function () { if (timer) window.clearTimeout(timer); form._answerSubmitting = false; };

    fetch(action, { method: "POST", body: data, headers: { "X-CSRFToken": csrfToken(), "X-Requested-With": "XMLHttpRequest" }, credentials: "same-origin", redirect: "follow", signal: controller ? controller.signal : undefined })
      .then(function (res) { return res.text().then(function (html) { return { res: res, html: html }; }); })
      .then(function (out) {
        var finalUrl = out.res.url || action;
        if (/\/report(\/|$|\?)/.test(finalUrl) || /\/finish(\/|$|\?)/.test(finalUrl)) {
          // Interview completed server-side; stop + save recording, then open report.
          finish();
          return stopAndUploadFinal("interview_completed").then(function () { window.location.assign(finalUrl); });
        }
        swapInterview(out.html);
        finish();
      })
      .catch(function (err) {
        finish();
        // Graceful error: never silently drop the answer. Offer retry +
        // preserve typed content; DO NOT re-submit automatically (server may
        // already have processed it -> duplicate protection on backend).
        var isTimeout = err && (err.name === "AbortError");
        var msg = isTimeout ? "Processing is taking longer than expected. Your answer may have been saved; please check before retrying."
                            : "We couldn't reach the server. Your answer was not lost; check your connection and retry.";
        if (ansEl) ansEl.textContent = msg;
        if (loading) { loading.hidden = false; loading.textContent = msg; }
        notify(msg, "warning");
        // re-enable button on the (still current) form so user can retry
        var cur = document.getElementById("answerForm") || form;
        var curBtn = cur.querySelector('[type="submit"]') || btn;
        if (curBtn) { curBtn.disabled = false; curBtn.removeAttribute("aria-busy"); curBtn.textContent = "Submit answer"; }
      });
  }

  function ajaxPauseResume(form, kind) {
    var data = new FormData(form);
    var action = form.action;
    fetch(action, { method: "POST", body: data, headers: { "X-CSRFToken": csrfToken(), "X-Requested-With": "XMLHttpRequest" }, credentials: "same-origin", redirect: "follow" })
      .then(function (res) { return res.text(); })
      .then(function (html) {
        if (kind === "pause") pauseRecording(); else resumeRecording();
        swapInterview(html);
      })
      .catch(function () { try { form.submit(); } catch (e) {} });
  }

  function endRecordingThenSubmit(form) {
    // explicitly terminated / completed => stop recording + save BEFORE navigating
    stopAndUploadFinal(form.action.match(/\/end/) ? "interview_terminated" : "interview_completed")
      .catch(function () {})
      .then(function () { HTMLFormElement.prototype.submit.call(form); });
  }

  function swapInterview(html) {
    var doc = new DOMParser().parseFromString(html, "text/html");
    var fresh = doc.getElementById("interviewContent");
    var current = $("interviewContent");
    if (fresh && current) {
      current.innerHTML = fresh.innerHTML;
      current.hidden = false;
      // flashed messages
      var toasts = doc.querySelector(".toasts");
      var curToasts = document.querySelector(".toasts");
      if (toasts && curToasts) curToasts.innerHTML = toasts.innerHTML;
      if (window.initAnswerForm) window.initAnswerForm();
    }
  }

  /* ----------------------------- Leave / focus / visibility ----------------------------- */
  function onVisibilityChange() {
    if (document.visibilityState === "hidden") {
      if (STATE.hiddenSince == null) STATE.hiddenSince = Date.now();
      show(els.leaveNotice, true);
      recordEvent("tab_hidden", "");
    } else {
      var dur = STATE.hiddenSince != null ? (Date.now() - STATE.hiddenSince) / 1000 : null;
      STATE.hiddenSince = null;
      show(els.leaveNotice, false);
      recordEvent("tab_visible", "", dur != null ? { duration_seconds: Math.round(dur * 1000) / 1000 } : {});
    }
    flushEvents(false);
  }

  function onWindowBlur() {
    if (STATE.blurredSince == null) STATE.blurredSince = Date.now();
    show(els.leaveNotice, true);
    recordEvent("window_blur", "");
    flushEvents(true);
  }

  function onWindowFocus() {
    var dur = STATE.blurredSince != null ? (Date.now() - STATE.blurredSince) / 1000 : null;
    STATE.blurredSince = null;
    show(els.leaveNotice, document.visibilityState === "hidden");
    recordEvent("window_focus", "", dur != null ? { duration_seconds: Math.round(dur * 1000) / 1000 } : {});
    flushEvents(false);
  }

  /* ----------------------------- Unexpected navigation ----------------------------- */
  function onPageHide() {
    if (STATE.pageUnloading) return;
    STATE.pageUnloading = true;
    if (!STATE.cameraActive) { stopStream(); return; }
    // Best-effort flush + mark incomplete. Never silently claim saved.
    var recorder = STATE.recorder;
    if (recorder && recorder.state !== "inactive") { try { recorder.stop(); } catch (e) {} }
    recordEvent("page_unloaded", "");
    var url = STATE.recordingId ? recUrl(CFG.urls.incomplete, STATE.recordingId) : null;
    if (url && navigator.sendBeacon) {
      try {
        var fd = new FormData();
        fd.append("csrf_token", csrfToken());
        fd.append("reason", "unexpected_navigation");
        fd.append("timestamp_seconds", String(Math.round((currentElapsedMs() / 1000) * 1000) / 1000));
        navigator.sendBeacon(url, fd);
      } catch (e) {}
    }
    flushEvents(true);
    stopStream();
  }

  function onBeforeUnload(e) {
    if (STATE.cameraActive) {
      // warn; also handled by pagehide flush
      try { e.preventDefault(); e.returnValue = ""; return ""; } catch (err) {}
    }
  }

  function stopStream() {
    // Stop every track from every source; combined streams share track references (safe to stop twice).
    [STATE.stream, STATE.cameraStream, STATE.micStream].forEach(function (s) {
      if (s && s.getTracks) s.getTracks().forEach(function (t) { try { t.stop(); } catch (e) {} });
    });
    STATE.stream = null; STATE.cameraStream = null; STATE.micStream = null;
    STATE.cameraReady = false; STATE.micReady = false;
    stopMicLevel();
  }

  /* ----------------------------- Recovery ----------------------------- */
  function checkIncomplete() {
    if (!CFG.urls.active) return;
    fetch(CFG.urls.active, { credentials: "same-origin", headers: { "Accept": "application/json" } })
      .then(function (r) { return r.json().catch(function () { return {}; }); })
      .then(function (data) {
        var inc = data && data.incomplete;
        if (inc && (inc.recording_status === "incomplete" || inc.recording_status === "failed" || inc.recording_status === "recording")) {
          // Don't interfere with a currently-active session recording.
          if (STATE.cameraActive) return;
          STATE.incompleteRecordingId = inc.id;
          if (els.incompleteText) {
            els.incompleteText.textContent = inc.recording_status === "failed"
              ? "A previous recording for this session was not fully saved."
              : "A previous recording for this session was interrupted and may be incomplete.";
          }
          show(els.incomplete, true);
        }
      }).catch(function () {});
  }

  function recoverPartial() {
    if (!STATE.incompleteRecordingId) return;
    var id = STATE.incompleteRecordingId;
    postJson(recUrl(CFG.urls.recover, id), {}).then(function (r) {
      show(els.incomplete, false);
      notify(r && r.ok ? "Partial recording recovered and saved." : "Could not recover a playable partial recording.", r && r.ok ? "success" : "warning");
    });
  }

  /* ----------------------------- Notifications ----------------------------- */
  function notify(msg, category) {
    var toasts = document.querySelector(".toasts");
    if (!toasts) { window.alert(msg); return; }
    var div = document.createElement("div");
    div.className = "toast-msg toast-" + (category || "info");
    div.setAttribute("role", "status");
    div.textContent = msg;
    toasts.appendChild(div);
    setTimeout(function () { div.style.opacity = "0"; }, 5200);
  }

  /* ----------------------------- Init ----------------------------- */
  function init() {
    bindEls();
    if (!els.setup) return;

    if (els.consent) els.consent.addEventListener("change", updateStartEnabled);
    setMicPrep("unknown", "Microphone not checked"); updateStartEnabled();
    // Camera permission is requested only on this explicit user action.
    if (els.enableBtn) els.enableBtn.addEventListener("click", function () { requestCamera(); });
    if (els.testBtn) els.testBtn.addEventListener("click", cameraTest);
    if (els.retryBtn) els.retryBtn.addEventListener("click", function () { requestCamera(); });
    if (els.startBtn) els.startBtn.addEventListener("click", function () {
      // re-verify live camera + consent; backend re-validates state
      if (!(STATE.cameraReady && hasLiveCamera() && els.consent && els.consent.checked)) { updateStartEnabled(); notify("A working camera and consent are required to start.", "warning"); return; }
      startInterviewBackend();
    });
    if (els.recoverBtn) els.recoverBtn.addEventListener("click", recoverPartial);
    if (els.dismissIncompleteBtn) els.dismissIncompleteBtn.addEventListener("click", function () { show(els.incomplete, false); });

    // Recording does NOT start automatically; user must grant permission first.
    document.addEventListener("submit", onSubmit, true);
    document.addEventListener("visibilitychange", onVisibilityChange);
    window.addEventListener("blur", onWindowBlur);
    window.addEventListener("focus", onWindowFocus);
    window.addEventListener("pagehide", onPageHide);
    window.addEventListener("beforeunload", onBeforeUnload);

    // No silent background recording; nothing is requested until the user
    // explicitly enables the camera, and recording needs a separate start.
    checkIncomplete();
  }

  // expose minimal API for tests/debug (no private data)
  window.InterviaCamera = {
    isActive: function () { return STATE.cameraActive; },
    state: function () { return STATE.state; },
    stop: stopAndUploadFinal,
    requestCamera: requestCamera,
    requestMic: requestMic,   // independent microphone permission request
    cameraTest: cameraTest,
    pause: pauseRecording,
    resume: resumeRecording,
    startRecording: startRecording,
    // read-only snapshot for tests/observability (no private data)
    snapshot: function () {
      return {
        state: STATE.state, cameraReady: STATE.cameraReady, cameraActive: STATE.cameraActive, recordingStartedAtMs: STATE.recordingStartedAt, elapsedMs: currentElapsedMs(),
        recordingId: STATE.recordingId, nextChunkIndex: STATE.nextChunkIndex,
        uploadFailed: STATE.uploadFailed, pendingEvents: STATE.pendingEvents.length,
      };
    },
    _recordEventForTest: recordEvent,
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
