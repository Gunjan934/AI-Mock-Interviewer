/* Intervia live speech-to-text transcription.
 *
 * Browser Web Speech API (window.SpeechRecognition / webkitSpeechRecognition)
 * with partial (interim) + final results, associated with the current question,
 * + typed fallback. Original recording is retained; transcription failure or
 * unsupported browser NEVER discards the answer. Microphone permission is
 * explicit (camera module already requests audio; we also surface mic status).
 * Final transcript is sent to the server and stored per question.
 *
 * VOICE TYPING vs INTERVIEW RECORDING:
 *  - Speech recognition (this module, Web Speech API) converts spoken words
 *    into editable text in the answer box. It is NOT a recording.
 *  - Interview audio/video recording (interview_camera.js, MediaRecorder)
 *    captures a separate recording for review/monitoring.
 * They are separate features with separate controls; voice typing neither
 * starts/stops interview recording nor creates a second persistent media
 * stream of its own, and it does not interfere with MediaRecorder.
 *
 * Spoken text is APPENDED to any text already in the answer box; it never
 * overwrites what the candidate typed, and the candidate can edit afterwards.
 *
 * Event handling uses DOCUMENT-LEVEL DELEGATION so it keeps working after the
 * interview area is re-rendered in place (interview_camera.js swapInterview)
 * and no duplicate listeners are created.
 *
 * Honesty: browser support + accuracy vary; no emotion/identity inference.
 */
(function () {
  "use strict";

  var CFG = window.INTERVIA_CAMERA || {};
  var SPEECH = {
    recognition: null,
    supported: false,
    listening: false,
    activeTurnId: null,
    baseText: "",      // text already in answer box when listening started
    finalText: "",
    interimText: "",
    segments: [],
    answerStartedAt: null,
    confidenceSum: 0,
    confidenceN: 0,
    micStatus: "unknown", // unknown|granted|denied|unavailable
    transcriptionStatus: "pending", // pending|partial|completed|failed|unsupported|empty
    _wantListening: false,
    _speechStart: null,
    _errored: null,        // terminal error name for current round; prevents onend from overwriting error status
    _initialised: false,
  };

  function $(id) { return document.getElementById(id); }
  function csrf() { return CFG.csrfToken || (document.querySelector('input[name="csrf_token"]') || {}).value || ""; }

  function setMic(state, text) {
    SPEECH.micStatus = state;
    var el = $("micStatus");
    if (el) { el.setAttribute("data-state", state); }
    var t = $("micStatusText"); if (t) t.textContent = text;
    var p = $("micPrepStatus"); if (p) { p.setAttribute("data-state", state); p.textContent = text || state; }
  }

  function setTranscriptionStatus(state, text) {
    SPEECH.transcriptionStatus = state;
    var el = $("transcriptionStatus"); if (el) el.setAttribute("data-state", state);
    var t = $("transcriptionStatusText"); if (t) t.textContent = text || state;
  }

  /* ---------------- voice-typing button state (not a recorder) ---------------- */
  function setVoiceState(listening, hint) {
    var btn = $("voiceAnswerBtn");
    if (btn) {
      btn.classList.toggle("is-listening", listening);
      btn.setAttribute("aria-pressed", listening ? "true" : "false");
      btn.setAttribute("aria-label", listening ? "Stop voice typing" : "Start voice typing");
      var lbl = btn.querySelector(".mic-label");
      if (lbl) lbl.textContent = listening ? "Listening..." : "Speak your answer";
    }
    var vs = $("voiceStatus");
    if (vs) {
      vs.textContent = hint || (listening ? "Listening... Speak your answer now." : (SPEECH.supported ? "Voice input available" : "Voice input unavailable in this browser; you can type."));
    }
  }

  function currentTurnId() {
    var form = $("answerForm");
    if (!form) return null;
    var inp = form.querySelector('input[name="turn_id"]');
    return inp ? inp.value : null;
  }

  function answerEl() { return $("answer"); }

  function updateLive() {
    var live = $("liveTranscript"); if (!live) return;
    var combined = (SPEECH.finalText + " " + SPEECH.interimText).replace(/\s+/g, " ").trim();
    live.textContent = combined || "…";
    var finalEl = $("finalTranscript"); if (finalEl && !finalEl.matches(":focus")) finalEl.value = combined;
  }

  function combine(base, spoken) {
    var b = (base || "").replace(/\s+/g, " ").trim();
    var s = (spoken || "").replace(/\s+/g, " ").trim();
    if (!b) return s;
    if (!s) return b;
    return (b + " " + s).trim();
  }

  /* Append recognized speech to whatever the candidate already typed;
     never overwrite; stay editable; fire input for persistence. */
  function applyTranscriptToAnswer(spoken) {
    var ans = answerEl();
    if (!ans) return;
    var next = combine(SPEECH.baseText, spoken);
    ans.value = next;
    try { ans.dispatchEvent(new Event("input", { bubbles: true })); } catch (e) {}
  }

  function SpeechRecCtor() {
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
  }

  function setup() {
    var Ctor = SpeechRecCtor();
    SPEECH.supported = !!Ctor;
    if (!Ctor) {
      setTranscriptionStatus("unsupported", "Speech recognition not supported in this browser; type your answer.");
      setVoiceState(false, "Voice input unavailable in this browser; you can type.");
      return;
    }
    var rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = (document.documentElement.lang || "en");
    rec.maxAlternatives = 1;

    rec.onstart = function () { SPEECH.listening = true; setMic("granted", "Microphone active"); setTranscriptionStatus("partial", "Listening..."); setVoiceState(true); };
    rec.onaudiostart = function () { setMic("granted", "Microphone active"); };
    rec.onaudioend = function () {};
    rec.onspeechstart = function () { if (SPEECH.segments) SPEECH._speechStart = Date.now(); };
    rec.onspeechend = function () {
      if (SPEECH._speechStart) {
        var end = Date.now();
        SPEECH.segments.push({ start: (SPEECH._speechStart - (SPEECH.answerStartedAt || SPEECH._speechStart)) / 1000, end: (end - (SPEECH.answerStartedAt || SPEECH._speechStart)) / 1000 });
        SPEECH._speechStart = null;
      }
    };
    rec.onresult = function (event) {
      var interim = "";
      for (var i = event.resultIndex; i < event.results.length; i++) {
        var res = event.results[i];
        var txt = res[0] && res[0].transcript ? res[0].transcript : "";
        if (res.isFinal) {
          SPEECH.finalText = (SPEECH.finalText + " " + txt).replace(/\s+/g, " ").trim();
          if (res[0] && typeof res[0].confidence === "number") { SPEECH.confidenceSum += res[0].confidence; SPEECH.confidenceN++; }
        } else { interim += txt; }
      }
      SPEECH.interimText = interim;
      updateLive();
      applyTranscriptToAnswer((SPEECH.finalText + " " + interim).replace(/\s+/g, " ").trim());
      setTranscriptionStatus("partial", "Listening...");
    };
    rec.onerror = function (ev) {
      var name = ev && ev.error ? ev.error : "error";
      SPEECH.listening = false; // recognition is not actively listening on error
      if (name === "not-allowed") { SPEECH._wantListening = false; SPEECH._errored = name; setMic("denied", "Microphone permission denied"); setVoiceState(false, "Microphone permission denied; you can type."); }
      else if (name === "service-not-allowed") { SPEECH._wantListening = false; SPEECH._errored = name; setTranscriptionStatus("failed", "Speech recognition service is not available; your microphone is unaffected, you can type."); setVoiceState(false, "Speech recognition unavailable; you can type."); } // NOT a microphone-permission denial
      else if (name === "no-speech") { SPEECH._wantListening = false; SPEECH._errored = name; setTranscriptionStatus("empty", "No speech detected; you can type."); setVoiceState(false, "No speech detected; you can type."); } // no restart loop; user can retry
      else if (name === "audio-capture") { SPEECH._wantListening = false; SPEECH._errored = name; setMic("unavailable", "No microphone available"); setVoiceState(false, "No microphone available; you can type."); }
      else if (name === "network") { SPEECH._wantListening = false; SPEECH._errored = name; setTranscriptionStatus("failed", "Transcription network error; your answer is kept."); setVoiceState(false, "Transcription network error; your answer is kept."); }
      else if (name === "aborted") { /* manual stop / restart; not a failure; onend reconciles */ }
      else { SPEECH._wantListening = false; SPEECH._errored = name; setTranscriptionStatus("failed", "Transcription error; your answer is kept."); setVoiceState(false, "Transcription error; your answer is kept."); }
    };
    rec.onend = function () {
      SPEECH.listening = false;
      // auto restart while answering (continuous across pauses) unless stopped or a terminal error cleared _wantListening
      if (SPEECH._wantListening) { try { rec.start(); } catch (e) { SPEECH._wantListening = false; setVoiceState(false); } }
      else if (SPEECH._errored) { SPEECH._errored = null; setVoiceState(false); } // keep accurate error status; don't overwrite with success/empty
      else { finalizeSave(); setVoiceState(false); }
    };
    SPEECH.recognition = rec;
  }

  /* Explicit, user-initiated microphone permission check BEFORE starting
     recognition. Calls navigator.mediaDevices.getUserMedia({audio:true}) so
     Chrome shows its mic prompt; a successful getUserMedia is NOT assumed to
     mean SpeechRecognition works (that has its own onstart/onerror).
     Transient probe stops ONLY its own tracks; never stops a stream another
     active feature (e.g. interview MediaRecorder) needs. */
  function ensureMicPermission() {
    if (!micSecureContextOK()) { setMic("unavailable", "Microphone access requires a secure context. Open this page over HTTPS or on localhost."); setVoiceState(false, "Microphone access requires a secure context (HTTPS or localhost)."); return Promise.resolve(false); }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { setMic("unavailable", "No microphone support in this browser"); setVoiceState(false, "Microphone not supported in this browser; you can type."); return Promise.resolve(false); }
    return navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
      var tracks = stream && stream.getTracks ? stream.getTracks() : [];
      tracks.forEach(function (t) { try { t.stop(); } catch (e) {} }); // release our transient probe only
      setMic("granted", "Microphone available"); // permission granted; recognition.onstart still required for Listening
      return true;
    }).catch(function (err) {
      var name = err && err.name ? err.name : "error";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") { setMic("denied", "Microphone permission denied. Allow microphone access for this site in your browser, then try again."); setVoiceState(false, "Microphone permission denied. Allow microphone access in Chrome site settings, then retry."); }
      else if (name === "SecurityError") { setMic("denied", "Microphone access is blocked by a security restriction. Use a secure (HTTPS or localhost) page."); setVoiceState(false, "Microphone access blocked by a security restriction."); }
      else if (name === "NotFoundError" || name === "DevicesNotFoundError") { setMic("unavailable", "No microphone was detected. Please connect a microphone and retry."); setVoiceState(false, "No microphone detected; you can type."); }
      else if (name === "NotReadableError" || name === "TrackStartError") { setMic("unavailable", "The microphone is unavailable or in use by another app. Close it and retry."); setVoiceState(false, "Microphone unavailable or in use; close other apps and retry."); }
      else { setMic("unavailable", "Microphone could not be started (" + name + "). Please retry."); setVoiceState(false, "Microphone could not be started; you can type."); }
      return false;
    });
  }

  function startListening() {
    if (!SPEECH.supported || !SPEECH.recognition) { setVoiceState(false, "Voice input unavailable in this browser; you can type."); return; }
    if (SPEECH.listening || SPEECH._wantListening) return;   // no duplicate recognition instance / no repeated permission request
    var ans = answerEl();
    SPEECH.baseText = ans ? ans.value : "";   // preserve what's already typed
    SPEECH.finalText = ""; SPEECH.interimText = ""; SPEECH.segments = [];
    SPEECH.confidenceSum = 0; SPEECH.confidenceN = 0;
    SPEECH.answerStartedAt = Date.now();
    SPEECH.activeTurnId = currentTurnId();
    SPEECH._wantListening = true;
    SPEECH._errored = null;
    setTranscriptionStatus("pending", "Checking microphone…"); setVoiceState(false, "Checking microphone…");
    // NOT marked Listening; only recognition.onstart proves speech recognition actually started.
    ensureMicPermission().then(function (ok) {
      if (!SPEECH._wantListening) return;     // user cancelled while checking
      if (!ok) { SPEECH._wantListening = false; return; }
      var rec = SPEECH.recognition; if (!rec) { SPEECH._wantListening = false; return; }
      try { rec.start(); } catch (e) { /* already started / InvalidStateError; onstart/onerror reconcile */ }
    });
  }

  function stopListening() {
    SPEECH._wantListening = false;
    if (SPEECH.recognition && SPEECH.listening) { try { SPEECH.recognition.stop(); } catch (e) {} }
    else { finalizeSave(); setVoiceState(false); }
    setVoiceState(false);
  }

  function finalizeSave() {
    var finalText = (SPEECH.finalText + " " + SPEECH.interimText).replace(/\s+/g, " ").trim();
    applyTranscriptToAnswer(finalText);
    var ans = answerEl();
    var typedFallback = ans ? ans.value : combine(SPEECH.baseText, finalText);
    setTranscriptionStatus(finalText ? "completed" : "empty", finalText ? "Transcript ready" : "No speech detected; you can type.");
    saveTranscript({
      question_id: SPEECH.activeTurnId,
      transcript_text: finalText,
      typed_fallback_text: typedFallback,
      transcription_source: "browser_speech",
      transcription_confidence: SPEECH.confidenceN ? (SPEECH.confidenceSum / SPEECH.confidenceN) : null,
      answer_started_at: SPEECH.answerStartedAt ? new Date(SPEECH.answerStartedAt).toISOString() : null,
      answer_ended_at: new Date().toISOString(),
      answer_duration_seconds: SPEECH.answerStartedAt ? (Date.now() - SPEECH.answerStartedAt) / 1000 : null,
      segments: SPEECH.segments,
      transcription_failed: SPEECH.transcriptionStatus === "failed",
      transcription_unsupported: !SPEECH.supported,
    });
  }

  function saveTranscript(payload) {
    var url = (CFG.urls && CFG.urls.transcript) || ("/interview/" + CFG.sessionId + "/transcript");
    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRFToken": csrf(), "X-Requested-With": "XMLHttpRequest" },
      body: JSON.stringify(payload), credentials: "same-origin",
    }).then(function (r) { return r.json().catch(function () { return {}; }); }).then(function (j) {
      if (j && j.transcript) {
        var finalEl = $("finalTranscript"); if (finalEl) finalEl.value = j.transcript.transcript_text || finalEl.value;
      }
    }).catch(function () { /* keep answer; never silently discard */ });
  }

  /* ---------------- Microphone permission + status ---------------- */
  /* Permission is requested ONLY on explicit user action (e.g. Enable/Test
     Microphone or voice typing). Never auto-marked denied on page load.
     Unsupported APIs / not-yet-checked are NOT "denied". A transient,
     self-stopping probe; never a second persistent stream. */
  function micSecureContextOK() { return window.isSecureContext !== false; }

  function checkMic() {
    // Secure-context requirement (HTTPS or localhost); not a permission denial.
    if (!micSecureContextOK()) { setMic("unavailable", "Microphone access requires a secure context. Open this page over HTTPS or on localhost."); return Promise.resolve(false); }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { setMic("unavailable", "No microphone support in this browser"); return Promise.resolve(false); }
    // MICROPHONE ONLY; independent of camera permission/status.
    return navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
      var hasAudio = stream && stream.getAudioTracks && stream.getAudioTracks().length > 0;
      stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) {} }); // transient probe; release immediately
      if (!hasAudio) { setMic("unavailable", "No microphone track was available. Check your microphone connection and privacy settings."); return false; } // not granted without a real audio track
      setMic("granted", "Microphone enabled");   // only after a real audio stream
      return true;
    }).catch(function (err) {
      var name = err && err.name ? err.name : "error";
      // Map precisely; never treat an unsupported Permissions API as denied.
      if (name === "NotAllowedError" || name === "PermissionDeniedError") { setMic("denied", "Microphone permission is blocked. Please allow microphone access for this site in your browser and OS privacy settings, then retry."); }
      else if (name === "SecurityError") { setMic("denied", micSecureContextOK() ? "Microphone access is blocked by a security restriction. Use a secure (HTTPS or localhost) page; no restrictive iframe permissions." : "Microphone access requires a secure context (HTTPS or localhost)."); }
      else if (name === "NotFoundError" || name === "DevicesNotFoundError") { setMic("unavailable", "No microphone was detected. Please connect a microphone and retry."); }
      else if (name === "NotReadableError" || name === "TrackStartError") { setMic("unavailable", "The microphone is unavailable or already being used by another application. Close other apps using it and retry."); }
      else if (name === "OverconstrainedError") { setMic("unavailable", "The requested microphone settings are not supported. Please try again."); }
      else { setMic("unavailable", "Microphone could not be started (" + name + "). Please retry."); }
      return false;
    });
  }

  /* ---------------- Wire UI (document-level delegation; init once) ---------------- */
  function isVoiceBtn(target) {
    return target && target.closest && target.closest("#voiceAnswerBtn");
  }

  function init() {
    if (SPEECH._initialised) return;
    SPEECH._initialised = true;
    setup();

    // Mic toggle: click starts/stops speech recognition; text kept + appended.
    document.addEventListener("click", function (ev) {
      if (!isVoiceBtn(ev.target)) return;
      ev.preventDefault();
      if (SPEECH.listening || SPEECH._wantListening) { stopListening(); }
      else { startListening(); }
    });

    // Explicit microphone controls (only request permission on user click).
    var micEnable = $("micEnableBtn"); if (micEnable) micEnable.addEventListener("click", function (ev) { ev.preventDefault(); if (window.InterviaCamera && window.InterviaCamera.requestMic) { window.InterviaCamera.requestMic(); } else { checkMic(); } });
    var micTest = $("micTestBtn"); if (micTest) micTest.addEventListener("click", function (ev) { ev.preventDefault(); checkMic(); });

    // On submit: stop listening + persist final (possibly edited) transcript.
    document.addEventListener("submit", function (ev) {
      var form = ev.target;
      if (!form || !form.id || form.id !== "answerForm") return;
      if (SPEECH.listening || SPEECH._wantListening) { try { stopListening(); } catch (e) {} }
      var ans = answerEl();
      var turn = form.querySelector('input[name="turn_id"]');
      saveTranscript({
        question_id: turn ? turn.value : SPEECH.activeTurnId,
        transcript_text: ans ? ans.value : SPEECH.finalText,
        transcript_text_override: ans ? ans.value : null,
        typed_fallback_text: ans ? ans.value : null,
        transcription_source: SPEECH.finalText ? "mixed" : "manual_typed",
        transcription_status: "completed",
        transcription_failed: false, transcription_unsupported: !SPEECH.supported,
      });
    }, true);

    // NOTE: microphone permission is NOT requested and NOT marked denied on page load.
    // It is checked only on an explicit user action (Enable/Test Microphone or voice typing).
    setMic("unknown", "Microphone not checked");
    setVoiceState(false);
  }

  window.InterviaTranscription = {
    start: startListening, stop: stopListening, supported: SPEECH.supported, checkMic: checkMic,
    snapshot: function () { return { listening: SPEECH.listening, micStatus: SPEECH.micStatus, transcriptionStatus: SPEECH.transcriptionStatus, supported: SPEECH.supported }; },
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
