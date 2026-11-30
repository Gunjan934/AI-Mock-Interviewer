/* Intervia live speech-to-text transcription.
 *
 * Browser Web Speech API (window.SpeechRecognition / webkitSpeechRecognition)
 * with partial (interim) + final results, associated with the current question,
 * + typed fallback. Original recording is retained; transcription failure or
 * unsupported browser NEVER discards the answer. Microphone permission is
 * explicit (camera module already requests audio; we also surface mic status).
 * Final transcript is sent to the server and stored per question.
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
    finalText: "",
    interimText: "",
    segments: [],
    answerStartedAt: null,
    confidenceSum: 0,
    confidenceN: 0,
    micStatus: "unknown", // unknown|granted|denied|unavailable
    transcriptionStatus: "pending", // pending|partial|completed|failed|unsupported|empty
  };

  function $(id) { return document.getElementById(id); }
  function csrf() { return CFG.csrfToken || (document.querySelector('input[name="csrf_token"]') || {}).value || ""; }

  function setMic(state, text) {
    SPEECH.micStatus = state;
    var el = $("micStatus");
    if (el) { el.setAttribute("data-state", state); }
    var t = $("micStatusText"); if (t) t.textContent = text;
  }

  function setTranscriptionStatus(state, text) {
    SPEECH.transcriptionStatus = state;
    var el = $("transcriptionStatus"); if (el) el.setAttribute("data-state", state);
    var t = $("transcriptionStatusText"); if (t) t.textContent = text || state;
  }

  function currentTurnId() {
    var form = $("answerForm");
    if (!form) return null;
    var inp = form.querySelector('input[name="turn_id"]');
    return inp ? inp.value : null;
  }

  function updateLive() {
    var live = $("liveTranscript"); if (!live) return;
    var combined = (SPEECH.finalText + " " + SPEECH.interimText).replace(/\s+/g, " ").trim();
    live.textContent = combined || "…";
    var finalEl = $("finalTranscript"); if (finalEl && !finalEl.matches(":focus")) finalEl.value = combined;
  }

  function applyTranscriptToAnswer(text) {
    var ans = $("answer");
    if (!ans) return;
    // Fill the answer textarea; candidate can still edit. Never discard.
    ans.value = text;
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
      return;
    }
    var rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = (document.documentElement.lang || "en");
    rec.maxAlternatives = 1;

    rec.onstart = function () { SPEECH.listening = true; setMic("granted", "Microphone active"); setTranscriptionStatus("partial", "Listening…"); };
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
      setTranscriptionStatus("partial", "Listening…");
    };
    rec.onerror = function (ev) {
      var name = ev && ev.error ? ev.error : "error";
      if (name === "not-allowed" || name === "service-not-allowed") { setMic("denied", "Microphone permission denied"); }
      else if (name === "no-speech") { /* harmless */ }
      else if (name === "audio-capture") { setMic("unavailable", "No microphone available"); }
      else if (name === "network") { setTranscriptionStatus("failed", "Transcription network error; your answer is kept."); }
      else { setTranscriptionStatus("failed", "Transcription error; your answer is kept."); }
    };
    rec.onend = function () {
      SPEECH.listening = false;
      // auto restart while answering (continuous across pauses) unless stopped
      if (SPEECH._wantListening) { try { rec.start(); } catch (e) {} }
      else { finalizeSave(); }
    };
    SPEECH.recognition = rec;
  }

  function startListening() {
    if (!SPEECH.recognition) return;
    SPEECH.finalText = ""; SPEECH.interimText = ""; SPEECH.segments = [];
    SPEECH.confidenceSum = 0; SPEECH.confidenceN = 0;
    SPEECH.answerStartedAt = Date.now();
    SPEECH.activeTurnId = currentTurnId();
    SPEECH._wantListening = true;
    try { SPEECH.recognition.start(); } catch (e) {}
  }

  function stopListening() {
    SPEECH._wantListening = false;
    if (SPEECH.recognition && SPEECH.listening) { try { SPEECH.recognition.stop(); } catch (e) {} }
    else { finalizeSave(); }
  }

  function finalizeSave() {
    var finalText = (SPEECH.finalText + " " + SPEECH.interimText).replace(/\s+/g, " ").trim();
    applyTranscriptToAnswer(finalText);
    var ans = $("answer");
    var typedFallback = ans ? ans.value : finalText;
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
  function checkMic() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { setMic("unavailable", "No microphone support"); return; }
    navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
      setMic("granted", "Microphone available");
      stream.getTracks().forEach(function (t) { try { t.stop(); } catch (e) {} });
    }).catch(function (err) {
      var name = err && err.name ? err.name : "error";
      if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") setMic("denied", "Microphone permission denied");
      else setMic("unavailable", "No microphone available");
    });
  }

  /* ---------------- Wire UI ---------------- */
  function init() {
    setup();
    // voice answer controls (optional; existing typed answer preserved)
    var voiceBtn = $("voiceAnswerBtn");
    if (voiceBtn) voiceBtn.addEventListener("click", function () {
      if (SPEECH.listening) { stopListening(); voiceBtn.textContent = "Speak answer"; }
      else { startListening(); voiceBtn.textContent = "Stop speaking"; }
    });

    // When submitting, capture any manual edits of the transcript + final text.
    var form = $("answerForm");
    if (form) {
      form.addEventListener("submit", function () {
        if (SPEECH.listening) stopListening();
        // persist final (possibly edited) transcript text for this question
        var ans = $("answer");
        var turn = form.querySelector('input[name="turn_id"]');
        saveTranscript({
          question_id: turn ? turn.value : SPEECH.activeTurnId,
          transcript_text: ans ? ans.value : SPEECH.finalText,
          transcript_text_override: ans ? ans.value : null,
          typed_fallback_text: ans ? ans.value : null,
          transcription_source: SPEECH.finalText ? "mixed" : "manual_typed",
          transcription_status: SPEECH.finalText ? "completed" : "completed",
          transcription_failed: false, transcription_unsupported: !SPEECH.supported,
        });
      }, true);
    }

    checkMic();
  }

  window.InterviaTranscription = {
    start: startListening, stop: stopListening, supported: SPEECH.supported,
    snapshot: function () { return { listening: SPEECH.listening, micStatus: SPEECH.micStatus, transcriptionStatus: SPEECH.transcriptionStatus, supported: SPEECH.supported }; },
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
