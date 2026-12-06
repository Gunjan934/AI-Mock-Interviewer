/* ============================================================================
   AI Job Description Generator (Job Management)
   ----------------------------------------------------------------------------
   Vanilla JS. Calls the existing Flask endpoint POST /jd/generate (CSRF +
   session auth). Generation NEVER saves; on success the draft is placed in
   the existing job-description field for the user to review/edit. On error
   the user's prompt and existing field content are left untouched.
   ========================================================================== */
(function () {
  "use strict";

  var generateBtn = document.getElementById("jdGenerateBtn");
  if (!generateBtn) { return; }

  var promptField = document.getElementById("aiPrompt");
  var descField = document.getElementById("jd");
  var csrfField = document.getElementById("jdCsrfToken");
  var spinner = document.getElementById("jdSpinner");
  var label = document.getElementById("jdGenerateLabel");
  var feedback = document.getElementById("jdAiFeedback");
  var saveBtn = document.getElementById("jdSaveBtn");

  var GENERATE_URL = generateBtn.getAttribute("data-generate-url") || "/jd/generate";
  var generating = false;
  var originalLabel = label ? label.textContent : "Generate with AI";

  function showFeedback(kind, message) {
    if (!feedback) { return; }
    feedback.textContent = message || "";
    feedback.className = "jd-ai-feedback jd-ai-feedback--" + kind;
    feedback.hidden = !message;
  }

  function setGenerating(on) {
    generating = on;
    generateBtn.disabled = on;
    generateBtn.setAttribute("aria-busy", on ? "true" : "false");
    if (spinner) { spinner.hidden = !on; }
    if (label) { label.textContent = on ? "Generating…" : originalLabel; }
    // don't allow saving while a generation request is in flight
    if (saveBtn) { saveBtn.disabled = on; }
  }

  function csrfToken() {
    if (csrfField && csrfField.value) { return csrfField.value; }
    var meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  }

  function generate() {
    if (generating) { return; }

    var userPrompt = (promptField ? promptField.value : "").trim();
    if (!userPrompt) {
      showFeedback("error", "Enter a short instruction describing the role in AI Description Prompt.");
      if (promptField) { promptField.focus(); }
      return;
    }

    // Don't silently overwrite existing content.
    var current = descField ? descField.value : "";
    var hasExisting = !!(descField && current.trim().length > 0);
    var willReplaceLater = hasExisting;   // actual check re-checked after response

    setGenerating(true);
    showFeedback("info", "");

    var body = JSON.stringify({ prompt: userPrompt });
    var headers = { "Content-Type": "application/json", "Accept": "application/json" };
    var token = csrfToken();
    if (token) { headers["X-CSRFToken"] = token; }

    fetch(GENERATE_URL, {
      method: "POST",
      headers: headers,
      credentials: "same-origin",
      body: body,
    })
      .then(function (resp) {
        return resp.json().then(function (data) { return { status: resp.status, data: data }; })
          .catch(function () { return { status: resp.status, data: null }; });
      })
      .then(function (result) {
        var data = result.data || {};
        if (result.status >= 200 && result.status < 300 && data.ok && typeof data.description === "string" && data.description.trim()) {
          var generated = data.description;
          if (descField) {
            var before = descField.value;
            // Confirm before replacing any non-empty existing description.
            var replace = true;
            if (willReplaceLater && before.trim().length > 0 && before.trim() !== generated.trim()) {
              replace = window.confirm(
                "Replace the current job description with the AI-generated draft? " +
                "Your current text hasn't been saved and would be replaced in the field."
              );
            }
            if (replace) {
              descField.value = generated;
              // keep original prompt intact; do NOT save automatically
              showFeedback("success", "Draft generated. Review/edit it, then click Save and analyze. Nothing has been saved yet.");
              try { descField.focus(); } catch (e) { /* noop */ }
            } else {
              showFeedback("info", "Kept your existing text. Generated draft was discarded.");
            }
          }
        } else {
          var msg = (data && data.error) || "AI generation failed. Please try again.";
          // user's prompt + existing description are left untouched
          showFeedback("error", msg);
        }
      })
      .catch(function () {
        showFeedback("error", "Could not reach the AI service. Check your connection and try again. Your text was not changed.");
      })
      .then(function () { setGenerating(false); });
  }

  generateBtn.addEventListener("click", generate);
  // keyboard: Enter on the button triggers (native), no form submit
})();
