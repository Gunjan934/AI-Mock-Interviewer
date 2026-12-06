/* Interview Knowledge Gap Detector - vanilla JS, no framework. */
(function () {
  "use strict";

  // File inputs inside dropzones: show selected names + drag highlight.
  document.querySelectorAll("[data-dropzone]").forEach(function (zone) {
    var input = zone.querySelector('input[type="file"]');
    var nameEl = zone.querySelector("[data-file-name]");
    if (!input || !nameEl) return;

    input.addEventListener("change", function () {
      if (!input.files || input.files.length === 0) {
        nameEl.textContent = "No file selected";
        return;
      }
      var names = Array.prototype.map.call(input.files, function (f) { return f.name; });
      nameEl.textContent = names.join(", ");
    });

    ["dragenter", "dragover"].forEach(function (evt) {
      zone.addEventListener(evt, function (e) {
        e.preventDefault();
        zone.classList.add("kg-drag");
      });
    });
    ["dragleave", "drop"].forEach(function (evt) {
      zone.addEventListener(evt, function (e) {
        e.preventDefault();
        zone.classList.remove("kg-drag");
      });
    });
  });

  // Analysis submit: useful loading state (the pipeline runs in one request).
  var form = document.getElementById("kgAnalyzeForm");
  if (form) {
    form.addEventListener("submit", function () {
      if (!form.checkValidity()) return;
      var btn = document.getElementById("kgAnalyzeBtn");
      if (!btn) return;
      var label = btn.querySelector(".kg-btn-label");
      var loading = btn.querySelector(".kg-btn-loading");
      if (label) label.hidden = true;
      if (loading) loading.hidden = false;
      btn.disabled = true;
      btn.setAttribute("aria-busy", "true");
      // Elapsed-time indicator: honest feedback while the request runs.
      var elapsed = btn.querySelector(".kg-elapsed");
      var started = Date.now();
      if (elapsed) {
        setInterval(function () {
          elapsed.textContent = Math.round((Date.now() - started) / 1000) + "s";
        }, 1000);
      }
    });
  }
})();
