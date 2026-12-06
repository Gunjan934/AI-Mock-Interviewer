/* Resume Management — three-dot menu, actual-PDF preview modal, rename, delete. */
(function () {
  "use strict";

  /* ---- three-dot menu ---- */
  function closeAllMenus() {
    document.querySelectorAll("[data-menu]").forEach(function (m) { m.hidden = true; });
    document.querySelectorAll("[data-menu-toggle]").forEach(function (t) { t.setAttribute("aria-expanded", "false"); });
  }
  document.addEventListener("click", function (event) {
    var toggle = event.target.closest("[data-menu-toggle]");
    if (toggle) {
      var root = toggle.closest("[data-menu-root]");
      var menu = root ? root.querySelector("[data-menu]") : null;
      var willOpen = menu && menu.hidden;
      closeAllMenus();
      if (menu && willOpen) { menu.hidden = false; toggle.setAttribute("aria-expanded", "true"); }
      event.stopPropagation();
      return;
    }
    if (event.target.closest("[data-menu]")) { return; }
    closeAllMenus();
  });
  document.addEventListener("keydown", function (event) { if (event.key === "Escape") { closeAllMenus(); } });

  /* ---- PDF preview modal ---- */
  var dialog = document.getElementById("rpPreviewDialog");
  var frame = document.getElementById("rpFrame");
  var nameEl = document.getElementById("rpPreviewName");
  var bodyEl = document.getElementById("rpPreviewBody");
  var zoom = 1;

  function applyZoom() { if (frame) { frame.style.transform = "scale(" + zoom + ")"; frame.style.width = (100 / zoom) + "%"; frame.style.height = (100 / zoom) + "%"; } }

  function openPreview(url, name) {
    if (!dialog || !frame) { return; }
    zoom = 1; applyZoom();
    frame.src = url;   // actual uploaded PDF via authenticated route
    if (nameEl) { nameEl.textContent = name || "Resume"; }
    if (typeof dialog.showModal === "function") { dialog.showModal(); } else { dialog.setAttribute("open", ""); }
  }
  function closePreview() {
    if (!dialog) { return; }
    if (typeof dialog.close === "function") { dialog.close(); } else { dialog.removeAttribute("open"); }
    if (frame) { frame.src = "about:blank"; }
  }

  // clicking a resume card / thumbnail opens preview
  document.addEventListener("click", function (event) {
    var trigger = event.target.closest(".rp-preview-trigger");
    if (trigger) { event.preventDefault(); openPreview(trigger.getAttribute("data-preview-url"), trigger.getAttribute("data-preview-name")); return; }
    var viewBtn = event.target.closest('[data-rp-action="view"]');
    if (viewBtn) { closeAllMenus(); openPreview(viewBtn.getAttribute("data-preview-url"), viewBtn.getAttribute("data-preview-name")); return; }
  });

  var closeBtn = document.getElementById("rpPreviewClose");
  if (closeBtn) { closeBtn.addEventListener("click", closePreview); }
  var zin = document.getElementById("rpZoomIn"), zout = document.getElementById("rpZoomOut"), zreset = document.getElementById("rpZoomReset");
  if (zin) { zin.addEventListener("click", function () { zoom = Math.min(3, zoom + 0.2); applyZoom(); }); }
  if (zout) { zout.addEventListener("click", function () { zoom = Math.max(0.4, zoom - 0.2); applyZoom(); }); }
  if (zreset) { zreset.addEventListener("click", function () { zoom = 1; applyZoom(); }); }
  if (dialog) {
    // click outside content closes; Escape handled natively by <dialog> + this
    dialog.addEventListener("click", function (event) { if (event.target === dialog) { closePreview(); } });
    dialog.addEventListener("cancel", function (event) { event.preventDefault(); closePreview(); });
    dialog.addEventListener("keydown", function (event) { if (event.key === "Escape") { event.preventDefault(); closePreview(); } });
  }

  /* ---- rename ---- */
  var renameDialog = document.getElementById("rpRenameDialog");
  var renameForm = document.getElementById("rpRenameForm");
  var renameInput = document.getElementById("rpRenameInput");
  var renameCancel = renameDialog ? renameDialog.querySelector("[data-rp-rename-cancel]") : null;
  document.addEventListener("click", function (event) {
    var btn = event.target.closest('[data-rp-action="rename"]');
    if (!btn || !renameDialog) { return; }
    closeAllMenus();
    renameForm.setAttribute("action", btn.getAttribute("data-rename-url") || "");
    renameInput.value = btn.getAttribute("data-current-name") || "";
    if (typeof renameDialog.showModal === "function") { renameDialog.showModal(); } else { renameDialog.setAttribute("open", ""); }
    renameInput.focus(); renameInput.select();
  });
  if (renameCancel) { renameCancel.addEventListener("click", function () { renameDialog.close(); }); }

  /* ---- delete ---- */
  var deleteDialog = document.getElementById("rpDeleteDialog");
  var deleteForm = document.getElementById("rpDeleteForm");
  var deleteName = document.getElementById("rpDeleteName");
  var deleteCancel = deleteDialog ? deleteDialog.querySelector("[data-rp-delete-cancel]") : null;
  document.addEventListener("click", function (event) {
    var btn = event.target.closest('[data-rp-action="delete"]');
    if (!btn || !deleteDialog) { return; }
    closeAllMenus();
    deleteForm.setAttribute("action", btn.getAttribute("data-delete-url") || "");
    if (deleteName) { deleteName.textContent = btn.getAttribute("data-name") || "this resume"; }
    if (typeof deleteDialog.showModal === "function") { deleteDialog.showModal(); } else { deleteDialog.setAttribute("open", ""); }
  });
  if (deleteCancel) { deleteCancel.addEventListener("click", function () { deleteDialog.close(); }); }
})();
