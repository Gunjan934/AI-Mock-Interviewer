/* Interview History three-dot menu + Rename/Delete dialogs. Vanilla JS. */
(function () {
  "use strict";

  /* ---------- three-dot menu: open/close, click-outside, Escape ---------- */
  var openMenu = null;

  function closeMenu(menu, toggle) {
    if (!menu) { return; }
    menu.hidden = true;
    if (toggle) { toggle.setAttribute("aria-expanded", "false"); }
    if (openMenu === menu) { openMenu = null; }
  }

  function closeAllMenus() {
    document.querySelectorAll("[data-menu]").forEach(function (m) { m.hidden = true; });
    document.querySelectorAll("[data-menu-toggle]").forEach(function (t) { t.setAttribute("aria-expanded", "false"); });
    openMenu = null;
  }

  document.addEventListener("click", function (event) {
    var toggle = event.target.closest("[data-menu-toggle]");
    if (toggle) {
      var root = toggle.closest("[data-menu-root]");
      var menu = root ? root.querySelector("[data-menu]") : null;
      var willOpen = menu && menu.hidden;
      closeAllMenus();
      if (menu && willOpen) { menu.hidden = false; toggle.setAttribute("aria-expanded", "true"); openMenu = menu; }
      event.stopPropagation();
      return;
    }
    // click inside an open menu: let actions fire, but don't immediately close before handlers
    if (event.target.closest("[data-menu]")) { return; }
    closeAllMenus();
  });

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") { closeAllMenus(); }
  });

  /* ---------- Save As ---------- */
  document.addEventListener("click", function (event) {
    var saveAs = event.target.closest('[data-action="save-as"]');
    if (saveAs) { closeAllMenus(); /* <a download> proceeds */ }
  });

  /* ---------- Rename ---------- */
  var renameDialog = document.getElementById("ihRenameDialog");
  var renameForm = document.getElementById("ihRenameForm");
  var renameInput = document.getElementById("ihRenameInput");
  var renameCancel = renameDialog ? renameDialog.querySelector("[data-rename-cancel]") : null;

  document.addEventListener("click", function (event) {
    var renameBtn = event.target.closest('[data-action="rename"]');
    if (!renameBtn || !renameDialog) { return; }
    closeAllMenus();
    renameForm.setAttribute("action", renameBtn.getAttribute("data-rename-url") || "");
    renameInput.value = renameBtn.getAttribute("data-current-title") || "";
    if (typeof renameDialog.showModal === "function") { renameDialog.showModal(); } else { renameDialog.setAttribute("open", ""); }
    renameInput.focus();
    renameInput.select();
  });
  if (renameCancel) { renameCancel.addEventListener("click", function () { renameDialog.close(); }); }
  if (renameInput) {
    renameInput.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && renameDialog) { e.preventDefault(); renameDialog.close(); }
    });
  }

  /* ---------- Delete ---------- */
  var deleteDialog = document.getElementById("ihDeleteDialog");
  var deleteForm = document.getElementById("ihDeleteForm");
  var deleteName = document.getElementById("ihDeleteName");
  var deleteCancel = deleteDialog ? deleteDialog.querySelector("[data-delete-cancel]") : null;

  document.addEventListener("click", function (event) {
    var delBtn = event.target.closest('[data-action="delete"]');
    if (!delBtn || !deleteDialog) { return; }
    closeAllMenus();
    deleteForm.setAttribute("action", delBtn.getAttribute("data-delete-url") || "");
    if (deleteName) { deleteName.textContent = delBtn.getAttribute("data-title") || "this interview"; }
    if (typeof deleteDialog.showModal === "function") { deleteDialog.showModal(); } else { deleteDialog.setAttribute("open", ""); }
  });
  if (deleteCancel) { deleteCancel.addEventListener("click", function () { deleteDialog.close(); }); }
})();
