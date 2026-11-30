// Intervia UI helpers: sidebar toggle, toast auto-dismiss, upload affordance,
// and account dropdown. No backend logic here. Existing selectors/IDs preserved.
(function () {
  "use strict";

  /* ---------------- Mobile navigation (off-canvas sidebar) --------------- */
  var toggle = document.getElementById("menuToggle");
  var scrim = document.getElementById("scrim");
  var sidebar = document.getElementById("sidebar");

  function navOpen() { return document.body.classList.contains("nav-open"); }

  function setNav(open) {
    document.body.classList.toggle("nav-open", open);
    if (toggle) { toggle.setAttribute("aria-expanded", open ? "true" : "false"); }
    if (toggle) { toggle.setAttribute("aria-label", open ? "Close navigation" : "Open navigation"); }
  }

  if (toggle) {
    toggle.addEventListener("click", function () { setNav(!navOpen()); });
  }
  if (scrim) {
    scrim.addEventListener("click", function () { setNav(false); });
  }
  // Close on Escape, and close after choosing a nav link on small screens.
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && navOpen()) { setNav(false); if (toggle) { toggle.focus(); } }
  });
  if (sidebar) {
    sidebar.addEventListener("click", function (event) {
      var link = event.target.closest ? event.target.closest(".nav-link") : null;
      if (link && navOpen()) { setNav(false); }
    });
  }

  /* ---------------- Flash toasts: auto-dismiss --------------------------- */
  document.querySelectorAll(".toast-msg").forEach(function (el) {
    window.setTimeout(function () { el.style.opacity = "0"; }, 5200);
  });

  /* ---------------- File input label shows chosen filename --------------- */
  document.querySelectorAll('input[type="file"]').forEach(function (input) {
    input.addEventListener("change", function () {
      var form = input.closest("form");
      var hint = form ? form.querySelector(".file-hint") : null;
      if (hint && input.files.length) { hint.textContent = input.files[0].name; }
    });
  });

  /* ---------------- Password show/hide (auth forms) ---------------------- */
  document.querySelectorAll(".password-toggle").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var input = document.getElementById(btn.getAttribute("data-target"));
      if (!input) { return; }
      var show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.textContent = show ? "Hide" : "Show";
      btn.setAttribute("aria-label", show ? "Hide password" : "Show password");
    });
  });

  /* ---------------- User menu (top-right account dropdown) --------------- */
  var menuRoot = document.getElementById("userMenu");
  var menuBtn = document.getElementById("userMenuBtn");
  var dropdown = document.getElementById("userMenuDropdown");
  if (menuRoot && menuBtn && dropdown) {
    var open = false;

    function positionMenu() {
      var rect = menuBtn.getBoundingClientRect();
      dropdown.style.top = (rect.bottom + 6) + "px";
      dropdown.style.right = (window.innerWidth - rect.right + 6) + "px";
      dropdown.style.left = "auto";
    }

    function openMenu() {
      open = true;
      dropdown.hidden = false;
      positionMenu();
      menuBtn.setAttribute("aria-expanded", "true");
    }

    function closeMenu(returnFocus) {
      if (!open) { return; }
      open = false;
      dropdown.hidden = true;
      menuBtn.setAttribute("aria-expanded", "false");
      if (returnFocus) { menuBtn.focus(); }
    }

    menuBtn.addEventListener("click", function (event) {
      event.preventDefault();
      if (open) { closeMenu(false); } else { openMenu(); }
    });

    document.addEventListener("click", function (event) {
      if (open && !menuRoot.contains(event.target)) { closeMenu(false); }
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && open) { event.preventDefault(); closeMenu(true); }
    });

    // Basic keyboard navigation within the menu.
    dropdown.addEventListener("keydown", function (event) {
      var items = Array.prototype.slice.call(dropdown.querySelectorAll(".user-menu-item"));
      if (!items.length) { return; }
      var idx = items.indexOf(document.activeElement);
      if (event.key === "ArrowDown") { event.preventDefault(); (items[idx + 1] || items[0]).focus(); }
      else if (event.key === "ArrowUp") { event.preventDefault(); (items[idx - 1] || items[items.length - 1]).focus(); }
      else if (event.key === "Home") { event.preventDefault(); items[0].focus(); }
      else if (event.key === "End") { event.preventDefault(); items[items.length - 1].focus(); }
    });

    window.addEventListener("resize", function () { if (open) { positionMenu(); } });
    window.addEventListener("scroll", function () { if (open) { positionMenu(); } }, true);
  }
})();
