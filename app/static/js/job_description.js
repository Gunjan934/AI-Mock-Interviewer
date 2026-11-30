/* ============================================================================
   Job Management — Job Details drawer
   ----------------------------------------------------------------------------
   Vanilla JS, no dependencies. Reads read-only JSON rendered by the server
   (#jdJobsData). Never fabricates content: sections are hidden when the
   underlying field is empty. CSRF-protected forms are untouched; Edit Post
   uses the existing edit route; no new backend endpoints are called.
   ========================================================================== */
(function () {
  "use strict";

  var drawer = document.getElementById("jdDrawer");
  var overlay = document.getElementById("jdOverlay");
  if (!drawer || !overlay) { return; }

  var bodyEl = document.getElementById("jdDrawerBody");
  var titleEl = document.getElementById("jdDrawerTitle");
  var sublineEl = document.getElementById("jdSubline");
  var jobMetaEl = document.getElementById("jdJobMeta");
  var shareBtn = document.getElementById("jdShareBtn");
  var shareLabel = shareBtn ? shareBtn.querySelector(".jd-share-label") : null;
  var shareStatus = document.getElementById("jdShareStatus");
  var editBtn = document.getElementById("jdEditBtn");
  var closeBtn = document.getElementById("jdCloseBtn");
  var fullscreenBtn = document.getElementById("jdFullscreenBtn");
  var prevBtn = document.getElementById("jdPrevBtn");
  var nextBtn = document.getElementById("jdNextBtn");
  var table = document.getElementById("jdTable");
  var page = document.getElementById("jdPage");

  var tabs = Array.prototype.slice.call(drawer.querySelectorAll(".jd-tab"));
  var panels = Array.prototype.slice.call(drawer.querySelectorAll(".jd-tabpanel"));

  /* ---------- Read-only data (server-rendered JSON; treated as data) ------ */
  var jobs = [];
  try {
    var dataEl = document.getElementById("jdJobsData");
    var parsed = dataEl ? JSON.parse(dataEl.textContent || "[]") : [];
    if (Array.isArray(parsed)) { jobs = parsed; }
  } catch (err) {
    jobs = [];
  }

  var currentIndex = -1;
  var currentTab = "overview";
  var lastFocused = null;

  /* ---------- Small DOM helpers ------------------------------------------- */
  function setText(el, value) { if (el) { el.textContent = value == null ? "" : String(value); } }
  function show(el, visible) { if (el) { el.hidden = !visible; } }

  function clearChildren(el) { while (el && el.firstChild) { el.removeChild(el.firstChild); } }

  function makeBulletList(listEl, items) {
    clearChildren(listEl);
    items.forEach(function (text) {
      var li = document.createElement("li");
      li.textContent = text;                 // textContent: no HTML injection
      listEl.appendChild(li);
    });
  }

  /* ---------- Job rendering ---------------------------------------------- */
  function jobById(id) {
    for (var i = 0; i < jobs.length; i++) {
      if (String(jobs[i].id) === String(id)) { return i; }
    }
    return -1;
  }

  function renderJob(job) {
    /* Title (real record) */
    setText(titleEl, job.title || "Untitled role");

    /* Subline: location + employment type; hidden when not present */
    var location = (job.location || "").trim();
    var empType = (job.employment_type || "").trim();
    var subline = "";
    if (location && empType) { subline = location + " (" + empType + ")"; }
    else if (location) { subline = location; }
    else if (empType) { subline = empType; }
    setText(sublineEl, subline);
    show(sublineEl, subline.length > 0);

    /* Real metadata chips: saved date + requirement count */
    clearChildren(jobMetaEl);
    var meta = [];
    if (job.created) { meta.push("Saved " + job.created); }
    if (typeof job.requirements_count === "number") {
      meta.push(job.requirements_count + (job.requirements_count === 1 ? " requirement" : " requirements"));
    }
    meta.forEach(function (m) {
      var chip = document.createElement("span");
      chip.className = "jd-meta-chip";
      chip.textContent = m;
      jobMetaEl.appendChild(chip);
    });
    show(jobMetaEl, meta.length > 0);

    /* Edit Post -> existing edit route */
    if (editBtn) { editBtn.setAttribute("href", job.edit_url || "#"); }

    /* ---- Overview ---- */
    var description = (job.description || "").trim();
    var descEl = document.getElementById("jdDescription");
    var descSection = document.getElementById("jdDescriptionSection");
    setText(descEl, description);
    show(descSection, description.length > 0);

    var requirements = Array.isArray(job.requirements) ? job.requirements.filter(function (r) {
      return r && r.text;
    }) : [];
    var reqList = document.getElementById("jdRequirements");
    var reqSection = document.getElementById("jdRequirementsSection");
    makeBulletList(reqList, requirements.map(function (r) { return r.text; }));
    show(reqSection, requirements.length > 0);

    var benefits = Array.isArray(job.benefits) ? job.benefits.filter(Boolean) : [];
    var benList = document.getElementById("jdBenefits");
    var benSection = document.getElementById("jdBenefitsSection");
    makeBulletList(benList, benefits);
    show(benSection, benefits.length > 0);

    var skills = Array.isArray(job.skills) ? job.skills.filter(Boolean) : [];
    var skillsEl = document.getElementById("jdSkills");
    var skillsSection = document.getElementById("jdSkillsSection");
    clearChildren(skillsEl);
    skills.forEach(function (skill) {
      var tag = document.createElement("span");
      tag.className = "jd-skill";
      tag.textContent = "#" + skill;               // display prefix; value is the stored skill
      skillsEl.appendChild(tag);
    });
    show(skillsSection, skills.length > 0);

    /* ---- AI Insight: real stored match analysis only ---- */
    renderAiInsight(job);

    /* ---- Footer navigation ---- */
    var idx = jobs.indexOf(job);
    if (prevBtn) { prevBtn.disabled = idx <= 0; }
    if (nextBtn) { nextBtn.disabled = idx < 0 || idx >= jobs.length - 1; }
  }

  function renderAiInsight(job) {
    var host = document.getElementById("jdAiInsight");
    if (!host) { return; }
    clearChildren(host);

    var total = typeof job.requirements_count === "number" ? job.requirements_count : 0;
    if (total === 0) {
      var empty = document.createElement("div");
      empty.className = "jd-empty";
      var t = document.createElement("p");
      t.className = "jd-empty-title";
      t.textContent = "No match analysis available";
      var p = document.createElement("p");
      p.className = "jd-empty-text";
      p.textContent = "No requirements were identified for this job description, so there is nothing to score. Nothing is shown here rather than fabricated insight.";
      empty.appendChild(t);
      empty.appendChild(p);
      host.appendChild(empty);
      return;
    }

    var counts = job.match_counts || {};
    var evidenced = counts.evidenced || 0;
    var partial = counts.partially_evidenced || 0;
    var notEvidenced = counts.not_evidenced || 0;
    var unclear = counts.unclear || 0;

    var grid = document.createElement("div");
    grid.className = "jd-insight-grid";
    [
      [evidenced, "Evidenced"],
      [partial, "Partially evidenced"],
      [notEvidenced, "Not evidenced"],
    ].forEach(function (pair) {
      var stat = document.createElement("div");
      stat.className = "jd-insight-stat";
      var num = document.createElement("span");
      num.className = "jd-insight-num";
      num.textContent = String(pair[0]);
      var label = document.createElement("span");
      label.className = "jd-insight-label";
      label.textContent = pair[1];
      stat.appendChild(num);
      stat.appendChild(label);
      grid.appendChild(stat);
    });
    host.appendChild(grid);

    var note = document.createElement("p");
    note.className = "jd-insight-note";
    note.textContent = "Real match classifications stored for this job's requirements against your profile and resume" +
      (unclear ? " (" + unclear + " need manual review)" : "") +
      ". This reflects stored match status, not a hiring decision.";
    host.appendChild(note);

    if (job.match_url) {
      var link = document.createElement("a");
      link.className = "jd-insight-link";
      link.href = job.match_url;
      link.textContent = "Open full match analysis";
      host.appendChild(link);
    }
  }

  /* ---------- Open / close ----------------------------------------------- */
  function openJobAt(index, triggerEl) {
    if (index < 0 || index >= jobs.length) { return; }
    currentIndex = index;
    /* Only remember triggers OUTSIDE the drawer for focus restoration. */
    if (triggerEl && !drawer.contains(triggerEl)) { lastFocused = triggerEl; }
    renderJob(jobs[currentIndex]);
    selectTab("overview", false);
    if (page) { page.setAttribute("aria-hidden", "true"); }
    overlay.hidden = false;
    drawer.hidden = false;
    document.body.classList.add("jd-scroll-lock");
    /* move focus into dialog for keyboard users */
    if (closeBtn) { closeBtn.focus(); } else { drawer.focus(); }
    if (bodyEl) { bodyEl.scrollTop = 0; }
  }

  function closeDrawer() {
    if (drawer.hidden) { return; }
    drawer.hidden = true;
    overlay.hidden = true;
    document.body.classList.remove("jd-scroll-lock");
    drawer.classList.remove("jd-drawer--fullscreen");
    if (fullscreenBtn) { fullscreenBtn.setAttribute("aria-pressed", "false"); }
    if (page) { page.removeAttribute("aria-hidden"); }
    var restore = lastFocused;
    lastFocused = null;
    currentIndex = -1;
    if (restore && typeof restore.focus === "function" && document.contains(restore)) { restore.focus(); }
  }

  function openById(id, triggerEl) {
    var index = jobById(id);
    if (index >= 0) { openJobAt(index, triggerEl); }
  }

  /* ---------- Tabs -------------------------------------------------------- */
  function selectTab(name, focusTab) {
    currentTab = name;
    tabs.forEach(function (tab) {
      var active = tab.getAttribute("data-tab") === name;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
      tab.tabIndex = active ? 0 : -1;
      if (active && focusTab) { tab.focus(); }
    });
    panels.forEach(function (panel) {
      var active = panel.getAttribute("data-tab") === name;
      panel.classList.toggle("is-active", active);
      panel.hidden = !active;
    });
    if (bodyEl) { bodyEl.scrollTop = 0; }
  }

  tabs.forEach(function (tab, i) {
    tab.addEventListener("click", function () { selectTab(tab.getAttribute("data-tab"), false); });
    tab.addEventListener("keydown", function (event) {
      var key = event.key;
      var target = null;
      if (key === "ArrowRight") { target = tabs[(i + 1) % tabs.length]; }
      else if (key === "ArrowLeft") { target = tabs[(i - 1 + tabs.length) % tabs.length]; }
      else if (key === "Home") { target = tabs[0]; }
      else if (key === "End") { target = tabs[tabs.length - 1]; }
      if (target) {
        event.preventDefault();
        selectTab(target.getAttribute("data-tab"), true);
      }
    });
  });

  /* ---------- Share ------------------------------------------------------- */
  function shareFeedback(msg) {
    if (shareLabel) {
      var original = shareLabel.textContent;
      shareLabel.textContent = msg;
      window.setTimeout(function () { shareLabel.textContent = original; }, 1800);
    }
    if (shareStatus) { shareStatus.textContent = msg; }
  }

  if (shareBtn) {
    shareBtn.addEventListener("click", function () {
      var job = currentIndex >= 0 ? jobs[currentIndex] : null;
      if (!job) { return; }
      var url = job.share_url || window.location.href;
      var title = job.title || "Job";
      if (navigator.share) {
        navigator.share({ title: title, url: url })
          .then(function () { shareFeedback("Shared"); })
          .catch(function () { /* user cancelled; not an error */ });
        return;
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(url)
          .then(function () { shareFeedback("Link copied"); })
          .catch(function () { window.prompt("Copy this link:", url); });
        return;
      }
      window.prompt("Copy this link:", url);
    });
  }

  /* ---------- Fullscreen --------------------------------------------------- */
  if (fullscreenBtn) {
    fullscreenBtn.addEventListener("click", function () {
      var on = drawer.classList.toggle("jd-drawer--fullscreen");
      fullscreenBtn.setAttribute("aria-pressed", on ? "true" : "false");
      fullscreenBtn.setAttribute("aria-label", on ? "Collapse panel" : "Expand panel");
      fullscreenBtn.title = on ? "Collapse panel" : "Expand panel";
    });
  }

  /* ---------- Previous / Next --------------------------------------------- */
  if (prevBtn) {
    prevBtn.addEventListener("click", function () {
      if (currentIndex > 0) { openJobAt(currentIndex - 1); }
    });
  }
  if (nextBtn) {
    nextBtn.addEventListener("click", function () {
      if (currentIndex >= 0 && currentIndex < jobs.length - 1) { openJobAt(currentIndex + 1); }
    });
  }

  /* ---------- Close triggers ---------------------------------------------- */
  if (closeBtn) { closeBtn.addEventListener("click", closeDrawer); }
  overlay.addEventListener("click", closeDrawer);

  /* ---------- Escape + focus trap ----------------------------------------- */
  document.addEventListener("keydown", function (event) {
    if (drawer.hidden) { return; }
    if (event.key === "Escape") { event.preventDefault(); closeDrawer(); return; }
    if (event.key === "Tab") {
      var focusables = drawer.querySelectorAll(
        'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"]), input, select, textarea'
      );
      if (!focusables.length) { return; }
      var first = focusables[0];
      var last = focusables[focusables.length - 1];
      var active = document.activeElement;
      if (event.shiftKey && (active === first || !drawer.contains(active))) {
        event.preventDefault(); last.focus();
      } else if (!event.shiftKey && active === last) {
        event.preventDefault(); first.focus();
      }
    }
  });

  /* ---------- Open triggers: row click / title click ---------------------- */
  function onActivate(event, id) {
    /* Ignore clicks on nested interactive elements (Edit / View match / links) */
    var interactive = event.target.closest ? event.target.closest("a, button") : null;
    if (interactive && !interactive.classList.contains("jd-title-btn")) { return; }
    openById(id, event.currentTarget);
  }

  if (table) {
    table.addEventListener("click", function (event) {
      var row = event.target.closest ? event.target.closest("tr[data-jd-id]") : null;
      if (!row || !table.contains(row)) { return; }
      onActivate(event, row.getAttribute("data-jd-id"));
    });
    table.addEventListener("keydown", function (event) {
      if (event.key !== "Enter" && event.key !== " " && event.key !== "Spacebar") { return; }
      var row = event.target.closest ? event.target.closest("tr[data-jd-id]") : null;
      if (!row) { return; }
      /* let native buttons (title) handle themselves */
      if (event.target.closest("a, button")) { return; }
      event.preventDefault();
      openById(row.getAttribute("data-jd-id"), row);
    });
  }

  /* Title buttons work even if clicked inside the row */
  Array.prototype.slice.call(document.querySelectorAll("[data-jd-open]")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      openById(btn.getAttribute("data-jd-open"), btn);
    });
  });
})();
