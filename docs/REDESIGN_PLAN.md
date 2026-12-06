# Intervia — Project-Wide UI/UX Redesign Plan

Frontend-only redesign. **No backend changes** (no Flask routes, models, migrations,
auth, APIs, form contracts, CSRF, Jinja variable names, template inheritance, or JS
selector/ID changes). See the preservation checklist at the end.

## Phase 1 — Frontend audit (actual repository findings)

Architecture: **Flask + Jinja2**, `app/templates/base.html` shared shell
(sidebar `.nav`, sticky `.topbar`, `.content`, flash toasts), **Bootstrap 5.3 CDN**
(grid + JS bundle), **Inter** font, custom `app/static/css/main.css` +
`components.css` + `pages/*.css` + `career_guidance.css`, vanilla JS
(`app/static/js/main.js`, `career_guidance.js`). CSS tokens live in `main.css :root`
with legacy aliases. **No browser was connected in this session**, so verification is
via Jinja render smoke tests + `pytest` + CSS review (stated honestly in the report).

### Current structure per page
- `base.html` — sidebar + topbar + content + toasts; **no footer**; emoji/unicode icons
  (`◫ ▹ ◷ ≡ ▤ ◎ ✦ ▦ ☰`); inline `style=`; no `aria-current`; no keyboard close for mobile nav.
- `landing.html` — standalone marketing page; own `landing.css`; own footer; duplicate tokens.
- `auth/login.html`, `auth/register.html` — override `{% block shell %}`; own `auth.css`;
  **duplicate `.password-toggle` JS** in both; no footer.
- `dashboard/index.html` — welcome + 4 stats + **5 equal cards in a 2-col grid (unbalanced)**;
  "Activity Overview" duplicates top stats; inline styles; `<p>` empty state (no CTA);
  relies on `dashboard.css`. `.q-progress` lives in `interview.css` (**unstyled on profile**).
- `interview/setup.html` — `.row`/`.col-md-*`, `.source-cards`; inline `style=`.
- `interview/room.html` — `.q-card`, `.a-card`, `.transcript`, `.meta-row`, `.last-score`,
  paused/retry panels; inline `style=`; keeps localStorage draft + idempotency + submit-locking JS.
- `interview/report.html` — heavy inline `style=`; nested `.panel` inside `<details class="qa">`;
  `.ring`; `.two-col`; `.scorebar`; score pills.
- `interview/history.html` — `.table`; `ui.status_pill`; empty macro.
- `interview/bank.html` — `.row` filter form; `.list-row`; inline `style=`.
- `resume/index.html` — `.steps`, `.upload-zone`, `.list-row`; **duplicate `id="resume-upload"`**
  on `<form>` and `<a>`; inline `style=`.
- `resume/review.html`, `resume/recommendations.html`, `resume/interview_setup.html` — inline `style=`;
  `.meta-row` misused as `<ul>`.
- `job_description/index.html`, `detail.html`, `match.html` — inline `max-width`; `.two-col`; `.ring`.
- `career_guidance/chat.html` — `.cg` app-in-app; `cg-*` JS hooks; own drawer; own header title.
- `knowledge/index.html` — **`.stats-grid`/`.stat-card`/`.stat-label`/`.stat-value` NOT defined in CSS**;
  table not in `.table-wrap`; raw status; inline `style=`.
- `knowledge/upload.html`, `knowledge/search.html`, `knowledge/detail.html` — inline `max-width`;
  `style="display:none"` + JS `style.display`; nested panels.
- `profile/view.html` — `.two-col`; `.pill`; `.q-progress` (unstyled without interview.css);
  `style=`. `profile/edit.html` — `.row`/`.col-md-*`; `max-width`.
- `errors/error.html` — `.empty`; inline `margin-top`.

### Defects found
- No global footer; inconsistent footers (landing only).
- Inconsistent icon style (unicode glyphs vs inline SVG; varying sizes).
- No `aria-current`; active-state styling via class only.
- Inline `style=` throughout; duplicated spacing utilities; **`main.css` redefines
  `.row`/`.col-md-*`/`.g-2`/`.w-100`, overriding Bootstrap grid**.
- Undefined classes: `.stats-grid`, `.stat-card`, `.stat-label`, `.stat-value`.
- `.q-progress` only in `interview.css`, used on `profile/view.html`.
- No tab markup currently exists; no styled `.nav-tabs`; no modal markup (only custom dropdown).
- Duplicate `id="resume-upload"`. Hardcoded `interview.css`-local progress bar.
- Page CSS loaded ad-hoc; legacy alias sprawl; `font-serif` alias unused; `.hero` gradient
  (discouraged); `.retry-panel` hardcoded colors; `.dg-*` overly granular.

## Phase 2 — Design system (single visual language)
Professional, minimal, elegant, calm, trustworthy **navy-blue** identity. No excessive
gradients/shadows/rounded cards/motion. Centralized tokens in `main.css :root`:

**Color** (keep existing token names; tune values): `--color-primary`, `--color-primary-dark`
(navy #172B4D), `--color-primary` (#315C8C), `--color-primary-soft`, `--color-primary-muted`,
`--color-background` (#F7F8FA), `--color-surface`, `--color-surface-alt`, `--color-text`,
`--color-text-secondary`, `--color-text-muted`, `--color-border`, `--color-border-strong`,
`--color-success(+soft)`, `--color-warning(+soft)`, `--color-danger(+soft)`, `--color-focus`.
**Keep all legacy aliases** (`--bg`, `--ink`, `--line`, `--accent`, `--success`, `--danger`, …)
so no page/component breaks. `--font-serif`→sans; `--mono`.

**Spacing**: `--space-1..8`, `--control-height`, `--content-max`, `--sidebar-width`.
**Radii**: `--radius-sm/md/lg`, `--radius`. **Shadows**: `--shadow-sm`, `--shadow-md`.
**Type scale**: `--text-xs/sm/base/md/lg/xl/2xl`; `--leading-*`; `--weight-*`.
Consistent hierarchy: page-title, section-title, card heading, body, muted, label, table-head, meta.

**Reusable patterns**: `.btn` variants (primary/secondary/outline/`btn-ghost` text/danger/
`btn-outline-primary`/`btn-outline-danger`, `btn-sm`, `btn-block`, `btn-icon`); `.form-*`
(consistent height, label, text, check, select, `is-invalid`, file); `.panel`, `.panel-pad`,
`.card-header`, `.card-body`, `.card-title`; `.table-wrap`, `.table`, `.table-sm`, `.table-actions`,
`.table-empty`; `.pill`, `.badge*`; `.alert*`; `.toast*`; `.empty`; `.list-row`; `.stat-grid`,
`.stat`, `.stats-grid`, `.stat-card`, `.stat-label`, `.stat-value`; `.two-col`, `.dash-grid`,
`.section-header`, `.page-header`, `.page-actions`, `.meta-row`; `.q-progress`; `.ring`;
`.scorebar*`; `.upload-zone`; `.steps`, `.step`; `.qa`; `.ans-text`; `.nav-tabs` (polished);
`.app-footer`. `.dg-*` dashboard layer on top of shared tokens.

**CSS organization**: `main.css` = tokens + base + shell + nav + topbar + footer + buttons +
forms + tables + alerts + utilities + a11y + responsive. `components.css` = reusable
components. `pages/*.css` = page-specific only. `career_guidance.css` = `.cg` scope. **No
new dependencies, no Tailwind, no inline styles except dynamic data (`--p`, `width:%`).**

## Phase 3 — Global navigation
**Sidebar**: brand block; grouped nav (**Practice**: Dashboard/Practice Interview/Interview
History/Question Bank; **Career**: Resume/Job Match/Career Guidance/Knowledge Base); uniform
item height/padding; consistent inline-SVG icons (`.ico`, 18px); vertically centered text;
`aria-current="page"` + `.active`; subtle hover; restrained active state; bottom account
section (avatar, name/email, Sign out); mobile off-canvas + `.scrim`, `body.nav-open`,
`#menuToggle`, Escape + scrim close, `aria-expanded`. **Preserve** `menuToggle`, `scrim`,
`nav-open`, `nav-link`, `nav-label`, `nav`, `ico`, `active`, existing `url_for`s.
**Topbar**: sticky; `#menuToggle`; current `{% block crumb %}` title; right-aligned
`#userMenu` avatar dropdown (My Profile / Personal Information / Resume & Skills / Sign out,
all real `url_for`s); `#userMenuBtn`, `#userMenuDropdown`, `.user-*` preserved; consistent
height; bottom border; no fake buttons. **Footer**: minimal `.app-footer`, Intervia brand +
short description + copyright + valid in-app links; `.main` flex column + `.content{flex:1}`
so it sits at bottom on short pages, never overlaps; on auth/landing appropriately.

## Phase 4 — Dashboard
Balanced hierarchy (no "everything in a card"): (1) polished welcome (personalized greeting
from `profile.full_name`/email, supporting text, primary CTA Start Mock Interview + existing
secondary, real `active_count`); (2) performance stats grid (Average Score `avg`, Completed
`completed`/`total`, Profile Completion `profile.completion_percent()`, Saved Job Descriptions
`jd_count`) — **only real backend metrics**; (3) main grid `.dg-grid` (Recent Interviews wide
+ right column Recommended Next Action / Your Preparation); secondary grid (Readiness
Checklist + Activity Overview + Quick Access) reusing shared components; (4) polished empty
states with working CTA; (5) `.dg-*` cleaned; `ui.empty_state` reused. **All `dg-*`/Jinja
vars preserved.**

## Phase 5 — Tabs / tables / forms / components
Polished `.nav-tabs` (clear active, indicator, consistent height, keyboard, responsive
scroll) **without converting sections** and **without touching tab JS**. Tables: header row,
row height, alignment, tabular-nums, dividers, action buttons, `.table-wrap` scroll,
empty state. Forms: consistent height, label spacing, textarea, select, validation,
`.is-invalid`, file input, action grouping; CSRF/field-names/actions untouched. Consistent
button variants + states. Cards only where they organize; no nesting.

## Phase 6 — All feature pages
One system across Dashboard, Resume (+review/recommendations/resume-based setup),
Job Match (+detail/match), Knowledge Base (stats now styled, doc table `.table-wrap`,
upload, search), Career Guidance (`.cg` aligned to shared tokens, JS hooks intact),
Practice Interview (setup + room + paused/retry), Interview History, Report, Question Bank,
Login/Registration, Profile view/edit, Landing, Errors. Strip non-essential inline styles.

## Phase 7 — Responsive
Breakpoints ~960/768/640/520; sidebar off-canvas <960; topbar responsive; grids collapse;
tables `.table-wrap` scroll; forms stack; tabs scroll; cards reflow; footer; no horizontal
overflow; nothing cut off. Preserve existing responsive rules + improve.

## Phase 8 — Accessibility
Visible `:focus-visible`; keyboard (Escape nav, dropdown close + return focus; `aria-expanded`;
`aria-current`; `role`/`aria-label`); label↔input `for`/`id` intact; contrast; `.reduced-motion`
`@media (prefers-reduced-motion: reduce)`; meaningful hover; `aria-live` toasts preserved.

## Phase 9 — Implementation & code quality
Reuse architecture; keep `{% extends %}`/blocks; `ui.*` macros; add `icon` macro + reusable
partials; centralize tokens; organize global vs page CSS; remove only verified-obsolete
rules; dedupe (single `.password-toggle` via `main.js`, drop duplicated inline JS); no new
deps. Conflicts between new markup and existing JS are checked.

## Phase 10 — Verification
`pytest` full suite (baseline: **161 passed, 1 pre-existing live-AI failure
`test_phase2_live::test_live_question_generation`**), Jinja render smoke test for **every
template** with realistic context, `jinja2` env parse check, grep confirming **no backend
file changed**, grep for leftover inline `style=` / undefined classes, `node --check` JS.
Report honestly what was/wasn't browser-tested.

## Strict preservation checklist (must not change)
Flask routes, `url_for`, form `action`/`method`, field `name`s, CSRF `csrf_token`, hidden
fields, `onclick/onsubmit confirm`, `data-*`, `role`/`aria-*`, template inheritance & block
names, **all Jinja variable names**, `hidden`, `id`s & JS selectors
(`menuToggle`,`scrim`,`userMenu`,`userMenuBtn`,`userMenuDropdown`,`answerForm`,`answer`,
`submitAnswer`,`aiLoading`,`turn_id`,`idempotency_key`,`source-ai`,`source-bank`,`aiModes`,
`resume-upload`,`resume-file`,`ragSearchForm`,`ragGenerateBtn`,`ragGenerateResult`,
`ragGenerateOutput`,`q`,`file`,`collection`,`cg*`,`.password-toggle`,`data-target`, …),
`.cg-*` hooks, `cg-drawer-open`, `nav-open`, `meta[name=csrf-token]`, `csrf-token` reads in
`career_guidance.js`, `X-CSRFToken`, `same-origin`, API paths/`base='/career-guidance'`,
`knowledge.api_generate`, `fetch` contracts, `localStorage` keys (`intervia_answer_*`),
`spinner*`, `.toast-*`. **Do not modify any backend file.**
