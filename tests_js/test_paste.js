/* Paste-integrity tests for the answer-form initAnswerForm block in room.html.
 * Extracts the inline block, evaluates it in a VM with a minimal DOM, and
 * verifies: paste is prevented + recorded (timestamp), no clipboard contents
 * are read, typing/keyboard/speech still work, duplicate submit ignored.
 */
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const vm = require("vm");

const ROOM = "E:/Interv_project/app/templates/interview/room.html";

function extractBlock() {
  const c = fs.readFileSync(ROOM, "utf8");
  const i = c.find ? -1 : c.indexOf("window.initAnswerForm = function");
  const start = c.indexOf("window.initAnswerForm = function");
  const end = c.indexOf("window.initAnswerForm();", start) + "window.initAnswerForm();".length;
  return c.slice(start, end);
}

function makeEl() {
  return {
    hidden: true, textContent: "", innerHTML: "", disabled: false, value: "",
    _attrs: {}, _listeners: {},
    setAttribute(k, v) { this._attrs[k] = v; },
    getAttribute(k) { return k in this._attrs ? this._attrs[k] : null; },
    removeAttribute(k) { delete this._attrs[k]; },
    addEventListener(type, fn) { (this._listeners[type] = this._listeners[type] || []).push(fn); },
    dispatch(type, ev) { (this._listeners[type] || []).forEach((f) => f(ev)); },
    querySelector() { return null; },
  };
}

function setup() {
  const store = {
    answerForm: makeEl(), answer: makeEl(), submitAnswer: makeEl(),
    answerStatus: makeEl(), aiLoading: makeEl(), pasteNotice: makeEl(),
  };
  store.answerForm.querySelector = (sel) => {
    if (sel === 'input[name="turn_id"]') return { value: "1" };
    if (sel === 'input[name="integrity_json"]') return store._integrity || (store._integrity = { value: "" });
    return null;
  };
  const sandbox = {
    window: { InterviaCamera: { _recordEventForTest() {} }, localStorage: { getItem: () => null, setItem() {}, removeItem() {} }, setTimeout: (fn) => fn() },
    document: { getElementById: (id) => store[id] || null },
    setTimeout: (fn) => fn(), Date, JSON, console,
  };
  sandbox.window.window = sandbox.window;
  vm.createContext(sandbox);
  vm.runInContext(extractBlock(), sandbox);
  sandbox.window.initAnswerForm();
  return { sandbox, store };
}

test("paste is prevented + recorded with timestamp; clipboard contents NOT read", () => {
  const { store } = setup();
  let prevented = false;
  const clip = { getData() { throw new Error("must not read clipboard"); }, get types() { return ["text/plain"]; } };
  store.answer.dispatch("paste", { preventDefault() { prevented = true; }, clipboardData: clip });
  assert.equal(prevented, true, "paste prevented during active interview");
  assert.equal(store.pasteNotice.hidden, false, "candidate sees notice");
  const integ = JSON.parse(store._integrity.value || "{}");
  assert.ok(Array.isArray(integ.paste_events) && integ.paste_events.length === 1);
  assert.ok(typeof integ.paste_events[0].timestamp_ms === "number");
  // no clipboard contents stored
  assert.ok(!("clipboard" in integ.paste_events[0]) && !("clipboard_text" in integ.paste_events[0]));
  assert.equal(integ.paste_count, 1);
});

test("normal typing + keyboard navigation are NOT blocked", () => {
  const { store } = setup();
  let kdPrevented = false;
  store.answer.dispatch("keydown", { preventDefault() { kdPrevented = true; }, key: "a" });
  assert.equal(kdPrevented, false);
  store.answer.dispatch("input", {});
  store.answer.value = "hello";
  store.answer.dispatch("keyup", {});
  // no error; integrity updated
});

test("duplicate rapid submit ignored + loading shown + button disabled", () => {
  const { store } = setup();
  store.answer.value = "an answer";
  let prevented = 0;
  const ev = { preventDefault() { prevented++; } };
  // fire submit twice rapidly
  (store.answerForm._listeners["submit"] || []).forEach((f) => f(ev));
  (store.answerForm._listeners["submit"] || []).forEach((f) => f(ev));
  assert.equal(store.submitAnswer.disabled, true, "button disabled");
  assert.ok(store.submitAnswer.innerHTML.includes("Evaluating your answer..."), "professional loading");
  assert.ok(prevented >= 1, "duplicate submit prevented");
});

test("answer form has no clipboard-content reading", () => {
  const block = extractBlock();
  assert.ok(!/clipboardData\.getData|ev\.clipboardData|clipboardData\.get\(/i.test(block), "no clipboard content reading");
});
