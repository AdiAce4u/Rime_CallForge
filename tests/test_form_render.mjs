import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { diffFormState, BookingFormController, UI_STRINGS } = require("../frontend/form_render.js");

function makeMockElement(tagName = "div") {
  const classes = new Set();
  const attrs = new Map();
  const listeners = new Map();
  const el = {
    tagName: tagName.toUpperCase(),
    className: "",
    textContent: "",
    value: "",
    type: "",
    disabled: false,
    id: "",
    children: [],
    style: {},
    classList: {
      add: (...names) => names.forEach((n) => classes.add(n)),
      remove: (...names) => names.forEach((n) => classes.delete(n)),
      toggle: (n, force) => {
        if (force === undefined) {
          if (classes.has(n)) classes.delete(n);
          else classes.add(n);
        } else if (force) {
          classes.add(n);
        } else {
          classes.delete(n);
        }
      },
      contains: (n) => classes.has(n),
    },
    setAttribute: (k, v) => {
      attrs.set(k, String(v));
      if (k === "id") el.id = String(v);
      if (k === "type") el.type = String(v);
    },
    getAttribute: (k) => attrs.get(k) ?? null,
    appendChild: (child) => {
      child.parentNode = el;
      el.children.push(child);
      return child;
    },
    addEventListener: (evt, fn) => {
      if (!listeners.has(evt)) listeners.set(evt, []);
      listeners.get(evt).push(fn);
    },
    dispatchEvent: (evt) => {
      const list = listeners.get(evt.type || evt) || [];
      list.forEach((fn) => fn(evt));
    },
    innerHTML: "",
  };
  return el;
}

function makeMockDoc() {
  return {
    activeElement: null,
    createElement: (tag) => makeMockElement(tag),
  };
}

function sampleHotelPayload(seq, overrides = {}) {
  return {
    type: "form_state",
    booking_type: "hotel",
    title: "Hotel booking",
    fields: [
      { slot: "city", label: "City", value: "Goa", display: "Goa", kind: "text", options: null, status: "confirmed", derived: false, required: true, active: false, error: null },
      { slot: "check_in", label: "Check-in", value: null, display: "", kind: "date", options: null, status: "empty", derived: false, required: true, active: true, error: null },
      { slot: "nights", label: "Nights", value: null, display: "", kind: "number", options: null, status: "empty", derived: false, required: true, active: false, error: null },
    ],
    progress: { done: 1, total: 3 },
    complete: false,
    seq,
    ...overrides,
  };
}

test("diffFormState drops stale seq and detects booking type and value changes", () => {
  const d1 = diffFormState(null, sampleHotelPayload(2));
  assert.equal(d1.ignored, false);
  assert.equal(d1.bookingChanged, true);
  assert.deepEqual(d1.changedSlots, ["city"]);

  const stale = diffFormState({ lastSeq: 2, bookingType: "hotel", values: { city: "Goa" } }, sampleHotelPayload(1));
  assert.equal(stale.ignored, true);

  const d2 = diffFormState(
    { lastSeq: 2, bookingType: "hotel", values: { city: "Goa", check_in: null, nights: null } },
    sampleHotelPayload(3, {
      fields: [
        { slot: "city", label: "City", value: "Goa", display: "Goa", kind: "text", options: null, status: "confirmed", derived: false, required: true, active: false, error: null },
        { slot: "check_in", label: "Check-in", value: "2026-12-12", display: "12 December", kind: "date", options: null, status: "confirmed", derived: false, required: true, active: false, error: null },
        { slot: "nights", label: "Nights", value: 3, display: "3 nights", kind: "number", options: null, status: "inferred", derived: true, required: true, active: false, error: null },
      ],
      progress: { done: 3, total: 3 },
      complete: true,
    })
  );
  assert.equal(d2.ignored, false);
  assert.equal(d2.bookingChanged, false);
  assert.deepEqual(d2.changedSlots, ["check_in", "nights"]);
});

test("BookingFormController renders rows in place, preserves focus/unsent edits, handles errors and language switching", () => {
  const doc = makeMockDoc();
  const container = makeMockElement("aside");
  const edits = [];
  let confirmed = 0;
  let cancelled = 0;

  const ctrl = new BookingFormController(container, {
    doc,
    onEdit: (slot, val) => edits.push([slot, val]),
    onConfirm: () => { confirmed += 1; },
    onCancel: () => { cancelled += 1; },
    scheduleRevert: () => 1, // manual trigger or immediate test
    cancelRevert: () => {},
  });

  // 1. Apply initial form_state
  ctrl.applyFormState(sampleHotelPayload(1), "eng");
  assert.equal(ctrl.rows.size, 3);
  const cityRowBefore = ctrl.rows.get("city").row;
  assert.equal(ctrl.rows.get("check_in").row.classList.contains("is-active"), true);
  assert.equal(ctrl.confirmBtn.disabled, true);

  // 2. Typing into check_in keeps focus/dirty state untouched on incoming form_state
  const checkInInput = ctrl.rows.get("check_in").input;
  doc.activeElement = checkInInput;
  checkInInput.dispatchEvent({ type: "focus" });
  checkInInput.value = "2026-12-14";
  checkInInput.dispatchEvent({ type: "input" });

  ctrl.applyFormState(sampleHotelPayload(2, {
    fields: [
      { slot: "city", label: "City", value: "Goa", display: "Goa", kind: "text", options: null, status: "confirmed", derived: false, required: true, active: false, error: null },
      { slot: "check_in", label: "Check-in", value: "2026-12-12", display: "12 December", kind: "date", options: null, status: "confirmed", derived: false, required: true, active: false, error: null },
      { slot: "nights", label: "Nights", value: 3, display: "3 nights", kind: "number", options: null, status: "inferred", derived: true, required: true, active: false, error: null },
    ],
    progress: { done: 3, total: 3 },
    complete: true,
  }), "eng");

  // Focused row NOT overwritten, row node reused, Confirm enabled
  assert.equal(ctrl.rows.get("city").row, cityRowBefore);
  assert.equal(checkInInput.value, "2026-12-14");
  assert.equal(ctrl.rows.get("nights").row.classList.contains("is-derived"), true);
  assert.equal(ctrl.confirmBtn.disabled, false);

  // Blur/change sends slot_edit
  checkInInput.dispatchEvent({ type: "change" });
  assert.deepEqual(edits[0], ["check_in", "2026-12-14"]);

  // Confirm & Cancel callbacks + language switch dictionary check
  ctrl.confirmBtn.dispatchEvent({ type: "click" });
  ctrl.cancelBtn.dispatchEvent({ type: "click" });
  assert.equal(confirmed, 1);
  assert.equal(cancelled, 1);

  ctrl.setLanguage("hin");
  assert.equal(ctrl.confirmBtn.textContent, UI_STRINGS.hin.confirm);
  assert.equal(ctrl.cancelBtn.textContent, UI_STRINGS.hin.cancel);

  // Security: no script tags ever parsed via innerHTML
  ctrl.applyFormError({ slot: "city", code: "unknown", message: "<img src=x onerror=1>" });
  assert.equal(ctrl.rows.get("city").errorEl.textContent, "<img src=x onerror=1>");

  // Clear resets rows & hides panel, preserves seq monotonicity
  ctrl.clear();
  assert.equal(ctrl.rows.size, 0);
  const dropped = ctrl.applyFormState(sampleHotelPayload(1), "eng");
  assert.equal(dropped, false);
});
