/**
 * Pure Live Booking Form Diff & DOM Controller (UMD: Browser + Node --test).
 * Zero innerHTML with server or user data; uses textContent and setAttribute strictly.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.BookingFormRender = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : window, function () {
  "use strict";

  const UI_STRINGS = {
    eng: {
      confirm: "Confirm booking",
      cancel: "Cancel",
      listening: "Listening…",
      auto: "auto",
      selectPlaceholder: "Select...",
      optionalPlaceholder: "Optional",
    },
    hin: {
      confirm: "बुकिंग कन्फर्म करें",
      cancel: "रद्द करें",
      listening: "सुन रहा हूँ…",
      auto: "ऑटो",
      selectPlaceholder: "चुनें...",
      optionalPlaceholder: "वैकल्पिक",
    },
    spa: {
      confirm: "Confirmar reserva",
      cancel: "Cancelar",
      listening: "Escuchando…",
      auto: "auto",
      selectPlaceholder: "Seleccionar...",
      optionalPlaceholder: "Opcional",
    },
  };

  function normalizeLangKey(lang) {
    if (lang === "hin" || lang === "hi") return "hin";
    if (lang === "spa" || lang === "es") return "spa";
    return "eng";
  }

  function diffFormState(prevState, payload) {
    if (!payload || payload.type !== "form_state" || !payload.booking_type) {
      return { ignored: true, reason: "invalid_payload" };
    }
    const nextSeq = typeof payload.seq === "number" ? payload.seq : 0;
    if (prevState && typeof prevState.lastSeq === "number" && nextSeq < prevState.lastSeq) {
      return { ignored: true, reason: "stale_seq" };
    }
    const bookingChanged = !prevState || prevState.bookingType !== payload.booking_type;
    const prevVals = (prevState && prevState.values) || {};
    const fields = Array.isArray(payload.fields) ? payload.fields : [];
    const changedSlots = [];

    for (const f of fields) {
      const nextRaw = f.value === undefined ? null : f.value;
      const hadPrev = Object.prototype.hasOwnProperty.call(prevVals, f.slot);
      const prevRaw = hadPrev ? prevVals[f.slot] : null;
      if (nextRaw !== null && nextRaw !== "" && nextRaw !== prevRaw) {
        changedSlots.push(f.slot);
      }
    }

    return {
      ignored: false,
      nextSeq,
      bookingChanged,
      changedSlots,
      fields,
      title: payload.title || payload.booking_type,
      progress: payload.progress || { done: 0, total: 0 },
      complete: Boolean(payload.complete),
    };
  }

  class BookingFormController {
    constructor(containerEl, opts = {}) {
      this.container = containerEl;
      this.doc = opts.doc || (typeof document !== "undefined" ? document : null);
      this.onEdit = typeof opts.onEdit === "function" ? opts.onEdit : () => {};
      this.onConfirm = typeof opts.onConfirm === "function" ? opts.onConfirm : () => {};
      this.onCancel = typeof opts.onCancel === "function" ? opts.onCancel : () => {};
      this.onVisibilityChange = typeof opts.onVisibilityChange === "function" ? opts.onVisibilityChange : () => {};
      this.scheduleTimer = typeof opts.scheduleRevert === "function" ? opts.scheduleRevert : (fn, ms) => setTimeout(fn, ms);
      this.cancelTimer = typeof opts.cancelRevert === "function" ? opts.cancelRevert : (id) => clearTimeout(id);

      this.langKey = normalizeLangKey(opts.lang || "eng");
      this.lastSeq = 0;
      this.bookingType = null;
      this.prevValues = {};
      this.serverValues = {};
      this.rows = new Map();
      this.focusedSlot = null;
      this.dirtySlots = new Set();
      this.pendingServerValues = new Map();
      this.errorTimers = new Map();
      this.flashTimers = new Map();
      this.visible = false;

      this._buildChrome();
    }

    _buildChrome() {
      const d = this.doc;
      if (!d || !this.container) return;

      this.headerEl = d.createElement("div");
      this.headerEl.className = "bf-header";

      this.titleEl = d.createElement("h3");
      this.titleEl.className = "bf-title";
      this.titleEl.textContent = "";

      this.progressEl = d.createElement("span");
      this.progressEl.className = "bf-progress";
      this.progressEl.setAttribute("aria-live", "polite");
      this.progressEl.textContent = "0/0";

      this.headerEl.appendChild(this.titleEl);
      this.headerEl.appendChild(this.progressEl);

      this.progressTrack = d.createElement("div");
      this.progressTrack.className = "bf-progress-track";
      this.progressBar = d.createElement("div");
      this.progressBar.className = "bf-progress-bar";
      this.progressBar.style.width = "0%";
      this.progressTrack.appendChild(this.progressBar);

      this.rowsEl = d.createElement("div");
      this.rowsEl.className = "bf-rows";

      this.bannerErrorEl = d.createElement("div");
      this.bannerErrorEl.className = "bf-banner-error hidden";
      this.bannerErrorEl.setAttribute("aria-live", "polite");

      this.completionNoteEl = d.createElement("div");
      this.completionNoteEl.className = "bf-completion-note hidden";
      this.completionNoteEl.setAttribute("aria-live", "polite");

      this.actionsEl = d.createElement("div");
      this.actionsEl.className = "bf-actions";

      this.confirmBtn = d.createElement("button");
      this.confirmBtn.className = "bf-btn bf-btn-confirm";
      this.confirmBtn.setAttribute("type", "button");
      this.confirmBtn.disabled = true;
      this.confirmBtn.addEventListener("click", () => this.onConfirm());

      this.cancelBtn = d.createElement("button");
      this.cancelBtn.className = "bf-btn bf-btn-cancel";
      this.cancelBtn.setAttribute("type", "button");
      this.cancelBtn.addEventListener("click", () => this.onCancel());

      this.actionsEl.appendChild(this.confirmBtn);
      this.actionsEl.appendChild(this.cancelBtn);

      this.container.appendChild(this.headerEl);
      this.container.appendChild(this.progressTrack);
      this.container.appendChild(this.rowsEl);
      this.container.appendChild(this.bannerErrorEl);
      this.container.appendChild(this.completionNoteEl);
      this.container.appendChild(this.actionsEl);

      this._applyStaticStrings();
    }

    _applyStaticStrings() {
      const dict = UI_STRINGS[this.langKey] || UI_STRINGS.eng;
      if (this.confirmBtn) this.confirmBtn.textContent = dict.confirm;
      if (this.cancelBtn) this.cancelBtn.textContent = dict.cancel;

      for (const [slot, rec] of this.rows.entries()) {
        if (rec.autoTagEl) rec.autoTagEl.textContent = dict.auto;
        const fieldMeta = rec.field || {};
        if (rec.input && fieldMeta.kind !== "select") {
          if (fieldMeta.active) {
            rec.input.setAttribute("placeholder", dict.listening);
          } else if (!fieldMeta.required) {
            rec.input.setAttribute("placeholder", dict.optionalPlaceholder);
          } else {
            rec.input.setAttribute("placeholder", "");
          }
        }
        if (rec.selectEmptyOption) {
          rec.selectEmptyOption.textContent = dict.selectPlaceholder;
        }
      }
    }

    setLanguage(lang) {
      this.langKey = normalizeLangKey(lang);
      this._applyStaticStrings();
    }

    _clearRowsOnly() {
      for (const id of this.errorTimers.values()) this.cancelTimer(id);
      for (const id of this.flashTimers.values()) this.cancelTimer(id);
      this.errorTimers.clear();
      this.flashTimers.clear();
      this.rows.clear();
      this.prevValues = {};
      this.serverValues = {};
      this.focusedSlot = null;
      this.dirtySlots.clear();
      this.pendingServerValues.clear();
      if (this.rowsEl) {
        this.rowsEl.innerHTML = "";
        this.rowsEl.children = [];
      }
      if (this.bannerErrorEl) {
        this.bannerErrorEl.textContent = "";
        this.bannerErrorEl.classList.add("hidden");
      }
      if (this.completionNoteEl) {
        this.completionNoteEl.textContent = "";
        this.completionNoteEl.classList.add("hidden");
      }
    }

    _createControl(field) {
      const d = this.doc;
      const dict = UI_STRINGS[this.langKey] || UI_STRINGS.eng;
      const inputId = `bf-input-${field.slot}`;
      let input;
      let selectEmptyOption = null;

      if (field.kind === "select" && Array.isArray(field.options)) {
        input = d.createElement("select");
        input.className = "bf-input bf-select";
        const optEmpty = d.createElement("option");
        optEmpty.setAttribute("value", "");
        optEmpty.textContent = dict.selectPlaceholder;
        input.appendChild(optEmpty);
        selectEmptyOption = optEmpty;

        for (const optVal of field.options) {
          const opt = d.createElement("option");
          opt.setAttribute("value", optVal);
          opt.textContent = optVal;
          input.appendChild(opt);
        }
      } else {
        input = d.createElement("input");
        input.className = "bf-input";
        const htmlType =
          field.kind === "date"
            ? "date"
            : field.kind === "time"
              ? "time"
              : field.kind === "number"
                ? "number"
                : "text";
        input.setAttribute("type", htmlType);
        if (field.kind === "number") {
          input.setAttribute("min", "1");
        }
      }

      input.setAttribute("id", inputId);
      input.setAttribute("data-slot", field.slot);

      const commitIfChanged = () => {
        const slot = field.slot;
        const val = input.value;
        const prevCommitted = this.serverValues[slot] == null ? "" : String(this.serverValues[slot]);
        const wasDirty = this.dirtySlots.has(slot);
        this.dirtySlots.delete(slot);

        if (wasDirty && val !== prevCommitted) {
          this.pendingServerValues.delete(slot);
          this.onEdit(slot, val);
        } else if (this.pendingServerValues.has(slot)) {
          const deferred = this.pendingServerValues.get(slot);
          this.pendingServerValues.delete(slot);
          input.value = deferred == null ? "" : String(deferred);
        }
      };

      input.addEventListener("focus", () => {
        this.focusedSlot = field.slot;
      });
      input.addEventListener("input", () => {
        this.dirtySlots.add(field.slot);
      });
      input.addEventListener("change", () => {
        this.dirtySlots.add(field.slot);
        commitIfChanged();
      });
      input.addEventListener("blur", () => {
        if (this.focusedSlot === field.slot) {
          this.focusedSlot = null;
        }
        commitIfChanged();
      });

      return { input, selectEmptyOption, inputId };
    }

    _getOrCreateRow(field) {
      if (this.rows.has(field.slot)) {
        return this.rows.get(field.slot);
      }
      const d = this.doc;
      const dict = UI_STRINGS[this.langKey] || UI_STRINGS.eng;

      const row = d.createElement("div");
      row.className = "bf-row";
      row.setAttribute("data-slot", field.slot);

      const labelRow = d.createElement("div");
      labelRow.className = "bf-label-row";

      const labelEl = d.createElement("label");
      labelEl.className = "bf-label";

      const labelTextEl = d.createElement("span");
      labelTextEl.className = "bf-label-text";
      labelTextEl.textContent = field.label || field.slot;
      labelEl.appendChild(labelTextEl);

      const reqMarkEl = d.createElement("span");
      reqMarkEl.className = "bf-required-mark";
      reqMarkEl.textContent = field.required ? " *" : "";
      labelEl.appendChild(reqMarkEl);

      const badgesEl = d.createElement("div");
      badgesEl.className = "bf-badges";

      const autoTagEl = d.createElement("span");
      autoTagEl.className = "bf-auto-tag hidden";
      autoTagEl.textContent = dict.auto;

      const statusIconEl = d.createElement("span");
      statusIconEl.className = "bf-status-icon";
      statusIconEl.textContent = "";

      badgesEl.appendChild(autoTagEl);
      badgesEl.appendChild(statusIconEl);

      labelRow.appendChild(labelEl);
      labelRow.appendChild(badgesEl);

      const { input, selectEmptyOption, inputId } = this._createControl(field);
      labelEl.setAttribute("for", inputId);

      const errorEl = d.createElement("div");
      errorEl.className = "bf-error hidden";
      errorEl.setAttribute("aria-live", "polite");

      row.appendChild(labelRow);
      row.appendChild(input);
      row.appendChild(errorEl);

      if (this.rowsEl) {
        this.rowsEl.appendChild(row);
      }

      const rec = {
        row,
        labelTextEl,
        reqMarkEl,
        autoTagEl,
        statusIconEl,
        input,
        selectEmptyOption,
        errorEl,
        field,
      };
      this.rows.set(field.slot, rec);
      return rec;
    }

    _toInputValue(field) {
      if (field.value === null || field.value === undefined) return "";
      if (field.kind === "time") {
        const s = String(field.value);
        // <input type="time"> requires HH:MM; fall back cleanly if relative text like "now"
        return /^\d{2}:\d{2}$/.test(s) ? s : "";
      }
      return String(field.value);
    }

    applyFormState(payload, langOverride = null) {
      if (langOverride) {
        this.langKey = normalizeLangKey(langOverride);
      }
      const diff = diffFormState(
        this.lastSeq > 0 || this.bookingType
          ? { lastSeq: this.lastSeq, bookingType: this.bookingType, values: this.prevValues }
          : null,
        payload
      );
      if (diff.ignored) {
        return false;
      }

      this.lastSeq = diff.nextSeq;
      if (diff.bookingChanged) {
        this._clearRowsOnly();
        this.bookingType = payload.booking_type;
      }

      if (!this.visible) {
        this.visible = true;
        if (this.container) {
          this.container.classList.remove("hidden");
          this.container.classList.add("is-visible");
        }
        this.onVisibilityChange(true, this.bookingType);
      }

      if (this.titleEl) this.titleEl.textContent = diff.title;
      const done = diff.progress.done || 0;
      const total = diff.progress.total || 0;
      if (this.progressEl) this.progressEl.textContent = `${done}/${total}`;
      if (this.progressBar) {
        const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
        this.progressBar.style.width = `${pct}%`;
      }
      if (this.confirmBtn) {
        this.confirmBtn.disabled = !diff.complete;
      }
      if (!diff.complete && this.completionNoteEl) {
        this.completionNoteEl.textContent = "";
        this.completionNoteEl.classList.add("hidden");
      }

      const dict = UI_STRINGS[this.langKey] || UI_STRINGS.eng;
      const changedSet = new Set(diff.changedSlots);

      for (const field of diff.fields) {
        const rec = this._getOrCreateRow(field);
        rec.field = field;
        rec.labelTextEl.textContent = field.label || field.slot;
        rec.reqMarkEl.textContent = field.required ? " *" : "";

        const inputVal = this._toInputValue(field);
        const isFocused = this.focusedSlot === field.slot || (this.doc && this.doc.activeElement === rec.input);
        const isDirty = this.dirtySlots.has(field.slot);

        this.serverValues[field.slot] = inputVal;
        this.prevValues[field.slot] = field.value === undefined ? null : field.value;

        if (isFocused || isDirty) {
          this.pendingServerValues.set(field.slot, inputVal);
        } else {
          rec.input.value = inputVal;
        }

        // Clear preview styling upon authoritative form_state
        rec.row.classList.remove("is-preview");
        rec.row.classList.toggle("is-empty", field.status === "empty");
        rec.row.classList.toggle("is-active", Boolean(field.active));
        rec.row.classList.toggle("is-filled", field.status === "inferred" || field.status === "confirmed");
        rec.row.classList.toggle("is-confirmed", field.status === "confirmed");
        rec.row.classList.toggle("is-derived", Boolean(field.derived));

        rec.autoTagEl.textContent = dict.auto;
        rec.autoTagEl.classList.toggle("hidden", !field.derived);
        rec.statusIconEl.textContent = field.status === "confirmed" ? "✓" : "";

        if (field.kind !== "select") {
          if (field.kind === "time" && field.value && !/^\d{2}:\d{2}$/.test(String(field.value))) {
            rec.input.setAttribute("placeholder", String(field.display || field.value));
          } else if (field.active) {
            rec.input.setAttribute("placeholder", dict.listening);
          } else if (!field.required) {
            rec.input.setAttribute("placeholder", dict.optionalPlaceholder);
          } else {
            rec.input.setAttribute("placeholder", "");
          }
        }

        if (field.error) {
          rec.errorEl.textContent = field.error;
          rec.errorEl.classList.remove("hidden");
          rec.row.classList.add("has-error");
        } else if (!this.errorTimers.has(field.slot)) {
          rec.errorEl.textContent = "";
          rec.errorEl.classList.add("hidden");
          rec.row.classList.remove("has-error");
        }

        if (changedSet.has(field.slot)) {
          rec.row.classList.add("is-flash");
          if (this.flashTimers.has(field.slot)) {
            this.cancelTimer(this.flashTimers.get(field.slot));
          }
          const fid = this.scheduleTimer(() => {
            rec.row.classList.remove("is-flash");
            this.flashTimers.delete(field.slot);
          }, 650);
          this.flashTimers.set(field.slot, fid);
        }
      }

      this._applyStaticStrings();
      return true;
    }

    applyPreview(slotsMap) {
      if (!slotsMap || typeof slotsMap !== "object") return;
      for (const [slot, displayVal] of Object.entries(slotsMap)) {
        const rec = this.rows.get(slot);
        if (!rec || !rec.field || rec.field.status !== "empty") continue;
        if (this.focusedSlot === slot || this.dirtySlots.has(slot)) continue;
        rec.row.classList.add("is-preview");
        if (rec.field.kind !== "select") {
          rec.input.setAttribute("placeholder", String(displayVal));
        }
      }
    }

    applyFormError(errPayload) {
      if (!errPayload) return;
      const slot = errPayload.slot;
      const msg = errPayload.message || "Invalid value.";

      if (!slot || !this.rows.has(slot)) {
        if (this.bannerErrorEl) {
          this.bannerErrorEl.textContent = msg;
          this.bannerErrorEl.classList.remove("hidden");
        }
        return;
      }

      const rec = this.rows.get(slot);
      rec.errorEl.textContent = msg;
      rec.errorEl.classList.remove("hidden");
      rec.row.classList.add("has-error");

      if (this.errorTimers.has(slot)) {
        this.cancelTimer(this.errorTimers.get(slot));
      }
      const tid = this.scheduleTimer(() => {
        rec.input.value = this.serverValues[slot] == null ? "" : String(this.serverValues[slot]);
        this.dirtySlots.delete(slot);
        rec.errorEl.textContent = "";
        rec.errorEl.classList.add("hidden");
        rec.row.classList.remove("has-error");
        this.errorTimers.delete(slot);
      }, 3000);
      this.errorTimers.set(slot, tid);
    }

    setCompletionNote(noteText) {
      if (!this.completionNoteEl) return;
      if (noteText) {
        this.completionNoteEl.textContent = noteText;
        this.completionNoteEl.classList.remove("hidden");
      } else {
        this.completionNoteEl.textContent = "";
        this.completionNoteEl.classList.add("hidden");
      }
    }

    clear() {
      this._clearRowsOnly();
      this.bookingType = null;
      this.visible = false;
      if (this.container) {
        this.container.classList.remove("is-visible");
        this.container.classList.add("hidden");
      }
      this.onVisibilityChange(false, null);
    }
  }

  return {
    UI_STRINGS,
    normalizeLangKey,
    diffFormState,
    BookingFormController,
  };
});
