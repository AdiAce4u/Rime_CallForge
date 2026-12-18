"""
Structured ConversationState, state update/validation integration,
and isolated per-user Session manager for Saarthi.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import asyncio
import re
import threading
import time
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Set, Tuple
import weakref

from backend.config import MAX_HISTORY_MESSAGES
from backend.dates import DEFAULT_TIMEZONE, spoken_date, today_for, validate_timezone
from backend.extraction import (
    BOOKING_SLOT_SCHEMAS,
    ExtractionResult,
    IntentSlotExtractor,
    normalize_booking_type,
)
from backend.state_validator import (
    SlotValidator,
    StateConflict,
    StateUpdateResult,
    ValidationIssue,
)

SlotStatus = Literal["inferred", "confirmed"]

_DOMAIN_TRANSFERS: Dict[Tuple[str, str], Dict[str, str]] = {
    ("flight", "train"): {
        "origin": "origin",
        "destination": "destination",
        "date": "date",
        "return_date": "return_date",
        "passengers": "passengers",
    },
    ("train", "flight"): {
        "origin": "origin",
        "destination": "destination",
        "date": "date",
        "return_date": "return_date",
        "passengers": "passengers",
    },
    ("flight", "hotel"): {"destination": "city", "date": "check_in"},
    ("train", "hotel"): {"destination": "city", "date": "check_in"},
    ("flight", "cab"): {"origin": "pickup", "destination": "dropoff"},
    ("train", "cab"): {"origin": "pickup", "destination": "dropoff"},
    ("hotel", "cab"): {"city": "pickup"},
    ("cab", "flight"): {"pickup": "origin", "dropoff": "destination"},
    ("cab", "train"): {"pickup": "origin", "dropoff": "destination"},
    ("hotel", "flight"): {"city": "destination"},
    ("hotel", "train"): {"city": "destination"},
}


def _normalize_transcript(text: str) -> str:
    """Normalize transcript text for duplicate-utterance suppression."""
    cleaned = re.sub(r"[^\w\u0900-\u097F\s]", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass
class ConversationState:
    """
    Structured booking dialogue state tracked independently of LLM message history.

    Distinguishes inferred vs user-confirmed slot values, validates fields,
    handles explicit corrections, detects conflicts, and guards against duplicate transcripts.
    """

    session_id: str
    active_intent: str = "idle"
    language: str = "eng"
    tz: str = DEFAULT_TIMEZONE
    booking_type: Optional[str] = None
    slots: Dict[str, Any] = field(default_factory=dict)
    slot_statuses: Dict[str, SlotStatus] = field(default_factory=dict)
    confirmed_slots: Set[str] = field(default_factory=set)
    derived_slots: Set[str] = field(default_factory=set)
    pending_date_range: Optional[Tuple[str, str]] = None
    correction_history: List[Dict[str, Any]] = field(default_factory=list)
    conflicts: List[StateConflict] = field(default_factory=list)
    validation_errors: List[ValidationIssue] = field(default_factory=list)
    last_extraction: Optional[ExtractionResult] = None
    last_update_result: Optional[StateUpdateResult] = None
    pending_modification_slot: Optional[str] = None
    last_question_slot: Optional[str] = None
    last_question_value: Any = None
    ask_counts: Dict[str, int] = field(default_factory=dict)
    conflict_ask_counts: Dict[str, int] = field(default_factory=dict)
    skip_reask_increment: bool = False
    turn_counter: int = 0
    summary_presented_turn: Optional[int] = None
    pending_transfer_notice: Optional[Dict[str, Any]] = None
    last_derived_slots: Dict[str, Any] = field(default_factory=dict)
    consecutive_offscript_turns: int = 0
    last_user_text: str = ""
    last_turn_had_progress: bool = False
    form_seq: int = 0
    last_slot_errors: Dict[str, str] = field(default_factory=dict)
    last_extract_telemetry: Dict[str, Any] = field(default_factory=lambda: {
        "llm_extract_used": False,
        "llm_extract_ms": 0.0,
        "llm_extract_slots": [],
        "llm_extract_failed": False,
        "llm_extract_rejected": [],
    })
    archived_bookings: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _last_transcript_norm: str = ""
    _last_transcript_ts: float = 0.0

    def set_booking_type(self, booking_type: str, today: Optional[date] = None) -> None:
        """
        Switch or initialize booking_type, archiving prior booking slots and
        transferring/restoring validated slots via the explicit TRANSFER table.
        """
        normalized = normalize_booking_type(booking_type)
        if not normalized:
            raise ValueError(f"Unsupported booking type: {booking_type}")
        if self.booking_type == normalized:
            return

        old_type = self.booking_type
        if old_type:
            self.archived_bookings[old_type] = {
                "slots": dict(self.slots),
                "confirmed_slots": set(self.confirmed_slots),
                "slot_statuses": dict(self.slot_statuses),
                "derived_slots": set(self.derived_slots),
            }

        old_slots = dict(self.slots)
        restored = self.archived_bookings.get(normalized, {})
        restored_slots = restored.get("slots", {})
        restored_confirmed = restored.get("confirmed_slots", set())
        restored_statuses = restored.get("slot_statuses", {})
        restored_derived = restored.get("derived_slots", set())

        new_slots: Dict[str, Any] = {}
        new_confirmed: Set[str] = set()
        new_statuses: Dict[str, SlotStatus] = {}
        new_derived: Set[str] = set()
        transferred: Dict[str, Any] = {}
        eff_today = today if today is not None else today_for(self)

        schema = BOOKING_SLOT_SCHEMAS[normalized]
        valid_keys = set(schema["required"] + schema["optional"])

        # 1. Restore any previously archived slots for the target booking_type
        for target_key in valid_keys:
            if target_key in restored_slots and restored_slots[target_key] not in (None, ""):
                new_slots[target_key] = restored_slots[target_key]
                new_statuses[target_key] = restored_statuses.get(target_key, "inferred")
                if target_key in restored_confirmed:
                    new_confirmed.add(target_key)
                if target_key in restored_derived:
                    new_derived.add(target_key)

        # 2. Apply explicit per-pair TRANSFER mapping from old_type -> normalized
        if old_type:
            transfer_map = _DOMAIN_TRANSFERS.get((old_type, normalized), {})
            for src_key, dst_key in transfer_map.items():
                if dst_key in new_slots:
                    continue
                val = old_slots.get(src_key)
                if val in (None, ""):
                    continue
                ok, clean_val, _err, _code = SlotValidator.validate_slot_detailed(
                    dst_key, val, booking_type=normalized, today=eff_today, language=self.language
                )
                if ok:
                    new_slots[dst_key] = clean_val
                    new_statuses[dst_key] = "inferred"
                    transferred[dst_key] = clean_val

        self.booking_type = normalized
        self.slots = new_slots
        self.slot_statuses = new_statuses
        self.confirmed_slots = new_confirmed
        self.derived_slots = new_derived
        self.last_question_slot = None
        self.last_question_value = None
        self.ask_counts.clear()
        self.conflict_ask_counts.clear()
        self.skip_reask_increment = False
        self.last_slot_errors.clear()
        self.summary_presented_turn = None
        self.pending_transfer_notice = (
            {"from_type": old_type, "to_type": normalized, "slots": transferred}
            if transferred
            else None
        )
        self.conflicts = [c for c in self.conflicts if c.slot in valid_keys]
        if self.active_intent == "idle":
            self.active_intent = "booking"

    def derive_slots(self, changed_slots: Optional[Set[str]] = None) -> None:
        """
        Compute derived slots from collected values (e.g. hotel check_in + check_out <-> nights).
        Derived values are marked 'inferred' and recomputed when a source slot is corrected.
        """
        if self.booking_type != "hotel":
            return

        changed = changed_slots or set()
        ci_str = self.slots.get("check_in")
        co_str = self.slots.get("check_out")
        nights_val = self.slots.get("nights")

        ci_date: Optional[date] = None
        if isinstance(ci_str, str):
            try:
                ci_date = date.fromisoformat(ci_str)
            except ValueError:
                ci_date = None

        co_date: Optional[date] = None
        if isinstance(co_str, str):
            try:
                co_date = date.fromisoformat(co_str)
            except ValueError:
                co_date = None

        if ci_date is not None and co_date is not None:
            diff = (co_date - ci_date).days
            if diff > 0:
                should_derive_nights = (
                    nights_val is None
                    or "nights" in self.derived_slots
                    or (("check_in" in changed or "check_out" in changed) and "nights" not in changed and "check_out" not in self.derived_slots)
                )
                if should_derive_nights:
                    prev_nights = self.slots.get("nights")
                    was_derived = "nights" in self.derived_slots
                    self.slots["nights"] = diff
                    self.slot_statuses["nights"] = "inferred"
                    self.confirmed_slots.discard("nights")
                    self.derived_slots.add("nights")
                    if prev_nights != diff or not was_derived or "check_in" in changed or "check_out" in changed:
                        self.last_derived_slots["nights"] = diff

        if ci_date is not None and isinstance(nights_val, int) and nights_val > 0:
            should_derive_checkout = (
                co_str is None
                or "check_out" in self.derived_slots
                or ("nights" in changed and "check_out" not in changed)
            )
            if should_derive_checkout:
                new_co = (ci_date + timedelta(days=nights_val)).isoformat()
                was_derived_co = "check_out" in self.derived_slots
                self.slots["check_out"] = new_co
                self.slot_statuses["check_out"] = "inferred"
                self.confirmed_slots.discard("check_out")
                self.derived_slots.add("check_out")
                if co_str != new_co or not was_derived_co or "check_in" in changed or "nights" in changed:
                    self.last_derived_slots["check_out"] = new_co

    def update_slot(
        self,
        slot: str,
        value: Any,
        confirmed: bool = False,
        verified: bool = True,
        confidence: float = 1.0,
        is_correction: bool = False,
        today: Optional[date] = None,
        run_derive: bool = True,
    ) -> bool:
        """
        Validate and update a single slot value.

        - Rejects null, empty, unverified, or field-invalid values.
        - Preserves confirmed slots if contradicted without an explicit correction.
        - Downgrades confirmation to 'inferred' when a previously confirmed value is corrected.
        """
        if not verified or confidence < 0.5:
            self.validation_errors.append(
                ValidationIssue(slot=slot, value=value, reason="Unverified or low-confidence value.", code="unverified")
            )
            return False

        eff_today = today if today is not None else today_for(self)
        is_valid, clean_val, err_reason, err_code = SlotValidator.validate_slot_detailed(
            slot,
            value,
            booking_type=self.booking_type,
            today=eff_today,
            language=self.language,
        )
        if not is_valid:
            if err_code == "date_in_past" and isinstance(value, str):
                ord_ok, ord_reason, ord_code = SlotValidator.validate_date_ordering(
                    slot, value.strip(), self.slots, booking_type=self.booking_type
                )
                if not ord_ok:
                    err_reason = ord_reason
                    err_code = ord_code
            self.validation_errors.append(
                ValidationIssue(slot=slot, value=value, reason=err_reason or "Invalid value.", code=err_code)
            )
            return False

        if isinstance(clean_val, str):
            ord_ok, ord_reason, ord_code = SlotValidator.validate_date_ordering(
                slot, clean_val, self.slots, booking_type=self.booking_type
            )
            if not ord_ok:
                self.validation_errors.append(
                    ValidationIssue(slot=slot, value=clean_val, reason=ord_reason or "Invalid date ordering.", code=ord_code)
                )
                return False

        prev_val = self.slots.get(slot)
        if prev_val is not None and prev_val != clean_val:
            # Confirmed slot contradicted without explicit correction -> flag conflict and preserve confirmed value
            # Derived slots never block a correction of their source or themselves.
            if slot in self.confirmed_slots and slot not in self.derived_slots and not is_correction:
                self.conflicts.append(
                    StateConflict(
                        slot=slot,
                        existing_value=prev_val,
                        incoming_value=clean_val,
                        conflict_type="confirmed_slot_conflict",
                        message=f"Incoming value '{clean_val}' conflicts with confirmed {slot} '{prev_val}'.",
                    )
                )
                return False

            if not is_correction:
                self.conflicts.append(
                    StateConflict(
                        slot=slot,
                        existing_value=prev_val,
                        incoming_value=clean_val,
                        conflict_type="ambiguous_slot_conflict",
                        message=f"Inferred {slot} changed from '{prev_val}' to '{clean_val}' without explicit correction.",
                    )
                )
            else:
                # Explicit correction resolves prior conflicts on this slot
                self.conflicts = [c for c in self.conflicts if c.slot != slot]

            self.correction_history.append({
                "slot": slot,
                "old_value": prev_val,
                "new_value": clean_val,
            })
            self.confirmed_slots.discard(slot)
        elif is_correction:
            self.conflicts = [c for c in self.conflicts if c.slot != slot]

        self.slots[slot] = clean_val
        self.derived_slots.discard(slot)
        self.last_slot_errors.pop(slot, None)
        self.ask_counts.pop(slot, None)
        if not any(c.slot == slot for c in self.conflicts):
            self.conflict_ask_counts.pop(slot, None)
        if confirmed:
            self.confirmed_slots.add(slot)
            self.slot_statuses[slot] = "confirmed"
        else:
            if prev_val == clean_val and slot in self.confirmed_slots:
                self.slot_statuses[slot] = "confirmed"
            else:
                self.slot_statuses[slot] = "inferred"
        if run_derive:
            self.derive_slots(changed_slots={slot})
        return True

    def update_slots(
        self,
        updates: Dict[str, Any],
        confirmed: bool = False,
        is_correction: bool = False,
        today: Optional[date] = None,
    ) -> None:
        for slot, value in updates.items():
            self.update_slot(slot, value, confirmed=confirmed, is_correction=is_correction, today=today)

    def clear_slot(self, slot: str) -> bool:
        """Clear a non-derived slot and re-derive dependent hotel slots."""
        if slot in self.derived_slots:
            return False
        existed = slot in self.slots
        self.slots.pop(slot, None)
        self.confirmed_slots.discard(slot)
        self.slot_statuses.pop(slot, None)
        self.last_slot_errors.pop(slot, None)
        self.conflicts = [c for c in self.conflicts if c.slot != slot]
        self.summary_presented_turn = None
        if self.booking_type == "hotel" and slot == "check_in":
            if "check_out" in self.derived_slots:
                self.slots.pop("check_out", None)
                self.slot_statuses.pop("check_out", None)
                self.derived_slots.discard("check_out")
            if "nights" in self.derived_slots:
                self.slots.pop("nights", None)
                self.slot_statuses.pop("nights", None)
                self.derived_slots.discard("nights")
        elif self.booking_type == "hotel" and slot == "check_out":
            if "nights" in self.derived_slots:
                self.slots.pop("nights", None)
                self.slot_statuses.pop("nights", None)
                self.derived_slots.discard("nights")
        elif self.booking_type == "hotel" and slot == "nights":
            if "check_out" in self.derived_slots:
                self.slots.pop("check_out", None)
                self.slot_statuses.pop("check_out", None)
                self.derived_slots.discard("check_out")
        if existed:
            self.derive_slots(changed_slots={slot})
        return True

    def confirm_slot(self, slot: str) -> bool:
        if slot in self.slots and self.slots[slot] not in (None, ""):
            self.confirmed_slots.add(slot)
            self.slot_statuses[slot] = "confirmed"
            self.conflicts = [c for c in self.conflicts if c.slot != slot]
            return True
        return False

    def confirm_all_collected(self) -> None:
        for slot, value in self.slots.items():
            if value not in (None, ""):
                self.confirmed_slots.add(slot)
                self.slot_statuses[slot] = "confirmed"
        self.conflicts = [c for c in self.conflicts if c.conflict_type == "cross_slot_conflict"]

    def get_collected_slots(self) -> Dict[str, Any]:
        return {k: v for k, v in self.slots.items() if v not in (None, "")}

    def get_inferred_slots(self) -> Dict[str, Any]:
        return {
            k: v
            for k, v in self.slots.items()
            if k not in self.confirmed_slots and v not in (None, "")
        }

    def get_confirmed_slots(self) -> Dict[str, Any]:
        return {
            k: self.slots[k]
            for k in sorted(self.confirmed_slots)
            if k in self.slots and self.slots[k] not in (None, "")
        }

    def get_missing_slots(self) -> List[str]:
        if not self.booking_type:
            return []
        required = BOOKING_SLOT_SCHEMAS[self.booking_type]["required"]
        missing = [slot for slot in required if self.slots.get(slot) in (None, "")]
        if self.booking_type == "hotel" and "nights" in missing:
            if self.slots.get("check_in") not in (None, "") and self.slots.get("check_out") not in (None, ""):
                missing.remove("nights")
        return missing

    def is_ready_to_confirm(self) -> bool:
        return bool(self.booking_type) and len(self.get_missing_slots()) == 0 and len(self.conflicts) == 0

    def confirm_from_ui(self) -> bool:
        """Confirm all slots from a UI action only when the booking is ready to confirm."""
        if not self.is_ready_to_confirm():
            return False
        self.confirm_all_collected()
        self.active_intent = "confirming"
        return True

    def reset(self) -> None:
        self.active_intent = "idle"
        self.booking_type = None
        self.slots.clear()
        self.slot_statuses.clear()
        self.confirmed_slots.clear()
        self.derived_slots.clear()
        self.pending_date_range = None
        self.correction_history.clear()
        self.conflicts.clear()
        self.validation_errors.clear()
        self.last_extraction = None
        self.last_update_result = None
        self.pending_modification_slot = None
        self.last_question_slot = None
        self.last_question_value = None
        self.ask_counts.clear()
        self.conflict_ask_counts.clear()
        self.skip_reask_increment = False
        self.turn_counter = 0
        self.summary_presented_turn = None
        self.pending_transfer_notice = None
        self.last_derived_slots.clear()
        self.consecutive_offscript_turns = 0
        self.last_user_text = ""
        self.last_turn_had_progress = False
        self.last_slot_errors.clear()
        self.last_extract_telemetry = {
            "llm_extract_used": False,
            "llm_extract_ms": 0.0,
            "llm_extract_slots": [],
            "llm_extract_failed": False,
            "llm_extract_rejected": [],
        }
        self.archived_bookings.clear()
        self._last_transcript_norm = ""
        self._last_transcript_ts = 0.0

    def apply_extraction(self, extraction: ExtractionResult, today: Optional[date] = None) -> StateUpdateResult:
        """Merge a validated ExtractionResult into ConversationState and return StateUpdateResult."""
        self.turn_counter += 1
        self.last_extraction = extraction
        self.language = extraction.language
        self.validation_errors = []
        self.last_slot_errors.clear()
        self.last_derived_slots = {}
        prior_corrections_count = len(self.correction_history)
        eff_today = today if today is not None else today_for(self)

        if self.active_intent == "canceling":
            self.active_intent = "idle"

        if extraction.intent == "canceling":
            self.reset()
            self.active_intent = "canceling"
            self.last_extraction = extraction
            result = StateUpdateResult(
                applied_slots={},
                preserved_slots={},
                inferred_slots={},
                confirmed_slots={},
                missing_slots=[],
            )
            self.last_update_result = result
            return result

        prev_booking_type = self.booking_type
        if extraction.booking_type:
            self.set_booking_type(extraction.booking_type, today=eff_today)
        topic_changed = bool(extraction.booking_type and prev_booking_type and prev_booking_type != self.booking_type)

        handled_last_q_yesno = False
        reask_last_q_slot = False
        if self.last_question_slot and self.last_question_value is not None and not extraction.slot_updates:
            if extraction.is_confirmation:
                self.confirm_slot(self.last_question_slot)
                self.last_question_slot = None
                self.last_question_value = None
                handled_last_q_yesno = True
            elif getattr(extraction, "is_negative", False):
                self.slots.pop(self.last_question_slot, None)
                self.confirmed_slots.discard(self.last_question_slot)
                self.slot_statuses.pop(self.last_question_slot, None)
                self.last_question_value = None
                reask_last_q_slot = True

        can_confirm_booking = (
            extraction.is_confirmation
            and bool(self.booking_type)
            and not handled_last_q_yesno
            and self.summary_presented_turn is not None
            and self.summary_presented_turn == (self.turn_counter - 1)
            and not extraction.slot_updates
            and not extraction.is_correction
        )

        if extraction.is_correction:
            self.active_intent = "modifying"
        elif can_confirm_booking:
            self.confirm_all_collected()
            self.active_intent = "confirming" if self.is_ready_to_confirm() else "booking"
        elif extraction.intent == "booking" or handled_last_q_yesno or reask_last_q_slot:
            self.active_intent = "booking"
        elif extraction.is_confirmation and self.booking_type:
            # Backchannel / early "ok" before summary -> stay in booking without confirming
            if self.active_intent == "idle":
                self.active_intent = "booking"
        elif extraction.intent in ("inquiry", "out_of_scope", "unknown") and self.active_intent in ("idle", "out_of_scope", "inquiry", "unknown"):
            self.active_intent = extraction.intent

        applied_slots: Dict[str, Any] = {}
        before_slots = self.get_collected_slots()

        # Clear transient non-cross conflicts from prior turns unless re-triggered this turn
        self.conflicts = [c for c in self.conflicts if c.conflict_type == "confirmed_slot_conflict"]

        for upd in extraction.slot_updates:
            upd_confirmed = True if upd.confirmed_override is None else bool(upd.confirmed_override)
            updated = self.update_slot(
                upd.slot,
                upd.value,
                confirmed=upd_confirmed,
                verified=upd.verified,
                confidence=upd.confidence,
                is_correction=bool(extraction.is_correction or upd.is_correction),
                today=eff_today,
                run_derive=False,
            )
            if updated:
                applied_slots[upd.slot] = self.slots[upd.slot]

        if extraction.rejected_date_range:
            rej = extraction.rejected_date_range
            self.validation_errors.append(
                ValidationIssue(
                    slot=rej.get("slot", "check_out"),
                    value=rej.get("value", ""),
                    reason=rej.get("reason", "Invalid date range."),
                    code=rej.get("code"),
                )
            )

        if extraction.pending_date_range:
            if not self.booking_type:
                self.pending_date_range = extraction.pending_date_range
            else:
                self._apply_pending_date_range(extraction.pending_date_range, applied_slots, eff_today)

        if self.booking_type and self.pending_date_range:
            pending_pair = self.pending_date_range
            self.pending_date_range = None
            self._apply_pending_date_range(pending_pair, applied_slots, eff_today)

        if applied_slots or (self.booking_type == "hotel" and self.slots.get("check_in")):
            self.derive_slots(changed_slots=set(applied_slots.keys()))

        if applied_slots:
            self.pending_modification_slot = None
        elif extraction.target_modification_slot:
            self.pending_modification_slot = extraction.target_modification_slot
        elif not extraction.is_correction:
            self.pending_modification_slot = None

        if topic_changed or (applied_slots and (not self.last_question_slot or self.last_question_slot in applied_slots or any(k != self.last_question_slot for k in applied_slots))):
            self.last_question_slot = None
            self.last_question_value = None

        # Re-evaluate cross-slot contradictions (e.g., origin == destination)
        cross_conflicts = SlotValidator.detect_cross_slot_conflicts(self.get_collected_slots(), self.booking_type)
        for cc in cross_conflicts:
            if not any(c.slot == cc.slot and c.conflict_type == cc.conflict_type and c.incoming_value == cc.incoming_value for c in self.conflicts):
                self.conflicts.append(cc)
            if cc.slot in ("destination", "dropoff"):
                self.validation_errors.append(
                    ValidationIssue(
                        slot=cc.slot,
                        value=cc.incoming_value,
                        reason=cc.message,
                        code="same_origin_destination",
                    )
                )

        if applied_slots or extraction.is_correction or topic_changed:
            self.summary_presented_turn = None

        self.skip_reask_increment = bool(
            getattr(extraction, "is_filler_or_backchannel", False)
            and not applied_slots
            and not can_confirm_booking
            and not handled_last_q_yesno
            and not reask_last_q_slot
        )
        self.last_turn_had_progress = bool(
            applied_slots
            or self.last_derived_slots
            or handled_last_q_yesno
            or reask_last_q_slot
            or topic_changed
            or extraction.booking_type
            or extraction.slot_updates
            or extraction.pending_date_range
            or extraction.is_correction
            or can_confirm_booking
            or extraction.target_modification_slot
        )

        if self.booking_type and self.is_ready_to_confirm() and can_confirm_booking:
            self.active_intent = "confirming"

        for verr in self.validation_errors:
            self.last_slot_errors[verr.slot] = verr.code or verr.reason

        preserved_slots = {
            k: v for k, v in before_slots.items() if k not in applied_slots and self.slots.get(k) == v
        }

        result = StateUpdateResult(
            applied_slots=applied_slots,
            derived_slots=dict(self.last_derived_slots),
            preserved_slots=preserved_slots,
            inferred_slots=self.get_inferred_slots(),
            confirmed_slots=self.get_confirmed_slots(),
            missing_slots=self.get_missing_slots(),
            corrections=self.correction_history[prior_corrections_count:],
            conflicts=list(self.conflicts),
            validation_errors=list(self.validation_errors),
            duplicate_skipped=False,
        )
        self.last_update_result = result
        return result

    def _apply_pending_date_range(
        self,
        pair: Tuple[str, str],
        applied_slots: Dict[str, Any],
        eff_today: date,
    ) -> None:
        start_iso, end_iso = pair
        if self.booking_type == "hotel":
            if end_iso <= start_iso:
                self.validation_errors.append(
                    ValidationIssue(
                        slot="check_out",
                        value=end_iso,
                        reason="Check-out date must be after check-in date.",
                        code="checkout_before_checkin",
                    )
                )
                return
            if self.update_slot("check_in", start_iso, today=eff_today, run_derive=False):
                applied_slots["check_in"] = self.slots["check_in"]
            if self.update_slot("check_out", end_iso, today=eff_today, run_derive=False):
                applied_slots["check_out"] = self.slots["check_out"]
        elif self.booking_type in ("flight", "train"):
            if end_iso < start_iso:
                self.validation_errors.append(
                    ValidationIssue(
                        slot="return_date",
                        value=end_iso,
                        reason="Return date cannot be earlier than departure date.",
                        code="return_before_departure",
                    )
                )
                return
            if self.update_slot("date", start_iso, today=eff_today, run_derive=False):
                applied_slots["date"] = self.slots["date"]
            if self.update_slot("return_date", end_iso, today=eff_today, run_derive=False):
                applied_slots["return_date"] = self.slots["return_date"]
        elif self.booking_type == "cab":
            if self.update_slot("pickup_time", start_iso, today=eff_today, run_derive=False):
                applied_slots["pickup_time"] = self.slots["pickup_time"]

    def check_and_mark_duplicate(
        self,
        text: str,
        dedup_window_sec: float = 2.5,
    ) -> bool:
        """Record normalized transcript timestamp and return True if it duplicates the previous utterance inside dedup_window_sec."""
        raw = (text or "").strip()
        norm = _normalize_transcript(raw)
        mono_now = time.monotonic()
        if norm and norm == self._last_transcript_norm and (mono_now - self._last_transcript_ts) <= dedup_window_sec:
            self.last_derived_slots = {}
            self.last_turn_had_progress = False
            self.last_update_result = StateUpdateResult(
                applied_slots={},
                derived_slots={},
                preserved_slots=self.get_collected_slots(),
                inferred_slots=self.get_inferred_slots(),
                confirmed_slots=self.get_confirmed_slots(),
                missing_slots=self.get_missing_slots(),
                conflicts=list(self.conflicts),
                duplicate_skipped=True,
            )
            return True
        self._last_transcript_norm = norm
        self._last_transcript_ts = mono_now
        self.last_user_text = raw
        return False

    def extract_and_update(
        self,
        text: str,
        language: Optional[str] = None,
        dedup_window_sec: float = 2.5,
        today: Optional[date] = None,
        now: Optional[datetime] = None,
    ) -> ExtractionResult:
        """
        Run extraction, prevent duplicate transcript reprocessing within dedup_window_sec,
        validate & merge into state, and return the ExtractionResult.
        """
        raw = (text or "").strip()
        norm = _normalize_transcript(raw)
        mono_now = time.monotonic()

        if norm and norm == self._last_transcript_norm and (mono_now - self._last_transcript_ts) <= dedup_window_sec:
            self.last_derived_slots = {}
            self.last_turn_had_progress = False
            self.last_update_result = StateUpdateResult(
                applied_slots={},
                derived_slots={},
                preserved_slots=self.get_collected_slots(),
                inferred_slots=self.get_inferred_slots(),
                confirmed_slots=self.get_confirmed_slots(),
                missing_slots=self.get_missing_slots(),
                conflicts=list(self.conflicts),
                duplicate_skipped=True,
            )
            return self.last_extraction or ExtractionResult(intent="unknown", language="eng")

        self._last_transcript_norm = norm
        self._last_transcript_ts = mono_now
        self.last_user_text = raw

        eff_today = today if today is not None else today_for(self)
        extraction = IntentSlotExtractor.extract(raw, state=self, language=language, today=eff_today, now=now)
        self.apply_extraction(extraction, today=eff_today)
        return extraction

    def process_user_utterance(
        self,
        text: str,
        language: Optional[str] = None,
        dedup_window_sec: float = 2.5,
        today: Optional[date] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Extract intent/slots from text, validate/merge state, and return serialized state dict."""
        if not (text or "").strip():
            return self.to_dict()
        self.extract_and_update(text, language=language, dedup_window_sec=dedup_window_sec, today=today, now=now)
        return self.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "active_intent": self.active_intent,
            "language": self.language,
            "booking_type": self.booking_type,
            "collected_slots": self.get_collected_slots(),
            "inferred_slots": self.get_inferred_slots(),
            "confirmed_slots": sorted(self.confirmed_slots),
            "missing_slots": self.get_missing_slots(),
            "correction_history": list(self.correction_history),
            "pending_modification_slot": self.pending_modification_slot,
            "last_question_slot": self.last_question_slot,
            "last_question_value": self.last_question_value,
            "ask_counts": dict(self.ask_counts),
            "turn_counter": self.turn_counter,
            "summary_presented_turn": self.summary_presented_turn,
            "conflicts": [c.model_dump() for c in self.conflicts],
            "validation_errors": [e.model_dump() for e in self.validation_errors],
        }

    def _humanize_prompt_slots(self, slot_dict: Dict[str, Any], eff_today: date) -> Dict[str, Any]:
        date_keys = {"date", "check_in", "check_out", "return_date", "pickup_date"}
        out: Dict[str, Any] = {}
        for k, v in slot_dict.items():
            if k in date_keys and isinstance(v, str):
                out[k] = spoken_date(v, self.language, today=eff_today)
            else:
                out[k] = v
        return out

    def to_prompt_context(self, today: Optional[date] = None) -> str:
        """Render authoritative state summary for system prompt injection."""
        eff_today = today if today is not None else today_for(self)
        collected = self._humanize_prompt_slots(self.get_collected_slots(), eff_today)
        inferred = self._humanize_prompt_slots(self.get_inferred_slots(), eff_today)
        confirmed = sorted(self.confirmed_slots)
        missing = self.get_missing_slots()
        conflict_msgs = [c.message for c in self.conflicts]
        lines = [
            "[CONVERSATION STATE]",
            f"active_intent: {self.active_intent}",
            f"language: {self.language}",
            f"booking_type: {self.booking_type or 'none'}",
            f"collected_slots: {collected}",
            f"inferred_slots: {inferred}",
            f"confirmed_slots: {confirmed}",
            f"missing_slots: {missing}",
        ]
        if self.pending_modification_slot:
            lines.append(f"pending_modification_slot: {self.pending_modification_slot}")
        if self.correction_history:
            latest = self.correction_history[-1]
            c_slot = latest["slot"]
            old_v = spoken_date(str(latest["old_value"]), self.language, today=eff_today) if c_slot in {"date", "check_in", "check_out", "return_date", "pickup_date"} else latest["old_value"]
            new_v = spoken_date(str(latest["new_value"]), self.language, today=eff_today) if c_slot in {"date", "check_in", "check_out", "return_date", "pickup_date"} else latest["new_value"]
            lines.append(
                f"latest_correction: {c_slot} changed from '{old_v}' to '{new_v}'"
            )
        if conflict_msgs:
            lines.append(f"conflicts: {conflict_msgs}")
        return "\n".join(lines)


@dataclass
class Session:
    """Isolated per-user session holding independent ConversationState and LLM history."""

    session_id: str
    tz: str = DEFAULT_TIMEZONE
    state: ConversationState = field(init=False)
    history: List[Dict[str, str]] = field(default_factory=list)
    _sync_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    _async_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = field(
        default_factory=weakref.WeakKeyDictionary, init=False, repr=False, compare=False
    )
    last_activity_ts: float = field(default_factory=time.time)

    def touch(self, now: Optional[float] = None) -> None:
        self.last_activity_ts = now if now is not None else time.time()

    def __post_init__(self) -> None:
        self.tz = validate_timezone(self.tz)
        self.state = ConversationState(session_id=self.session_id, tz=self.tz)

    def set_timezone(self, tz_name: Optional[str]) -> str:
        """Validate and update the session's timezone (falls back to DEFAULT_TIMEZONE if invalid)."""
        validated = validate_timezone(tz_name)
        self.tz = validated
        self.state.tz = validated
        return validated

    @asynccontextmanager
    async def async_lock(self) -> AsyncIterator[None]:
        """Acquire a per-event-loop asyncio.Lock + RLock to serialize concurrent state updates."""
        loop = asyncio.get_running_loop()
        lock = self._async_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._async_locks[loop] = lock
        async with lock:
            with self._sync_lock:
                yield

    def append_history(self, user_text: str, assistant_text: str, max_messages: int = MAX_HISTORY_MESSAGES) -> None:
        if not assistant_text:
            return
        with self._sync_lock:
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": assistant_text})
            if len(self.history) > max_messages:
                del self.history[: len(self.history) - max_messages]

    def clear(self) -> None:
        with self._sync_lock:
            self.history.clear()
            self.state.reset()
            self.touch()


_SID_HEX_RE = re.compile(r"^[0-9a-fA-F]{32}$")


class SessionManager:
    """Registry isolating Session objects by session_id with TTL expiry and LRU eviction."""

    def __init__(self, ttl_seconds: float = 1800.0, max_sessions: int = 500) -> None:
        self._sessions: Dict[str, Session] = {}
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions

    @staticmethod
    def is_valid_sid(sid: Optional[str]) -> bool:
        return bool(sid and isinstance(sid, str) and _SID_HEX_RE.fullmatch(sid.strip()))

    def sweep_expired(self, now: Optional[float] = None) -> int:
        cur = now if now is not None else time.time()
        expired = [
            key
            for key, sess in list(self._sessions.items())
            if (cur - sess.last_activity_ts) > self.ttl_seconds
        ]
        for key in expired:
            self._sessions.pop(key, None)
        return len(expired)

    def _evict_oldest_if_full(self) -> None:
        while len(self._sessions) >= self.max_sessions and self._sessions:
            oldest_key = min(self._sessions, key=lambda k: self._sessions[k].last_activity_ts)
            self._sessions.pop(oldest_key, None)

    def get_or_create(self, sid: str, now: Optional[float] = None) -> Session:
        """Validate 32-hex sid, expire stale sessions, evict oldest if full, and return or create Session."""
        if not self.is_valid_sid(sid):
            raise ValueError(f"Invalid session id format: {sid!r}")
        cur = now if now is not None else time.time()
        norm_sid = sid.strip().lower()
        self.sweep_expired(now=cur)
        if norm_sid in self._sessions:
            sess = self._sessions[norm_sid]
            sess.touch(now=cur)
            return sess
        self._evict_oldest_if_full()
        sess = Session(session_id=norm_sid)
        sess.touch(now=cur)
        self._sessions[norm_sid] = sess
        return sess

    def get_session(self, session_id: str, now: Optional[float] = None) -> Session:
        if not session_id or not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id is required")
        cur = now if now is not None else time.time()
        key = session_id.strip()
        self.sweep_expired(now=cur)
        if key in self._sessions:
            sess = self._sessions[key]
            sess.touch(now=cur)
            return sess
        self._evict_oldest_if_full()
        sess = Session(session_id=key)
        sess.touch(now=cur)
        self._sessions[key] = sess
        return sess

    def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def clear_all(self) -> None:
        self._sessions.clear()
