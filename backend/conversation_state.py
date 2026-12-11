"""
Structured ConversationState, state update/validation integration,
and isolated per-user Session manager for Saarthi.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date
import asyncio
import re
import threading
import time
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Set
import weakref

from backend.config import MAX_HISTORY_MESSAGES
from backend.dates import DEFAULT_TIMEZONE, today_for, validate_timezone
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
    correction_history: List[Dict[str, Any]] = field(default_factory=list)
    conflicts: List[StateConflict] = field(default_factory=list)
    validation_errors: List[ValidationIssue] = field(default_factory=list)
    last_extraction: Optional[ExtractionResult] = None
    last_update_result: Optional[StateUpdateResult] = None
    pending_modification_slot: Optional[str] = None
    archived_bookings: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _last_transcript_norm: str = ""
    _last_transcript_ts: float = 0.0

    def set_booking_type(self, booking_type: str) -> None:
        """
        Switch or initialize booking_type, archiving prior booking slots and
        preserving compatible/previously archived slot values and statuses.
        """
        normalized = normalize_booking_type(booking_type)
        if not normalized:
            raise ValueError(f"Unsupported booking type: {booking_type}")
        if self.booking_type == normalized:
            return

        if self.booking_type:
            self.archived_bookings[self.booking_type] = {
                "slots": dict(self.slots),
                "confirmed_slots": set(self.confirmed_slots),
                "slot_statuses": dict(self.slot_statuses),
            }

        old_slots = dict(self.slots)
        old_confirmed = set(self.confirmed_slots)
        old_statuses = dict(self.slot_statuses)
        restored = self.archived_bookings.get(normalized, {})
        restored_slots = restored.get("slots", {})
        restored_confirmed = restored.get("confirmed_slots", set())
        restored_statuses = restored.get("slot_statuses", {})

        new_slots: Dict[str, Any] = {}
        new_confirmed: Set[str] = set()
        new_statuses: Dict[str, SlotStatus] = {}

        shared_mapping = {
            "origin": ("origin", "pickup"),
            "pickup": ("pickup", "origin"),
            "destination": ("destination", "dropoff", "city"),
            "dropoff": ("dropoff", "destination", "city"),
            "city": ("city", "destination", "dropoff"),
            "date": ("date", "check_in", "pickup_time"),
            "check_in": ("check_in", "date", "pickup_time"),
            "pickup_time": ("pickup_time", "date", "check_in"),
            "passengers": ("passengers", "guests"),
            "guests": ("guests", "passengers"),
        }

        schema = BOOKING_SLOT_SCHEMAS[normalized]
        valid_keys = set(schema["required"] + schema["optional"])
        for target_key in valid_keys:
            if target_key in old_slots and old_slots[target_key] not in (None, ""):
                new_slots[target_key] = old_slots[target_key]
                new_statuses[target_key] = old_statuses.get(target_key, "inferred")
                if target_key in old_confirmed:
                    new_confirmed.add(target_key)
                continue
            matched_shared = False
            for source_key in shared_mapping.get(target_key, ()):
                if source_key in old_slots and old_slots[source_key] not in (None, ""):
                    new_slots[target_key] = old_slots[source_key]
                    new_statuses[target_key] = old_statuses.get(source_key, "inferred")
                    if source_key in old_confirmed:
                        new_confirmed.add(target_key)
                    matched_shared = True
                    break
            if not matched_shared and target_key in restored_slots and restored_slots[target_key] not in (None, ""):
                new_slots[target_key] = restored_slots[target_key]
                new_statuses[target_key] = restored_statuses.get(target_key, "inferred")
                if target_key in restored_confirmed:
                    new_confirmed.add(target_key)

        self.booking_type = normalized
        self.slots = new_slots
        self.slot_statuses = new_statuses
        self.confirmed_slots = new_confirmed
        self.conflicts = [c for c in self.conflicts if c.slot in valid_keys]
        if self.active_intent == "idle":
            self.active_intent = "booking"

    def update_slot(
        self,
        slot: str,
        value: Any,
        confirmed: bool = False,
        verified: bool = True,
        confidence: float = 1.0,
        is_correction: bool = False,
        today: Optional[date] = None,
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
            self.validation_errors.append(
                ValidationIssue(slot=slot, value=value, reason=err_reason or "Invalid value.", code=err_code)
            )
            return False

        prev_val = self.slots.get(slot)
        if prev_val is not None and prev_val != clean_val:
            # Confirmed slot contradicted without explicit correction -> flag conflict and preserve confirmed value
            if slot in self.confirmed_slots and not is_correction:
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
        if confirmed:
            self.confirmed_slots.add(slot)
            self.slot_statuses[slot] = "confirmed"
        else:
            if prev_val == clean_val and slot in self.confirmed_slots:
                self.slot_statuses[slot] = "confirmed"
            else:
                self.slot_statuses[slot] = "inferred"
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
        return [slot for slot in required if self.slots.get(slot) in (None, "")]

    def is_ready_to_confirm(self) -> bool:
        return bool(self.booking_type) and len(self.get_missing_slots()) == 0 and len(self.conflicts) == 0

    def reset(self) -> None:
        self.active_intent = "idle"
        self.booking_type = None
        self.slots.clear()
        self.slot_statuses.clear()
        self.confirmed_slots.clear()
        self.correction_history.clear()
        self.conflicts.clear()
        self.validation_errors.clear()
        self.last_extraction = None
        self.last_update_result = None
        self.pending_modification_slot = None
        self.archived_bookings.clear()
        self._last_transcript_norm = ""
        self._last_transcript_ts = 0.0

    def apply_extraction(self, extraction: ExtractionResult, today: Optional[date] = None) -> StateUpdateResult:
        """Merge a validated ExtractionResult into ConversationState and return StateUpdateResult."""
        self.last_extraction = extraction
        self.language = extraction.language
        self.validation_errors = []
        prior_corrections_count = len(self.correction_history)
        eff_today = today if today is not None else today_for(self)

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

        if extraction.booking_type:
            self.set_booking_type(extraction.booking_type)

        if extraction.is_correction:
            self.active_intent = "modifying"
        elif extraction.is_confirmation and self.booking_type:
            self.confirm_all_collected()
            self.active_intent = "confirming" if self.is_ready_to_confirm() else "booking"
        elif extraction.intent == "booking":
            self.active_intent = "booking"
        elif extraction.intent in ("inquiry", "unknown") and self.active_intent == "idle":
            self.active_intent = extraction.intent

        applied_slots: Dict[str, Any] = {}
        before_slots = self.get_collected_slots()

        # Clear transient non-cross conflicts from prior turns unless re-triggered this turn
        self.conflicts = [c for c in self.conflicts if c.conflict_type == "confirmed_slot_conflict"]

        for upd in extraction.slot_updates:
            updated = self.update_slot(
                upd.slot,
                upd.value,
                confirmed=False,
                verified=upd.verified,
                confidence=upd.confidence,
                is_correction=bool(extraction.is_correction or upd.is_correction),
                today=eff_today,
            )
            if updated:
                applied_slots[upd.slot] = self.slots[upd.slot]

        if applied_slots:
            self.pending_modification_slot = None
        elif extraction.target_modification_slot:
            self.pending_modification_slot = extraction.target_modification_slot
        elif not extraction.is_correction:
            self.pending_modification_slot = None

        # Re-evaluate cross-slot contradictions (e.g., origin == destination)
        cross_conflicts = SlotValidator.detect_cross_slot_conflicts(self.get_collected_slots(), self.booking_type)
        for cc in cross_conflicts:
            if not any(c.slot == cc.slot and c.conflict_type == cc.conflict_type and c.incoming_value == cc.incoming_value for c in self.conflicts):
                self.conflicts.append(cc)

        if self.booking_type and self.is_ready_to_confirm() and extraction.is_confirmation and not extraction.is_correction:
            self.active_intent = "confirming"

        preserved_slots = {
            k: v for k, v in before_slots.items() if k not in applied_slots and self.slots.get(k) == v
        }

        result = StateUpdateResult(
            applied_slots=applied_slots,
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

    def extract_and_update(
        self,
        text: str,
        language: Optional[str] = None,
        dedup_window_sec: float = 2.5,
        today: Optional[date] = None,
    ) -> ExtractionResult:
        """
        Run extraction, prevent duplicate transcript reprocessing within dedup_window_sec,
        validate & merge into state, and return the ExtractionResult.
        """
        raw = (text or "").strip()
        norm = _normalize_transcript(raw)
        now = time.monotonic()

        if norm and norm == self._last_transcript_norm and (now - self._last_transcript_ts) <= dedup_window_sec:
            self.last_update_result = StateUpdateResult(
                applied_slots={},
                preserved_slots=self.get_collected_slots(),
                inferred_slots=self.get_inferred_slots(),
                confirmed_slots=self.get_confirmed_slots(),
                missing_slots=self.get_missing_slots(),
                conflicts=list(self.conflicts),
                duplicate_skipped=True,
            )
            return self.last_extraction or ExtractionResult(intent="unknown", language="eng")

        self._last_transcript_norm = norm
        self._last_transcript_ts = now

        eff_today = today if today is not None else today_for(self)
        extraction = IntentSlotExtractor.extract(raw, state=self, language=language, today=eff_today)
        self.apply_extraction(extraction, today=eff_today)
        return extraction

    def process_user_utterance(
        self,
        text: str,
        language: Optional[str] = None,
        dedup_window_sec: float = 2.5,
        today: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Extract intent/slots from text, validate/merge state, and return serialized state dict."""
        if not (text or "").strip():
            return self.to_dict()
        self.extract_and_update(text, language=language, dedup_window_sec=dedup_window_sec, today=today)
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
            "conflicts": [c.model_dump() for c in self.conflicts],
            "validation_errors": [e.model_dump() for e in self.validation_errors],
        }

    def to_prompt_context(self) -> str:
        """Render authoritative state summary for system prompt injection."""
        collected = self.get_collected_slots()
        inferred = self.get_inferred_slots()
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
            lines.append(
                f"latest_correction: {latest['slot']} changed from '{latest['old_value']}' to '{latest['new_value']}'"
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


class SessionManager:
    """Registry isolating Session objects by session_id."""

    def __init__(self) -> None:
        self._sessions: Dict[str, Session] = {}

    def get_session(self, session_id: Optional[str] = None) -> Session:
        key = (session_id or "default_session").strip() or "default_session"
        if key not in self._sessions:
            self._sessions[key] = Session(session_id=key)
        return self._sessions[key]

    def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def clear_all(self) -> None:
        self._sessions.clear()
