"""
State Update & Validation Layer for Saarthi ConversationState.

Provides:
  - Field-level validation for dates, times, passenger/guest counts, nights,
    locations, and travel classes across English, Hindi, and Spanish.
  - Conflict detection (confirmed-slot contradictions, ambiguous overwrites,
    and cross-slot contradictions such as origin == destination).
  - Explicit separation of inferred vs user-confirmed slots.
  - Structured StateUpdateResult reporting applied, preserved, inferred,
    confirmed, missing, corrected, conflicting, and rejected fields.
"""

from __future__ import annotations

from datetime import date, datetime
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from backend.dates import resolve_date, today_for
from backend.extraction import BOOKING_SLOT_SCHEMAS

_TIME_RELATIVE_TOKENS = frozenset({
    "now", "immediately", "today", "tomorrow", "tonight",
    "अभी", "तुरंत", "आज", "कल", "aaj", "kal",
    "ahora", "hoy", "mañana", "manana",
})

_ALLOWED_CLASSES: Dict[str, frozenset[str]] = {
    "cabin_class": frozenset({"economy", "business", "first class"}),
    "travel_class": frozenset({"economy", "business", "first class", "ac", "sleeper"}),
    "vehicle_type": frozenset({"sedan", "suv", "mini"}),
}

_LOCATION_SLOTS = frozenset({"origin", "destination", "city", "pickup", "dropoff"})
_DATE_SLOTS = frozenset({"date", "check_in", "return_date", "check_out", "pickup_date", "pickup_time"})
_PAX_SLOTS = frozenset({"passengers", "guests"})


class ValidationIssue(BaseModel):
    """Represents a slot value rejected by field validation."""

    slot: str
    value: Any
    reason: str
    code: Optional[str] = None


class StateConflict(BaseModel):
    """Represents a detected contradiction in booking state."""

    slot: str
    existing_value: Any
    incoming_value: Any
    conflict_type: Literal["confirmed_slot_conflict", "ambiguous_slot_conflict", "cross_slot_conflict"]
    message: str


class StateUpdateResult(BaseModel):
    """Structured report of merging an extraction or update into ConversationState."""

    applied_slots: Dict[str, Any] = Field(default_factory=dict)
    derived_slots: Dict[str, Any] = Field(default_factory=dict)
    preserved_slots: Dict[str, Any] = Field(default_factory=dict)
    inferred_slots: Dict[str, Any] = Field(default_factory=dict)
    confirmed_slots: Dict[str, Any] = Field(default_factory=dict)
    missing_slots: List[str] = Field(default_factory=list)
    corrections: List[Dict[str, Any]] = Field(default_factory=list)
    conflicts: List[StateConflict] = Field(default_factory=list)
    validation_errors: List[ValidationIssue] = Field(default_factory=list)
    duplicate_skipped: bool = False


class SlotValidator:
    """Validates booking slot values and detects cross-slot contradictions."""

    @classmethod
    def validate_slot_detailed(
        cls,
        slot: str,
        value: Any,
        booking_type: Optional[str] = None,
        today: Optional[date] = None,
        language: str = "eng",
    ) -> Tuple[bool, Any, Optional[str], Optional[str]]:
        """Validate a single slot value. Returns (is_valid, normalized_value, error_reason, error_code)."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return False, None, "Value is empty or null.", "empty_value"

        if booking_type and booking_type in BOOKING_SLOT_SCHEMAS:
            schema = BOOKING_SLOT_SCHEMAS[booking_type]
            if slot not in schema["required"] and slot not in schema["optional"]:
                return False, None, f"Slot '{slot}' is not valid for booking type '{booking_type}'.", "invalid_slot"

        if slot in _LOCATION_SLOTS:
            ok, val, reason = cls._validate_location(value)
            return ok, val, reason, None if ok else "unknown_place_format"
        if slot in _DATE_SLOTS:
            eff_today = today if today is not None else today_for()
            return cls._validate_date_or_time(
                value,
                today=eff_today,
                language=language,
                allow_time_only=(slot == "pickup_time"),
            )
        if slot in _PAX_SLOTS:
            ok, val, reason = cls._validate_positive_int(value, min_val=1, max_val=20, label=slot)
            return ok, val, reason, None if ok else "invalid_count"
        if slot == "nights":
            ok, val, reason = cls._validate_positive_int(value, min_val=1, max_val=90, label="nights")
            return ok, val, reason, None if ok else "invalid_count"
        if slot in _ALLOWED_CLASSES:
            ok, val, reason = cls._validate_enum_field(slot, value, _ALLOWED_CLASSES[slot])
            return ok, val, reason, None if ok else "invalid_enum"

        clean_val = value.strip() if isinstance(value, str) else value
        return True, clean_val, None, None

    @classmethod
    def validate_slot(
        cls,
        slot: str,
        value: Any,
        booking_type: Optional[str] = None,
        today: Optional[date] = None,
        language: str = "eng",
    ) -> Tuple[bool, Any, Optional[str]]:
        """Validate a single slot value. Returns (is_valid, normalized_value, error_reason)."""
        ok, clean_val, reason, _code = cls.validate_slot_detailed(
            slot, value, booking_type=booking_type, today=today, language=language
        )
        return ok, clean_val, reason

    @staticmethod
    def _validate_location(value: Any) -> Tuple[bool, Any, Optional[str]]:
        if not isinstance(value, str):
            return False, None, "Location must be a string."
        cleaned = re.sub(r"\s+", " ", value.strip())
        if len(cleaned) < 2 or len(cleaned) > 80:
            return False, None, "Location length must be between 2 and 80 characters."
        if cleaned.isdigit():
            return False, None, "Location cannot be purely numeric."
        return True, cleaned, None

    @staticmethod
    def _validate_positive_int(value: Any, min_val: int, max_val: int, label: str) -> Tuple[bool, Any, Optional[str]]:
        if isinstance(value, bool):
            return False, None, f"{label} cannot be a boolean."
        if isinstance(value, str) and value.strip().isdigit():
            value = int(value.strip())
        if not isinstance(value, int):
            return False, None, f"{label} must be an integer."
        if value < min_val or value > max_val:
            return False, None, f"{label} must be between {min_val} and {max_val}."
        return True, value, None

    @staticmethod
    def _validate_enum_field(slot: str, value: Any, allowed: frozenset[str]) -> Tuple[bool, Any, Optional[str]]:
        if not isinstance(value, str):
            return False, None, f"{slot} must be a string."
        norm = value.strip().lower()
        if norm not in allowed:
            return False, None, f"Unsupported {slot} '{value}'."
        return True, norm, None

    @classmethod
    def _validate_date_or_time(
        cls,
        value: Any,
        today: Optional[date] = None,
        language: str = "eng",
        allow_time_only: bool = False,
    ) -> Tuple[bool, Any, Optional[str], Optional[str]]:
        if not isinstance(value, str):
            return False, None, "Date/time must be a string.", "invalid_date"
        raw = re.sub(r"\s+", " ", value.strip())
        if not raw:
            return False, None, "Date/time cannot be empty.", "invalid_date"
        lower = raw.lower()
        eff_today = today if today is not None else today_for()

        if allow_time_only:
            m_ampm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lower)
            if m_ampm:
                hour = int(m_ampm.group(1))
                minute = int(m_ampm.group(2) or 0)
                if hour < 1 or hour > 12 or minute > 59:
                    return False, None, f"Invalid 12-hour time '{m_ampm.group(0)}'.", "invalid_date"
                return True, raw, None, None

            m_24h = re.search(r"\b(\d{1,2}):(\d{2})\b", lower)
            if m_24h:
                hour = int(m_24h.group(1))
                minute = int(m_24h.group(2))
                if hour > 23 or minute > 59:
                    return False, None, f"Invalid 24-hour time '{m_24h.group(0)}'.", "invalid_date"
                return True, raw, None, None

            if re.search(r"\d{1,2}\s*बजे", raw):
                return True, raw, None, None
            if lower in _TIME_RELATIVE_TOKENS or any(tok in lower for tok in _TIME_RELATIVE_TOKENS):
                return True, raw, None, None

        iso = resolve_date(raw, today=eff_today, lang=language)
        if iso is None:
            return False, None, f"Unrecognized or invalid date/time '{raw}'.", "invalid_date"

        parsed = date.fromisoformat(iso)
        if parsed < eff_today:
            return False, None, f"Date '{iso}' cannot be in the past.", "date_in_past"
        return True, iso, None, None

    @classmethod
    def validate_date_ordering(
        cls,
        slot: str,
        clean_iso: str,
        existing_slots: Dict[str, Any],
        booking_type: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Validate ISO chronological ordering against already-collected start/end dates."""
        try:
            incoming = date.fromisoformat(clean_iso)
        except (TypeError, ValueError):
            return True, None, None

        if slot == "check_out" or (booking_type == "hotel" and slot == "check_out"):
            ci = existing_slots.get("check_in")
            if isinstance(ci, str):
                try:
                    if incoming <= date.fromisoformat(ci):
                        return False, "Check-out date must be after check-in date.", "checkout_before_checkin"
                except ValueError:
                    pass

        if slot == "return_date":
            dep = existing_slots.get("date")
            if isinstance(dep, str):
                try:
                    if incoming < date.fromisoformat(dep):
                        return False, "Return date cannot be earlier than departure date.", "return_before_departure"
                except ValueError:
                    pass

        return True, None, None

    @classmethod
    def detect_cross_slot_conflicts(
        cls,
        slots: Dict[str, Any],
        booking_type: Optional[str],
    ) -> List[StateConflict]:
        """Detect logical contradictions across already-collected slots."""
        conflicts: List[StateConflict] = []

        if booking_type in ("flight", "train"):
            origin = slots.get("origin")
            dest = slots.get("destination")
            if isinstance(origin, str) and isinstance(dest, str) and origin.strip().lower() == dest.strip().lower():
                conflicts.append(
                    StateConflict(
                        slot="destination",
                        existing_value=origin,
                        incoming_value=dest,
                        conflict_type="cross_slot_conflict",
                        message=f"Origin and destination cannot both be '{dest}'.",
                    )
                )

        if booking_type == "cab":
            pickup = slots.get("pickup")
            dropoff = slots.get("dropoff")
            if isinstance(pickup, str) and isinstance(dropoff, str) and pickup.strip().lower() == dropoff.strip().lower():
                conflicts.append(
                    StateConflict(
                        slot="dropoff",
                        existing_value=pickup,
                        incoming_value=dropoff,
                        conflict_type="cross_slot_conflict",
                        message=f"Pickup and dropoff cannot both be '{dropoff}'.",
                    )
                )

        # Check return_date >= date and check_out > check_in when ISO dates are present
        s_flight = slots.get("date")
        e_flight = slots.get("return_date")
        if isinstance(s_flight, str) and isinstance(e_flight, str):
            m_s = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", s_flight)
            m_e = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", e_flight)
            if m_s and m_e:
                d_s = datetime.strptime(m_s.group(1), "%Y-%m-%d").date()
                d_e = datetime.strptime(m_e.group(1), "%Y-%m-%d").date()
                if d_e < d_s:
                    conflicts.append(
                        StateConflict(
                            slot="return_date",
                            existing_value=s_flight,
                            incoming_value=e_flight,
                            conflict_type="cross_slot_conflict",
                            message=f"return_date ('{e_flight}') cannot be earlier than date ('{s_flight}').",
                        )
                    )

        s_hotel = slots.get("check_in")
        e_hotel = slots.get("check_out")
        if isinstance(s_hotel, str) and isinstance(e_hotel, str):
            m_s = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", s_hotel)
            m_e = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", e_hotel)
            if m_s and m_e:
                d_s = datetime.strptime(m_s.group(1), "%Y-%m-%d").date()
                d_e = datetime.strptime(m_e.group(1), "%Y-%m-%d").date()
                if d_e <= d_s:
                    conflicts.append(
                        StateConflict(
                            slot="check_out",
                            existing_value=s_hotel,
                            incoming_value=e_hotel,
                            conflict_type="cross_slot_conflict",
                            message=f"check_out ('{e_hotel}') must be after check_in ('{s_hotel}').",
                        )
                    )

        return conflicts
