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

import calendar
from datetime import date, datetime
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from backend.extraction import BOOKING_SLOT_SCHEMAS

_MONTH_NUMBERS: Dict[str, int] = {
    "jan": 1, "january": 1, "enero": 1,
    "feb": 2, "february": 2, "febrero": 2,
    "mar": 3, "march": 3, "marzo": 3,
    "apr": 4, "april": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "jun": 6, "june": 6, "junio": 6,
    "jul": 7, "july": 7, "julio": 7,
    "aug": 8, "august": 8, "agosto": 8,
    "sep": 9, "sept": 9, "september": 9, "septiembre": 9,
    "oct": 10, "october": 10, "octubre": 10,
    "nov": 11, "november": 11, "noviembre": 11,
    "dec": 12, "december": 12, "diciembre": 12,
}

_RELATIVE_DATE_TOKENS = frozenset({
    "today", "tomorrow", "tonight", "now", "immediately",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "आज", "कल", "परसों", "अभी", "तुरंत", "aaj", "kal", "parso",
    "सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार",
    "hoy", "mañana", "pasado mañana", "ahora",
    "lunes", "martes", "miércoles", "miercoles", "jueves", "viernes", "sábado", "sabado", "domingo",
})

_ALLOWED_CLASSES: Dict[str, frozenset[str]] = {
    "cabin_class": frozenset({"economy", "business", "first class"}),
    "travel_class": frozenset({"economy", "business", "first class", "ac", "sleeper"}),
    "vehicle_type": frozenset({"sedan", "suv", "mini"}),
}

_LOCATION_SLOTS = frozenset({"origin", "destination", "city", "pickup", "dropoff"})
_DATE_SLOTS = frozenset({"date", "check_in", "return_date", "check_out", "pickup_time"})
_PAX_SLOTS = frozenset({"passengers", "guests"})


class ValidationIssue(BaseModel):
    """Represents a slot value rejected by field validation."""

    slot: str
    value: Any
    reason: str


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
    def validate_slot(
        cls,
        slot: str,
        value: Any,
        booking_type: Optional[str] = None,
    ) -> Tuple[bool, Any, Optional[str]]:
        """Validate a single slot value. Returns (is_valid, normalized_value, error_reason)."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return False, None, "Value is empty or null."

        if booking_type and booking_type in BOOKING_SLOT_SCHEMAS:
            schema = BOOKING_SLOT_SCHEMAS[booking_type]
            if slot not in schema["required"] and slot not in schema["optional"]:
                return False, None, f"Slot '{slot}' is not valid for booking type '{booking_type}'."

        if slot in _LOCATION_SLOTS:
            return cls._validate_location(value)
        if slot in _DATE_SLOTS:
            return cls._validate_date_or_time(value)
        if slot in _PAX_SLOTS:
            return cls._validate_positive_int(value, min_val=1, max_val=20, label=slot)
        if slot == "nights":
            return cls._validate_positive_int(value, min_val=1, max_val=90, label="nights")
        if slot in _ALLOWED_CLASSES:
            return cls._validate_enum_field(slot, value, _ALLOWED_CLASSES[slot])

        clean_val = value.strip() if isinstance(value, str) else value
        return True, clean_val, None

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
    def _validate_date_or_time(cls, value: Any) -> Tuple[bool, Any, Optional[str]]:
        if not isinstance(value, str):
            return False, None, "Date/time must be a string."
        raw = re.sub(r"\s+", " ", value.strip())
        lower = raw.lower()

        # 1. Validate explicit ISO date (YYYY-MM-DD)
        m_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", lower)
        if m_iso:
            iso_str = m_iso.group(1)
            try:
                parsed = datetime.strptime(iso_str, "%Y-%m-%d").date()
            except ValueError:
                return False, None, f"Invalid calendar date '{iso_str}'."
            if parsed < date.today():
                return False, None, f"Date '{iso_str}' cannot be in the past."
            return True, raw, None

        # 2. Validate Month + Day or Day + Month (EN / ES)
        m_md = re.search(
            r"\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?\b|\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:de\s+)?([a-z]+)\b",
            lower,
        )
        if m_md:
            month_str = (m_md.group(1) or m_md.group(4) or "").lower()
            day_str = m_md.group(2) or m_md.group(3)
            if month_str in _MONTH_NUMBERS and day_str:
                month_num = _MONTH_NUMBERS[month_str]
                day_num = int(day_str)
                max_days = calendar.monthrange(date.today().year if month_num != 2 else 2028, month_num)[1]
                if day_num < 1 or day_num > max_days:
                    return False, None, f"Invalid day '{day_num}' for month '{month_str}'."
                return True, raw, None

        # 3. Validate explicit time expressions
        m_ampm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lower)
        if m_ampm:
            hour = int(m_ampm.group(1))
            minute = int(m_ampm.group(2) or 0)
            if hour < 1 or hour > 12 or minute > 59:
                return False, None, f"Invalid 12-hour time '{m_ampm.group(0)}'."
            return True, raw, None

        m_24h = re.search(r"\b(\d{1,2}):(\d{2})\b", lower)
        if m_24h:
            hour = int(m_24h.group(1))
            minute = int(m_24h.group(2))
            if hour > 23 or minute > 59:
                return False, None, f"Invalid 24-hour time '{m_24h.group(0)}'."
            return True, raw, None

        # 4. Validate relative date/time phrases (EN / HI / ES)
        cleaned_rel = re.sub(r"^(?:next|el)\s+", "", lower).strip()
        if cleaned_rel in _RELATIVE_DATE_TOKENS or any(tok in lower for tok in _RELATIVE_DATE_TOKENS):
            return True, raw, None
        if re.search(r"\d{1,2}\s*बजे", raw):
            return True, raw, None

        return False, None, f"Unrecognized or invalid date/time '{raw}'."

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

        # Check return_date >= date or check_out >= check_in when ISO dates are present
        for start_key, end_key in (("date", "return_date"), ("check_in", "check_out")):
            s_val = slots.get(start_key)
            e_val = slots.get(end_key)
            if isinstance(s_val, str) and isinstance(e_val, str):
                m_s = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", s_val)
                m_e = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", e_val)
                if m_s and m_e:
                    d_s = datetime.strptime(m_s.group(1), "%Y-%m-%d").date()
                    d_e = datetime.strptime(m_e.group(1), "%Y-%m-%d").date()
                    if d_e < d_s:
                        conflicts.append(
                            StateConflict(
                                slot=end_key,
                                existing_value=s_val,
                                incoming_value=e_val,
                                conflict_type="cross_slot_conflict",
                                message=f"{end_key} ('{e_val}') cannot be earlier than {start_key} ('{s_val}').",
                            )
                        )

        return conflicts
