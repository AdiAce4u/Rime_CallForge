"""
Live Booking Form Payload builder & localized field/error catalog (Phase 3A).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from backend.conversation_state import ConversationState
from backend.dates import spoken_date, today_for
from backend.dialogue_manager import _VALIDATION_PROMPTS
from backend.extraction import BOOKING_SLOT_SCHEMAS

BOOKING_TITLES: Dict[str, Dict[str, str]] = {
    "flight": {"eng": "Flight booking", "hin": "फ़्लाइट बुकिंग", "spa": "Reserva de vuelo"},
    "train": {"eng": "Train booking", "hin": "ट्रेन बुकिंग", "spa": "Reserva de tren"},
    "hotel": {"eng": "Hotel booking", "hin": "होटल बुकिंग", "spa": "Reserva de hotel"},
    "cab": {"eng": "Cab booking", "hin": "कैब बुकिंग", "spa": "Reserva de taxi"},
}

SLOT_LABELS: Dict[str, Dict[str, str]] = {
    "origin": {"eng": "From", "hin": "कहाँ से", "spa": "Origen"},
    "destination": {"eng": "To", "hin": "कहाँ तक", "spa": "Destino"},
    "date": {"eng": "Departure date", "hin": "यात्रा की तारीख", "spa": "Fecha de salida"},
    "return_date": {"eng": "Return date", "hin": "वापसी की तारीख", "spa": "Fecha de regreso"},
    "passengers": {"eng": "Passengers", "hin": "यात्री", "spa": "Pasajeros"},
    "cabin_class": {"eng": "Cabin class", "hin": "केबिन क्लास", "spa": "Clase"},
    "travel_class": {"eng": "Travel class", "hin": "श्रेणी", "spa": "Clase"},
    "city": {"eng": "City", "hin": "शहर", "spa": "Ciudad"},
    "check_in": {"eng": "Check-in", "hin": "चेक-इन", "spa": "Entrada"},
    "check_out": {"eng": "Check-out", "hin": "चेक-आउट", "spa": "Salida"},
    "nights": {"eng": "Nights", "hin": "रातें", "spa": "Noches"},
    "guests": {"eng": "Guests", "hin": "मेहमान", "spa": "Huéspedes"},
    "room_type": {"eng": "Room type", "hin": "कमरे का प्रकार", "spa": "Tipo de habitación"},
    "pickup": {"eng": "Pickup location", "hin": "पिकअप स्थान", "spa": "Recogida"},
    "dropoff": {"eng": "Drop-off location", "hin": "ड्रॉप स्थान", "spa": "Destino"},
    "pickup_date": {"eng": "Pickup date", "hin": "पिकअप की तारीख", "spa": "Fecha de recogida"},
    "pickup_time": {"eng": "Pickup time", "hin": "पिकअप का समय", "spa": "Hora de recogida"},
    "vehicle_type": {"eng": "Vehicle type", "hin": "वाहन का प्रकार", "spa": "Tipo de vehículo"},
}

_DATE_SLOTS = frozenset({"date", "check_in", "check_out", "return_date", "pickup_date"})
_NUMBER_SLOTS = frozenset({"nights", "passengers", "guests"})

_SELECT_OPTIONS: Dict[str, List[str]] = {
    "cabin_class": ["economy", "business", "first class"],
    "travel_class": ["economy", "business", "first class", "ac", "sleeper"],
    "vehicle_type": ["sedan", "suv", "mini"],
}

_FORM_SPECIFIC_ERRORS: Dict[str, Dict[str, str]] = {
    "unknown_slot": {
        "eng": "That field is not part of the active booking.",
        "hin": "यह फ़ील्ड वर्तमान बुकिंग का हिस्सा नहीं है।",
        "spa": "Ese campo no pertenece a la reserva actual.",
    },
    "incomplete": {
        "eng": "Please fill in all required details before confirming.",
        "hin": "कृपया कन्फर्म करने से पहले सभी ज़रूरी विवरण भरें।",
        "spa": "Por favor complete todos los datos obligatorios antes de confirmar.",
    },
    "cannot_clear_derived": {
        "eng": "Auto-calculated fields update automatically from check-in and check-out dates.",
        "hin": "ऑटो-कैलकुलेटेड फ़ील्ड चेक-इन और चेक-आउट से अपने आप अपडेट होते हैं।",
        "spa": "Los campos calculados se actualizan automáticamente según las fechas.",
    },
}


def localized_error_message(code: Optional[str], lang: str = "eng", fallback_reason: Optional[str] = None) -> str:
    """Return a concise localized validation message for eng/hin/spa."""
    lkey = lang if lang in ("eng", "hin", "spa") else "eng"
    if code and code in _VALIDATION_PROMPTS:
        return _VALIDATION_PROMPTS[code][lkey]
    if code and code in _FORM_SPECIFIC_ERRORS:
        return _FORM_SPECIFIC_ERRORS[code][lkey]
    return fallback_reason or _FORM_SPECIFIC_ERRORS["unknown_slot"][lkey]


def _field_kind(slot: str) -> str:
    if slot in _DATE_SLOTS:
        return "date"
    if slot == "pickup_time":
        return "time"
    if slot in _NUMBER_SLOTS:
        return "number"
    if slot in _SELECT_OPTIONS:
        return "select"
    return "text"


def format_slot_display(slot: str, value: Any, lang: str = "eng") -> str:
    """Human-readable representation of a single slot value for UI display / preview."""
    if value in (None, ""):
        return ""
    lkey = lang if lang in ("eng", "hin", "spa") else "eng"
    if slot in _DATE_SLOTS and isinstance(value, str):
        return spoken_date(value, lkey, today=None)
    if slot == "nights" and isinstance(value, int):
        if lkey == "hin":
            return f"{value} रात" if value == 1 else f"{value} रातें"
        if lkey == "spa":
            return f"{value} noche" if value == 1 else f"{value} noches"
        return f"{value} night" if value == 1 else f"{value} nights"
    if slot == "passengers" and isinstance(value, int):
        if lkey == "hin":
            return f"{value} यात्री"
        if lkey == "spa":
            return f"{value} pasajero" if value == 1 else f"{value} pasajeros"
        return f"{value} passenger" if value == 1 else f"{value} passengers"
    if slot == "guests" and isinstance(value, int):
        if lkey == "hin":
            return f"{value} मेहमान"
        if lkey == "spa":
            return f"{value} huésped" if value == 1 else f"{value} huéspedes"
        return f"{value} guest" if value == 1 else f"{value} guests"
    return str(value)


def form_payload(
    state: ConversationState,
    lang: Optional[str] = None,
    today: Optional[date] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build the serialized `form_state` payload for a ConversationState, or None if booking_type is None.
    Increments `state.form_seq` monotonically so the client can drop stale payloads.
    """
    btype = state.booking_type
    if not btype or btype not in BOOKING_SLOT_SCHEMAS:
        return None

    lkey = lang if lang in ("eng", "hin", "spa") else (state.language if state.language in ("eng", "hin", "spa") else "eng")
    _ = today if today is not None else today_for(state)

    schema = BOOKING_SLOT_SCHEMAS[btype]
    required_slots = list(schema["required"])
    optional_slots = list(schema["optional"])
    if btype == "hotel":
        ordered_slots = ["city", "check_in", "check_out", "nights", "guests", "room_type"]
    else:
        ordered_slots = required_slots + optional_slots

    missing = state.get_missing_slots()
    active_slot = missing[0] if missing else None

    state.form_seq += 1
    fields: List[Dict[str, Any]] = []
    for slot in ordered_slots:
        val = state.slots.get(slot)
        is_empty = val in (None, "")
        if is_empty:
            status = "empty"
            raw_val = None
            display = ""
        else:
            raw_val = val
            status = "confirmed" if slot in state.confirmed_slots else "inferred"
            display = format_slot_display(slot, val, lkey)

        err_code = state.last_slot_errors.get(slot)
        err_msg = localized_error_message(err_code, lkey) if err_code else None
        options = list(_SELECT_OPTIONS[slot]) if slot in _SELECT_OPTIONS else None

        fields.append({
            "slot": slot,
            "label": SLOT_LABELS.get(slot, {}).get(lkey, slot.replace("_", " ").title()),
            "value": raw_val,
            "display": display,
            "kind": _field_kind(slot),
            "options": options,
            "status": status,
            "derived": slot in state.derived_slots,
            "required": slot in required_slots,
            "active": slot == active_slot,
            "error": err_msg,
        })

    total_req = len(required_slots)
    done_req = max(0, total_req - len(missing))

    return {
        "type": "form_state",
        "language": lkey,
        "booking_type": btype,
        "title": BOOKING_TITLES.get(btype, {}).get(lkey, f"{btype.title()} booking"),
        "fields": fields,
        "progress": {"done": done_req, "total": total_req},
        "complete": state.is_ready_to_confirm(),
        "seq": state.form_seq,
    }
