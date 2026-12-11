"""
Multilingual Intent & Slot Extraction for Saarthi (English, Hindi, Spanish).

Produces structured, Pydantic-validated extraction results with zero extra LLM
calls, supporting incremental multi-turn extraction, explicit corrections, and
strict protection against overwriting slots with null or unverified values.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from backend.text_utils import detect_language_from_text

if TYPE_CHECKING:
    from backend.conversation_state import ConversationState

IntentType = Literal["booking", "modifying", "confirming", "canceling", "inquiry", "unknown"]
LanguageCode = Literal["eng", "hin", "spa"]
BookingType = Literal["flight", "train", "hotel", "cab"]

BOOKING_TYPE_ALIASES: Dict[str, BookingType] = {
    "flight": "flight",
    "flights": "flight",
    "air": "flight",
    "plane": "flight",
    "train": "train",
    "trains": "train",
    "rail": "train",
    "railway": "train",
    "hotel": "hotel",
    "hotels": "hotel",
    "room": "hotel",
    "stay": "hotel",
    "cab": "cab",
    "cabs": "cab",
    "taxi": "cab",
    "car": "cab",
}

BOOKING_SLOT_SCHEMAS: Dict[BookingType, Dict[str, List[str]]] = {
    "flight": {
        "required": ["origin", "destination", "date"],
        "optional": ["passengers", "cabin_class", "return_date"],
    },
    "train": {
        "required": ["origin", "destination", "date"],
        "optional": ["passengers", "travel_class"],
    },
    "hotel": {
        "required": ["city", "check_in", "nights"],
        "optional": ["check_out", "guests", "room_type"],
    },
    "cab": {
        "required": ["pickup", "dropoff", "pickup_time"],
        "optional": ["vehicle_type", "passengers"],
    },
}

_BOOKING_KEYWORDS: Dict[BookingType, tuple[str, ...]] = {
    "flight": ("flight", "flights", "fly", "airline", "airlines", "फ़्लाइट", "फ्लाइट", "उड़ान", "vuelo", "vuelos", "avión"),
    "train": ("train", "trains", "rail", "railway", "shatabdi", "rajdhani", "ट्रेन", "गाड़ी", "रेल", "tren", "trenes"),
    "hotel": ("hotel", "hotels", "resort", "stay", "nights", "night", "check-in", "होटल", "कमरा", "habita", "habitación", "noches", "noche"),
    "cab": ("cab", "cabs", "taxi", "uber", "ola", "pickup", "कैब", "टैक्सी", "auto"),
}

_CORRECTION_CUES = (
    "actually", "change", "update", "modify", "instead", "make it", "correct",
    "not ", "rather", "switch", "replace", "wrong", "बदल", "की जगह", "नहीं",
    "mejor", "cambiar", "cambia", "en lugar de", "sino",
)

_CANCEL_CUES = (
    "cancel booking", "cancel the booking", "cancel my", "never mind", "nevermind",
    "forget it", "stop booking", "रद्द", "कैंसल", "cancelar", "anular",
)

_CONFIRM_CUES = frozenset({
    "yes", "yeah", "yep", "correct", "right", "confirm", "confirmed", "ok", "okay",
    "sure", "proceed", "book it", "go ahead", "haan", "ha", "हाँ", "जी", "सही",
    "sí", "si", "claro", "confirmo", "adelante",
})

_BOOKING_VERBS = frozenset({
    "book", "reserve", "find", "search", "need", "want", "looking",
    "बुक", "चाहिए", "जाना", "खोजें", "reservar", "reserva", "buscar", "quiero", "necesito",
})

_INQUIRY_GREETINGS = frozenset({
    "hi", "hello", "hey", "namaste", "namaskar", "hola", "help",
    "नमस्ते", "नमस्कार", "मदद", "ayuda", "buenos días", "buenas tardes",
})

_WORD_NUMBERS: Dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6,
    "uno": 1, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
}

_NON_PLACE_WORDS = frozenset({
    "a", "an", "the", "it", "this", "that", "here", "there", "me", "you", "my", "your", "our",
    "flight", "flights", "train", "trains", "hotel", "hotels", "cab", "cabs", "taxi",
    "book", "reserve", "confirm", "cancel", "travel", "go", "going", "want", "need",
    "please", "thanks", "yes", "no", "ok", "okay", "today", "tomorrow", "tonight", "now",
    "business", "economy", "sleeper", "sedan", "suv", "mini",
    "attraction", "attractions", "sightseeing", "monument", "monuments", "landmark", "landmarks",
    "place", "places", "location", "locations", "destination", "origin", "pickup", "dropoff",
    "option", "options", "price", "cost", "ticket", "tickets", "details", "detail",
    "info", "information", "idea", "sure", "know", "anything", "something", "nothing",
    "somewhere", "anywhere", "everything", "help", "reason", "way", "time", "date", "day",
    "wait", "second", "minute", "fine", "good", "nice", "best", "cheap", "cheapest",
    "fast", "fastest", "nearest", "closest", "nearby", "around", "tourist", "tourists",
    "some", "any", "what", "which", "where", "when", "how", "why", "who", "dont", "don't",
    "हाँ", "नहीं", "जी", "कृपया", "बुक", "कैब", "टैक्सी", "होटल", "ट्रेन", "फ़्लाइट", "फ्लाइट",
    "उड़ान", "चाहिए", "जाना", "आज", "कल", "परसों", "अभी", "तुरंत", "जगह", "आकर्षण", "जानकारी",
    "sí", "si", "por favor", "gracias", "reservar", "vuelo", "tren", "hotel", "taxi",
    "hoy", "mañana", "ahora", "quiero", "necesito", "ir", "atracción", "atracciones", "lugar", "ubicación",
})

# Tokens that invalidate an entire phrase as a place name if present anywhere inside it
_STRONG_NON_PLACE_TOKENS = frozenset({
    "attraction", "attractions", "sightseeing", "monument", "monuments", "landmark", "landmarks",
    "option", "options", "price", "cost", "ticket", "tickets", "details", "detail",
    "info", "information", "anything", "something", "nothing", "somewhere", "anywhere",
    "everything", "don't", "dont", "know", "location", "locations", "destination", "origin",
    "pickup", "dropoff", "आकर्षण", "जानकारी", "atracción", "atracciones", "ubicación",
})

_NON_PLACE_PREFIXES = (
    "what ", "which ", "where ", "who ", "when ", "how ", "why ", "tell ", "show ",
    "find ", "check ", "give ", "is ", "are ", "do ", "does ", "can ", "could ",
    "would ", "should ", "i ", "i'm ", "im ", "don't ", "dont ", "not ", "no ",
    "wait ", "any ", "some ", "near ", "around ", "see ", "visit ",
)

_FOLLOWUP_NON_PLACE_STARTERS = frozenset({
    "what", "which", "where", "who", "when", "how", "why", "is", "are", "do", "does",
    "can", "could", "would", "should", "tell", "show", "find", "check", "give",
    "i", "we", "you", "wait", "no", "not", "maybe", "probably", "actually",
    "change", "update", "replace", "switch", "modify",
})

_CLASS_MAP: Dict[str, str] = {
    "economy": "economy",
    "economic": "economy",
    "económica": "economy",
    "economica": "economy",
    "इकोनॉमी": "economy",
    "business": "business",
    "ejecutiva": "business",
    "negocios": "business",
    "बिजनेस": "business",
    "first class": "first class",
    "primera clase": "first class",
    "ac": "ac",
    "एसी": "ac",
    "sleeper": "sleeper",
    "स्लीपर": "sleeper",
    "sedan": "sedan",
    "sedán": "sedan",
    "सेडान": "sedan",
    "suv": "suv",
    "एसयूवी": "suv",
    "mini": "mini",
}


class ExtractedSlotUpdate(BaseModel):
    """Single validated slot candidate extracted from a user utterance."""

    slot: str
    value: Any
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    verified: bool = True
    is_correction: bool = False

    @field_validator("slot")
    @classmethod
    def _validate_slot_name(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("slot name cannot be empty")
        return clean

    @field_validator("value")
    @classmethod
    def _validate_value_not_null(cls, v: Any) -> Any:
        if v is None:
            raise ValueError("slot value cannot be null")
        if isinstance(v, str) and not v.strip():
            raise ValueError("slot value cannot be empty")
        return v.strip() if isinstance(v, str) else v


class SlotCorrection(BaseModel):
    """Structured record of a correction to a previously collected slot."""

    slot: str
    old_value: Any = None
    new_value: Any


class ExtractionResult(BaseModel):
    """Validated structured output produced by IntentSlotExtractor."""

    intent: IntentType = "unknown"
    language: LanguageCode = "eng"
    booking_type: Optional[BookingType] = None
    slots: Dict[str, Any] = Field(default_factory=dict)
    slot_updates: List[ExtractedSlotUpdate] = Field(default_factory=list)
    corrections: List[SlotCorrection] = Field(default_factory=list)
    is_confirmation: bool = False
    is_correction: bool = False
    target_modification_slot: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


def normalize_booking_type(raw: Optional[str]) -> Optional[BookingType]:
    if not raw:
        return None
    return BOOKING_TYPE_ALIASES.get(raw.strip().lower())


def _clean_place(raw: str) -> str:
    """Trim trailing date/time/connector words from a location phrase."""
    cleaned = re.split(
        r"(?:\s+|\b)(?:on|for|at|tomorrow|today|tonight|now|immediately|next|this|from|by|with|please|instead|actually|"
        r"in\s+\d+|के लिए|को|तक|में|पर|से|जाना|चाहिए|आज|कल|परसों|अभी|तुरंत|कर दो|"
        r"para|por|el|la|en|mañana|pasado mañana|hoy|ahora)(?:\b|\s|$)",
        raw.strip(),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = re.sub(r"^(?:the|a|an|el|la|los|las)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[.,!?;:]+$", "", cleaned).strip()
    return cleaned


def _verify_place(candidate: str) -> Optional[str]:
    """Validate an extracted location string; returns None if empty, date/time, or non-place noise."""
    cleaned = _clean_place(candidate)
    if not cleaned or len(cleaned) < 2 or cleaned.isdigit():
        return None
    # Reject ISO dates, times, or strings without any letters (e.g. "2026-12-30", "14:00")
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", cleaned) or re.fullmatch(r"\d{1,2}(?::\d{2})?\s*(?:am|pm)?", cleaned.lower()):
        return None
    if not re.search(r"[A-Za-z\u0900-\u097F]", cleaned):
        return None
    lower = cleaned.lower()
    if lower in _NON_PLACE_WORDS or lower.startswith(_NON_PLACE_PREFIXES):
        return None
    words = re.findall(r"[\w\u0900-\u097F']+", lower)
    if not words or all(w in _NON_PLACE_WORDS for w in words):
        return None
    if any(w in _STRONG_NON_PLACE_TOKENS for w in words):
        return None
    return cleaned


def _parse_int_token(token: str) -> Optional[int]:
    t = token.strip().lower()
    if t.isdigit():
        val = int(t)
        return val if 1 <= val <= 99 else None
    return _WORD_NUMBERS.get(t)


class IntentSlotExtractor:
    """Zero-LLM multilingual intent & slot extractor for English, Hindi, and Spanish."""

    @classmethod
    def extract(
        cls,
        text: str,
        state: Optional["ConversationState"] = None,
        language: Optional[str] = None,
    ) -> ExtractionResult:
        """Extract and validate intent, language, booking type, slots, and corrections."""
        raw = (text or "").strip()
        default_lang = state.language if state else "eng"
        is_fresh = state is None or (state.last_extraction is None and state.active_intent == "idle" and not state.slots)
        detected_lang = cls._normalize_lang(
            language or detect_language_from_text(raw, default_language=default_lang, min_margin=1 if is_fresh else 2)
        )
        if not raw:
            return ExtractionResult(intent="unknown", language=detected_lang, confidence=0.0)

        lower = raw.lower()
        words = set(re.findall(r"[\w\u0900-\u097F]+", lower))

        # 1. Detect booking type (prefer explicit utterance keyword, else preserve active state)
        explicit_type = cls._detect_booking_type(lower)
        active_type = explicit_type or (state.booking_type if state else None)

        # 2. Detect intent signals (canceling, correction, confirmation, inquiry)
        is_canceling = any(cue in lower for cue in _CANCEL_CUES) and not explicit_type
        is_correction = any(cue in lower for cue in _CORRECTION_CUES)
        is_confirmation = bool(words.intersection(_CONFIRM_CUES)) and not is_correction and not is_canceling

        # 3. Extract raw candidate slots using multilingual patterns + incremental missing-slot context
        updates = cls._extract_slot_updates(
            raw=raw,
            lower=lower,
            lang=detected_lang,
            booking_type=active_type,
            state=state,
            is_correction=is_correction,
            is_confirmation=is_confirmation,
            is_canceling=is_canceling,
        )

        # Validate updates and ensure null/unverified entries are excluded
        valid_updates: List[ExtractedSlotUpdate] = []
        valid_slots: Dict[str, Any] = {}
        corrections: List[SlotCorrection] = []
        existing_slots = state.get_collected_slots() if state else {}

        for upd in updates:
            if not upd.verified or upd.confidence < 0.5:
                continue
            # Filter out slots invalid for the active booking type if known
            if active_type:
                schema = BOOKING_SLOT_SCHEMAS[active_type]
                if upd.slot not in schema["required"] and upd.slot not in schema["optional"]:
                    continue

            prev_val = existing_slots.get(upd.slot)
            if prev_val is not None and prev_val != upd.value and is_correction:
                upd.is_correction = True
                corrections.append(SlotCorrection(slot=upd.slot, old_value=prev_val, new_value=upd.value))

            valid_updates.append(upd)
            valid_slots[upd.slot] = upd.value

        # 4. Classify high-level intent & detect slot-modification target if no value given yet
        target_mod_slot: Optional[str] = None
        if is_correction and not valid_updates:
            target_mod_slot = cls._detect_target_modification_slot(lower, active_type)

        has_booking_verb = bool(words.intersection(_BOOKING_VERBS))
        if is_canceling:
            intent: IntentType = "canceling"
        elif is_correction:
            intent = "modifying"
        elif is_confirmation and active_type:
            intent = "confirming"
        elif explicit_type or valid_updates or (active_type and has_booking_verb):
            intent = "booking"
        elif words.intersection(_INQUIRY_GREETINGS) or "?" in raw:
            intent = "inquiry"
        else:
            intent = "unknown"

        overall_conf = 0.92 if (explicit_type or valid_updates) else (0.85 if intent != "unknown" else 0.4)

        return ExtractionResult(
            intent=intent,
            language=detected_lang,
            booking_type=explicit_type,
            slots=valid_slots,
            slot_updates=valid_updates,
            corrections=corrections,
            is_confirmation=is_confirmation,
            is_correction=is_correction,
            target_modification_slot=target_mod_slot,
            confidence=overall_conf,
        )

    @staticmethod
    def _detect_target_modification_slot(lower: str, booking_type: Optional[BookingType]) -> Optional[str]:
        origin_key = "pickup" if booking_type == "cab" else "origin"
        dest_key = "dropoff" if booking_type == "cab" else ("city" if booking_type == "hotel" else "destination")
        date_key = "pickup_time" if booking_type == "cab" else ("check_in" if booking_type == "hotel" else "date")

        if any(k in lower for k in ("origin", "pickup", "pick up", "pick-up", "departure", "from where", "origen")):
            return origin_key
        if any(k in lower for k in ("destination", "dropoff", "drop off", "drop-off", "city", "destino", "ciudad")):
            return dest_key
        if any(k in lower for k in ("date", "time", "when", "check-in", "checkin", "तारीख", "समय", "fecha", "hora")):
            return date_key
        if any(k in lower for k in ("location", "place", "route", "stop", "जगह", "स्थान", "ubicaci", "lugar")):
            return "location"
        return None

    @staticmethod
    def _normalize_lang(lang: str) -> LanguageCode:
        if lang in ("hin", "hi"):
            return "hin"
        if lang in ("spa", "es"):
            return "spa"
        return "eng"

    @staticmethod
    def _detect_booking_type(lower_text: str) -> Optional[BookingType]:
        tokens = set(re.findall(r"[\w\u0900-\u097F-]+", lower_text))
        for btype, keywords in _BOOKING_KEYWORDS.items():
            for kw in keywords:
                if kw in tokens or kw in lower_text:
                    return btype
        return None

    @classmethod
    def _extract_slot_updates(
        cls,
        raw: str,
        lower: str,
        lang: LanguageCode,
        booking_type: Optional[BookingType],
        state: Optional["ConversationState"],
        is_correction: bool,
        is_confirmation: bool,
        is_canceling: bool,
    ) -> List[ExtractedSlotUpdate]:
        if is_canceling:
            return []

        updates: Dict[str, ExtractedSlotUpdate] = {}
        origin_key = "pickup" if booking_type == "cab" else "origin"
        dest_key = "dropoff" if booking_type == "cab" else ("city" if booking_type == "hotel" else "destination")
        date_key = "pickup_time" if booking_type == "cab" else ("check_in" if booking_type == "hotel" else "date")

        def _add(slot: str, value: Any, confidence: float = 0.9, corr: bool = False) -> None:
            if value is None or (isinstance(value, str) and not value.strip()):
                return
            updates[slot] = ExtractedSlotUpdate(
                slot=slot,
                value=value,
                confidence=confidence,
                verified=True,
                is_correction=corr,
            )

        def _resolve_slot_by_old_phrase(old_phrase: str, default_slot: str) -> str:
            if state is not None and old_phrase:
                old_l = old_phrase.strip().lower()
                for s_key, s_val in state.get_collected_slots().items():
                    if isinstance(s_val, str) and s_val.lower() in old_l:
                        return s_key
            return default_slot

        # ---- A0. Explicit Location-Change Patterns (before route "from X to Y"!) ----
        if is_correction:
            # Pattern: "change/update/switch [the] [slot] from <old> to <new>"
            m_change_from_to = re.search(
                r"\b(?:change|update|switch|modify)\s+(?:the\s+|my\s+)?"
                r"(?:(origin|pickup|pick-up|destination|dropoff|drop-off|city|location|place|it)\s+)?"
                r"from\s+([A-Za-z0-9\s'-]{2,35}?)\s+to\s+([A-Za-z0-9\s'-]{2,35})",
                raw,
                re.IGNORECASE,
            )
            # Pattern: "replace <old> with <new>"
            m_replace_with = re.search(
                r"\breplace\s+([A-Za-z0-9\s'-]{2,35}?)\s+with\s+([A-Za-z0-9\s'-]{2,35})",
                raw,
                re.IGNORECASE,
            )
            # Pattern: "instead of <old>, [use/make it/to/from] <new>"
            m_instead_of = re.search(
                r"\binstead\s+of\s+([A-Za-z0-9\s'-]{2,35}?)(?:,|\s+(?:make it|use|to|from|in))\s*([A-Za-z0-9\s'-]{2,35})",
                raw,
                re.IGNORECASE,
            )

            if m_change_from_to:
                slot_hint = (m_change_from_to.group(1) or "").lower()
                old_val = m_change_from_to.group(2)
                new_val = _verify_place(m_change_from_to.group(3))
                if new_val:
                    if slot_hint in ("origin", "pickup", "pick-up"):
                        target = origin_key
                    elif slot_hint in ("destination", "dropoff", "drop-off", "city"):
                        target = dest_key
                    else:
                        target = _resolve_slot_by_old_phrase(old_val, dest_key)
                    _add(target, new_val, 0.95, corr=True)
                    return list(updates.values())
            elif m_replace_with:
                new_val = _verify_place(m_replace_with.group(2))
                if new_val:
                    target = _resolve_slot_by_old_phrase(m_replace_with.group(1), dest_key)
                    _add(target, new_val, 0.94, corr=True)
                    return list(updates.values())
            elif m_instead_of:
                new_val = _verify_place(m_instead_of.group(2))
                if new_val:
                    target = _resolve_slot_by_old_phrase(m_instead_of.group(1), dest_key)
                    _add(target, new_val, 0.94, corr=True)
                    return list(updates.values())

        # ---- A. Multilingual Route / Location Extraction ----
        # 1) English: "from <A> to <B>"
        m_en_route = re.search(
            r"\bfrom\s+([A-Za-z0-9\s'-]{2,40}?)\s+to\s+([A-Za-z0-9\s'-]{2,40})",
            raw,
            re.IGNORECASE,
        )
        # 2) Spanish: "de/desde <A> a/hasta <B>"
        m_es_route = re.search(
            r"\b(?:desde|de)\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9\s'-]{2,35}?)\s+(?:hasta|a)\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9\s'-]{2,35})",
            raw,
            re.IGNORECASE,
        )
        # 3) Hindi / Hinglish: "<A> से <B>" or "<A> se <B>"
        m_hi_route = re.search(
            r"([\u0900-\u097FA-Za-z0-9'-]{2,30})\s+(?:से|se)\s+([\u0900-\u097FA-Za-z0-9'-]{2,30})",
            raw,
            re.IGNORECASE,
        )

        if m_en_route:
            o_val = _verify_place(m_en_route.group(1))
            d_val = _verify_place(m_en_route.group(2))
            if o_val:
                _add(origin_key, o_val, 0.95)
            if d_val and booking_type != "hotel":
                _add(dest_key, d_val, 0.95)
        elif m_es_route:
            o_val = _verify_place(m_es_route.group(1))
            d_val = _verify_place(m_es_route.group(2))
            if o_val:
                _add(origin_key, o_val, 0.95)
            if d_val and booking_type != "hotel":
                _add(dest_key, d_val, 0.95)
        elif m_hi_route:
            o_val = _verify_place(m_hi_route.group(1))
            d_val = _verify_place(m_hi_route.group(2))
            if o_val:
                _add(origin_key, o_val, 0.95)
            if d_val and booking_type != "hotel":
                _add(dest_key, d_val, 0.95)
        else:
            # Explicit single-side English/Spanish/Hindi markers
            m_from = re.search(r"\b(?:from|desde)\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9\s'-]{2,40})", raw, re.IGNORECASE)
            if m_from:
                o_val = _verify_place(m_from.group(1))
                if o_val:
                    _add(origin_key, o_val, 0.9)

            m_hi_from = re.search(r"([\u0900-\u097FA-Za-z0-9'-]{2,30})\s+(?:से|se)(?:\s|$|[.,!?])", raw, re.IGNORECASE)
            if m_hi_from and origin_key not in updates:
                o_val = _verify_place(m_hi_from.group(1))
                if o_val:
                    _add(origin_key, o_val, 0.9)

            # Corrections: "change destination to X", "make it X", "not X, Y", "en lugar de X, Y"
            m_not_replace = re.search(
                r"(?:\bnot|नहीं)\s+([^,]{2,40}),\s*(?:make it\s+)?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ\u0900-\u097F0-9\s'-]{2,35})",
                raw,
                re.IGNORECASE,
            )
            m_corr_dest = re.search(
                r"(?:\b(?:destination|dropoff|drop|city|location|going|fly|flying|destino|ciudad)\s+(?:to|in|as|a|para)?|"
                r"\b(?:change|update|switch)(?:\s+(?:it|the\s+location|the\s+city|the\s+destination|the\s+dropoff))?\s+to\b|"
                r"\b(?:make it|switch to|instead(?:\s+of\s+[\w\s'-]+)?|mejor(?:\s+a|\s+para)?|en lugar de\s+[\wÁÉÍÓÚÜÑáéíóúüñ\s'-]+,?|"
                r"की जगह))\s*([A-Za-zÁÉÍÓÚÜÑáéíóúüñ\u0900-\u097F0-9\s'-]{2,35})",
                raw,
                re.IGNORECASE,
            )
            if m_not_replace and is_correction:
                old_phrase = m_not_replace.group(1).strip().lower()
                new_val = _verify_place(m_not_replace.group(2))
                if new_val:
                    target_slot = dest_key
                    if state is not None:
                        for s_key, s_val in state.get_collected_slots().items():
                            if isinstance(s_val, str) and s_val.lower() in old_phrase:
                                target_slot = s_key
                                break
                    _add(target_slot, new_val, 0.94, corr=True)
            elif m_corr_dest and is_correction:
                d_val = _verify_place(m_corr_dest.group(1))
                if d_val:
                    _add(dest_key, d_val, 0.92, corr=True)

            m_corr_origin = re.search(
                r"\b(?:pickup|origin|origen)\s+(?:to|from|at|is|a|en)?\s*([A-Za-zÁÉÍÓÚÜÑáéíóúüñ\u0900-\u097F0-9\s'-]{2,35})",
                raw,
                re.IGNORECASE,
            )
            if m_corr_origin and (is_correction or origin_key not in updates):
                o_val = _verify_place(m_corr_origin.group(1))
                if o_val:
                    _add(origin_key, o_val, 0.92, corr=is_correction)

            # Standard destination/city patterns if not yet found
            if dest_key not in updates:
                if booking_type == "hotel":
                    m_city = re.search(
                        r"\b(?:in|at|to|en)\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ\s'-]{1,35})",
                        raw,
                        re.IGNORECASE,
                    )
                    if m_city:
                        c_val = _verify_place(m_city.group(1))
                        if c_val:
                            _add("city", c_val, 0.9)
                    m_hi_city = re.search(r"([\u0900-\u097FA-Za-z'-]{2,30})\s+में(?:\s|$|[.,!?])", raw)
                    if m_hi_city and "city" not in updates:
                        c_val = _verify_place(m_hi_city.group(1))
                        if c_val:
                            _add("city", c_val, 0.9)
                else:
                    to_preps = r"(?:a|para|hasta)" if lang == "spa" else r"to"
                    # Avoid treating "date to <X>" / "time to <X>" / "nights to <X>" as a destination
                    non_loc_target = bool(
                        re.search(r"\b(?:date|time|check-?in|check-?out|nights?|passengers?|guests?|class)\s+(?:to|a|para)\b", lower)
                    )
                    if not non_loc_target:
                        m_to = re.search(
                            rf"(?:^|\s){to_preps}\s+"
                            r"(?!(?:book|reserve|go|fly|travel|get|take|find|confirm|cancel|ir|reservar|viajar)\b)"
                            r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9\s'-]{1,40})",
                            raw,
                            re.IGNORECASE,
                        )
                        if m_to:
                            d_val = _verify_place(m_to.group(1))
                            if d_val:
                                _add(dest_key, d_val, 0.9)

            # Hindi "<City> के लिए" or "<City> जाना है" (skip for hotels where "के लिए" follows nights)
            if booking_type != "hotel" and dest_key not in updates:
                m_hi_dest = re.search(
                    r"([\u0900-\u097FA-Za-z0-9'-]{2,30})\s+(?:के\s+लिए|ke\s+liye|जाना\s+है|तक)",
                    raw,
                    re.IGNORECASE,
                )
                if m_hi_dest:
                    d_val = _verify_place(m_hi_dest.group(1))
                    if d_val:
                        _add(dest_key, d_val, 0.9)

        # ---- B. Date & Time Extraction (EN / HI / ES) ----
        m_time = re.search(r"\b(?:at\s+|a\s+las\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm)|a\s+las\s+\d{1,2}(?::\d{2})?)\b", lower)
        m_hi_time = re.search(r"(\d{1,2}(?::\d{2})?\s*बजे)", raw)
        m_iso_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", lower)
        m_month_date = re.search(
            r"\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?|"
            r"\d{1,2}(?:st|nd|rd|th)?\s+(?:de\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)[a-z]*)\b",
            lower,
        )
        m_rel_date = re.search(
            r"(?:^|\b|\s)(today|tomorrow|tonight|now|immediately|"
            r"next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
            r"pasado\s+mañana|mañana|hoy|ahora|"
            r"(?:el\s+)?(?:lunes|martes|miércoles|miercoles|jueves|viernes|sábado|sabado|domingo)|"
            r"परसों|कल|आज|अभी|तुरंत|kal|aaj|parso|सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)(?:\b|\s|$)",
            lower,
        )

        date_parts: List[str] = []
        if m_iso_date:
            date_parts.append(m_iso_date.group(1))
        elif m_month_date:
            date_parts.append(m_month_date.group(1))
        elif m_rel_date:
            date_parts.append(m_rel_date.group(1).strip())
        if m_time:
            date_parts.append(m_time.group(1).strip())
        elif m_hi_time:
            date_parts.append(m_hi_time.group(1).strip())

        if date_parts:
            _add(date_key, " ".join(date_parts), 0.92, corr=is_correction)

        # ---- C. Nights (Hotel) ----
        m_nights = re.search(
            r"(?:^|\b|\s)(\d+|one|two|three|four|five|six|एक|दो|तीन|चार|पांच|पाँच|uno|dos|tres|cuatro|cinco)\s+(?:nights?|रातें?|रात|noches?)(?:\b|\s|$)",
            lower,
        )
        if m_nights:
            n_val = _parse_int_token(m_nights.group(1))
            if n_val is not None:
                _add("nights", n_val, 0.95, corr=is_correction)

        # ---- D. Passengers / Guests ----
        m_pax = re.search(
            r"(?:^|\b|\s)(\d+|one|two|three|four|five|six|एक|दो|तीन|चार|पांच|पाँच|uno|dos|tres|cuatro|cinco)\s+"
            r"(?:passengers?|people|persons?|guests?|adults?|यात्री|लोग|मेहमान|pasajeros?|personas?|huéspedes?)(?:\b|\s|$)",
            lower,
        )
        if m_pax:
            p_val = _parse_int_token(m_pax.group(1))
            if p_val is not None:
                _add("guests" if booking_type == "hotel" else "passengers", p_val, 0.95, corr=is_correction)

        # ---- E. Cabin / Travel Class / Vehicle Type ----
        m_class = re.search(
            r"(?:^|\b|\s)(economy|economic|económica|economica|इकोनॉमी|business|ejecutiva|negocios|बिजनेस|"
            r"first class|primera clase|ac|एसी|sleeper|स्लीपर|sedan|sedán|सेडान|suv|एसयूवी|mini)(?:\b|\s|$)",
            lower,
        )
        if m_class:
            cls_val = _CLASS_MAP.get(m_class.group(1).strip())
            if cls_val:
                if booking_type == "cab":
                    _add("vehicle_type", cls_val, 0.9, corr=is_correction)
                elif booking_type == "train":
                    _add("travel_class", cls_val, 0.9, corr=is_correction)
                elif booking_type == "flight":
                    _add("cabin_class", cls_val, 0.9, corr=is_correction)

        # ---- F. Incremental Single-Slot & Pending-Modification Follow-Up ----
        if state is not None and booking_type and not is_confirmation:
            pending_mod = getattr(state, "pending_modification_slot", None)
            if pending_mod and pending_mod != "location":
                if pending_mod in updates:
                    updates[pending_mod].is_correction = True
                elif not updates:
                    if pending_mod in ("nights", "passengers", "guests"):
                        tokens = re.findall(r"[\w\u0900-\u097F]+", lower)
                        if len(tokens) == 1:
                            num_val = _parse_int_token(tokens[0])
                            if num_val is not None:
                                _add(pending_mod, num_val, 0.88, corr=True)
                    elif pending_mod in ("origin", "destination", "city", "pickup", "dropoff"):
                        first_word = re.split(r"\s+", lower.strip())[0] if lower.strip() else ""
                        if "?" not in raw and len(raw.split()) <= 4 and first_word not in _FOLLOWUP_NON_PLACE_STARTERS:
                            place = _verify_place(raw)
                            if place:
                                _add(pending_mod, place, 0.85, corr=True)

            missing = state.get_missing_slots()
            if missing and not updates:
                next_slot = missing[0]
                if next_slot in ("nights", "passengers", "guests"):
                    tokens = re.findall(r"[\w\u0900-\u097F]+", lower)
                    if len(tokens) == 1:
                        num_val = _parse_int_token(tokens[0])
                        if num_val is not None:
                            _add(next_slot, num_val, 0.85)
                elif next_slot in ("origin", "destination", "city", "pickup", "dropoff"):
                    # Accept a clean standalone location reply (1-4 words, not a question or conversational filler)
                    first_word = re.split(r"\s+", lower.strip())[0] if lower.strip() else ""
                    if "?" not in raw and len(raw.split()) <= 4 and first_word not in _FOLLOWUP_NON_PLACE_STARTERS:
                        place = _verify_place(raw)
                        if place:
                            _add(next_slot, place, 0.8)

        return list(updates.values())
