"""
Multilingual Intent & Slot Extraction for Saarthi (English, Hindi, Spanish).

Produces structured, Pydantic-validated extraction results with zero extra LLM
calls, supporting incremental multi-turn extraction, explicit corrections, and
strict protection against overwriting slots with null or unverified values.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import re
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator

from backend.dates import (
    _MONTH_NUMBERS,
    _WEEKDAY_NUMBERS,
    normalize_digits,
    resolve_date,
    resolve_date_range,
    resolve_ordinal_with_anchor,
    today_for,
    validate_timezone,
)
from backend.text_utils import detect_language_from_text

if TYPE_CHECKING:
    from backend.conversation_state import ConversationState

IntentType = Literal["booking", "modifying", "confirming", "canceling", "inquiry", "out_of_scope", "unknown"]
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
        "optional": ["pickup_date", "vehicle_type", "passengers"],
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
    "cancel booking", "cancel the booking", "cancel my", "cancel everything",
    "cancel it", "cancel all", "cancel this", "cancel that", "never mind", "nevermind",
    "forget it", "stop booking", "stop it", "stop this",
    "don't book", "dont book", "do not book", "don't want to book", "dont want to book",
    "do not want to book", "not booking", "no booking", "no need to book",
    "drop it", "leave it", "no thanks",
    "रद्द", "कैंसल", "बुक मत", "मत बुक", "बुक नहीं", "नहीं बुक", "रहने दो",
    "cancelar", "anular", "no reservar", "no quiero reservar", "no necesito reservar",
)

_CANCEL_WORD_RE = re.compile(r"(?:^|\s)(?:cancel|stop)(?:\s|[.!?,]|$)", re.IGNORECASE)
_SWITCH_WITH_CANCEL_RE = re.compile(
    r"\b(?:instead|rather|switch|actually|change|modify|instead\s+of)\b|बदल|की\s+जगह|cambiar|en\s+lugar\s+de",
    re.IGNORECASE,
)

_CONFIRM_CUES = frozenset({
    "yes", "yeah", "yep", "correct", "right", "confirm", "confirmed", "ok", "okay",
    "sure", "proceed", "book it", "go ahead", "haan", "ha", "हाँ", "जी", "सही",
    "ठीक है", "sí", "si", "claro", "confirmo", "adelante",
})

_NEGATIVE_CUES = frozenset({
    "no", "nope", "nah", "nahi", "nahin", "नहीं", "ना",
})

_FILLER_WORDS = frozenset({
    "uh", "um", "uhm", "uhh", "umm", "ah", "ahh", "eh", "oh", "hmm", "hm", "mm", "mhm",
    "er", "erm", "huh", "उम्म", "हम्म",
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
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6,
    "सात": 7, "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "panch": 5, "chhah": 6, "chhe": 6,
    "saat": 7, "aath": 8, "nau": 9, "das": 10,
    "uno": 1, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
    "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14,
}

_PROTECTED_PLACES: Tuple[str, ...] = (
    "Rio de Janeiro",
    "Santiago de Chile",
    "Buenos Aires",
    "San Francisco",
    "New Delhi",
    "Navi Mumbai",
)

_NON_PLACE_WORDS = frozenset({
    "a", "an", "the", "it", "this", "that", "here", "there", "me", "you", "my", "your", "our",
    "flight", "flights", "train", "trains", "hotel", "hotels", "cab", "cabs", "taxi",
    "book", "reserve", "confirm", "cancel", "travel", "go", "going", "want", "need",
    "please", "thanks", "yes", "no", "ok", "okay", "today", "tomorrow", "yesterday", "tonight", "now",
    "business", "economy", "sleeper", "sedan", "suv", "mini",
    "attraction", "attractions", "sightseeing", "monument", "monuments", "landmark", "landmarks",
    "place", "places", "location", "locations", "destination", "origin", "pickup", "dropoff",
    "option", "options", "price", "cost", "ticket", "tickets", "details", "detail",
    "info", "information", "idea", "sure", "know", "anything", "something", "nothing",
    "somewhere", "anywhere", "everything", "help", "reason", "way", "time", "date", "day", "days",
    "night", "nights", "week", "weeks", "weekend",
    "wait", "second", "minute", "fine", "good", "nice", "best", "cheap", "cheapest",
    "uh", "um", "uhm", "uhh", "umm", "ah", "ahh", "eh", "oh", "hmm", "hm", "mm", "mhm", "er", "erm",
    "pues", "bueno", "acha", "achha", "अच्छा", "हम्म", "cambiar", "destino",
    "fast", "fastest", "nearest", "closest", "nearby", "around", "tourist", "tourists",
    "some", "any", "what", "which", "where", "when", "how", "why", "who", "dont", "don't",
    "for", "from", "till", "until", "del", "desde", "al", "para", "hasta", "de", "la",
    "हाँ", "नहीं", "जी", "कृपया", "बुक", "कैब", "टैक्सी", "होटल", "ट्रेन", "फ़्लाइट", "फ्लाइट",
    "उड़ान", "चाहिए", "जाना", "आज", "कल", "परसों", "अभी", "तुरंत", "जगह", "आकर्षण", "जानकारी",
    "रात", "रातें", "हफ्ता", "हफ्ते", "सप्ताह", "दिन", "तक", "से", "को",
    "raat", "raatein", "hafta", "hafte", "din",
    "sí", "si", "por favor", "gracias", "reservar", "vuelo", "tren", "hotel", "taxi",
    "hoy", "mañana", "manana", "pasado", "ahora", "quiero", "necesito", "ir",
    "atracción", "atracciones", "lugar", "ubicación", "noche", "noches", "semana", "semanas", "día", "días",
    *_MONTH_NUMBERS.keys(),
    *_WEEKDAY_NUMBERS.keys(),
    *_WORD_NUMBERS.keys(),
})

# Tokens that invalidate an entire phrase as a place name if present anywhere inside it
_STRONG_NON_PLACE_TOKENS = frozenset({
    "attraction", "attractions", "sightseeing", "monument", "monuments", "landmark", "landmarks",
    "option", "options", "price", "cost", "ticket", "tickets", "details", "detail",
    "info", "information", "anything", "something", "nothing", "somewhere", "anywhere",
    "everything", "don't", "dont", "know", "location", "locations", "destination", "origin",
    "pickup", "dropoff", "आकर्षण", "जानकारी", "atracción", "atracciones", "ubicación",
    "hello", "hi", "hey", "thanks", "namaste", "नमस्ते", "कैसे", "हो", "आप", "क्या",
    "hola", "gracias", "cómo", "como", "estás", "estas",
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
    source: Literal["regex", "llm"] = "regex"
    confirmed_override: Optional[bool] = None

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
    is_negative: bool = False
    is_filler_or_backchannel: bool = False
    target_modification_slot: Optional[str] = None
    pending_date_range: Optional[Tuple[str, str]] = None
    rejected_date_range: Optional[Dict[str, str]] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


def normalize_booking_type(raw: Optional[str]) -> Optional[BookingType]:
    if not raw:
        return None
    return BOOKING_TYPE_ALIASES.get(raw.strip().lower())


_PLACE_SPLIT_WORDS_ALT = "|".join(
    sorted(
        {
            "on", "for", "at", "tomorrow", "today", "yesterday", "tonight", "now", "immediately",
            "next", "this", "from", "till", "until", "by", "with", "please", "instead", "actually",
            "arriving", "departing", "returning", "landing", "leaving", "staying", "checking",
            "del", "desde", "al", "para", "hasta", "de la", "en", "el", "la",
            "mañana", "manana", "pasado mañana", "hoy", "ahora",
            "के लिए", "को", "तक", "में", "पर", "से", "जाना", "चाहिए", "आज", "कल", "परसों", "अभी", "तुरंत", "कर दो",
            "night", "nights", "week", "weeks", "weekend", "noche", "noches", "semana", "semanas",
            "रात", "रातें", "हफ्ता", "हफ्ते", "सप्ताह", "दिन", "raat", "hafte", "din",
            *_MONTH_NUMBERS.keys(),
            *_WEEKDAY_NUMBERS.keys(),
            *_WORD_NUMBERS.keys(),
        },
        key=len,
        reverse=True,
    )
)


_MONTH_REGEX_ALT_OR_UNIT = "|".join(
    sorted(
        {
            "night", "nights", "day", "days", "week", "weeks",
            "noche", "noches", "semana", "semanas", "día", "días", "dias",
            "रात", "रातें", "हफ्ता", "हफ्ते", "सप्ताह", "दिन", "raat", "hafte", "din",
            "people", "passengers", "persons", "guests", "adults",
            "al", "to", "till", "until", "से", "se",
            *_MONTH_NUMBERS.keys(),
        },
        key=len,
        reverse=True,
    )
)


def _clean_place(raw: str) -> str:
    """Trim leading/trailing connectors, date/duration/number words, while preserving protected multi-word cities."""
    text = (raw or "").strip()
    if not text:
        return ""

    # Protect multi-word city names containing connectors like "de"/"San"/"New"
    tokens_map: Dict[str, str] = {}
    masked = text
    for idx, city in enumerate(_PROTECTED_PLACES):
        pat = re.compile(rf"(?<![A-Za-z\u0900-\u097F]){re.escape(city)}(?![A-Za-z\u0900-\u097F])", re.IGNORECASE)
        if pat.search(masked):
            marker = f"__PROTECTED_{idx}__"
            tokens_map[marker] = city
            masked = pat.sub(marker, masked)

    masked = re.sub(
        r"^(?:the|a|an|el|la|los|las|del|de\s+la|desde|al|para|hasta|for|from|till|until|"
        r"मुझे|हमें|मैं|हम|कृपया|mujhe|hame|hum|main|"
        r"uh|um|uhm|uhh|umm|hmm|hm|हम्म|उम्म|pues|bueno|acha|achha|अच्छा|"
        r"(?:(?:आज|कल|परसों|सुबह|शाम|दोपहर|रात|aaj|kal|parso|subah|shaam|sham)\s+)*"
        r"\d{1,2}(?::\d{2})?\s*(?:बजे|baje|am|pm))\s+",
        "",
        masked.strip(),
        flags=re.IGNORECASE,
    )
    masked = re.sub(
        r"^(?:मुझे|हमें|मैं|हम|कृपया|mujhe|hame|hum|main|आज|कल|परसों|सुबह|शाम|दोपहर|रात|aaj|kal|parso|subah|shaam|sham)\s+",
        "",
        masked.strip(),
        flags=re.IGNORECASE,
    )
    masked = re.split(
        rf"(?:\s+|(?<![A-Za-z0-9_\u0900-\u097F]))(?:\d{{4}}-\d{{2}}-\d{{2}}|in\s+\d+|\d+(?:st|nd|rd|th)(?![A-Za-z0-9_])|\d+\s+(?:{_MONTH_REGEX_ALT_OR_UNIT})|{_PLACE_SPLIT_WORDS_ALT})(?![A-Za-z0-9_\u0900-\u097F])",
        masked,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    masked = re.sub(
        r"^(?:the|a|an|el|la|los|las|del|de\s+la|desde|al|para|hasta|for|from|till|until|"
        r"uh|um|uhm|uhh|umm|hmm|hm|हम्म|उम्म|pues|bueno|acha|achha|अच्छा)\s+",
        "",
        masked.strip(),
        flags=re.IGNORECASE,
    )
    masked = re.sub(r"[.,!?;:]+$", "", masked).strip()

    for marker, canonical in tokens_map.items():
        masked = masked.replace(marker, canonical)
    return masked


def _verify_place(candidate: str) -> Optional[str]:
    """Validate an extracted location string; returns None if empty, date/time, ordinal, or non-place noise."""
    cleaned = _clean_place(candidate)
    if not cleaned or len(cleaned) < 2 or cleaned.isdigit():
        return None
    for city in _PROTECTED_PLACES:
        if cleaned.lower() == city.lower():
            return city
    # Reject ISO dates, times, ordinals, or strings without any letters
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", cleaned) or re.fullmatch(r"\d{1,2}(?::\d{2})?\s*(?:am|pm)?", cleaned.lower()):
        return None
    if re.fullmatch(r"\d+(?:st|nd|rd|th)", cleaned.lower()):
        return None
    if not re.search(r"[A-Za-z\u0900-\u097F]", cleaned):
        return None
    lower = cleaned.lower()
    if lower in _NON_PLACE_WORDS or lower.startswith(_NON_PLACE_PREFIXES):
        return None
    words = re.findall(r"[\w\u0900-\u097F']+", lower)
    if not words or all(w in _NON_PLACE_WORDS or re.fullmatch(r"\d+(?:st|nd|rd|th)", w) for w in words):
        return None
    if any(w in _STRONG_NON_PLACE_TOKENS for w in words):
        return None
    return cleaned


def _parse_int_token(token: str, min_val: int = 1, max_val: int = 99) -> Optional[int]:
    t = token.strip().lower()
    if t.isdigit():
        val = int(t)
        return val if min_val <= val <= max_val else None
    val = _WORD_NUMBERS.get(t)
    if val is not None and min_val <= val <= max_val:
        return val
    return None


def _parse_24h_time(raw: str, lower: str) -> Optional[str]:
    """Parse EN/HI/ES clock times into 24-hour 'HH:MM' format."""
    norm_raw = normalize_digits(raw)
    norm_lower = norm_raw.lower()

    m_ampm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", norm_lower)
    if m_ampm:
        hour = int(m_ampm.group(1))
        minute = int(m_ampm.group(2) or 0)
        ampm = m_ampm.group(3)
        if 1 <= hour <= 12 and 0 <= minute <= 59:
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            return f"{hour:02d}:{minute:02d}"

    m_24 = re.search(r"\b(\d{1,2}):(\d{2})\b", norm_lower)
    if m_24:
        hour = int(m_24.group(1))
        minute = int(m_24.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"

    m_es = re.search(
        r"\ba\s+las\s+(\d{1,2})(?::(\d{2}))?(?:\s+de\s+la\s+(mañana|manana|tarde|noche|madrugada))?\b",
        norm_lower,
    )
    if m_es:
        hour = int(m_es.group(1))
        minute = int(m_es.group(2) or 0)
        period = m_es.group(3) or ""
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            if period in ("tarde", "noche") and 1 <= hour <= 11:
                hour += 12
            elif not period and 1 <= hour <= 7:
                hour += 12
            return f"{hour:02d}:{minute:02d}"

    m_hi = re.search(
        r"(?:(सुबह|शाम|दोपहर|रात|subah|shaam|sham|dopahar|raat)\s+)?(\d{1,2})(?::(\d{2}))?\s*(?:बजे|baje)",
        norm_lower,
    )
    if m_hi:
        period = m_hi.group(1) or ""
        hour = int(m_hi.group(2))
        minute = int(m_hi.group(3) or 0)
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            if period in ("शाम", "रात", "shaam", "sham", "raat") and 1 <= hour <= 11:
                hour += 12
            elif period in ("दोपहर", "dopahar") and 1 <= hour <= 4:
                hour += 12
            elif not period and 1 <= hour <= 7:
                hour += 12
            return f"{hour:02d}:{minute:02d}"

    return None


class IntentSlotExtractor:
    """Zero-LLM multilingual intent & slot extractor for English, Hindi, and Spanish."""

    @classmethod
    def extract(
        cls,
        text: str,
        state: Optional["ConversationState"] = None,
        language: Optional[str] = None,
        today: Optional[date] = None,
        now: Optional[datetime] = None,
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

        eff_today = today if today is not None else today_for(state)
        lower = raw.lower()
        words = set(re.findall(r"[\w\u0900-\u097F]+", lower))

        # 1. Detect booking type (prefer explicit utterance keyword, else preserve active state)
        explicit_type = cls._detect_booking_type(lower)
        # Keep comparative/advisory questions (e.g. "cheap vs expensive hotels?") as inquiries
        # rather than locking a booking type when no booking verb is present.
        if (
            explicit_type
            and not words.intersection(_BOOKING_VERBS)
            and cls._is_mode_inquiry_question(lower, words)
        ):
            explicit_type = None
        active_type = explicit_type or (state.booking_type if state else None)

        # 2. Detect intent signals (canceling, correction, confirmation, negative, inquiry)
        has_cancel_cue = any(cue in lower for cue in _CANCEL_CUES) or bool(_CANCEL_WORD_RE.search(lower))
        has_switch_cue = bool(_SWITCH_WITH_CANCEL_RE.search(lower))
        is_canceling = has_cancel_cue and not (explicit_type and has_switch_cue)
        if is_canceling:
            explicit_type = None
            active_type = state.booking_type if state else None
        is_correction = (not is_canceling) and any(cue in lower for cue in _CORRECTION_CUES)
        is_negative = bool(words.intersection(_NEGATIVE_CUES))
        is_confirmation = bool(words.intersection(_CONFIRM_CUES)) and not is_correction and not is_canceling and not is_negative

        # 3. Extract raw candidate slots using multilingual patterns + incremental missing-slot context
        range_meta: Dict[str, Any] = {}
        updates = cls._extract_slot_updates(
            raw=raw,
            lower=lower,
            lang=detected_lang,
            booking_type=active_type,
            state=state,
            is_correction=is_correction,
            is_confirmation=is_confirmation,
            is_canceling=is_canceling,
            today=eff_today,
            now=now,
            range_meta=range_meta,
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
        pending_range = range_meta.get("pending_date_range")
        rejected_range = range_meta.get("rejected_date_range")
        word_list = re.findall(r"[\w\u0900-\u097F]+", lower)
        is_filler_only = bool(word_list) and all(w in _FILLER_WORDS for w in word_list)
        is_filler_or_backchannel = (
            not valid_updates
            and not is_correction
            and not is_canceling
            and not explicit_type
            and not pending_range
            and not rejected_range
            and (is_filler_only or is_confirmation)
        )
        if is_canceling:
            intent: IntentType = "canceling"
        elif is_correction:
            intent = "modifying"
        elif is_confirmation and active_type:
            intent = "confirming"
        elif explicit_type or valid_updates or pending_range or rejected_range or (active_type and has_booking_verb):
            intent = "booking"
        elif words.intersection(_INQUIRY_GREETINGS) or "?" in raw or "¿" in raw or cls._is_mode_inquiry_question(lower, words):
            intent = "inquiry"
        else:
            intent = "unknown"

        overall_conf = 0.92 if (explicit_type or valid_updates or pending_range) else (0.85 if intent != "unknown" else 0.4)

        return ExtractionResult(
            intent=intent,
            language=detected_lang,
            booking_type=explicit_type,
            slots=valid_slots,
            slot_updates=valid_updates,
            corrections=corrections,
            is_confirmation=is_confirmation,
            is_correction=is_correction,
            is_negative=is_negative,
            is_filler_or_backchannel=is_filler_or_backchannel,
            target_modification_slot=target_mod_slot,
            pending_date_range=pending_range,
            rejected_date_range=rejected_range,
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
    def _is_mode_inquiry_question(lower_text: str, words: set[str]) -> bool:
        """
        Return True when an utterance mentioning travel modes during an active booking is a
        comparative/general question (e.g. 'which is cheaper, train or flight?') rather than
        a booking/switch request.
        """
        if words & (_BOOKING_VERBS | {"switch", "actually", "instead", "change", "modify", "update", "cambiar", "बदल", "बदलो"}):
            return False
        return bool(
            "?" in lower_text
            or "¿" in lower_text
            or words & {
                "cheaper", "cheapest", "cheap", "expensive", "costly", "better", "best", "worse",
                "worst", "good", "worth", "faster", "fastest", "cost", "price", "prices", "compare",
                "comparison", "difference", "tradeoff", "tradeoffs", "pros", "cons", "option",
                "options", "recommend", "recommendation", "suggest", "suggestion", "advice",
                "advise", "vs", "versus", "budget", "luxury", "comfort", "comfortable", "safe",
                "safety", "reliable", "which", "what", "how", "why", "should", "would",
                "क्या", "सस्ता", "सस्ती", "महंगा", "महंगी", "बेहतर", "अच्छा", "अच्छी", "कैसा", "कैसी",
                "विकल्प", "सुझाव", "फायदा", "नुकसान", "कौन",
                "qué", "cuál", "cual", "barato", "barata", "caro", "cara", "económico", "mejor",
                "precio", "opciones", "recomienda", "ventajas", "desventajas", "conviene",
            }
            or "trade-off" in lower_text
            or "trade off" in lower_text
            or "vale la pena" in lower_text
        )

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
        today: Optional[date] = None,
        now: Optional[datetime] = None,
        range_meta: Optional[Dict[str, Any]] = None,
    ) -> List[ExtractedSlotUpdate]:
        if is_canceling:
            return []

        eff_today = today if today is not None else today_for(state)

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

        # ---- A00. Date-Range Patterns (checked BEFORE single-date and route patterns!) ----
        pending_slot: Optional[str] = None
        if state is not None:
            pending_slot = (
                getattr(state, "last_question_slot", None)
                or getattr(state, "pending_modification_slot", None)
            )
            if not pending_slot:
                missing_now = state.get_missing_slots()
                if missing_now:
                    pending_slot = missing_now[0]
        allow_monthless = (booking_type == "hotel") or (
            pending_slot in ("date", "check_in", "check_out", "return_date")
        )
        matched_range = resolve_date_range(raw, today=eff_today, lang=lang, allow_monthless=allow_monthless)
        raw_for_places = raw
        if matched_range is not None:
            # Consume matched span so range text never leaks into place extraction
            raw_for_places = re.sub(
                r"\s+",
                " ",
                (raw[: matched_range.span_start] + " " + raw[matched_range.span_end :]).strip(),
            )
            if booking_type == "hotel":
                if matched_range.end_iso <= matched_range.start_iso:
                    if range_meta is not None:
                        range_meta["rejected_date_range"] = {
                            "slot": "check_out",
                            "value": matched_range.end_iso,
                            "code": "checkout_before_checkin",
                            "reason": "Check-out date must be after check-in date.",
                        }
                else:
                    _add("check_in", matched_range.start_iso, 0.95, corr=is_correction)
                    _add("check_out", matched_range.end_iso, 0.95, corr=is_correction)
            elif booking_type in ("flight", "train"):
                if matched_range.end_iso < matched_range.start_iso:
                    if range_meta is not None:
                        range_meta["rejected_date_range"] = {
                            "slot": "return_date",
                            "value": matched_range.end_iso,
                            "code": "return_before_departure",
                            "reason": "Return date cannot be earlier than departure date.",
                        }
                else:
                    _add("date", matched_range.start_iso, 0.95, corr=is_correction)
                    _add("return_date", matched_range.end_iso, 0.95, corr=is_correction)
            elif booking_type == "cab":
                _add("pickup_time", matched_range.start_iso, 0.9, corr=is_correction)
            else:
                if matched_range.end_iso < matched_range.start_iso:
                    if range_meta is not None:
                        range_meta["rejected_date_range"] = {
                            "slot": "return_date",
                            "value": matched_range.end_iso,
                            "code": "return_before_departure",
                            "reason": "End date cannot be earlier than start date.",
                        }
                elif range_meta is not None:
                    range_meta["pending_date_range"] = (matched_range.start_iso, matched_range.end_iso)

        # ---- A0. Explicit Location-Change Patterns (before route "from X to Y"!) ----
        if is_correction and raw_for_places:
            # Pattern: "change/update/switch [the] [slot] from <old> to <new>"
            m_change_from_to = re.search(
                r"\b(?:change|update|switch|modify)\s+(?:the\s+|my\s+)?"
                r"(?:(origin|pickup|pick-up|destination|dropoff|drop-off|city|location|place|it)\s+)?"
                r"from\s+([A-Za-z0-9\s'-]{2,35}?)\s+to\s+([A-Za-z0-9\s'-]{2,35})",
                raw_for_places,
                re.IGNORECASE,
            )
            # Pattern: "replace <old> with <new>"
            m_replace_with = re.search(
                r"\breplace\s+([A-Za-z0-9\s'-]{2,35}?)\s+with\s+([A-Za-z0-9\s'-]{2,35})",
                raw_for_places,
                re.IGNORECASE,
            )
            # Pattern: "instead of <old>, [use/make it/to/from] <new>"
            m_instead_of = re.search(
                r"\binstead\s+of\s+([A-Za-z0-9\s'-]{2,35}?)(?:,|\s+(?:make it|use|to|from|in))\s*([A-Za-z0-9\s'-]{2,35})",
                raw_for_places,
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

        # ---- A. Multilingual Route / Location Extraction (runs on raw_for_places) ----
        # 1) English: "from <A> to <B>"
        m_en_route = re.search(
            r"\bfrom\s+([A-Za-z0-9\s'-]{2,40}?)\s+to\s+([A-Za-z0-9\s'-]{2,40})",
            raw_for_places,
            re.IGNORECASE,
        )
        # 2) Spanish: "de/desde <A> a/al/hasta <B>"
        m_es_route = re.search(
            r"\b(?:desde|de)\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9\s'-]{2,35}?)\s+(?:hasta|al|a)\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9\s'-]{2,35})",
            raw_for_places,
            re.IGNORECASE,
        )
        # 3) Hindi / Hinglish: "<A> से <B>" or "<A> se <B>" (multi-word location allowed before से)
        m_hi_route = re.search(
            r"([\u0900-\u097FA-Za-z0-9\s'-]{2,40}?)\s+(?:से|se)\s+([\u0900-\u097FA-Za-z0-9'-]{2,30})",
            raw_for_places,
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
        elif raw_for_places:
            # Explicit single-side English/Spanish/Hindi markers
            m_from = re.search(r"\b(?:from|desde)\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9\s'-]{2,40})", raw_for_places, re.IGNORECASE)
            if m_from:
                o_val = _verify_place(m_from.group(1))
                if o_val:
                    _add(origin_key, o_val, 0.9)

            m_hi_from = re.search(r"([\u0900-\u097FA-Za-z0-9'-]{2,30})\s+(?:से|se)(?:\s|$|[.,!?])", raw_for_places, re.IGNORECASE)
            if m_hi_from and origin_key not in updates:
                o_val = _verify_place(m_hi_from.group(1))
                if o_val:
                    _add(origin_key, o_val, 0.9)

            # Corrections: "change destination to X", "make it X", "not X, Y", "en lugar de X, Y"
            m_not_replace = re.search(
                r"(?:\bnot|नहीं)\s+([^,]{2,40}),\s*(?:make it\s+)?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ\u0900-\u097F0-9\s'-]{2,35})",
                raw_for_places,
                re.IGNORECASE,
            )
            m_corr_dest = re.search(
                r"(?:\b(?:mejor\s+)?(?:cambiar|cambio)\s+(?:destino|ciudad|location|city|destination)\s+(?:a|para|to)\s+|"
                r"\b(?:destination|dropoff|drop|city|location|going|fly|flying|destino|ciudad)\s+(?:to|in|as|a|para)?|"
                r"\b(?:change|update|switch)(?:\s+(?:it|the\s+location|the\s+city|the\s+destination|the\s+dropoff))?\s+to\b|"
                r"\b(?:make it|switch to|instead(?:\s+of\s+[\w\s'-]+)?|mejor(?:\s+a|\s+para)?|en lugar de\s+[\wÁÉÍÓÚÜÑáéíóúüñ\s'-]+,?|"
                r"की जगह))\s*([A-Za-zÁÉÍÓÚÜÑáéíóúüñ\u0900-\u097F0-9\s'-]{2,35})",
                raw_for_places,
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
                raw_for_places,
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
                        raw_for_places,
                        re.IGNORECASE,
                    )
                    if m_city:
                        c_val = _verify_place(m_city.group(1))
                        if c_val:
                            _add("city", c_val, 0.9)
                    m_hi_city = re.search(r"([\u0900-\u097FA-Za-z'-]{2,30})\s+(?:में|mein)(?:\s|$|[.,!?])", raw_for_places, re.IGNORECASE)
                    if m_hi_city and "city" not in updates:
                        c_val = _verify_place(m_hi_city.group(1))
                        if c_val:
                            _add("city", c_val, 0.9)
                else:
                    to_preps = r"(?:a|para|hasta)" if lang == "spa" else r"to"
                    # Avoid treating "date to <X>" / "time to <X>" / "nights to <X>" as a destination
                    non_loc_target = bool(
                        re.search(
                            r"\b(?:date|time|check-?in|check-?out|nights?|passengers?|guests?|class)\s+(?:to|a|para)\b",
                            raw_for_places.lower(),
                        )
                    )
                    if not non_loc_target:
                        m_to = re.search(
                            rf"(?:^|\s){to_preps}\s+"
                            r"(?!(?:book|reserve|go|fly|travel|get|take|find|confirm|cancel|ir|reservar|viajar)\b)"
                            r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9\s'-]{1,40})",
                            raw_for_places,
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
                    raw_for_places,
                    re.IGNORECASE,
                )
                if m_hi_dest:
                    d_val = _verify_place(m_hi_dest.group(1))
                    if d_val:
                        _add(dest_key, d_val, 0.9)

        # ---- B. Single Date & Time Extraction (EN / HI / ES; skipped if range matched or pending slot is numeric) ----
        is_bare_numeric_reply = False
        if state is not None and pending_slot in ("nights", "passengers", "guests"):
            stripped_num = re.sub(r"^(?:no|nope|nahi|nahin|नहीं|ना)[\s,]+", "", lower.strip())
            num_toks = re.findall(r"[\w\u0900-\u097F]+", normalize_digits(stripped_num))
            if len(num_toks) == 1 and _parse_int_token(num_toks[0]) is not None:
                is_bare_numeric_reply = True

        if matched_range is None and not is_bare_numeric_reply and (range_meta is None or "rejected_date_range" not in range_meta):
            target_date_slot = date_key
            if booking_type == "hotel":
                if re.search(r"\b(?:check[\s-]?out|checkout|salida)\b|चेक[\s-]?आउट", lower):
                    target_date_slot = "check_out"
                elif re.search(r"\b(?:check[\s-]?in|checkin|entrada)\b|चेक[\s-]?इन", lower):
                    target_date_slot = "check_in"
                elif pending_slot in ("check_in", "check_out") and not re.search(r"\b(?:check[\s-]?in|check[\s-]?out)\b", lower):
                    target_date_slot = pending_slot
                elif is_correction and state is not None and "check_out" in state.slots and "check_in" in state.slots:
                    target_date_slot = "check_out"
            elif booking_type in ("flight", "train"):
                if re.search(r"\b(?:return|returning|regreso|vuelta)\b|वापसी|लौट", lower):
                    target_date_slot = "return_date"
                elif pending_slot in ("date", "return_date"):
                    target_date_slot = pending_slot

            if target_date_slot == "pickup_time":
                parsed_24h = _parse_24h_time(raw, lower)
                iso_pdate = resolve_date(raw, today=eff_today, lang=lang)
                if parsed_24h:
                    _add("pickup_time", parsed_24h, 0.94, corr=is_correction)
                    if iso_pdate:
                        _add("pickup_date", iso_pdate, 0.92, corr=is_correction)
                    else:
                        tz_name = validate_timezone(getattr(state, "tz", None) if state else None)
                        eff_now = now if now is not None else datetime.now(ZoneInfo(tz_name))
                        hh, mm = (int(p) for p in parsed_24h.split(":"))
                        implied_date = (
                            eff_today + timedelta(days=1)
                            if (hh, mm) <= (eff_now.hour, eff_now.minute)
                            else eff_today
                        )
                        _add("pickup_date", implied_date.isoformat(), 0.9, corr=is_correction)
                elif iso_pdate:
                    _add("pickup_date", iso_pdate, 0.92, corr=is_correction)
                else:
                    m_rel_now = re.search(r"(?:^|\b|\s)(now|immediately|ahora|अभी|तुरंत)(?:\b|\s|$)", lower)
                    if m_rel_now:
                        _add("pickup_time", m_rel_now.group(1).strip(), 0.92, corr=is_correction)
            elif booking_type is not None or is_correction:
                iso_date = resolve_date(raw, today=eff_today, lang=lang)
                if iso_date is None and (
                    (state is not None and (state.slots.get("check_in") or state.slots.get("date") or state.slots.get("check_out")))
                    or pending_slot in ("date", "check_in", "check_out", "return_date")
                    or target_date_slot in ("check_out", "return_date")
                ):
                    anchor_str = None
                    if state is not None:
                        anchor_str = state.slots.get("check_in") or state.slots.get("date") or state.slots.get("check_out")
                    anchor_dt = None
                    if isinstance(anchor_str, str):
                        try:
                            anchor_dt = date.fromisoformat(anchor_str)
                        except ValueError:
                            anchor_dt = None
                    iso_date = resolve_ordinal_with_anchor(raw, today=eff_today, anchor=anchor_dt)

                if iso_date:
                    _add(target_date_slot, iso_date, 0.92, corr=is_correction)
                else:
                    m_bad_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", lower)
                    if m_bad_iso:
                        _add(target_date_slot, m_bad_iso.group(1), 0.92, corr=is_correction)

        # ---- C. Duration Phrases -> Nights (Hotel only) ----
        if booking_type == "hotel":
            norm_dur = normalize_digits(lower)
            num_alt = "|".join(sorted((re.escape(k) for k in _WORD_NUMBERS.keys()), key=len, reverse=True))
            nights_val: Optional[int] = None

            if re.search(r"\blong\s+weekend\b", norm_dur):
                nights_val = 3
            elif re.search(r"(?:^|\b)(?:(?:un\s+)?fin\s+de\s+semana|weekend)(?:\b|$)|वीकेंड", norm_dur):
                nights_val = 2
            else:
                m_one_week = re.search(
                    r"(?:^|\s)(?:a|an|one|una|un|एक|ek)\s+(?:week|semana|हफ्ते|हफ्ता|सप्ताह|hafte|hafta|saptah)(?=\s|$|[.,!?])",
                    norm_dur,
                )
                if m_one_week:
                    nights_val = 7
                else:
                    m_weeks = re.search(
                        rf"(?:^|\s)(\d+|{num_alt})\s+(?:weeks?|semanas?|हफ्ते|हफ्ता|सप्ताह|hafte|hafta|saptah)(?=\s|$|[.,!?])",
                        norm_dur,
                    )
                    if m_weeks:
                        w_num = _parse_int_token(m_weeks.group(1))
                        if w_num is not None:
                            nights_val = w_num * 7

            if nights_val is None:
                # Guard against "day after tomorrow"
                dur_text = re.sub(r"\bday\s+after\s+tomorrow\b", "", norm_dur)
                m_nights = re.search(
                    rf"(?:^|\s)(\d+|{num_alt})\s+(?:nights?|days?|रातें?|रात|दिन|raat|raatein|din|noches?|días?|dias)(?=\s|$|[.,!?])",
                    dur_text,
                )
                if m_nights:
                    n_val = _parse_int_token(m_nights.group(1), min_val=0, max_val=999)
                    if n_val is not None:
                        nights_val = n_val

            if nights_val is not None:
                _add("nights", nights_val, 0.95, corr=is_correction)

        # ---- D. Passengers / Guests ----
        m_pax = re.search(
            r"(?:^|\b|\s)(\d+|one|two|three|four|five|six|एक|दो|तीन|चार|पांच|पाँच|uno|dos|tres|cuatro|cinco)\s+"
            r"(?:passengers?|travelers?|travellers?|people|persons?|guests?|adults?|यात्री|लोग|मेहमान|logo|logon|pasajeros?|personas?|huéspedes?)(?:\b|\s|$)",
            lower,
        )
        if m_pax:
            p_val = _parse_int_token(m_pax.group(1), min_val=0, max_val=999)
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
                        tokens = re.findall(r"[\w\u0900-\u097F]+", normalize_digits(lower))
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

            target_followup = getattr(state, "last_question_slot", None)
            if not target_followup:
                missing = state.get_missing_slots()
                target_followup = missing[0] if missing else None

            if target_followup and not updates:
                if target_followup in ("nights", "passengers", "guests"):
                    stripped_num = re.sub(
                        r"^(?:no|nope|nahi|nahin|नहीं|ना|uh|um|uhm|uhh|umm|hmm|hm|हम्म|उम्म|pues|acha|अच्छा)[\s,]+",
                        "",
                        lower.strip(),
                    )
                    tokens = re.findall(r"[\w\u0900-\u097F]+", normalize_digits(stripped_num))
                    if len(tokens) == 1:
                        num_val = _parse_int_token(tokens[0])
                        if num_val is not None:
                            is_neg_replace = stripped_num != lower.strip()
                            _add(target_followup, num_val, 0.88, corr=is_neg_replace)
                elif target_followup in ("origin", "destination", "city", "pickup", "dropoff"):
                    # Accept a clean standalone location reply (1-4 words, not a question or conversational filler)
                    first_word = re.split(r"\s+", lower.strip())[0] if lower.strip() else ""
                    if "?" not in raw and len(raw.split()) <= 4 and first_word not in _FOLLOWUP_NON_PLACE_STARTERS:
                        place = _verify_place(raw)
                        if place:
                            _add(target_followup, place, 0.85)

        return list(updates.values())
