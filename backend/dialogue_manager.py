"""
Deterministic Dialogue Manager for Saarthi.

Uses ConversationState as the single source of truth to:
  1. Determine the next missing mandatory booking slot.
  2. Ask strictly one question at a time.
  3. Never ask for information already collected.
  4. Skip optional fields unless necessary.
  5. Detect when booking information is complete.
  6. Handle intent changes without losing relevant state.
  7. Support flights, trains, hotels, and cabs across English, Hindi, and Spanish.

Zero additional LLM calls are made by this module.
"""

from __future__ import annotations

from datetime import date
import re
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from backend.conversation_state import ConversationState
from backend.dates import spoken_date, spoken_date_range, today_for
from backend.extraction import BOOKING_SLOT_SCHEMAS, BookingType

if TYPE_CHECKING:
    from backend.conversation_state import Session

DialogueActionType = Literal[
    "clarify_booking_type",
    "resolve_conflict",
    "report_validation_error",
    "answer_then_return",
    "ask_slot",
    "confirm_booking",
    "complete_booking",
    "handle_cancellation",
    "greet_or_assist",
]

DialogueModeType = Literal["templated", "llm_phrase", "verbatim"]

_ACTION_MODE_MAP: Dict[str, DialogueModeType] = {
    "ask_slot": "llm_phrase",
    "answer_then_return": "llm_phrase",
    "greet_or_assist": "llm_phrase",
    "confirm_booking": "verbatim",
    "complete_booking": "verbatim",
    "report_validation_error": "verbatim",
    "resolve_conflict": "verbatim",
    "handle_cancellation": "verbatim",
    "clarify_booking_type": "verbatim",
}

_DATE_SLOT_NAMES = frozenset({"date", "check_in", "check_out", "return_date", "pickup_date"})

_OFFSCRIPT_QUESTION_RE = re.compile(
    r"(?:\?|¿|\b(?:what|which|when|where|who|whom|whose|why|how|can|could|would|should|do|does|did|is|are|will|"
    r"cheaper|cheapest|cheap|expensive|costly|better|best|worse|worst|good|worth|faster|fastest|"
    r"compare|comparison|difference|tradeoff|tradeoffs|pros|cons|option|options|recommend|recommendation|"
    r"suggest|suggestion|advice|advise|vs|versus|budget|luxury|comfort|comfortable|safe|safety|reliable|"
    r"price|prices|cost|luggage|baggage|weather|meals|wifi|"
    r"kya|kaise|kaisa|kaisi|kaun|kaunsa|kab|kahan|kitna|kitne|sasta|sasti|mehenga|mehnga|accha|achha|"
    r"qué|que|cuál|cual|cuáles|cuales|cómo|como|cuándo|cuando|dónde|donde|quién|quien|por\s+qué|cuánto|cuanto|"
    r"barato|barata|caro|cara|económico|mejor|precio|precios|equipaje|opciones|recomienda|ventajas|desventajas)\b|"
    r"trade[-\s]off|vale\s+la\s+pena|"
    r"(?:क्या|कैसे|कैसा|कैसी|कब|कहाँ|कहां|कौन|कौनसा|कौनसी|कितना|कितने|कितनी|सस्ता|सस्ती|महंगा|महंगी|बेहतर|अच्छा|अच्छी|सुझाव|विकल्प|फायदा|नुकसान|किराया|सामान))",
    re.IGNORECASE,
)

_CHITCHAT_RE = re.compile(
    r"(?:\b(?:hello|hi|hey|good morning|good evening|thanks|thank you|how are you|who are you|namaste|dhanyavad|shukriya|"
    r"hola|gracias|buenos\s+d[ií]as|buenas\s+tardes)\b|(?:नमस्ते|धन्यवाद|शुक्रिया|आप\s+कैसे))",
    re.IGNORECASE,
)

# Single, localized question per mandatory (booking_type, slot, language)
_SLOT_QUESTIONS: Dict[str, Dict[str, Dict[str, str]]] = {
    "flight": {
        "origin": {
            "eng": "Which city are you flying from?",
            "hin": "आप किस शहर से उड़ान भरना चाहते हैं?",
            "spa": "¿Desde qué ciudad desea volar?",
        },
        "destination": {
            "eng": "Where would you like to fly to?",
            "hin": "आप किस शहर के लिए उड़ान बुक करना चाहते हैं?",
            "spa": "¿A qué destino desea volar?",
        },
        "date": {
            "eng": "What date would you like to travel?",
            "hin": "आप किस तारीख को यात्रा करना चाहते हैं?",
            "spa": "¿En qué fecha desea viajar?",
        },
    },
    "train": {
        "origin": {
            "eng": "Which station or city are you departing from?",
            "hin": "आप किस स्टेशन या शहर से ट्रेन पकड़ना चाहते हैं?",
            "spa": "¿Desde qué estación o ciudad sale su tren?",
        },
        "destination": {
            "eng": "Which destination are you taking the train to?",
            "hin": "आप ट्रेन से कहाँ जाना चाहते हैं?",
            "spa": "¿A qué destino viaja en tren?",
        },
        "date": {
            "eng": "What date would you like to travel?",
            "hin": "आप किस तारीख को यात्रा करना चाहते हैं?",
            "spa": "¿Para qué fecha desea el tren?",
        },
    },
    "hotel": {
        "city": {
            "eng": "Which city do you need the hotel in?",
            "hin": "आपको किस शहर में होटल चाहिए?",
            "spa": "¿En qué ciudad necesita el hotel?",
        },
        "check_in": {
            "eng": "What is your check-in date?",
            "hin": "आपकी चेक-इन की तारीख क्या है?",
            "spa": "¿Cuál es su fecha de entrada?",
        },
        "nights": {
            "eng": "How many nights will you be staying?",
            "hin": "आप कितने रातों के लिए रुकेंगे?",
            "spa": "¿Cuántas noches se hospedará?",
        },
    },
    "cab": {
        "pickup": {
            "eng": "Where should the cab pick you up from?",
            "hin": "कैब आपको कहाँ से पिकअप करे?",
            "spa": "¿Dónde debe recogerlo el taxi?",
        },
        "dropoff": {
            "eng": "Where would you like the cab to drop you?",
            "hin": "आपको कैब से कहाँ जाना है?",
            "spa": "¿Cuál es su destino?",
        },
        "pickup_time": {
            "eng": "When do you need the cab pickup?",
            "hin": "आपको कैब किस समय चाहिए?",
            "spa": "¿A qué hora necesita el taxi?",
        },
    },
}

_GENERAL_PROMPTS: Dict[str, Dict[str, str]] = {
    "clarify_booking_type": {
        "eng": "Would you like to book a flight, train, hotel, or cab?",
        "hin": "क्या आप फ़्लाइट, ट्रेन, होटल या कैब बुक करना चाहते हैं?",
        "spa": "¿Desea reservar un vuelo, tren, hotel o taxi?",
    },
    "handle_cancellation": {
        "eng": "I have cancelled your current booking request. How else can I help?",
        "hin": "मैंने आपकी मौजूदा बुकिंग रद्द कर दी है। मैं और क्या मदद कर सकता हूँ?",
        "spa": "He cancelado su solicitud actual. ¿En qué más puedo ayudarle?",
    },
}

_VALIDATION_PROMPTS: Dict[str, Dict[str, str]] = {
    "checkout_before_checkin": {
        "eng": "Check-out has to be after check-in. Which date should it be?",
        "hin": "चेक-आउट की तारीख चेक-इन के बाद होनी चाहिए। आप किस तारीख को चेक-आउट करेंगे?",
        "spa": "La fecha de salida debe ser posterior a la entrada. ¿Qué fecha prefiere?",
    },
    "return_before_departure": {
        "eng": "Return date cannot be before departure. Which return date would you like?",
        "hin": "वापसी की तारीख जाने की तारीख से पहले नहीं हो सकती। आप किस तारीख को लौटेंगे?",
        "spa": "La fecha de regreso no puede ser anterior a la ida. ¿Qué fecha prefiere?",
    },
    "date_in_past": {
        "eng": "That date has already passed. Which upcoming date would you like?",
        "hin": "यह तारीख बीत चुकी है। आप आने वाली कौन-सी तारीख चाहेंगे?",
        "spa": "Esa fecha ya pasó. ¿Qué fecha futura prefiere?",
    },
    "invalid_date": {
        "eng": "I couldn't recognize a valid calendar date there. Which date would you like?",
        "hin": "यह तारीख सही नहीं लग रही है। आप कौन-सी तारीख चाहेंगे?",
        "spa": "No reconocí una fecha válida. ¿Qué fecha prefiere?",
    },
    "invalid_count": {
        "eng": "That number is out of range. How many should I put down?",
        "hin": "यह संख्या सही नहीं लग रही है। कृपया सही संख्या बताएं?",
        "spa": "Ese número no es válido. ¿Cuántos debo anotar?",
    },
    "same_origin_destination": {
        "eng": "Origin and destination cannot be the same. Which destination would you like?",
        "hin": "शुरुआती शहर और गंतव्य एक नहीं हो सकते। आप कहाँ जाना चाहते हैं?",
        "spa": "El origen y el destino no pueden ser iguales. ¿Cuál es su destino?",
    },
    "unknown_place_format": {
        "eng": "I didn't catch a valid city or place name. Which place should I put?",
        "hin": "मुझे जगह का सही नाम नहीं मिला। कृपया शहर या स्थान का नाम बताएं?",
        "spa": "No capté un nombre de lugar válido. ¿Qué ciudad o lugar prefiere?",
    },
}

_SLOT_EXAMPLES: Dict[str, Dict[str, str]] = {
    "check_in": {"eng": "12 December", "hin": "12 दिसंबर", "spa": "12 de diciembre"},
    "check_out": {"eng": "15 December", "hin": "15 दिसंबर", "spa": "15 de diciembre"},
    "date": {"eng": "12 December", "hin": "12 दिसंबर", "spa": "12 de diciembre"},
    "return_date": {"eng": "15 December", "hin": "15 दिसंबर", "spa": "15 de diciembre"},
    "city": {"eng": "Goa", "hin": "गोवा", "spa": "Madrid"},
    "origin": {"eng": "Delhi", "hin": "दिल्ली", "spa": "Madrid"},
    "destination": {"eng": "Mumbai", "hin": "मुंबई", "spa": "Barcelona"},
    "pickup": {"eng": "Connaught Place", "hin": "कनॉट प्लेस", "spa": "Atocha"},
    "dropoff": {"eng": "Delhi Airport", "hin": "दिल्ली एयरपोर्ट", "spa": "el aeropuerto"},
    "pickup_time": {"eng": "5 pm", "hin": "शाम 5 बजे", "spa": "las 5"},
    "nights": {"eng": "3 nights", "hin": "3 रातें", "spa": "3 noches"},
    "passengers": {"eng": "2 passengers", "hin": "2 यात्री", "spa": "2 pasajeros"},
    "guests": {"eng": "2 guests", "hin": "2 मेहमान", "spa": "2 huéspedes"},
}


class DialogueDecision(BaseModel):
    """Structured deterministic output produced by DialogueManager."""

    action: DialogueActionType
    language: str = "eng"
    booking_type: Optional[BookingType] = None
    target_slot: Optional[str] = None
    question: Optional[str] = None
    is_complete: bool = False
    ready_to_book: bool = False
    missing_mandatory_slots: List[str] = Field(default_factory=list)
    collected_slots: Dict[str, Any] = Field(default_factory=dict)
    skipped_optional_slots: List[str] = Field(default_factory=list)
    captured: List[Tuple[str, Any]] = Field(default_factory=list)
    derived: List[str] = Field(default_factory=list)
    question_slot: Optional[str] = None
    return_question: Optional[str] = None
    skip_ack: bool = False
    mode: DialogueModeType = "templated"
    directive: str

    def to_prompt_context(self) -> str:
        """Format deterministic dialogue instruction for system prompt guidance."""
        return (
            f"[DIALOGUE MANAGER]\n"
            f"next_action: {self.action}\n"
            f"mode: {self.mode}\n"
            f"target_slot: {self.target_slot or 'none'}\n"
            f"question_slot: {self.question_slot or 'none'}\n"
            f"is_complete: {self.is_complete}\n"
            f"ready_to_book: {self.ready_to_book}\n"
            f"skipped_optional_slots: {self.skipped_optional_slots}\n"
            f"instruction: {self.directive}"
        )


class DialogueManager:
    """
    Deterministic policy engine driving single-question slot filling,
    conflict clarification, completion detection, and intent transitions.
    """

    @staticmethod
    def _build_captured_for_state(state: ConversationState) -> Tuple[List[Tuple[str, Any]], List[str]]:
        res = getattr(state, "last_update_result", None)
        if not res or getattr(res, "duplicate_skipped", False):
            return [], []
        captured: List[Tuple[str, Any]] = []
        seen: set[str] = set()
        for k, v in (res.applied_slots or {}).items():
            captured.append((k, v))
            seen.add(k)
        derived_names: List[str] = []
        for k, v in (getattr(res, "derived_slots", None) or {}).items():
            derived_names.append(k)
            if k not in seen:
                captured.append((k, v))
                seen.add(k)
        return captured, derived_names

    @staticmethod
    def _is_offscript_question_or_chitchat(text: str) -> bool:
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        if "?" in cleaned or "¿" in cleaned:
            return True
        if _CHITCHAT_RE.search(cleaned):
            return True
        # Require explicit interrogative / off-script comparison keywords so statements like
        # "I am not sure yet" or "let me check my calendar" remain slot re-ask attempts.
        if _OFFSCRIPT_QUESTION_RE.search(cleaned):
            return True
        return False

    @classmethod
    def _humanize_slot_value(cls, slot: str, value: Any, lang: str, today: date) -> str:
        if slot in _DATE_SLOT_NAMES and isinstance(value, str):
            return spoken_date(value, lang, today=today)
        if slot == "nights" and isinstance(value, int):
            if lang == "hin":
                return f"{value} रात" if value == 1 else f"{value} रातें"
            if lang == "spa":
                return f"{value} noche" if value == 1 else f"{value} noches"
            return f"{value} night" if value == 1 else f"{value} nights"
        if slot in ("passengers", "guests") and isinstance(value, int):
            if slot == "passengers":
                if lang == "hin":
                    return f"{value} यात्री"
                if lang == "spa":
                    return f"{value} pasajero" if value == 1 else f"{value} pasajeros"
                return f"{value} passenger" if value == 1 else f"{value} passengers"
            if lang == "hin":
                return f"{value} मेहमान"
            if lang == "spa":
                return f"{value} huésped" if value == 1 else f"{value} huéspedes"
            return f"{value} guest" if value == 1 else f"{value} guests"
        return str(value)

    @classmethod
    def _humanize_slots_map(cls, slots: Dict[str, Any], lang: str, today: date) -> Dict[str, str]:
        return {k: cls._humanize_slot_value(k, v, lang, today) for k, v in slots.items()}

    @classmethod
    def decide(cls, state: ConversationState, today: Optional[date] = None) -> DialogueDecision:
        """Compute the exact next dialogue action solely from ConversationState."""
        lang = state.language if state.language in ("eng", "hin", "spa") else "eng"
        collected = state.get_collected_slots()
        booking_type = state.booking_type
        eff_today = today if today is not None else today_for(state)
        captured, derived = cls._build_captured_for_state(state)
        had_progress = bool(getattr(state, "last_turn_had_progress", False))

        # 1. Cancellation intent (fires once, then resets active_intent to idle)
        if state.active_intent == "canceling":
            state.active_intent = "idle"
            state.last_question_slot = None
            state.last_question_value = None
            state.consecutive_offscript_turns = 0
            question = _GENERAL_PROMPTS["handle_cancellation"][lang]
            return DialogueDecision(
                action="handle_cancellation",
                language=lang,
                booking_type=None,
                question=question,
                is_complete=False,
                ready_to_book=False,
                collected_slots=collected,
                captured=captured,
                derived=derived,
                mode=_ACTION_MODE_MAP["handle_cancellation"],
                directive="Acknowledge cancellation briefly and ask how else you can help.",
            )

        # 2. Actionable validation errors fire BEFORE resolve_conflict / ask_slot and clear after speaking once
        for err in reversed(state.validation_errors):
            if err.code in _VALIDATION_PROMPTS:
                state.last_question_slot = err.slot
                state.last_question_value = None
                state.consecutive_offscript_turns = 0
                question = _VALIDATION_PROMPTS[err.code][lang]
                state.validation_errors.clear()
                return DialogueDecision(
                    action="report_validation_error",
                    language=lang,
                    booking_type=booking_type,  # type: ignore[arg-type]
                    target_slot=err.slot,
                    question=question,
                    is_complete=False,
                    ready_to_book=False,
                    missing_mandatory_slots=state.get_missing_slots(),
                    collected_slots=collected,
                    skipped_optional_slots=cls._get_skipped_optional_slots(booking_type, collected),
                    captured=captured,
                    derived=derived,
                    question_slot=err.slot,
                    mode=_ACTION_MODE_MAP["report_validation_error"],
                    directive=f"Explain the validation issue briefly and re-ask only one question: {question}",
                )

        # 2.5 Unresolved conflicts take priority (with 2-attempt deadlock exit)
        transfer_prefix = cls._consume_transfer_notice(state, lang)
        conflict_kept_prefix = ""
        if state.conflicts:
            conflict = state.conflicts[0]
            attempts = state.conflict_ask_counts.get(conflict.slot, 0)
            if attempts >= 2:
                kept_val = conflict.existing_value
                state.conflicts = [c for c in state.conflicts if c.slot != conflict.slot]
                state.conflict_ask_counts.pop(conflict.slot, None)
                if lang == "hin":
                    conflict_kept_prefix = f"ठीक है, हम {kept_val} ही रख रहे हैं। "
                elif lang == "spa":
                    conflict_kept_prefix = f"De acuerdo, mantenemos {kept_val}. "
                else:
                    conflict_kept_prefix = f"Keeping {kept_val}. "
            else:
                state.conflict_ask_counts[conflict.slot] = attempts + 1
                state.last_question_slot = conflict.slot
                state.last_question_value = None
                state.consecutive_offscript_turns = 0
                question = cls._format_conflict_question(
                    conflict.slot, conflict.existing_value, conflict.incoming_value, conflict.conflict_type, lang
                )
                return DialogueDecision(
                    action="resolve_conflict",
                    language=lang,
                    booking_type=booking_type,  # type: ignore[arg-type]
                    target_slot=conflict.slot,
                    question=question,
                    is_complete=False,
                    ready_to_book=False,
                    missing_mandatory_slots=state.get_missing_slots(),
                    collected_slots=collected,
                    skipped_optional_slots=cls._get_skipped_optional_slots(booking_type, collected),
                    captured=captured,
                    derived=derived,
                    question_slot=conflict.slot,
                    mode=_ACTION_MODE_MAP["resolve_conflict"],
                    directive=f"Ask only one short question to resolve the conflict on '{conflict.slot}': {question}",
                )

        # 3. User asked to modify a specific slot or location without providing the new value yet
        pending_mod = getattr(state, "pending_modification_slot", None)
        if booking_type and pending_mod:
            state.last_question_slot = None if pending_mod == "location" else pending_mod
            state.last_question_value = None
            state.consecutive_offscript_turns = 0
            question = cls._format_modification_question(pending_mod, lang)
            q_slot = None if pending_mod == "location" else pending_mod
            return DialogueDecision(
                action="ask_slot",
                language=lang,
                booking_type=booking_type,  # type: ignore[arg-type]
                target_slot=pending_mod,
                question=question,
                is_complete=False,
                ready_to_book=False,
                missing_mandatory_slots=state.get_missing_slots(),
                collected_slots=collected,
                skipped_optional_slots=cls._get_skipped_optional_slots(booking_type, collected),
                captured=captured,
                derived=derived,
                question_slot=q_slot,
                mode=_ACTION_MODE_MAP["ask_slot"],
                directive=f"The user wants to change '{pending_mod}'. Ask ONLY one question for the new value: {question}",
            )

        # 4. Booking type not yet identified
        if not booking_type:
            state.last_question_slot = None
            state.last_question_value = None
            state.consecutive_offscript_turns = 0
            question = _GENERAL_PROMPTS["clarify_booking_type"][lang]
            action: DialogueActionType = (
                "greet_or_assist"
                if state.active_intent in ("idle", "inquiry", "out_of_scope")
                else "clarify_booking_type"
            )
            last_text = getattr(state, "last_user_text", "") or ""
            is_out_of_scope = state.active_intent == "out_of_scope"
            is_advisory = (
                action == "greet_or_assist"
                and state.active_intent == "inquiry"
                and (bool(_OFFSCRIPT_QUESTION_RE.search(last_text)) or not _CHITCHAT_RE.search(last_text))
            )
            if is_out_of_scope:
                directive = (
                    "Politely decline the non-travel request in one brief sentence, explain that you only "
                    "assist with travel planning and bookings (flights, trains, hotels, cabs), and ask how "
                    "you can help with their travel."
                )
            elif is_advisory:
                directive = (
                    "Answer the user's travel question directly and helpfully (compare options, tradeoffs, "
                    "cheap vs expensive tiers, comfort vs speed/budget, or pros and cons for hotels, trains, "
                    "cabs, or flights) without inventing live prices or claiming a booking. "
                    "Briefly offer to help book when they are ready."
                )
            else:
                directive = f"Ask only one question to identify whether the user wants a flight, train, hotel, or cab: {question}"
            return DialogueDecision(
                action=action,
                language=lang,
                booking_type=None,
                question=question,
                is_complete=False,
                ready_to_book=False,
                collected_slots=collected,
                captured=captured,
                derived=derived,
                mode=_ACTION_MODE_MAP[action],
                directive=directive,
            )

        # 4. Determine missing mandatory slots (or re-ask rejected optional slot from last_question_slot)
        missing = state.get_missing_slots()
        skipped_optional = cls._get_skipped_optional_slots(booking_type, collected)
        collected_h = cls._humanize_slots_map(collected, lang, eff_today)

        reask_slot = (
            state.last_question_slot
            if state.last_question_slot and state.slots.get(state.last_question_slot) in (None, "")
            else None
        )
        if missing or reask_slot:
            next_slot = missing[0] if missing else reask_slot  # type: ignore[assignment]

            # 4A-bis (2A): answer_then_return BEFORE ask_slot (max 2 consecutive turns)
            last_ext_intent = getattr(state.last_extraction, "intent", None) if state.last_extraction else None
            is_oos_mid_booking = last_ext_intent == "out_of_scope"
            if (
                not had_progress
                and not getattr(state, "skip_reask_increment", False)
                and getattr(state, "consecutive_offscript_turns", 0) < 2
                and (is_oos_mid_booking or cls._is_offscript_question_or_chitchat(getattr(state, "last_user_text", "")))
            ):
                state.consecutive_offscript_turns = getattr(state, "consecutive_offscript_turns", 0) + 1
                return_q = cls.get_slot_question(booking_type, next_slot, lang)
                state.last_question_slot = next_slot
                state.last_question_value = None
                atr_directive = (
                    f"Politely decline the non-travel request in one brief sentence (you only help with travel), "
                    f"then ask ONLY for '{next_slot}': {return_q}"
                    if is_oos_mid_booking
                    else f"Answer the user's question helpfully in 1-2 concise sentences (compare tradeoffs, options, "
                    f"or budget vs premium qualitatively without inventing exact live prices or availability), "
                    f"then ask ONLY for '{next_slot}': {return_q}"
                )
                return DialogueDecision(
                    action="answer_then_return",
                    language=lang,
                    booking_type=booking_type,  # type: ignore[arg-type]
                    target_slot=next_slot,
                    question=return_q,
                    is_complete=False,
                    ready_to_book=False,
                    missing_mandatory_slots=missing,
                    collected_slots=collected,
                    skipped_optional_slots=skipped_optional,
                    captured=captured,
                    derived=derived,
                    question_slot=next_slot,
                    return_question=return_q,
                    mode=_ACTION_MODE_MAP["answer_then_return"],
                    directive=atr_directive,
                )

            if had_progress:
                state.consecutive_offscript_turns = 0

            skip_inc = bool(getattr(state, "skip_reask_increment", False))
            state.skip_reask_increment = False
            if skip_inc:
                ask_num = 1
            else:
                ask_num = state.ask_counts.get(next_slot, 0) + 1
                state.ask_counts[next_slot] = ask_num
            base_q = cls.get_slot_question(booking_type, next_slot, lang)
            example = _SLOT_EXAMPLES.get(next_slot, {}).get(lang)

            if ask_num == 1:
                question = base_q
            elif ask_num == 2:
                if example:
                    if lang == "hin":
                        question = f"{base_q} उदाहरण के लिए, {example}।"
                    elif lang == "spa":
                        question = f"{base_q} Por ejemplo, {example}."
                    else:
                        question = f"{base_q} For example, {example}."
                else:
                    question = base_q
            elif ask_num == 3:
                ex_val = example or next_slot.replace("_", " ")
                if lang == "hin":
                    question = f"मुझे समझने में दिक्कत आ रही है। आप इसे फॉर्म में भी टाइप कर सकते हैं, या ऐसे बोलें जैसे {ex_val}।"
                elif lang == "spa":
                    question = f"Tengo problemas para entenderlo. También puede escribirlo en el formulario, o decirlo como {ex_val}."
                else:
                    question = f"I'm having trouble catching that. You can also type it in the form, or say it like {ex_val}."
            elif ask_num == 4:
                if lang == "hin":
                    question = f"कृपया आखिरी बार {next_slot.replace('_', ' ')} बताएं या फॉर्म में भरें।"
                elif lang == "spa":
                    question = "Por favor, indíquelo una vez más o escríbalo en el formulario."
                else:
                    question = f"One last try — please say or type the {next_slot.replace('_', ' ')} in the form."
            else:
                state.last_question_slot = None
                state.last_question_value = None
                if lang == "hin":
                    fallback_q = "कृपया फॉर्म में विवरण भरें या बताएं कि क्या आप फिर से शुरू करना चाहते हैं?"
                elif lang == "spa":
                    fallback_q = "Por favor complete los datos en el formulario o dígame si desea empezar de nuevo."
                else:
                    fallback_q = "Please enter the details in the form, or let me know if you'd like to start over."
                return DialogueDecision(
                    action="greet_or_assist",
                    language=lang,
                    booking_type=booking_type,  # type: ignore[arg-type]
                    target_slot=None,
                    question=f"{conflict_kept_prefix}{fallback_q}",
                    is_complete=False,
                    ready_to_book=False,
                    missing_mandatory_slots=missing,
                    collected_slots=collected,
                    skipped_optional_slots=skipped_optional,
                    captured=captured,
                    derived=derived,
                    mode=_ACTION_MODE_MAP["greet_or_assist"],
                    directive=f"Do not repeat the slot question again. Offer the form or starting over: {fallback_q}",
                )

            state.last_question_slot = next_slot
            state.last_question_value = None
            full_q = f"{transfer_prefix}{conflict_kept_prefix}{question}"
            return DialogueDecision(
                action="ask_slot",
                language=lang,
                booking_type=booking_type,  # type: ignore[arg-type]
                target_slot=next_slot,
                question=full_q,
                is_complete=False,
                ready_to_book=False,
                missing_mandatory_slots=missing,
                collected_slots=collected,
                skipped_optional_slots=skipped_optional,
                captured=captured,
                derived=derived,
                question_slot=next_slot,
                skip_ack=skip_inc,
                mode="templated" if skip_inc else _ACTION_MODE_MAP["ask_slot"],
                directive=(
                    f"Do NOT ask for already collected slots {list(collected.keys())} or optional slots {skipped_optional}. "
                    f"Ask ONLY one question for '{next_slot}': {full_q}"
                ),
            )

        # 5. All mandatory slots collected and no conflicts -> booking information is complete!
        state.last_question_slot = None
        state.last_question_value = None
        state.consecutive_offscript_turns = 0
        if state.active_intent == "confirming":
            question = f"{transfer_prefix}{conflict_kept_prefix}{cls._format_complete_message(booking_type, collected, lang, today=eff_today)}"
            return DialogueDecision(
                action="complete_booking",
                language=lang,
                booking_type=booking_type,  # type: ignore[arg-type]
                question=question,
                is_complete=True,
                ready_to_book=True,
                missing_mandatory_slots=[],
                collected_slots=collected,
                skipped_optional_slots=skipped_optional,
                captured=captured,
                derived=derived,
                mode=_ACTION_MODE_MAP["complete_booking"],
                directive=(
                    f"All mandatory {booking_type} details are recorded ({collected_h}). "
                    f"State clearly that details are ready without inventing confirmation numbers, prices, "
                    f"or claiming the booking succeeded: {question}"
                ),
            )

        state.summary_presented_turn = state.turn_counter
        question = f"{transfer_prefix}{conflict_kept_prefix}{cls._format_confirmation_question(booking_type, collected, lang, today=eff_today)}"
        return DialogueDecision(
            action="confirm_booking",
            language=lang,
            booking_type=booking_type,  # type: ignore[arg-type]
            question=question,
            is_complete=True,
            ready_to_book=False,
            missing_mandatory_slots=[],
            collected_slots=collected,
            skipped_optional_slots=skipped_optional,
            captured=captured,
            derived=derived,
            mode=_ACTION_MODE_MAP["confirm_booking"],
            directive=(
                f"All mandatory {booking_type} details are collected ({collected_h}). "
                f"Ask ONLY one concise confirmation question: {question}"
            ),
        )

    @classmethod
    def build_fallback_response(
        cls,
        decision: DialogueDecision,
        state: ConversationState,
        today: Optional[date] = None,
    ) -> str:
        """
        Build a localized templated response = rotated acknowledgement (from decision.captured) + question.
        Skips acknowledgement on verbatim turns, empty captures, or filler/repeat turns.
        """
        lang = decision.language if decision.language in ("eng", "hin", "spa") else state.language
        if lang not in ("eng", "hin", "spa"):
            lang = "eng"
        question = decision.question or _GENERAL_PROMPTS["clarify_booking_type"][lang]
        if decision.mode == "verbatim":
            return question

        is_repeat = bool(
            getattr(decision, "skip_ack", False)
            or getattr(state, "skip_reask_increment", False)
            or (
                decision.question_slot
                and state.ask_counts.get(decision.question_slot, 0) > 1
                and not decision.captured
            )
        )
        if is_repeat or not decision.captured:
            return question

        eff_today = today if today is not None else today_for(state)
        captured_map = {k: v for k, v in decision.captured}
        derived_set = set(decision.derived)

        explicit_phrases: List[str] = []
        derived_phrases: List[str] = []
        consumed_keys: set[str] = set()

        def _append_phrase(slot_name: str, text_val: str) -> None:
            if not text_val:
                return
            if slot_name in derived_set:
                if text_val not in explicit_phrases and text_val not in derived_phrases:
                    derived_phrases.append(text_val)
            else:
                if text_val not in explicit_phrases:
                    explicit_phrases.append(text_val)

        for slot_name, val in decision.captured:
            if slot_name in consumed_keys:
                continue
            if slot_name == "check_in" and "check_out" in captured_map:
                consumed_keys.add("check_in")
                consumed_keys.add("check_out")
                _append_phrase("check_in", spoken_date_range(str(val), str(captured_map["check_out"]), lang))
                continue
            if slot_name == "date" and "return_date" in captured_map:
                consumed_keys.add("date")
                consumed_keys.add("return_date")
                _append_phrase("date", spoken_date_range(str(val), str(captured_map["return_date"]), lang))
                continue
            consumed_keys.add(slot_name)
            _append_phrase(slot_name, cls._humanize_slot_value(slot_name, val, lang, eff_today))

        items = (explicit_phrases + derived_phrases)[:3]
        if not items:
            return question

        joined = ", ".join(items)
        idx = getattr(state, "turn_counter", 0) % 3
        if lang == "hin":
            ack = (f"ठीक है, {joined}। ", f"समझ गया, {joined}। ", f"जी, {joined}। ")[idx]
        elif lang == "spa":
            ack = (f"Perfecto, {joined}. ", f"Entendido, {joined}. ", f"Muy bien, {joined}. ")[idx]
        else:
            ack = (f"Got it, {joined}. ", f"Noted, {joined}. ", f"Sure, {joined}. ")[idx]
        return f"{ack}{question}"

    @staticmethod
    def _consume_transfer_notice(state: ConversationState, lang: str) -> str:
        notice = getattr(state, "pending_transfer_notice", None)
        if not notice:
            return ""
        state.pending_transfer_notice = None
        slots = notice.get("slots") or {}
        if not slots:
            return ""

        if "pickup" in slots and "dropoff" in slots:
            summary = f"{slots['pickup']} to {slots['dropoff']}" if lang == "eng" else (
                f"{slots['pickup']} से {slots['dropoff']}" if lang == "hin" else f"{slots['pickup']} a {slots['dropoff']}"
            )
        elif "origin" in slots and "destination" in slots:
            summary = f"{slots['origin']} to {slots['destination']}" if lang == "eng" else (
                f"{slots['origin']} से {slots['destination']}" if lang == "hin" else f"{slots['origin']} a {slots['destination']}"
            )
        else:
            summary = ", ".join(str(v) for v in slots.values())

        if lang == "hin":
            return f"मैंने {summary} की जानकारी आगे जोड़ दी है। "
        if lang == "spa":
            return f"He mantenido {summary}. "
        return f"I've carried over {summary}. "

    @staticmethod
    def get_slot_question(booking_type: str, slot: str, language: str = "eng") -> str:
        lang = language if language in ("eng", "hin", "spa") else "eng"
        type_prompts = _SLOT_QUESTIONS.get(booking_type, {})
        slot_prompts = type_prompts.get(slot, {})
        if lang in slot_prompts:
            return slot_prompts[lang]
        if "eng" in slot_prompts:
            return slot_prompts["eng"]
        return f"Please provide the {slot.replace('_', ' ')}."

    @staticmethod
    def _get_skipped_optional_slots(booking_type: Optional[str], collected: Dict[str, Any]) -> List[str]:
        if not booking_type or booking_type not in BOOKING_SLOT_SCHEMAS:
            return []
        return [s for s in BOOKING_SLOT_SCHEMAS[booking_type]["optional"] if s not in collected]

    @staticmethod
    def _format_modification_question(slot: str, lang: str) -> str:
        if slot == "location":
            if lang == "hin":
                return "आप कौन-सी लोकेशन बदलना चाहते हैं और नया स्थान क्या है?"
            if lang == "spa":
                return "¿Qué ubicación desea cambiar y cuál es la nueva?"
            return "Which location would you like to change, and what should I update it to?"
        label = slot.replace("_", " ")
        if lang == "hin":
            return f"आप नया {label} क्या रखना चाहते हैं?"
        if lang == "spa":
            return f"¿A qué valor desea cambiar {label}?"
        return f"What would you like to change the {label} to?"

    @staticmethod
    def _format_conflict_question(
        slot: str,
        existing_val: Any,
        incoming_val: Any,
        conflict_type: str,
        lang: str,
    ) -> str:
        label = slot.replace("_", " ")
        if conflict_type == "cross_slot_conflict":
            if lang == "hin":
                return f"कृपया {label} की जानकारी स्पष्ट करें?"
            if lang == "spa":
                return f"¿Podría aclarar el valor de {label}?"
            return f"Could you clarify a different {label}?"

        if lang == "hin":
            return f"क्या आप {label} को {existing_val} रखना चाहते हैं या {incoming_val}?"
        if lang == "spa":
            return f"¿Desea mantener {existing_val} o cambiarlo a {incoming_val}?"
        return f"Should I keep {label} as {existing_val} or change it to {incoming_val}?"

    @staticmethod
    def _format_booking_summary(
        booking_type: str,
        collected: Dict[str, Any],
        lang: str,
        today: Optional[date] = None,
    ) -> str:
        """Format collected slots into a natural, spoken summary without raw keys, colons, or ISO dates."""
        def _fmt_date(val: Any) -> str:
            if isinstance(val, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", val.strip()):
                return spoken_date(val.strip(), lang, today=today)
            return str(val or "")

        if booking_type == "hotel":
            city = collected.get("city", "")
            ci_raw = collected.get("check_in")
            co_raw = collected.get("check_out")
            ci_sp = _fmt_date(ci_raw)
            nights = collected.get("nights")
            guests = collected.get("guests")
            room_type = collected.get("room_type")
            range_str = (
                spoken_date_range(ci_raw, co_raw, lang)
                if isinstance(ci_raw, str) and isinstance(co_raw, str)
                else ""
            )

            if lang == "hin":
                nights_part = f", {nights} {'रात' if nights == 1 else 'रातें'}" if nights else ""
                date_part = f", {range_str}" if range_str else (f", {ci_sp} से" if ci_sp else "")
                opt_parts = []
                if guests:
                    opt_parts.append(f", {guests} मेहमान")
                if room_type:
                    opt_parts.append(f", {room_type} कमरा")
                return f"{city} में होटल{date_part}{nights_part}{''.join(opt_parts)}"
            if lang == "spa":
                nights_part = f", {nights} {'noche' if nights == 1 else 'noches'}" if nights else ""
                date_part = f", del {range_str}" if range_str else (f", desde el {ci_sp}" if ci_sp else "")
                opt_parts = []
                if guests:
                    opt_parts.append(f", para {guests} {'huésped' if guests == 1 else 'huéspedes'}")
                if room_type:
                    opt_parts.append(f", habitación {room_type}")
                return f"Hotel en {city}{date_part}{nights_part}{''.join(opt_parts)}"
            nights_part = f", {nights} {'night' if nights == 1 else 'nights'}" if nights else ""
            date_part = f", {range_str}" if range_str else (f", from {ci_sp}" if ci_sp else "")
            opt_parts = []
            if guests:
                opt_parts.append(f", for {guests} {'guest' if guests == 1 else 'guests'}")
            if room_type:
                opt_parts.append(f", {room_type} room")
            return f"Hotel in {city}{date_part}{nights_part}{''.join(opt_parts)}"

        if booking_type in ("flight", "train"):
            origin = collected.get("origin", "")
            dest = collected.get("destination", "")
            dep_raw = collected.get("date")
            ret_raw = collected.get("return_date")
            dep_sp = _fmt_date(dep_raw)
            range_str = (
                spoken_date_range(dep_raw, ret_raw, lang)
                if isinstance(dep_raw, str) and isinstance(ret_raw, str)
                else ""
            )
            pax = collected.get("passengers")
            cls_name = collected.get("cabin_class") or collected.get("travel_class")

            if lang == "hin":
                noun = "फ़्लाइट" if booking_type == "flight" else "ट्रेन"
                pax_part = f", {pax} यात्री" if pax else ""
                cls_part = f", {cls_name}" if cls_name else ""
                if range_str:
                    return f"{origin} से {dest} के लिए {range_str} की {noun}{pax_part}{cls_part}"
                return f"{origin} से {dest} के लिए {dep_sp} की {noun}{pax_part}{cls_part}"
            if lang == "spa":
                noun = "Vuelo" if booking_type == "flight" else "Tren"
                pax_part = f", para {pax} {'pasajero' if pax == 1 else 'pasajeros'}" if pax else ""
                cls_part = f", clase {cls_name}" if cls_name else ""
                if range_str:
                    return f"{noun} de {origin} a {dest} del {range_str}{pax_part}{cls_part}"
                return f"{noun} de {origin} a {dest} el {dep_sp}{pax_part}{cls_part}"
            noun = "Flight" if booking_type == "flight" else "Train"
            pax_part = f", for {pax} {'person' if pax == 1 else 'people'}" if pax else ""
            cls_part = f", {cls_name}" if cls_name else ""
            if range_str:
                return f"{noun} from {origin} to {dest}, {range_str}{pax_part}{cls_part}"
            date_phrase = f" {dep_sp}" if dep_sp.startswith(("today", "tomorrow")) else f" on {dep_sp}"
            return f"{noun} from {origin} to {dest}{date_phrase}{pax_part}{cls_part}"

        # cab
        pickup = collected.get("pickup", "")
        dropoff = collected.get("dropoff", "")
        pdate_sp = _fmt_date(collected.get("pickup_date")) if collected.get("pickup_date") else ""
        time_sp = _fmt_date(collected.get("pickup_time"))
        veh = collected.get("vehicle_type")
        pax = collected.get("passengers")
        if lang == "hin":
            veh_part = f", {veh}" if veh else ""
            pax_part = f", {pax} यात्री" if pax else ""
            when_part = f"{pdate_sp} को {time_sp}" if pdate_sp else time_sp
            return f"{pickup} से {dropoff} के लिए {when_part} की कैब{veh_part}{pax_part}"
        if lang == "spa":
            veh_part = f", {veh}" if veh else ""
            pax_part = f", para {pax} {'pasajero' if pax == 1 else 'pasajeros'}" if pax else ""
            time_phrase = time_sp if time_sp in ("ahora", "hoy", "mañana") or time_sp.startswith(("hoy", "mañana")) else f"a las {time_sp}"
            when_part = f"el {pdate_sp} {time_phrase}" if pdate_sp else time_phrase
            return f"Taxi de {pickup} a {dropoff} {when_part}{veh_part}{pax_part}"
        veh_part = f", {veh}" if veh else ""
        pax_part = f", for {pax} {'person' if pax == 1 else 'people'}" if pax else ""
        time_phrase = (
            f" {time_sp}"
            if time_sp in ("now", "immediately") or time_sp.startswith(("today", "tomorrow"))
            else f" at {time_sp}"
        )
        date_phrase = (
            (f" {pdate_sp}" if pdate_sp.startswith(("today", "tomorrow")) else f" on {pdate_sp}")
            if pdate_sp
            else ""
        )
        return f"Cab from {pickup} to {dropoff}{date_phrase}{time_phrase}{veh_part}{pax_part}"

    @classmethod
    def _format_confirmation_question(
        cls,
        booking_type: str,
        collected: Dict[str, Any],
        lang: str,
        today: Optional[date] = None,
    ) -> str:
        summary = cls._format_booking_summary(booking_type, collected, lang, today=today)
        if lang == "hin":
            return f"{summary}। क्या मैं कन्फर्म कर दूँ?"
        if lang == "spa":
            return f"{summary}. ¿Confirmo?"
        return f"{summary}. Shall I confirm?"

    @classmethod
    def _format_complete_message(
        cls,
        booking_type: str,
        collected: Dict[str, Any],
        lang: str,
        today: Optional[date] = None,
    ) -> str:
        summary = cls._format_booking_summary(booking_type, collected, lang, today=today)
        if lang == "hin":
            return f"{summary} की जानकारी दर्ज हो गई है। लाइव बुकिंग अभी उपलब्ध नहीं है।"
        if lang == "spa":
            return f"{summary}. La reserva en vivo no está disponible aún."
        return f"{summary}. Live booking is not connected yet, so no reservation has been placed."


def build_response_messages(
    session: "Session",
    user_text: str,
    decision: DialogueDecision,
    system_prompt: str,
    language_directive: str,
    max_history_messages: int = 10,
    today: Optional[date] = None,
) -> List[Dict[str, str]]:
    """
    Assemble LLM chat messages combining system prompt, structured ConversationState,
    DialogueManager decision, humanized KNOWN SLOTS / JUST_CAPTURED / QUESTION blocks,
    conversational style instructions, recent history, and the latest user utterance.
    """
    recent_history = session.history[-max_history_messages:] if max_history_messages > 0 else []
    already_greeted = len(session.history) > 0
    eff_today = today if today is not None else today_for(session.state)
    lang = decision.language if decision.language in ("eng", "hin", "spa") else session.state.language

    known_human = DialogueManager._humanize_slots_map(decision.collected_slots, lang, eff_today)
    captured_items = [
        f"{slot}={DialogueManager._humanize_slot_value(slot, val, lang, eff_today)}"
        + (" (derived)" if slot in decision.derived else "")
        for slot, val in decision.captured
    ]
    collected_keys = list(decision.collected_slots.keys())

    is_repeat = bool(getattr(session.state, "skip_reask_increment", False)) or (
        session.state.ask_counts.get(decision.question_slot or "", 0) > 1 and not decision.captured
    )

    blocks: List[str] = [
        "[KNOWN SLOTS]",
        ", ".join(f"{k}: {v}" for k, v in known_human.items()) if known_human else "none",
        "",
        "[JUST_CAPTURED]",
        f"slots: {', '.join(captured_items) if captured_items else 'none'}",
        f"is_repeat_turn: {is_repeat}",
        "",
        "[QUESTION]",
        f"QUESTION_SLOT: {decision.question_slot or 'none'}",
        f"QUESTION: {decision.question or ''}",
    ]
    if decision.return_question:
        blocks.extend(["", "[RETURN_QUESTION]", decision.return_question])

    is_out_of_scope = (
        decision.action == "greet_or_assist"
        and decision.directive.startswith("Politely decline the non-travel")
    )
    is_advisory_assist = (
        decision.action == "greet_or_assist"
        and decision.directive.startswith("Answer the user's travel question")
    )

    if is_out_of_scope:
        rules: List[str] = [
            "",
            "[RESPONSE STYLE]",
            "Politely decline the non-travel request in 1 short sentence.",
            "State that you are Saarthi, a travel concierge for flights, trains, hotels, cabs, and trip planning, and ask how you can help with their travel.",
            "Max 2 sentences, no lists/markdown/emojis.",
            f"Language: {language_directive}",
        ]
    elif is_advisory_assist:
        rules = [
            "",
            "[RESPONSE STYLE]",
            "Answer the user's travel question directly and thoughtfully (options, tradeoffs, cheap vs expensive tiers, destinations).",
            "2 to 4 concise spoken sentences (under 75 words). No lists, markdown, or emojis.",
            "Never invent exact live prices, availability, or claim a booking succeeded. Briefly offer to help book when ready.",
            f"Language: {language_directive}",
        ]
    else:
        length_hint = (
            "2 to 3 concise sentences (under 60 words)."
            if decision.action == "answer_then_return"
            else "Max 2 short sentences (~30 words)."
        )
        rules = [
            "",
            "[RESPONSE STYLE]",
            "Acknowledge JUST_CAPTURED briefly (skip if none/repeat), then ask ONE question about QUESTION_SLOT using QUESTION.",
            f"{length_hint} No lists, markdown, or emojis.",
            "If off-script, answer briefly first (without inventing live prices/availability), then ask QUESTION.",
            "Never re-ask KNOWN SLOTS or claim a booking succeeded.",
            f"Language: {language_directive}",
        ]
    if session.state.last_update_result and session.state.last_update_result.corrections:
        for corr in session.state.last_update_result.corrections:
            c_slot = corr["slot"]
            old_v = DialogueManager._humanize_slot_value(c_slot, corr["old_value"], lang, eff_today)
            new_v = DialogueManager._humanize_slot_value(c_slot, corr["new_value"], lang, eff_today)
            rules.append(
                f"- Location/detail updated: '{c_slot}' changed from '{old_v}' to '{new_v}'. "
                f"Use ONLY '{new_v}' and do NOT mention '{old_v}' as active."
            )
    if already_greeted:
        rules.append("- Do NOT greet again (no hello, hi, namaste, or hola) and do NOT repeat questions already answered.")
    if collected_keys:
        rules.append(f"- Do NOT ask about these collected fields: {collected_keys}.")

    full_system = (
        f"{system_prompt}\n\n"
        f"{session.state.to_prompt_context(today=eff_today)}\n\n"
        f"{decision.to_prompt_context()}\n\n"
        + "\n".join(blocks + rules)
    )

    return [
        {"role": "system", "content": full_system},
        *recent_history,
        {"role": "user", "content": user_text},
    ]
