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

from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from backend.conversation_state import ConversationState
from backend.extraction import BOOKING_SLOT_SCHEMAS, BookingType

if TYPE_CHECKING:
    from backend.conversation_state import Session

DialogueActionType = Literal[
    "clarify_booking_type",
    "resolve_conflict",
    "ask_slot",
    "confirm_booking",
    "complete_booking",
    "handle_cancellation",
    "greet_or_assist",
]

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
    directive: str

    def to_prompt_context(self) -> str:
        """Format deterministic dialogue instruction for system prompt guidance."""
        return (
            f"[DIALOGUE MANAGER]\n"
            f"next_action: {self.action}\n"
            f"target_slot: {self.target_slot or 'none'}\n"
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

    @classmethod
    def decide(cls, state: ConversationState) -> DialogueDecision:
        """Compute the exact next dialogue action solely from ConversationState."""
        lang = state.language if state.language in ("eng", "hin", "spa") else "eng"
        collected = state.get_collected_slots()
        booking_type = state.booking_type

        # 1. Cancellation intent
        if state.active_intent == "canceling":
            question = _GENERAL_PROMPTS["handle_cancellation"][lang]
            return DialogueDecision(
                action="handle_cancellation",
                language=lang,
                booking_type=None,
                question=question,
                is_complete=False,
                ready_to_book=False,
                collected_slots=collected,
                directive="Acknowledge cancellation briefly and ask how else you can help.",
            )

        # 2. Unresolved conflicts take priority (one clarification question at a time)
        if state.conflicts:
            conflict = state.conflicts[0]
            question = cls._format_conflict_question(conflict.slot, conflict.existing_value, conflict.incoming_value, conflict.conflict_type, lang)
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
                directive=f"Ask only one short question to resolve the conflict on '{conflict.slot}': {question}",
            )

        # 3. User asked to modify a specific slot or location without providing the new value yet
        pending_mod = getattr(state, "pending_modification_slot", None)
        if booking_type and pending_mod:
            question = cls._format_modification_question(pending_mod, lang)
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
                directive=f"The user wants to change '{pending_mod}'. Ask ONLY one question for the new value: {question}",
            )

        # 4. Booking type not yet identified
        if not booking_type:
            question = _GENERAL_PROMPTS["clarify_booking_type"][lang]
            action: DialogueActionType = "greet_or_assist" if state.active_intent in ("idle", "inquiry") else "clarify_booking_type"
            return DialogueDecision(
                action=action,
                language=lang,
                booking_type=None,
                question=question,
                is_complete=False,
                ready_to_book=False,
                collected_slots=collected,
                directive=f"Ask only one question to identify whether the user wants a flight, train, hotel, or cab: {question}",
            )

        # 4. Determine missing mandatory slots (skipping all optional fields)
        missing = state.get_missing_slots()
        skipped_optional = cls._get_skipped_optional_slots(booking_type, collected)

        if missing:
            next_slot = missing[0]
            question = cls.get_slot_question(booking_type, next_slot, lang)
            return DialogueDecision(
                action="ask_slot",
                language=lang,
                booking_type=booking_type,  # type: ignore[arg-type]
                target_slot=next_slot,
                question=question,
                is_complete=False,
                ready_to_book=False,
                missing_mandatory_slots=missing,
                collected_slots=collected,
                skipped_optional_slots=skipped_optional,
                directive=(
                    f"Do NOT ask for already collected slots {list(collected.keys())} or optional slots {skipped_optional}. "
                    f"Ask ONLY one question for '{next_slot}': {question}"
                ),
            )

        # 5. All mandatory slots collected and no conflicts -> booking information is complete!
        if state.active_intent == "confirming":
            question = cls._format_complete_message(booking_type, collected, lang)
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
                directive=(
                    f"All mandatory {booking_type} details are recorded ({collected}). "
                    f"State clearly that details are ready without inventing confirmation numbers, prices, "
                    f"or claiming the booking succeeded: {question}"
                ),
            )

        question = cls._format_confirmation_question(booking_type, collected, lang)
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
            directive=(
                f"All mandatory {booking_type} details are collected ({collected}). "
                f"Ask ONLY one concise confirmation question: {question}"
            ),
        )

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
    def _format_confirmation_question(booking_type: str, collected: Dict[str, Any], lang: str) -> str:
        summary = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in collected.items())
        if lang == "hin":
            return f"क्या मैं {booking_type} के लिए आपकी यह जानकारी पक्की कर दूँ: {summary}?"
        if lang == "spa":
            return f"¿Confirmo su reserva con estos datos: {summary}?"
        return f"Shall I proceed with your {booking_type} request for {summary}?"

    @staticmethod
    def _format_complete_message(booking_type: str, collected: Dict[str, Any], lang: str) -> str:
        summary = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in collected.items())
        if lang == "hin":
            return f"आपकी {booking_type} जानकारी दर्ज हो गई है: {summary}। लाइव बुकिंग अभी उपलब्ध नहीं है।"
        if lang == "spa":
            return f"Sus datos de {booking_type} están listos: {summary}. La reserva en vivo no está disponible aún."
        return f"Your {booking_type} details are ready: {summary}. Live booking is not connected yet, so no reservation has been placed."


def build_response_messages(
    session: "Session",
    user_text: str,
    decision: DialogueDecision,
    system_prompt: str,
    language_directive: str,
    max_history_messages: int = 6,
) -> List[Dict[str, str]]:
    """
    Assemble LLM chat messages combining system prompt, structured ConversationState,
    DialogueManager decision, anti-repetition & grounding rules, recent history,
    and the latest user utterance.
    """
    recent_history = session.history[-max_history_messages:] if max_history_messages > 0 else []
    already_greeted = len(session.history) > 0
    collected_keys = list(decision.collected_slots.keys())

    rules: List[str] = [
        "[RESPONSE GUIDELINES]",
        f"- Latest user utterance to address: {user_text}",
        f"- Language: {language_directive}",
        "- Speak in 1 to 2 natural, concise, voice-friendly sentences (under 25 words). No emojis or markdown.",
        "- Never invent flight/train/cab numbers, hotel names, availability, prices, or confirmation IDs.",
        "- Never claim a booking has succeeded unless a live booking confirmation occurred.",
    ]
    if session.state.last_update_result and session.state.last_update_result.corrections:
        for corr in session.state.last_update_result.corrections:
            rules.append(
                f"- Location/detail updated: '{corr['slot']}' changed from '{corr['old_value']}' to '{corr['new_value']}'. "
                f"Use ONLY '{corr['new_value']}' and do NOT mention '{corr['old_value']}' as active."
            )
    if already_greeted:
        rules.append("- Do NOT greet again (no hello, hi, namaste, or hola) and do NOT repeat questions already answered.")
    if collected_keys:
        rules.append(f"- Do NOT re-ask already collected fields: {collected_keys}.")
    if decision.question:
        rules.append(f"- Ask/deliver the Dialogue Manager prompt naturally: \"{decision.question}\"")

    full_system = (
        f"{system_prompt}\n\n"
        f"{session.state.to_prompt_context()}\n\n"
        f"{decision.to_prompt_context()}\n\n"
        + "\n".join(rules)
    )

    return [
        {"role": "system", "content": full_system},
        *recent_history,
        {"role": "user", "content": user_text},
    ]
