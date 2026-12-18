"""
Clause-by-clause Output Guard for Saarthi `llm_phrase` replies (Phase 2E).

Ensures streamed LLM output never hallucinates booking confirmations/PNRs or
prices/5+ digit numbers, stays in the user's language/script, stays concise
(<= 45 words), and never re-asks an already-known slot.
"""

from __future__ import annotations

from datetime import date
import re
from typing import Any, List, Optional, Set, Tuple

from backend.conversation_state import ConversationState
from backend.dialogue_manager import DialogueDecision, DialogueManager
from backend.text_utils import clean_tts_text, detect_language_from_text, extract_next_clause

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_SPANISH_DIACRITIC_RE = re.compile(r"[ñáéíóúü¿¡]", re.IGNORECASE)
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")

_BOOKING_CLAIM_RE = re.compile(
    r"(?:"
    r"\b(?:your\s+(?:flight|train|hotel|cab|taxi|room|trip|booking|ticket|reservation)\s+(?:is|has\s+been)\s+(?:booked|confirmed|reserved)"
    r"|(?:is|has\s+been|are)\s+(?:booked|confirmed|reserved)"
    r"|booking\s+(?:is\s+)?confirmed|reservation\s+(?:is\s+)?confirmed"
    r"|successfully\s+(?:booked|confirmed|reserved)"
    r"|(?:i|we)\s+have\s+(?:booked|confirmed|reserved)"
    r"|pnr(?:\s+number|\s+code|\s+is)?|confirmation\s+(?:number|code|id)"
    r"|ticket\s+(?:issued|confirmed|booked))\b"
    r"|(?:बुक\s+हो\s+ग(?:या|ई|ए)|कन्फर्म\s+हो\s+ग(?:या|ई|ए)|बुकिंग\s+(?:हो\s+गई|पक्की|कन्फर्म)|टिकट\s+(?:बुक|बन)\s+गया|पीएनआर)"
    r"|\b(?:est[aá]\s+(?:reservad[oa]|confirmad[oa])|ha\s+sido\s+(?:reservad[oa]|confirmad[oa])|reserva\s+confirmada|hemos\s+reservado|billete\s+confirmado|boleto\s+confirmado|c[oó]digo\s+de\s+confirmaci[oó]n)\b"
    r")",
    re.IGNORECASE,
)

_CURRENCY_OR_LARGE_NUM_RE = re.compile(
    r"(?:"
    r"[$€£₹¥]\s*\d+"
    r"|\b(?:rs\.?|inr|usd|eur|gbp|rupees?|dollars?|euros?|dólares?)\s*\d+"
    r"|\d+(?:[.,]\d+)?\s*(?:rs\.?|inr|usd|eur|gbp|rupees?|dollars?|euros?|रुपये|रुपए|dólares?)\b"
    r"|\b\d{5,}\b"
    r"|\b\d{1,3}(?:,\d{3}){2,}\b"
    r"|\b\d{2,},\d{3}\b"
    r")",
    re.IGNORECASE,
)

# English words disallowed inside Hindi or Spanish LLM replies (place names are whitelisted dynamically)
_ENGLISH_CONTAMINATION_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "will", "would", "can", "could", "should",
    "your", "you", "my", "we", "our", "when", "what", "which", "where", "who", "how",
    "got", "noted", "sure", "okay", "book", "booking", "booked", "hotel", "flight", "train",
    "cab", "taxi", "room", "nights", "night", "check", "checkin", "checkout", "date", "dates",
    "city", "from", "to", "for", "with", "have", "please", "thank", "thanks", "want", "need",
    "guests", "passengers", "people",
})

_KNOWN_SLOT_QUESTION_CUES: dict[str, tuple[str, ...]] = {
    "city": ("which city", "what city", "किस शहर", "qué ciudad", "en qué ciudad"),
    "origin": ("which city are you flying from", "flying from", "departing from", "किस शहर से", "किस स्टेशन", "desde qué ciudad", "desde qué estación"),
    "destination": ("where would you like to fly", "which destination", "कहाँ जाना", "किस शहर के लिए", "a qué destino"),
    "check_in": ("check-in date", "check in date", "चेक-इन की तारीख", "fecha de entrada"),
    "nights": ("how many nights", "कितने रातों", "cuántas noches"),
    "date": ("what date", "which date", "किस तारीख", "en qué fecha", "para qué fecha"),
    "pickup": ("pick you up", "pickup location", "कहाँ से पिकअप", "dónde debe recogerlo"),
    "dropoff": ("where are you heading", "dropoff", "कहाँ जाना", "a dónde se dirige"),
    "pickup_time": ("what time should the cab", "pickup time", "कितने बजे", "a qué hora"),
}


def _extract_allowed_tokens(state: ConversationState, decision: DialogueDecision) -> Set[str]:
    allowed: Set[str] = set()
    for val in list(state.get_collected_slots().values()) + [v for _, v in decision.captured]:
        if isinstance(val, str):
            for tok in re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", val.lower()):
                allowed.add(tok)
    return allowed


class OutputGuard:
    """
    Stateful clause-by-clause guard for `llm_phrase` turns.

    Accumulates approved clauses sent to TTS so that if a later clause trips a rule,
    further LLM output stops cleanly and the user hears either the full templated
    fallback (if nothing was sent yet) or only the pending question (if a partial
    acknowledgement was already spoken without a question).
    """

    def __init__(
        self,
        decision: DialogueDecision,
        state: ConversationState,
        today: Optional[date] = None,
        max_words: Optional[int] = None,
    ) -> None:
        self.decision = decision
        self.state = state
        self.today = today
        if max_words is not None:
            self.max_words = max_words
        elif decision.action == "greet_or_assist":
            self.max_words = 90
        elif decision.action == "answer_then_return":
            self.max_words = 75
        else:
            self.max_words = 45
        self.lang = decision.language if decision.language in ("eng", "hin", "spa") else state.language
        if self.lang not in ("eng", "hin", "spa"):
            self.lang = "eng"
        self.allowed_tokens = _extract_allowed_tokens(state, decision)
        self.fallback_full = clean_tts_text(
            DialogueManager.build_fallback_response(decision, state, today=today)
        )
        self.sent_clauses: List[str] = []
        self.rejected: bool = False
        self.reason: Optional[str] = None

    def _inspect_text(self, clause_text: str, cumulative_text: str) -> Optional[str]:
        if self.decision.action != "complete_booking" and _BOOKING_CLAIM_RE.search(cumulative_text):
            return "booking_claim"

        if _CURRENCY_OR_LARGE_NUM_RE.search(clause_text) or _CURRENCY_OR_LARGE_NUM_RE.search(cumulative_text):
            return "currency_or_number"

        words = re.findall(r"[^\s]+", cumulative_text)
        if len(words) > self.max_words:
            return "too_long"

        # Language & script checks
        if self.lang == "hin":
            has_alpha = bool(re.search(r"[A-Za-z\u0900-\u097F]", cumulative_text))
            has_dev = bool(_DEVANAGARI_RE.search(cumulative_text))
            if has_alpha and not has_dev:
                return "wrong_language"
            for tok in _LATIN_WORD_RE.findall(clause_text.lower()):
                if tok not in self.allowed_tokens:
                    return "wrong_language"
            detected = detect_language_from_text(cumulative_text, default_language="hin", min_margin=1)
            if detected != "hin":
                return "wrong_language"
        elif self.lang == "spa":
            if _DEVANAGARI_RE.search(cumulative_text):
                return "wrong_language"
            for tok in _LATIN_WORD_RE.findall(clause_text.lower()):
                if tok in _ENGLISH_CONTAMINATION_WORDS and tok not in self.allowed_tokens:
                    return "wrong_language"
            detected = detect_language_from_text(cumulative_text, default_language="spa", min_margin=1)
            if detected != "spa":
                return "wrong_language"
        else:
            if _DEVANAGARI_RE.search(cumulative_text):
                return "wrong_language"
            # Strip allowed place/entity words before checking Spanish diacritics or non-English indicators
            non_allowed = " ".join(
                w for w in re.findall(r"[^\s]+", cumulative_text)
                if re.sub(r"[^\w]", "", w.lower()) not in self.allowed_tokens
            )
            if _SPANISH_DIACRITIC_RE.search(non_allowed):
                return "wrong_language"
            detected = detect_language_from_text(non_allowed or cumulative_text, default_language="eng", min_margin=1)
            if detected != "eng":
                return "wrong_language"

        # Tight already-known slot question check
        if "?" in clause_text or "¿" in clause_text:
            low = clause_text.lower()
            known = set(self.decision.collected_slots.keys())
            q_slot = self.decision.question_slot
            for slot_name, cues in _KNOWN_SLOT_QUESTION_CUES.items():
                if slot_name in known and slot_name != q_slot:
                    if any(cue in low for cue in cues):
                        return "asks_known_slot"

        return None

    def check_clause(self, clause: str) -> Tuple[bool, Optional[str]]:
        """
        Validate a single outgoing TTS clause.

        Returns:
          (True, clean_clause) when safe to speak;
          (False, replacement_or_none) when rejected — caller must stop sending further
          LLM clauses for this turn and speak replacement_or_none if non-empty.
        """
        if self.rejected:
            return False, None

        cleaned = clean_tts_text(clause)
        if not cleaned:
            return True, ""

        cumulative = " ".join([*self.sent_clauses, cleaned]).strip()
        reason = self._inspect_text(cleaned, cumulative)
        if reason is None:
            self.sent_clauses.append(cleaned)
            return True, cleaned

        self.rejected = True
        self.reason = reason

        if not self.sent_clauses:
            return False, self.fallback_full

        already_asked = any(("?" in s or "¿" in s) for s in self.sent_clauses)
        if already_asked:
            return False, None
        q = clean_tts_text(self.decision.question or "")
        return False, (q or None)

    def filter_full_text(self, text: str) -> str:
        """Apply clause-by-clause guard to a full REST response string."""
        cleaned = clean_tts_text(text)
        if not cleaned:
            self.rejected = True
            self.reason = "empty"
            return self.fallback_full

        buf = cleaned
        clauses: List[str] = []
        while buf:
            part, rest = extract_next_clause(buf + " ")
            if not part:
                clauses.append(buf.strip())
                break
            clauses.append(part)
            buf = rest.strip()

        emitted: List[str] = []
        for part in clauses:
            ok, out = self.check_clause(part)
            if ok:
                if out:
                    emitted.append(out)
            else:
                if out:
                    emitted.append(out)
                break
        return clean_tts_text(" ".join(emitted)) or self.fallback_full
