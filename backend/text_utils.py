"""
Text sanitization, streaming think-tag stripping, language routing,
and sentence/clause boundary splitting utilities for low-latency TTS.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from backend.config import VOICE_PROFILES

# High-frequency Hindi & Hinglish markers (excluding loanwords and city/transport nouns)
_HINDI_INDICATORS = frozenset({
    "kya", "hai", "hain", "kyon", "kaise", "kripya", "namaste", "namaskar",
    "kaun", "batao", "bataiye", "samjha", "samjhao", "samjhaiye", "madad",
    "sakte", "sakta", "sakti", "hoga", "hogi", "hote", "hoti", "accha", "theek",
    "pucho", "puchna", "sawal", "prashna", "uttar", "mujhe", "mera", "meri",
    "aap", "tum", "yeh", "woh", "nahi", "haan",
    "karni", "karna", "karenge", "kijiye", "bhi", "jana",
    "shukriya", "kitna", "kitne", "kitni", "chalna", "chalo", "chahiye", "dhanyawad",
    "dhanyavaad", "pranam", "jaldi", "taraf", "idhar", "udhar", "baat", "shuru",
    "kal", "aaj", "parso", "liye", "mein", "raat", "baje", "karo",
})

_SPANISH_INDICATORS = frozenset({
    "hola", "gracias", "qué", "que", "dónde", "donde", "cómo", "como", "cuándo", "cuando",
    "quiero", "necesito", "ayuda", "estudiar", "aprender", "explicar", "explica",
    "profesor", "profe", "clase", "curso", "reserva", "reservar", "vuelo", "vuelos",
    "tren", "trenes", "habitación", "habitacion", "noches", "noche", "mañana", "manana",
    "hoy", "ahora", "desde", "hasta", "para", "un", "una", "unos", "unas", "en",
    "del", "al", "el", "la", "los", "las", "de", "con", "pasajeros", "personas",
    "huéspedes", "huespedes", "ciudad", "destino", "origen", "mejor", "cambiar",
    "cambia", "cancelar", "anular", "confirmo", "adelante", "claro",
    "dos", "tres", "cuatro", "cinco", "seis",
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
    "septiembre", "octubre", "noviembre", "diciembre",
    "lunes", "martes", "jueves", "viernes", "domingo",
})

_SPANISH_PHRASES = (
    "por favor",
    "buenos días",
    "buenas tardes",
    "buenas noches",
    "pasado mañana",
)

# Unicode emoji & symbol blocks (preserves Devanagari U+0900..U+097F and ZWJ conjuncts)
EMOJI_PATTERN = re.compile(
    "["
    "\U0001f600-\U0001f64f"
    "\U0001f300-\U0001f5ff"
    "\U0001f680-\U0001f6ff"
    "\U0001f1e0-\U0001f1ff"
    "\U00002600-\U000027bf"
    "\U000024c2-\U0001f251"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001faff"
    "\ufe0f"
    "]+",
    flags=re.UNICODE,
)


def clean_tts_text(text: str) -> str:
    """Strip reasoning blocks, markdown formatting, and emojis while preserving word spacing."""
    if not text:
        return ""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text)
    text = EMOJI_PATTERN.sub("", text)
    text = re.sub(r"```[\w-]*\n[\s\S]*?```", "", text)
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"(?:^|\s)#{1,6}\s+", " ", text)
    text = re.sub(r"\*{1,3}(.*?)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}(.*?)_{1,3}", r"\1", text)
    text = re.sub(r"~~(.*?)~~", r"\1", text)
    text = re.sub(r"[*_~#]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


class ThinkTagStripper:
    """Incremental streaming filter that strips <think>...</think> reasoning blocks."""

    def __init__(self) -> None:
        self._inside_think = False
        self._carry = ""

    def feed(self, token: str) -> str:
        """Process one streamed token and return only user-visible text."""
        text = self._carry + token
        self._carry = ""
        out: List[str] = []

        while text:
            if self._inside_think:
                end_idx = text.find("</think>")
                if end_idx != -1:
                    self._inside_think = False
                    text = text[end_idx + len("</think>") :]
                else:
                    if len(text) > 8:
                        self._carry = text[-8:]
                    text = ""
            else:
                start_idx = text.find("<think>")
                if start_idx != -1:
                    out.append(text[:start_idx])
                    self._inside_think = True
                    text = text[start_idx + len("<think>") :]
                else:
                    # Buffer a trailing prefix if it could be the start of "<think>"
                    last_lt = text.rfind("<")
                    if last_lt != -1 and len(text) - last_lt < 7 and "<think>".startswith(text[last_lt:]):
                        out.append(text[:last_lt])
                        self._carry = text[last_lt:]
                        text = ""
                    else:
                        out.append(text)
                        text = ""

        return "".join(out)

    def flush(self) -> str:
        """Flush any buffered non-thinking trailing characters at end of stream."""
        if self._inside_think:
            self._carry = ""
            return ""
        rem = self._carry
        self._carry = ""
        return rem


_ENGLISH_INDICATORS = frozenset({
    "i", "me", "my", "you", "your", "we", "the", "a", "an", "to", "from", "in", "at", "on", "for",
    "is", "are", "am", "was", "will", "would", "can", "could", "please", "thanks", "thank",
    "yes", "yeah", "hi", "hello", "hey", "help",
    "book", "reserve", "find", "search", "want", "need", "change", "cancel", "confirm",
    "flight", "flights", "train", "trains", "cab", "cabs", "room", "stay",
    "today", "tomorrow", "tonight", "now", "next", "nights", "night", "passengers", "people",
})


def detect_language_from_text(
    text: str,
    default_language: str = "eng",
    min_margin: int = 2,
) -> str:
    """
    Detect English ('eng'), Hindi ('hin'), or Spanish ('spa') from user text.
    Uses strong script/diacritic signals and scored indicator hits, requiring a
    margin >= min_margin (2 for active sessions, 1 for fresh sessions) to switch
    away from default_language.
    """
    default_lang = default_language if default_language in ("eng", "hin", "spa") else "eng"
    if not text or not text.strip():
        return default_lang
    if re.search(r"[\u0900-\u097F]", text):
        return "hin"
    lower = text.lower()
    if any(c in lower for c in ("ñ", "á", "é", "í", "ó", "ú", "ü", "¿", "¡")):
        return "spa"

    words = set(re.findall(r"\b\w+\b", lower))
    if not words:
        return default_lang

    scores: Dict[str, int] = {
        "eng": len(words & _ENGLISH_INDICATORS),
        "hin": len(words & _HINDI_INDICATORS),
        "spa": len(words & _SPANISH_INDICATORS),
    }
    for phrase in _SPANISH_PHRASES:
        if phrase in lower:
            scores["spa"] += 2

    max_score = max(scores.values())
    if max_score == 0:
        return default_lang

    top_langs = [lang for lang, sc in scores.items() if sc == max_score]
    if len(top_langs) > 1:
        return default_lang

    best_lang = top_langs[0]
    if best_lang == default_lang:
        return default_lang
    required_margin = max(1, min_margin)
    if (scores[best_lang] - scores[default_lang]) >= required_margin:
        return best_lang
    return default_lang


def resolve_voice_profile(detected_key: str, preferred_voice: Optional[str] = None) -> Dict[str, str]:
    """Select Rime voice profile, keeping Hindi/Spanish auto-switch and English speaker choice."""
    profile = dict(VOICE_PROFILES.get(detected_key, VOICE_PROFILES["eng"]))
    if detected_key == "eng" and preferred_voice in ("astra", "marsh"):
        profile["speaker"] = preferred_voice
    return profile


def build_language_directive(detected_key: str) -> str:
    """Build strict conciseness and script directives for the LLM turn."""
    if detected_key == "hin":
        return (
            "The user spoke Hindi. You MUST respond strictly in natural, conversational Hindi "
            "using clean Devanagari script. Keep reply strictly 1 to 2 short sentences under 35 words. "
            "Do NOT use English words except place names."
        )
    if detected_key == "spa":
        return (
            "The user spoke Spanish. You MUST respond strictly in natural, conversational Spanish. "
            "Keep reply strictly 1 to 2 short sentences under 35 words. "
            "Do NOT use English words except place names."
        )
    return (
        "The user spoke English. You MUST respond strictly in natural, conversational English. "
        "Keep reply strictly 1 to 2 short sentences under 35 words."
    )


def extract_next_clause(buffer: str) -> Tuple[Optional[str], str]:
    """
    Split a streaming token buffer at the earliest natural sentence or clause boundary.
    Returns (clause, remaining_buffer) or (None, buffer) when more tokens are needed.
    """
    # Split on sentence-ending punctuation followed by whitespace (avoids splitting decimals like 3.5)
    sentence_match = re.search(r"(?:[!?।॥]|(?<!\d)\.(?!\d))\s+", buffer)
    if sentence_match:
        split_at = sentence_match.end()
        clause = buffer[:split_at].strip()
        if clause:
            return clause, buffer[split_at:]

    # Split long utterances on clause punctuation for faster time-to-first-audio
    if len(buffer) >= 24:
        clause_match = re.search(r"[,;:—]\s+", buffer[16:])
        if clause_match:
            split_at = 16 + clause_match.end()
            clause = buffer[:split_at].strip()
            if clause:
                return clause, buffer[split_at:]

    return None, buffer
