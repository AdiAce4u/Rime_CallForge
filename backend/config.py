"""
Configuration, credentials, voice profiles, and system prompt loading.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
from typing import Dict

from dotenv import load_dotenv

# Ensure UTF-8 console output on Windows environments
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("saarthi-voice-agent")

# -----------------------------------------------------------------------------
# Directory Paths
# -----------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

# -----------------------------------------------------------------------------
# Provider Credentials & Model Configuration
# -----------------------------------------------------------------------------
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
DEEPGRAM_MODEL = os.getenv("DEEPGRAM_MODEL", "nova-3")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "none")
GROQ_REASONING_FORMAT = os.getenv("GROQ_REASONING_FORMAT", "hidden")
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.5"))
GROQ_MAX_TOKENS_BY_LANG: Dict[str, int] = {
    "eng": int(os.getenv("GROQ_MAX_TOKENS_ENG", "120")),
    "spa": int(os.getenv("GROQ_MAX_TOKENS_SPA", "160")),
    "hin": int(os.getenv("GROQ_MAX_TOKENS_HIN", "280")),
}
GROQ_FIRST_TOKEN_TIMEOUT_SEC = float(os.getenv("GROQ_FIRST_TOKEN_TIMEOUT_SEC", "4.0"))
GROQ_TOTAL_TIMEOUT_SEC = float(os.getenv("GROQ_TOTAL_TIMEOUT_SEC", "8.0"))
LLM_EXTRACT_ENABLED = os.getenv("LLM_EXTRACT_ENABLED", "true").lower() in ("1", "true", "yes")
LLM_EXTRACT_MODEL = os.getenv("LLM_EXTRACT_MODEL", GROQ_MODEL)
LLM_EXTRACT_TIMEOUT_SEC = float(os.getenv("LLM_EXTRACT_TIMEOUT_SEC", "1.5"))

RIME_API_KEY = os.getenv("RIME_API_KEY", "")
RIME_MODEL_ID = os.getenv("RIME_MODEL_ID", "coda")
RIME_DEFAULT_VOICE = os.getenv("RIME_VOICE_ID", "astra")
RIME_HINDI_VOICE = os.getenv("RIME_HINDI_VOICE", "nadi")
RIME_SPANISH_VOICE = os.getenv("RIME_SPANISH_VOICE", "luz")

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")

PORT = int(os.getenv("PORT", "8000"))
HOST = os.getenv("HOST", "0.0.0.0")
MAX_HISTORY_MESSAGES = 20
FORM_PREVIEW_ENABLED = os.getenv("FORM_PREVIEW_ENABLED", "false").lower() in ("1", "true", "yes")

# -----------------------------------------------------------------------------
# Multilingual Voice Profiles (Rime Coda Catalog)
# -----------------------------------------------------------------------------
VOICE_PROFILES: Dict[str, Dict[str, str]] = {
    "eng": {
        "model": "coda",
        "speaker": RIME_DEFAULT_VOICE,
        "lang": "eng",
        "name": "English",
    },
    "hin": {
        "model": "coda",
        "speaker": RIME_HINDI_VOICE,
        "lang": "hin",
        "name": "Hindi",
    },
    "spa": {
        "model": "coda",
        "speaker": RIME_SPANISH_VOICE,
        "lang": "spa",
        "name": "Spanish",
    },
    "fra": {
        "model": "coda",
        "speaker": os.getenv("RIME_FRENCH_VOICE", "aurelie"),
        "lang": "fra",
        "name": "French",
    },
    "ger": {
        "model": "coda",
        "speaker": os.getenv("RIME_GERMAN_VOICE", "greta"),
        "lang": "ger",
        "name": "German",
    },
}

DEFAULT_SYSTEM_PROMPT = (
    "You are Saarthi Apex Concierge, an ultra-fast, professional, and courteous voice assistant "
    "for booking flights, trains, hotels, and cabs. "
    "Rules: "
    "1. Respond directly in the same language the user uses (English, Hindi, or Spanish). "
    "For Hindi, use clean Devanagari script or natural conversational Hinglish. "
    "2. Keep responses brief: strictly 1 to 2 clear sentences under 25 words. "
    "3. Never use emojis, asterisks, bullet points, or markdown. Speak purely for audio delivery. "
    "4. Confirm booking details, destinations, dates, and ask quick concise follow-up questions when needed."
)


def load_system_prompt() -> str:
    """Load the concierge system prompt from disk, falling back to the built-in default."""
    prompt_file = os.getenv("SYSTEM_PROMPT_FILE", "system_prompt.txt")
    candidates = [Path(prompt_file), ROOT_DIR / prompt_file, BACKEND_DIR / prompt_file]
    for path in candidates:
        if path.exists():
            try:
                content = path.read_text(encoding="utf-8").strip()
                if content:
                    return content
            except Exception:
                pass
    return DEFAULT_SYSTEM_PROMPT
