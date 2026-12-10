"""Vercel serverless ASGI entrypoint for Saarthi Voice Concierge."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.final import app  # noqa: E402, F401
