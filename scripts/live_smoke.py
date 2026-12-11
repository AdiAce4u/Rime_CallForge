"""
Live Groq smoke verification script (Phase 3-PRE).

Reads GROQ_API_KEY and config from `.env`, checks whether GROQ_MODEL appears in
GET /openai/v1/models, and sends one real streaming POST /openai/v1/chat/completions
request built with the production `build_response_messages` builder.
Prints HTTP status, raw body on non-200, first-token latency, and streamed text.
"""

from __future__ import annotations

import asyncio
from datetime import date
import json
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.config import (
    GROQ_API_KEY,
    GROQ_FIRST_TOKEN_TIMEOUT_SEC,
    GROQ_MAX_TOKENS_BY_LANG,
    GROQ_MODEL,
    GROQ_REASONING_EFFORT,
    GROQ_REASONING_FORMAT,
    GROQ_TEMPERATURE,
    GROQ_TOTAL_TIMEOUT_SEC,
    load_system_prompt,
)
from backend.conversation_state import Session
from backend.dialogue_manager import DialogueManager, build_response_messages
from backend.text_utils import ThinkTagStripper, build_language_directive


async def run_live_smoke() -> int:
    if not GROQ_API_KEY:
        print("GROQ_API_KEY not set in environment/.env; live smoke not run.")
        return 0

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    timeout = httpx.Timeout(
        timeout=GROQ_TOTAL_TIMEOUT_SEC,
        connect=GROQ_FIRST_TOKEN_TIMEOUT_SEC,
        read=GROQ_FIRST_TOKEN_TIMEOUT_SEC,
    )

    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        models_res = await client.get("https://api.groq.com/openai/v1/models")
        print(f"GET /openai/v1/models -> HTTP {models_res.status_code}")
        if models_res.status_code == 200:
            model_ids = [m.get("id") for m in models_res.json().get("data", []) if isinstance(m, dict)]
            present = GROQ_MODEL in model_ids
            print(f"Configured GROQ_MODEL={GROQ_MODEL!r} present_in_models={present}")
        else:
            print(f"Models raw body: {models_res.text}")

        sess = Session(session_id="live_smoke")
        turn_today = date(2026, 12, 11)
        user_text = "I need a hotel in Goa"
        sess.state.process_user_utterance(user_text, language="eng", today=turn_today)
        decision = DialogueManager.decide(sess.state, today=turn_today)
        messages = build_response_messages(
            session=sess,
            user_text=user_text,
            decision=decision,
            system_prompt=load_system_prompt(),
            language_directive=build_language_directive("eng"),
            today=turn_today,
        )

        payload = {
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": GROQ_TEMPERATURE,
            "max_tokens": GROQ_MAX_TOKENS_BY_LANG.get("eng", 120),
            "stream": True,
        }
        if GROQ_REASONING_EFFORT:
            payload["reasoning_effort"] = GROQ_REASONING_EFFORT
        if GROQ_REASONING_FORMAT:
            payload["reasoning_format"] = GROQ_REASONING_FORMAT

        stripper = ThinkTagStripper()
        start = time.perf_counter()
        ttft_ms = None
        chunks: list[str] = []

        async with client.stream("POST", "https://api.groq.com/openai/v1/chat/completions", json=payload) as res:
            print(f"POST /openai/v1/chat/completions -> HTTP {res.status_code}")
            if res.status_code != 200:
                body = (await res.aread()).decode("utf-8", errors="replace")
                print(f"Non-200 raw body: {body}")
                return 1

            async for line in res.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                delta = ((chunk.get("choices") or [{}])[0]).get("delta") or {}
                tok = delta.get("content") or ""
                vis = stripper.feed(tok)
                if vis:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - start) * 1000, 1)
                    chunks.append(vis)
            tail = stripper.flush()
            if tail:
                chunks.append(tail)

        print(f"First-token latency: {ttft_ms} ms")
        print(f"Text: {''.join(chunks).strip()!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_live_smoke()))
