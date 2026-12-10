"""
Preflight diagnostic check for Deepgram Nova-3, Groq LLM, and Rime Coda TTS.
Uses httpx so it shares the exact runtime dependencies in requirements.txt.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
import httpx

load_dotenv()


def print_status(component: str, status: str, details: str = "") -> None:
    detail_str = f" - {details}" if details else ""
    print(f"[{status}] {component}{detail_str}")


def run_preflight() -> bool:
    print("=" * 65)
    print("       SAARTHI VOICE CONCIERGE PREFLIGHT CHECK")
    print("=" * 65)

    all_passed = True

    deepgram_key = os.getenv("DEEPGRAM_API_KEY", "")
    groq_key = os.getenv("GROQ_API_KEY", "")
    rime_key = os.getenv("RIME_API_KEY", "")

    missing = []
    if not deepgram_key:
        missing.append("DEEPGRAM_API_KEY")
    if not groq_key:
        missing.append("GROQ_API_KEY")
    if not rime_key:
        missing.append("RIME_API_KEY")

    if missing:
        print_status("Environment", "FAIL", f"Missing variables: {', '.join(missing)}")
        all_passed = False
    else:
        print_status("Environment", "PASS", "All required API keys are present.")

    with httpx.Client(timeout=10.0) as client:
        # 1. Groq LLM check
        if groq_key:
            groq_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
            try:
                res = client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    json={
                        "model": groq_model,
                        "messages": [{"role": "user", "content": "Respond with OK"}],
                        "max_tokens": 5,
                    },
                )
                if res.status_code == 200:
                    reply = res.json()["choices"][0]["message"]["content"].strip()
                    print_status("Groq LLM", "PASS", f"{groq_model} -> '{reply}'")
                else:
                    print_status("Groq LLM", "FAIL", f"HTTP {res.status_code}: {res.text}")
                    all_passed = False
            except Exception as e:
                print_status("Groq LLM", "FAIL", str(e))
                all_passed = False

        # 2. Rime TTS check
        if rime_key:
            voice = os.getenv("RIME_VOICE_ID", "astra")
            model = os.getenv("RIME_MODEL_ID", "coda")
            try:
                res = client.post(
                    "https://users.rime.ai/v1/rime-tts",
                    headers={
                        "Authorization": f"Bearer {rime_key}",
                        "Content-Type": "application/json",
                        "Accept": "audio/wav",
                    },
                    json={"text": "Preflight check successful.", "speaker": voice, "modelId": model, "lang": "eng"},
                )
                if res.status_code == 200:
                    with open("preflight_output.wav", "wb") as f:
                        f.write(res.content)
                    print_status("Rime TTS", "PASS", f"Audio clip saved -> preflight_output.wav ({voice}/{model})")
                else:
                    print_status("Rime TTS", "FAIL", f"HTTP {res.status_code}: {res.text}")
                    all_passed = False
            except Exception as e:
                print_status("Rime TTS", "FAIL", str(e))
                all_passed = False

        # 3. Deepgram STT auth check
        if deepgram_key:
            try:
                res = client.get(
                    "https://api.deepgram.com/v1/projects",
                    headers={"Authorization": f"Token {deepgram_key}"},
                )
                if res.status_code in (200, 201):
                    print_status("Deepgram STT", "PASS", "API key authenticated.")
                else:
                    print_status("Deepgram STT", "FAIL", f"HTTP {res.status_code}: {res.text}")
                    all_passed = False
            except Exception as e:
                print_status("Deepgram STT", "FAIL", str(e))
                all_passed = False

    print("=" * 65)
    print(" SUCCESS: ALL SYSTEMS READY" if all_passed else " ATTENTION: Some checks failed.")
    print("=" * 65)
    return all_passed


if __name__ == "__main__":
    sys.exit(0 if run_preflight() else 1)
