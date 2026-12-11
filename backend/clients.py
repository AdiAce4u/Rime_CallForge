"""
Non-blocking async HTTP clients (httpx.AsyncClient) and streaming service wrappers
for Deepgram Nova-3, Groq LLM, Rime Coda TTS, and Google OAuth.
"""

from __future__ import annotations

import asyncio
import base64
import json
import random
import re
import time
from typing import Any, Dict, List, Optional

import httpx

from backend.config import (
    DEEPGRAM_API_KEY,
    DEEPGRAM_MODEL,
    GROQ_API_KEY,
    GROQ_FIRST_TOKEN_TIMEOUT_SEC,
    GROQ_MAX_TOKENS_BY_LANG,
    GROQ_MODEL,
    GROQ_REASONING_EFFORT,
    GROQ_REASONING_FORMAT,
    GROQ_TEMPERATURE,
    GROQ_TOTAL_TIMEOUT_SEC,
    RIME_API_KEY,
    RIME_DEFAULT_VOICE,
    RIME_MODEL_ID,
    logger,
)
from backend.text_utils import ThinkTagStripper, clean_tts_text, extract_next_clause

_groq_client: Optional[httpx.AsyncClient] = None
_rime_client: Optional[httpx.AsyncClient] = None
_deepgram_client: Optional[httpx.AsyncClient] = None
_oauth_client: Optional[httpx.AsyncClient] = None


def _pool_limits() -> httpx.Limits:
    return httpx.Limits(max_keepalive_connections=20, max_connections=50, keepalive_expiry=120.0)


def get_groq_client() -> httpx.AsyncClient:
    global _groq_client
    if _groq_client is None or _groq_client.is_closed:
        _groq_client = httpx.AsyncClient(
            timeout=httpx.Timeout(15.0, connect=5.0),
            limits=_pool_limits(),
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
        )
    return _groq_client


def get_rime_client() -> httpx.AsyncClient:
    global _rime_client
    if _rime_client is None or _rime_client.is_closed:
        _rime_client = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=5.0),
            limits=_pool_limits(),
            headers={
                "Authorization": f"Bearer {RIME_API_KEY}",
                "Content-Type": "application/json",
                "Accept": "audio/wav",
            },
        )
    return _rime_client


def get_deepgram_client() -> httpx.AsyncClient:
    global _deepgram_client
    if _deepgram_client is None or _deepgram_client.is_closed:
        _deepgram_client = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=5.0),
            limits=_pool_limits(),
            headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"},
        )
    return _deepgram_client


def get_oauth_client() -> httpx.AsyncClient:
    global _oauth_client
    if _oauth_client is None or _oauth_client.is_closed:
        _oauth_client = httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, connect=5.0),
            limits=_pool_limits(),
        )
    return _oauth_client


async def prewarm_connection_pools() -> None:
    """Prewarm TCP/TLS keep-alive pools to Groq and Rime without blocking the event loop."""
    logger.info("Prewarming persistent async connection pools to Groq and Rime APIs...")

    async def _warm_groq() -> None:
        if not GROQ_API_KEY:
            return
        try:
            await get_groq_client().post(
                "https://api.groq.com/openai/v1/chat/completions",
                json={"model": GROQ_MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
                timeout=5.0,
            )
        except Exception as e:
            logger.debug(f"Groq prewarm note: {e}")

    async def _warm_rime() -> None:
        if not RIME_API_KEY:
            return
        try:
            await get_rime_client().post(
                "https://users.rime.ai/v1/rime-tts",
                json={"text": "Hi", "speaker": RIME_DEFAULT_VOICE, "modelId": RIME_MODEL_ID, "lang": "eng"},
                timeout=5.0,
            )
        except Exception as e:
            logger.debug(f"Rime prewarm note: {e}")

    await asyncio.gather(_warm_groq(), _warm_rime(), return_exceptions=True)
    logger.info("Async connection pools prewarmed and ready.")


async def close_connection_pools() -> None:
    """Close all persistent httpx.AsyncClient pools cleanly on shutdown."""
    global _groq_client, _rime_client, _deepgram_client, _oauth_client
    for client in (_groq_client, _rime_client, _deepgram_client, _oauth_client):
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception:
                pass
    _groq_client = None
    _rime_client = None
    _deepgram_client = None
    _oauth_client = None


async def run_stt_async(audio_bytes: bytes, content_type: str = "audio/webm") -> Dict[str, Any]:
    """Batch Deepgram Nova-3 transcription used by REST fallback and Live Audio Transcriber."""
    start = time.perf_counter()
    url = f"https://api.deepgram.com/v1/listen?model={DEEPGRAM_MODEL}&smart_format=true&language=multi"
    headers = {"Content-Type": content_type or "audio/webm"}
    try:
        res = await get_deepgram_client().post(url, headers=headers, content=audio_bytes, timeout=10.0)
        elapsed = (time.perf_counter() - start) * 1000
        if res.status_code == 200:
            data = res.json()
            channels = data.get("results", {}).get("channels", [])
            transcript = ""
            language = "en"
            confidence = 0.0
            if channels and channels[0].get("alternatives"):
                alt = channels[0]["alternatives"][0]
                transcript = alt.get("transcript", "").strip()
                confidence = round(alt.get("confidence", 0.0), 2)
                langs = alt.get("languages", [])
                if langs:
                    language = langs[0]
                elif alt.get("language"):
                    language = alt.get("language")
            return {
                "transcript": transcript,
                "language": language,
                "confidence": confidence,
                "latency_ms": round(elapsed, 1),
            }
        logger.error(f"Deepgram STT HTTP {res.status_code}: {res.text}")
        return {"transcript": "", "language": "en", "confidence": 0.0, "latency_ms": round(elapsed, 1)}
    except Exception as e:
        elapsed = (time.perf_counter() - start) * 1000
        logger.exception(f"Deepgram error: {e}")
        return {"transcript": "", "language": "en", "confidence": 0.0, "latency_ms": round(elapsed, 1)}


def _trim_to_sentence_end(text: str) -> str:
    """Trim partial/truncated text back to the last complete sentence terminator."""
    cleaned = clean_tts_text(text)
    if not cleaned:
        return ""
    matches = list(re.finditer(r"(?:[!?।॥]|(?<!\d)\.(?!\d))", cleaned))
    if not matches:
        return ""
    return cleaned[: matches[-1].end()].strip()


async def stream_groq_clauses(
    messages: List[Dict[str, str]],
    clause_queue: asyncio.Queue[Optional[str]],
    telemetry: Dict[str, Any],
    groq_client: Optional[httpx.AsyncClient] = None,
    fallback_text: Optional[str] = None,
    language: str = "eng",
) -> None:
    """
    Stream SSE tokens from Groq LLM, strip reasoning/emojis, and push
    complete sentence/clause segments onto clause_queue for immediate TTS synthesis.
    Enforces first-token (4s) and total (8s) timeouts, 1 retry on connect errors/429
    only before the first token streams, sentence-end trimming when finish_reason=='length',
    and empty-output templated fallback so the user never receives silence.
    """
    llm_start = time.perf_counter()
    url = "https://api.groq.com/openai/v1/chat/completions"
    lang_key = language if language in GROQ_MAX_TOKENS_BY_LANG else "eng"
    max_tokens = GROQ_MAX_TOKENS_BY_LANG.get(lang_key, 120)
    payload: Dict[str, Any] = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": GROQ_TEMPERATURE,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if GROQ_REASONING_EFFORT:
        payload["reasoning_effort"] = GROQ_REASONING_EFFORT
    if GROQ_REASONING_FORMAT:
        payload["reasoning_format"] = GROQ_REASONING_FORMAT

    telemetry["llm_empty"] = False
    telemetry["llm_timeout"] = False
    telemetry["fallback_used"] = False

    stripper = ThinkTagStripper()
    buffer = ""
    client = groq_client or get_groq_client()
    emitted_count = 0
    first_token_seen = False
    truncated_by_length = False

    req_timeout = httpx.Timeout(
        timeout=GROQ_TOTAL_TIMEOUT_SEC,
        connect=GROQ_FIRST_TOKEN_TIMEOUT_SEC,
        read=GROQ_FIRST_TOKEN_TIMEOUT_SEC,
    )

    try:
        for attempt in range(2):
            should_retry = False
            try:
                async with client.stream("POST", url, json=payload, timeout=req_timeout) as res:
                    if res.status_code != 200:
                        body = (await res.aread()).decode("utf-8", errors="replace")
                        if 400 <= res.status_code < 500:
                            logger.warning(f"Groq LLM HTTP {res.status_code}: {body}")
                        else:
                            logger.error(f"Groq LLM HTTP {res.status_code}: {body}")
                        if res.status_code == 429 and attempt == 0 and not first_token_seen:
                            logger.warning("Groq HTTP 429; retrying once with jittered backoff.")
                            should_retry = True
                        else:
                            break
                    else:
                        ait = res.aiter_lines().__aiter__()
                        total_deadline = time.perf_counter() + GROQ_TOTAL_TIMEOUT_SEC
                        first_token_deadline = time.perf_counter() + GROQ_FIRST_TOKEN_TIMEOUT_SEC

                        while True:
                            now_ts = time.perf_counter()
                            deadline = total_deadline if first_token_seen else min(total_deadline, first_token_deadline)
                            remaining = deadline - now_ts
                            if remaining <= 0:
                                raise asyncio.TimeoutError("Groq streaming deadline exceeded")

                            try:
                                line = await asyncio.wait_for(ait.__anext__(), timeout=remaining)
                            except StopAsyncIteration:
                                break
                            except asyncio.TimeoutError:
                                telemetry["llm_timeout"] = True
                                raise

                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue

                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            choice0 = choices[0]
                            if choice0.get("finish_reason") == "length":
                                truncated_by_length = True
                            delta = choice0.get("delta") or {}
                            raw_token = delta.get("content") or ""
                            if not raw_token:
                                continue

                            visible_token = stripper.feed(raw_token)
                            if not visible_token:
                                continue

                            first_token_seen = True
                            if telemetry.get("llm_ttft_ms") is None:
                                telemetry["llm_ttft_ms"] = round((time.perf_counter() - llm_start) * 1000, 1)

                            buffer += visible_token
                            while True:
                                clause, buffer = extract_next_clause(buffer)
                                if not clause:
                                    break
                                cleaned = clean_tts_text(clause)
                                if cleaned:
                                    await clause_queue.put(cleaned)
                                    emitted_count += 1
            except (httpx.ConnectError, httpx.ConnectTimeout) as conn_err:
                if attempt == 0 and not first_token_seen:
                    logger.warning(f"Groq connect error ({conn_err}); retrying once.")
                    should_retry = True
                else:
                    raise

            if should_retry:
                await asyncio.sleep(random.uniform(0.05, 0.25))
                continue
            break

        tail = stripper.flush()
        if tail:
            buffer += tail
        if truncated_by_length:
            final_clause = _trim_to_sentence_end(buffer)
        else:
            final_clause = clean_tts_text(buffer)
        if final_clause:
            first_token_seen = True
            if telemetry.get("llm_ttft_ms") is None:
                telemetry["llm_ttft_ms"] = round((time.perf_counter() - llm_start) * 1000, 1)
            await clause_queue.put(final_clause)
            emitted_count += 1

        telemetry["llm_ms"] = round((time.perf_counter() - llm_start) * 1000, 1)
        if telemetry.get("llm_ttft_ms") is None:
            telemetry["llm_ttft_ms"] = telemetry["llm_ms"]
    except asyncio.CancelledError:
        raise
    except (asyncio.TimeoutError, httpx.TimeoutException) as te:
        elapsed = round((time.perf_counter() - llm_start) * 1000, 1)
        logger.warning(f"Groq timeout: {te}")
        telemetry["llm_timeout"] = True
        if telemetry.get("llm_ttft_ms") is None:
            telemetry["llm_ttft_ms"] = elapsed
        telemetry["llm_ms"] = elapsed
    except Exception as e:
        elapsed = round((time.perf_counter() - llm_start) * 1000, 1)
        logger.exception(f"Groq streaming error: {e}")
        if telemetry.get("llm_ttft_ms") is None:
            telemetry["llm_ttft_ms"] = elapsed
        telemetry["llm_ms"] = elapsed
    finally:
        if emitted_count == 0:
            telemetry["llm_empty"] = True
            telemetry["fallback_used"] = True
            fb = clean_tts_text(
                fallback_text or "I am ready to help you with your booking. What destination do you need?"
            )
            if fb:
                await clause_queue.put(fb)
        await clause_queue.put(None)


async def run_llm_async(
    messages: List[Dict[str, str]],
    language: str = "eng",
    fallback_text: Optional[str] = None,
    groq_client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Collect a streamed Groq completion for REST fallback endpoints."""
    clause_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
    telemetry: Dict[str, Any] = {"llm_ttft_ms": None, "llm_ms": 0.0}
    await stream_groq_clauses(
        messages,
        clause_queue,
        telemetry,
        groq_client=groq_client,
        fallback_text=fallback_text,
        language=language,
    )

    clauses: List[str] = []
    while True:
        item = await clause_queue.get()
        if item is None:
            break
        clauses.append(item)

    reply = clean_tts_text(" ".join(clauses))
    return {
        "text": reply,
        "latency_ms": telemetry["llm_ms"],
        "ttft_ms": telemetry["llm_ttft_ms"] or telemetry["llm_ms"],
        "llm_empty": telemetry.get("llm_empty", False),
        "llm_timeout": telemetry.get("llm_timeout", False),
        "fallback_used": telemetry.get("fallback_used", False),
    }


async def run_tts_async(
    text: str,
    speaker: str = "astra",
    model_id: str = "coda",
    lang: str = "eng",
    speed: float = 1.0,
) -> Dict[str, Any]:
    """Synthesize a clean sentence/clause to base64 WAV via Rime Coda."""
    start = time.perf_counter()
    cleaned = clean_tts_text(text)
    if not cleaned:
        return {"audio_base64": "", "latency_ms": 0.0}

    url = "https://users.rime.ai/v1/rime-tts"
    payload: Dict[str, Any] = {
        "text": cleaned,
        "speaker": speaker or RIME_DEFAULT_VOICE,
        "modelId": model_id or RIME_MODEL_ID,
        "lang": lang or "eng",
        "reduceLatency": True,
    }
    if speed != 1.0:
        payload["speedAlpha"] = speed

    try:
        res = await get_rime_client().post(url, json=payload, timeout=10.0)
        elapsed = (time.perf_counter() - start) * 1000
        if res.status_code == 200:
            b64 = base64.b64encode(res.content).decode("utf-8")
            return {"audio_base64": b64, "latency_ms": round(elapsed, 1)}
        logger.error(f"Rime TTS HTTP {res.status_code}: {res.text}")
        return {"audio_base64": "", "latency_ms": round(elapsed, 1)}
    except asyncio.CancelledError:
        raise
    except Exception as e:
        elapsed = (time.perf_counter() - start) * 1000
        logger.exception(f"Rime error: {e}")
        return {"audio_base64": "", "latency_ms": round(elapsed, 1)}
