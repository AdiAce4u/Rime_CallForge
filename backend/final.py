"""
Saarthi Unified Voice Concierge FastAPI Application (backend/final.py)
======================================================================
Provides:
  - Full-duplex bidirectional WebSocket pipeline (`/ws/voice`) connecting
    Deepgram Nova-3 Live Streaming STT, Groq streaming LLM, and Rime Coda TTS
    with sentence/clause streaming and instant server-side barge-in.
  - REST fallback endpoints (`/api/concierge/chat`, `/api/concierge/audio-turn`,
    `/api/tts/synthesize`, `/api/stt/transcribe`, `/api/logs`, `/api/status`,
    and Google OAuth routes).
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
import copy
import inspect
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.parse
import uuid

# Allow launching directly via `python backend/final.py` from repo root
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import websockets

from backend.clients import (
    close_connection_pools,
    get_groq_client,
    get_oauth_client,
    prewarm_connection_pools,
    run_llm_async,
    run_stt_async,
    run_tts_async,
    stream_groq_clauses,
)
from backend.config import (
    DEEPGRAM_API_KEY,
    DEEPGRAM_MODEL,
    FORM_PREVIEW_ENABLED,
    FRONTEND_DIR,
    GOOGLE_CLIENT_ID,
    GOOGLE_CLIENT_SECRET,
    GROQ_API_KEY,
    GROQ_MODEL,
    HOST,
    PORT,
    RIME_API_KEY,
    RIME_DEFAULT_VOICE,
    RIME_MODEL_ID,
    VOICE_PROFILES,
    load_system_prompt,
    logger,
)
from backend.conversation_state import ConversationState, Session, SessionManager
from backend.dates import today_for
from backend.dialogue_manager import DialogueDecision, DialogueManager, build_response_messages
from backend.extraction import BOOKING_SLOT_SCHEMAS, IntentSlotExtractor
from backend.form import form_payload, format_slot_display, localized_error_message
from backend.guard import OutputGuard
from backend.llm_extract import extract_hybrid
from backend.state_validator import SlotValidator
from backend.logs import get_log_summary, record_log, service_logs
from backend.text_utils import (
    build_language_directive,
    clean_tts_text,
    detect_language_from_text,
    resolve_voice_profile,
)

# Isolated per-session state & history registry for REST & WS endpoints
session_manager = SessionManager(ttl_seconds=1800.0, max_sessions=500)
http_session_histories = session_manager._sessions
_active_ws_conns: Dict[str, Dict[str, Any]] = {}


# -----------------------------------------------------------------------------
# FastAPI Lifespan & App Initialization
# -----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not os.getenv("VERCEL") and not os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        await prewarm_connection_pools()
    else:
        logger.info("Serverless environment detected: skipping TCP prewarm.")

    async def _session_sweeper_loop() -> None:
        try:
            while True:
                await asyncio.sleep(60.0)
                session_manager.sweep_expired()
        except asyncio.CancelledError:
            pass

    sweeper_task = asyncio.create_task(_session_sweeper_loop())
    try:
        yield
    finally:
        sweeper_task.cancel()
        try:
            await sweeper_task
        except asyncio.CancelledError:
            pass
        await close_connection_pools()


import os  # noqa: E402

app = FastAPI(title="Saarthi Voice Concierge Backend", version="3.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    text: str
    voice: Optional[str] = "astra"
    language: Optional[str] = "en"
    session_id: Optional[str] = None


class SynthesizeRequest(BaseModel):
    text: str
    speaker: Optional[str] = "astra"
    model: Optional[str] = "coda"
    lang: Optional[str] = "eng"
    speed_alpha: Optional[float] = 1.0


@app.get("/api/status")
async def get_status():
    return {
        "stt": {
            "name": f"Deepgram {DEEPGRAM_MODEL.capitalize()} (Live WS)",
            "status": "Connected" if bool(DEEPGRAM_API_KEY) else "Disconnected",
            "model": DEEPGRAM_MODEL,
        },
        "llm": {
            "name": f"Groq ({GROQ_MODEL})",
            "status": "Connected" if bool(GROQ_API_KEY) else "Disconnected",
            "model": GROQ_MODEL,
        },
        "tts": {
            "name": f"Rime {RIME_MODEL_ID.capitalize()} (Sub-Clause)",
            "status": "Connected" if bool(RIME_API_KEY) else "Disconnected",
            "model": RIME_MODEL_ID,
            "default_voice": RIME_DEFAULT_VOICE,
        },
    }


# -----------------------------------------------------------------------------
# Full-Duplex Bidirectional Voice WebSocket (/ws/voice)
# -----------------------------------------------------------------------------
_INTERRUPT_WORDS = frozenset({
    "stop", "wait", "cancel", "hold", "quiet", "pause", "enough", "actually",
    "रुको", "सुनो", "बंद", "नहीं", "para", "espera", "basta", "detente",
})
_FILLER_NOISE_WORDS = frozenset({
    "uh", "um", "uhh", "umm", "ah", "ahh", "eh", "oh", "hmm", "hm", "mm", "mhm",
    "a", "i", "the", "an",
})


def _log_turn_diagnostics(transcript: str, state: ConversationState) -> None:
    """Log single-line diagnostic summary right after extract_and_update/process_user_utterance."""
    updates = (
        list(state.last_update_result.applied_slots.items())
        if state.last_update_result is not None
        else []
    )
    recent_errors = [
        {"slot": e.slot, "value": e.value, "code": e.code, "reason": e.reason}
        for e in state.validation_errors[-3:]
    ]
    logger.info(
        "TURN %r | updates=%s | validation_errors=%s | missing=%s | booking_type=%s",
        transcript,
        updates,
        recent_errors,
        state.get_missing_slots(),
        state.booking_type,
    )


async def _commit_turn_state(
    session: Session,
    user_text: str,
    preferred_voice: Optional[str],
) -> tuple[str, Dict[str, str], DialogueDecision, List[Dict[str, str]]]:
    """Commit state extraction and dialogue decision under session.async_lock before any reply task starts."""
    async with session.async_lock():
        is_fresh = len(session.history) == 0 and session.state.last_extraction is None
        detected_key = detect_language_from_text(
            user_text,
            default_language=session.state.language,
            min_margin=1 if is_fresh else 2,
        )
        profile = resolve_voice_profile(detected_key, preferred_voice)
        turn_today = today_for(session)
        raw = (user_text or "").strip()
        if raw:
            if not session.state.check_and_mark_duplicate(raw):
                extraction, ex_tel = await extract_hybrid(
                    session.state,
                    raw,
                    today=turn_today,
                    lang=detected_key,
                    tz=session.tz,
                )
                session.state.apply_extraction(extraction, today=turn_today)
                session.state.last_extract_telemetry = ex_tel
            else:
                session.state.last_extract_telemetry = {
                    "llm_extract_used": False,
                    "llm_extract_ms": 0.0,
                    "llm_extract_slots": [],
                    "llm_extract_failed": False,
                    "llm_extract_rejected": [],
                }
        _log_turn_diagnostics(user_text, session.state)
        decision = DialogueManager.decide(session.state, today=turn_today)
        llm_messages = build_response_messages(
            session=session,
            user_text=user_text,
            decision=decision,
            system_prompt=load_system_prompt(),
            language_directive=build_language_directive(detected_key),
            today=turn_today,
        )
        return detected_key, profile, decision, llm_messages


async def _call_run_llm_compat(
    messages: List[Dict[str, str]],
    language: str,
    fallback_text: str,
) -> Dict[str, Any]:
    params = inspect.signature(run_llm_async).parameters
    if "language" in params:
        return await run_llm_async(
            messages,
            language=language,
            fallback_text=fallback_text,
            groq_client=get_groq_client(),
        )
    return await run_llm_async(messages)


async def _call_stream_groq_compat(
    messages: List[Dict[str, str]],
    clause_queue: asyncio.Queue[Optional[str]],
    telemetry: Dict[str, Any],
    fallback_text: str,
    language: str,
) -> None:
    params = inspect.signature(stream_groq_clauses).parameters
    if "language" in params:
        await stream_groq_clauses(
            messages,
            clause_queue,
            telemetry,
            groq_client=get_groq_client(),
            fallback_text=fallback_text,
            language=language,
        )
    else:
        await stream_groq_clauses(
            messages,
            clause_queue,
            telemetry,
            groq_client=get_groq_client(),
            fallback_text=fallback_text,
        )


async def _generate_rest_reply(
    session: Session,
    user_text: str,
    preferred_voice: Optional[str],
) -> tuple[str, Dict[str, str], DialogueDecision, str, float, float, Dict[str, Any]]:
    """Run state commit + mode-aware reply generation (verbatim/templated vs guarded llm_phrase) for REST endpoints."""
    detected_key, profile, decision, conversation = await _commit_turn_state(session, user_text, preferred_voice)
    turn_today = today_for(session)
    async with session.async_lock():
        f_state = form_payload(session.state, lang=detected_key, today=turn_today)
        ex_tel = dict(getattr(session.state, "last_extract_telemetry", None) or {})
    mode = decision.mode

    ex_fields = {
        "llm_extract_used": bool(ex_tel.get("llm_extract_used", False)),
        "llm_extract_ms": float(ex_tel.get("llm_extract_ms", 0.0) or 0.0),
        "llm_extract_slots": list(ex_tel.get("llm_extract_slots", [])),
        "llm_extract_failed": bool(ex_tel.get("llm_extract_failed", False)),
        "llm_extract_rejected": list(ex_tel.get("llm_extract_rejected", [])),
    }

    if mode in ("verbatim", "templated"):
        agent_reply = (
            clean_tts_text(DialogueManager.build_fallback_response(decision, session.state, today=turn_today))
            if mode == "templated"
            else clean_tts_text(decision.question or "")
        )
        return (
            detected_key,
            profile,
            decision,
            agent_reply,
            0.0,
            0.0,
            {
                "mode": mode,
                "llm_empty": False,
                "llm_timeout": False,
                "guard_rejected": False,
                "fallback_used": False,
                "form_state": f_state,
                **ex_fields,
            },
        )

    guard = OutputGuard(decision=decision, state=session.state, today=turn_today)
    llm_res = await _call_run_llm_compat(
        conversation,
        language=detected_key,
        fallback_text=guard.fallback_full,
    )
    if llm_res.get("fallback_used"):
        agent_reply = clean_tts_text(llm_res.get("text", "")) or guard.fallback_full
    else:
        agent_reply = guard.filter_full_text(llm_res.get("text", ""))
    llm_ms = float(llm_res.get("latency_ms", 0.0) or 0.0)
    llm_ttft_ms = float(llm_res.get("ttft_ms", llm_ms) or 0.0)
    return (
        detected_key,
        profile,
        decision,
        agent_reply,
        llm_ms,
        llm_ttft_ms,
        {
            "mode": mode,
            "llm_empty": bool(llm_res.get("llm_empty", False)),
            "llm_timeout": bool(llm_res.get("llm_timeout", False)),
            "guard_rejected": guard.rejected,
            "fallback_used": bool(llm_res.get("fallback_used", False) or guard.rejected),
            "form_state": f_state,
            **ex_fields,
        },
    )


def _is_filler_only(text: str) -> bool:
    words = re.findall(r"[\w\u0900-\u097F]+", text.strip().lower())
    return not words or all(w in _FILLER_NOISE_WORDS for w in words)


def _is_agent_echo(user_text: str, active_agent_text: str) -> bool:
    if not active_agent_text:
        return False
    user_words = re.findall(r"[\w\u0900-\u097F]+", user_text.strip().lower())
    if len(user_words) < 2:
        return False
    norm_user = " ".join(user_words)
    norm_agent = " ".join(re.findall(r"[\w\u0900-\u097F]+", active_agent_text.lower()))
    return norm_user in norm_agent


def _is_meaningful_barge_in(
    transcript: str,
    is_final: bool,
    confidence: float = 1.0,
    active_agent_text: str = "",
) -> bool:
    """
    Require real user speech before interrupting agent playback to avoid
    false barge-in from raw VAD spikes, coughs, filler sounds, or speaker echo.
    """
    cleaned = transcript.strip()
    if not cleaned:
        return False
    if confidence and 0.0 < confidence < 0.45 and not is_final:
        return False

    words = re.findall(r"[\w\u0900-\u097F]+", cleaned.lower())
    if not words or _is_filler_only(cleaned):
        return False

    if _is_agent_echo(cleaned, active_agent_text):
        return False

    # Immediate barge-in for explicit interruption commands
    if any(w in _INTERRUPT_WORDS for w in words):
        return True

    # Finalized user speech (after endpointing) should interrupt if non-filler
    if is_final:
        return True

    # For interim hypotheses, require >= 2 words or >= 8 chars so 1-syllable glitches don't cut off TTS
    return len(words) >= 2 or len(cleaned) >= 8


def _build_deepgram_ws_url(
    encoding: Optional[str] = None,
    sample_rate: Optional[str] = None,
    channels: Optional[str] = None,
) -> str:
    base = (
        f"wss://api.deepgram.com/v1/listen"
        f"?model={DEEPGRAM_MODEL}"
        f"&language=multi"
        f"&smart_format=true"
        f"&interim_results=true"
        f"&endpointing=250"
        f"&vad_events=true"
    )
    if encoding and re.fullmatch(r"[a-zA-Z0-9_-]+", encoding):
        base += f"&encoding={encoding}"
    if sample_rate and sample_rate.isdigit():
        base += f"&sample_rate={sample_rate}"
    if channels and channels.isdigit():
        base += f"&channels={channels}"
    return base


async def _connect_deepgram_ws(url: str):
    headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}
    sig = inspect.signature(websockets.connect)
    header_kwarg = "additional_headers" if "additional_headers" in sig.parameters else "extra_headers"
    return await websockets.connect(url, **{header_kwarg: headers}, ping_interval=20, ping_timeout=20)


@app.websocket("/ws/voice")
async def voice_websocket_endpoint(websocket: WebSocket):
    """
    Bidirectional voice WebSocket endpoint:
      - Receives binary PCM16/WebM audio frames -> proxies to Deepgram Nova-3 live WS.
      - Receives JSON control messages (`text_input`, `config`, `playback_state`, `barge_in`, `clear_history`, `slot_edit`, `form_confirm`, `form_cancel`, `form_sync`).
      - Emits `transcript`, `barge_in`, `audio_chunk`, `turn_complete`, `form_state`, `form_preview`, `form_error`, `form_clear`, and `error` JSON events.
    """
    if "sid" in websocket.query_params:
        raw_sid = websocket.query_params.get("sid")
        if not SessionManager.is_valid_sid(raw_sid):
            await websocket.close(code=4001, reason="Invalid sid")
            return
        ws_sid = raw_sid.strip().lower()
    else:
        ws_sid = uuid.uuid4().hex

    await websocket.accept()

    preferred_voice: str = websocket.query_params.get("voice") or RIME_DEFAULT_VOICE
    encoding = websocket.query_params.get("encoding")
    sample_rate = websocket.query_params.get("sample_rate")
    channels = websocket.query_params.get("channels")

    ws_session = session_manager.get_or_create(ws_sid)
    conn_token = uuid.uuid4().hex
    ws_send_lock = asyncio.Lock()
    client_closed = False

    active_turn_task: Optional[asyncio.Task] = None
    pending_commit_task: Optional[asyncio.Task] = None
    active_turn_seq: int = 0
    client_agent_playing = False
    barge_in_sent = False
    active_agent_text = ""

    final_utterance_parts: List[str] = []
    last_audio_ts: Optional[float] = None
    last_interim_ts: Optional[float] = None
    speech_started_ts: Optional[float] = None
    last_speech_end_sec: Optional[float] = None
    last_interim_snapshot = ""
    last_committed_norm = ""
    last_committed_ts = 0.0
    last_preview_ts = 0.0
    last_preview_text = ""

    is_pcm16 = encoding == "linear16"
    sample_rate_hz = int(sample_rate) if (sample_rate and sample_rate.isdigit()) else 16000
    channel_count = int(channels) if (channels and channels.isdigit()) else 1
    bytes_per_sec = max(1, sample_rate_hz * 2 * channel_count)
    cumulative_audio_sec = 0.0
    audio_timeline: deque[tuple[float, float]] = deque(maxlen=1200)

    dg_ws = None

    async def safe_send_json(payload: Dict[str, Any]) -> bool:
        nonlocal client_closed
        if client_closed:
            return False
        async with ws_send_lock:
            if client_closed:
                return False
            try:
                await websocket.send_json(payload)
                return True
            except (WebSocketDisconnect, RuntimeError):
                client_closed = True
                return False
            except Exception as e:
                logger.debug(f"WebSocket send failed: {e}")
                client_closed = True
                return False

    async def cancel_task(task: Optional[asyncio.Task]) -> None:
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    async def _cancel_active_reply_for_replace() -> None:
        nonlocal active_turn_task
        await cancel_task(active_turn_task)
        active_turn_task = None

    async def _close_replaced() -> None:
        nonlocal client_closed
        client_closed = True
        try:
            await websocket.close(code=4000, reason="replaced")
        except Exception:
            pass

    prev_conn = _active_ws_conns.get(ws_sid)
    if prev_conn is not None:
        try:
            await prev_conn["cancel_reply"]()
        except Exception:
            pass
        try:
            await prev_conn["close_replaced"]()
        except Exception:
            pass

    _active_ws_conns[ws_sid] = {
        "token": conn_token,
        "cancel_reply": _cancel_active_reply_for_replace,
        "close_replaced": _close_replaced,
    }

    async def trigger_barge_in() -> None:
        nonlocal active_turn_task, active_turn_seq, client_agent_playing, barge_in_sent, active_agent_text
        if barge_in_sent:
            return
        barge_in_sent = True
        client_agent_playing = False
        active_agent_text = ""
        # Advance sequence immediately so any in-flight TTS chunks from the old turn are discarded
        active_turn_seq += 1
        await cancel_task(active_turn_task)
        active_turn_task = None
        await safe_send_json({"type": "barge_in", "min_turn_seq": active_turn_seq})

    async def run_turn_pipeline(
        user_text: str,
        stt_ms: float,
        turn_start: float,
        turn_seq: int,
        detected_key: str,
        profile: Dict[str, str],
        decision: DialogueDecision,
        llm_messages: List[Dict[str, str]],
    ) -> None:
        nonlocal barge_in_sent, active_agent_text
        turn_id = uuid.uuid4().hex[:12]
        active_agent_text = ""
        speaker = profile["speaker"]
        rime_lang = profile["lang"]

        clause_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        telemetry: Dict[str, Any] = {
            "llm_ttft_ms": None,
            "llm_ms": None,
            "llm_empty": False,
            "llm_timeout": False,
            "fallback_used": False,
        }
        llm_start = time.perf_counter()
        turn_today = today_for(ws_session)
        mode = decision.mode
        guard = OutputGuard(decision=decision, state=ws_session.state, today=turn_today)
        producer_task: Optional[asyncio.Task[None]] = None

        spoken_clauses: List[str] = []
        total_tts_ms = 0.0
        first_audio_ms: Optional[float] = None
        chunk_index = 0

        async def _tts_consumer() -> None:
            nonlocal total_tts_ms, first_audio_ms, chunk_index, active_agent_text
            stop_after_this = False
            while True:
                clause = await clause_queue.get()
                if clause is None:
                    break
                if turn_seq != active_turn_seq:
                    continue

                if mode in ("verbatim", "templated") or telemetry.get("fallback_used"):
                    cleaned_clause = clean_tts_text(clause)
                else:
                    ok, out_clause = guard.check_clause(clause)
                    if not ok:
                        stop_after_this = True
                        if producer_task is not None and not producer_task.done():
                            producer_task.cancel()
                        if not out_clause:
                            break
                        cleaned_clause = clean_tts_text(out_clause)
                    else:
                        cleaned_clause = clean_tts_text(out_clause or "")

                if not cleaned_clause:
                    if stop_after_this:
                        break
                    continue

                tts_res = await run_tts_async(
                    text=cleaned_clause,
                    speaker=speaker,
                    model_id=profile["model"],
                    lang=rime_lang,
                )
                # Discard stale TTS audio chunk if interrupted or superseded while synthesizing
                if turn_seq != active_turn_seq:
                    break

                chunk_tts_ms = tts_res["latency_ms"]
                total_tts_ms = round(total_tts_ms + chunk_tts_ms, 1)
                post_stt_ms = round((time.perf_counter() - turn_start) * 1000, 1)
                elapsed_turn_ms = round(stt_ms + post_stt_ms, 1)
                if first_audio_ms is None:
                    first_audio_ms = elapsed_turn_ms

                ttft_val = telemetry.get("llm_ttft_ms")
                if ttft_val is None:
                    ttft_val = round((time.perf_counter() - llm_start) * 1000, 1)
                llm_ms_val = telemetry.get("llm_ms")
                if llm_ms_val is None:
                    llm_ms_val = round((time.perf_counter() - llm_start) * 1000, 1)

                chunk_latency = {
                    "stt_ms": round(stt_ms, 1),
                    "llm_ttft_ms": ttft_val,
                    "llm_ms": llm_ms_val,
                    "tts_ms": round(total_tts_ms, 1),
                    "chunk_tts_ms": chunk_tts_ms,
                    "first_audio_ms": first_audio_ms,
                    "total_ms": elapsed_turn_ms,
                }

                spoken_clauses.append(cleaned_clause)
                active_agent_text = " ".join(spoken_clauses)
                sent = await safe_send_json(
                    {
                        "type": "audio_chunk",
                        "turn_id": turn_id,
                        "turn_seq": turn_seq,
                        "chunk_index": chunk_index,
                        "audio_base64": tts_res["audio_base64"],
                        "text": cleaned_clause,
                        "detected_language": detected_key,
                        "speaker": speaker,
                        "latency": chunk_latency,
                    }
                )
                chunk_index += 1
                if not sent or stop_after_this:
                    break

        async def _emit_direct() -> None:
            telemetry["llm_ttft_ms"] = 0.0
            telemetry["llm_ms"] = 0.0
            direct_raw = (
                DialogueManager.build_fallback_response(decision, ws_session.state, today=turn_today)
                if mode == "templated"
                else (decision.question or "")
            )
            d_text = clean_tts_text(direct_raw)
            if d_text:
                await clause_queue.put(d_text)
            await clause_queue.put(None)

        if mode in ("verbatim", "templated"):
            producer_task = asyncio.create_task(_emit_direct())
        else:
            producer_task = asyncio.create_task(
                _call_stream_groq_compat(
                    llm_messages,
                    clause_queue,
                    telemetry,
                    fallback_text=guard.fallback_full,
                    language=detected_key,
                )
            )
        consumer_task = asyncio.create_task(_tts_consumer())

        try:
            await asyncio.gather(producer_task, consumer_task, return_exceptions=True)
            if producer_task.cancelled() and not guard.rejected:
                raise asyncio.CancelledError()
            if producer_task.done() and not producer_task.cancelled():
                exc = producer_task.exception()
                if exc is not None:
                    raise exc
            if consumer_task.cancelled():
                raise asyncio.CancelledError()
            if consumer_task.done() and not consumer_task.cancelled():
                exc = consumer_task.exception()
                if exc is not None:
                    raise exc
        except asyncio.CancelledError:
            await cancel_task(producer_task)
            await cancel_task(consumer_task)
            partial = clean_tts_text(" ".join(spoken_clauses))
            async with ws_session.async_lock():
                ws_session.append_history(user_text, partial)
            raise

        if turn_seq != active_turn_seq:
            return

        full_reply = clean_tts_text(" ".join(spoken_clauses))
        final_total_ms = round(stt_ms + (time.perf_counter() - turn_start) * 1000, 1)
        final_latency = {
            "stt_ms": round(stt_ms, 1),
            "llm_ttft_ms": telemetry.get("llm_ttft_ms") or 0.0,
            "llm_ms": telemetry.get("llm_ms") or 0.0,
            "tts_ms": round(total_tts_ms, 1),
            "first_audio_ms": first_audio_ms or final_total_ms,
            "total_ms": final_total_ms,
        }

        async with ws_session.async_lock():
            ws_session.append_history(user_text, full_reply)
            ex_tel = dict(getattr(ws_session.state, "last_extract_telemetry", None) or {})

        record_log(
            log_type="Voice Concierge",
            action="Live Voice Turn (WS)" if stt_ms > 0 else "Live Text Turn (WS)",
            user_input=user_text,
            agent_output=full_reply,
            latency=final_latency,
            details={
                "speaker": speaker,
                "model": GROQ_MODEL,
                "lang": rime_lang,
                "chunks": chunk_index,
                "mode": mode,
                "llm_empty": bool(telemetry.get("llm_empty", False)),
                "llm_timeout": bool(telemetry.get("llm_timeout", False)),
                "guard_rejected": guard.rejected,
                "fallback_used": bool(telemetry.get("fallback_used", False) or guard.rejected),
                "llm_extract_used": bool(ex_tel.get("llm_extract_used", False)),
                "llm_extract_ms": float(ex_tel.get("llm_extract_ms", 0.0) or 0.0),
                "llm_extract_slots": list(ex_tel.get("llm_extract_slots", [])),
                "llm_extract_failed": bool(ex_tel.get("llm_extract_failed", False)),
                "llm_extract_rejected": list(ex_tel.get("llm_extract_rejected", [])),
            },
        )

        await safe_send_json(
            {
                "type": "turn_complete",
                "turn_id": turn_id,
                "turn_seq": turn_seq,
                "text": full_reply,
                "detected_language": detected_key,
                "speaker": speaker,
                "latency": final_latency,
            }
        )
        barge_in_sent = False

    async def start_turn(user_text: str, stt_ms: float, turn_start: float) -> None:
        nonlocal active_turn_task, active_turn_seq, barge_in_sent
        is_busy = (active_turn_task is not None and not active_turn_task.done()) or client_agent_playing
        if is_busy and not barge_in_sent:
            await trigger_barge_in()
        barge_in_sent = False
        ws_session.touch()
        had_booking_before = ws_session.state.booking_type is not None
        # Commit state synchronously under session async lock BEFORE creating the reply task
        detected_key, profile, decision, llm_messages = await asyncio.shield(
            _commit_turn_state(ws_session, user_text, preferred_voice)
        )
        async with ws_session.async_lock():
            f_state = form_payload(ws_session.state, lang=detected_key, today=today_for(ws_session))
        if f_state is not None:
            await safe_send_json(f_state)
        elif had_booking_before:
            await safe_send_json({"type": "form_clear"})

        active_turn_seq += 1
        my_seq = active_turn_seq
        await cancel_task(active_turn_task)
        active_turn_task = asyncio.create_task(
            run_turn_pipeline(
                user_text,
                stt_ms=stt_ms,
                turn_start=turn_start,
                turn_seq=my_seq,
                detected_key=detected_key,
                profile=profile,
                decision=decision,
                llm_messages=llm_messages,
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    async def spawn_verbatim_turn(
        user_text: str,
        detected_key: str,
        profile: Dict[str, str],
        decision: DialogueDecision,
    ) -> None:
        nonlocal active_turn_task, active_turn_seq, barge_in_sent
        is_busy = (active_turn_task is not None and not active_turn_task.done()) or client_agent_playing
        if is_busy and not barge_in_sent:
            await trigger_barge_in()
        barge_in_sent = False
        decision.mode = "verbatim"
        active_turn_seq += 1
        my_seq = active_turn_seq
        await cancel_task(active_turn_task)
        active_turn_task = asyncio.create_task(
            run_turn_pipeline(
                user_text,
                stt_ms=0.0,
                turn_start=time.perf_counter(),
                turn_seq=my_seq,
                detected_key=detected_key,
                profile=profile,
                decision=decision,
                llm_messages=[],
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    def _measure_stt_ms(now: float) -> float:
        # 1. Prefer exact PCM16 audio-cursor matching against Deepgram's (start + duration)
        if is_pcm16 and last_speech_end_sec is not None and audio_timeline:
            matched_ts = audio_timeline[-1][1]
            for cursor_sec, send_ts in audio_timeline:
                if cursor_sec >= last_speech_end_sec:
                    matched_ts = send_ts
                    break
            delta_ms = (now - matched_ts) * 1000
            if 1.0 <= delta_ms <= 5000.0:
                return round(delta_ms, 1)

        # 2. Fallback: elapsed since last non-final interim transcript update (endpointing + STT)
        if last_interim_ts is not None and (now - last_interim_ts) < 5.0:
            return round(max(1.0, (now - last_interim_ts) * 1000), 1)

        # 3. Fallback: elapsed since SpeechStarted or last received audio chunk
        if speech_started_ts is not None and (now - speech_started_ts) < 5.0:
            return round(max(1.0, (now - speech_started_ts) * 1000), 1)
        if last_audio_ts is not None:
            return round(max(1.0, (now - last_audio_ts) * 1000), 1)
        return 1.0

    async def commit_accumulated_utterance() -> None:
        nonlocal final_utterance_parts, last_interim_snapshot, last_interim_ts, speech_started_ts, last_speech_end_sec, last_committed_norm, last_committed_ts, last_preview_text
        full_utterance = " ".join(final_utterance_parts).strip()
        final_utterance_parts.clear()
        last_interim_snapshot = ""
        last_preview_text = ""
        if not full_utterance:
            last_interim_ts = None
            speech_started_ts = None
            last_speech_end_sec = None
            return

        is_busy = (active_turn_task is not None and not active_turn_task.done()) or client_agent_playing
        if is_busy and (_is_filler_only(full_utterance) or _is_agent_echo(full_utterance, active_agent_text)):
            last_interim_ts = None
            speech_started_ts = None
            last_speech_end_sec = None
            return

        # Deduplicate repeated STT final transcripts emitted within 2.5s
        norm_text = re.sub(r"\s+", " ", re.sub(r"[^\w\u0900-\u097F\s]", "", full_utterance.lower())).strip()
        mono_now = time.monotonic()
        if norm_text and norm_text == last_committed_norm and (mono_now - last_committed_ts) <= 2.5:
            last_interim_ts = None
            speech_started_ts = None
            last_speech_end_sec = None
            return
        last_committed_norm = norm_text
        last_committed_ts = mono_now

        now = time.perf_counter()
        stt_ms = _measure_stt_ms(now)
        last_interim_ts = None
        speech_started_ts = None
        last_speech_end_sec = None

        await safe_send_json({"type": "transcript", "text": full_utterance, "is_final": True})
        await start_turn(full_utterance, stt_ms=stt_ms, turn_start=now)

    async def delayed_fallback_commit() -> None:
        try:
            await asyncio.sleep(0.65)
            if final_utterance_parts:
                await commit_accumulated_utterance()
        except asyncio.CancelledError:
            pass

    if DEEPGRAM_API_KEY:
        dg_url = _build_deepgram_ws_url(encoding=encoding, sample_rate=sample_rate, channels=channels)
        try:
            dg_ws = await _connect_deepgram_ws(dg_url)
        except Exception as e:
            logger.error(f"Deepgram live WebSocket connection error: {e}")
            await safe_send_json({"type": "error", "message": f"Deepgram connection error: {e}"})
            dg_ws = None
    else:
        logger.warning("DEEPGRAM_API_KEY not configured; /ws/voice running in text-only mode.")

    async def browser_to_deepgram() -> None:
        nonlocal preferred_voice, client_agent_playing, last_audio_ts, cumulative_audio_sec, client_closed, active_turn_task
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    client_closed = True
                    break

                audio_bytes = msg.get("bytes")
                if audio_bytes:
                    now = time.perf_counter()
                    last_audio_ts = now
                    if is_pcm16:
                        cumulative_audio_sec += len(audio_bytes) / bytes_per_sec
                        audio_timeline.append((cumulative_audio_sec, now))
                    if dg_ws is not None:
                        try:
                            await dg_ws.send(audio_bytes)
                        except Exception as e:
                            logger.debug(f"Deepgram audio send ended: {e}")
                    continue

                raw_text = msg.get("text")
                if raw_text:
                    try:
                        payload = json.loads(raw_text)
                    except json.JSONDecodeError:
                        continue

                    msg_type = payload.get("type")
                    ws_session.touch()
                    if msg_type in ("text_input", "text"):
                        user_text = (payload.get("text") or "").strip()
                        if payload.get("voice"):
                            preferred_voice = payload["voice"]
                        if user_text:
                            await start_turn(user_text, stt_ms=0.0, turn_start=time.perf_counter())
                    elif msg_type == "config":
                        if payload.get("voice"):
                            preferred_voice = payload["voice"]
                        if payload.get("timezone"):
                            ws_session.set_timezone(payload["timezone"])
                    elif msg_type == "playback_state":
                        client_agent_playing = bool(payload.get("playing", False))
                    elif msg_type in ("barge_in", "interrupt"):
                        await trigger_barge_in()
                    elif msg_type == "clear_history":
                        await cancel_task(active_turn_task)
                        active_turn_task = None
                        async with ws_session.async_lock():
                            ws_session.clear()
                        await safe_send_json({"type": "form_clear"})
                    elif msg_type == "form_sync":
                        async with ws_session.async_lock():
                            sync_payload = form_payload(
                                ws_session.state,
                                lang=ws_session.state.language,
                                today=today_for(ws_session),
                            )
                        await safe_send_json(sync_payload if sync_payload is not None else {"type": "form_clear"})
                    elif msg_type == "slot_edit":
                        slot_name = payload.get("slot")
                        raw_edit_val = payload.get("value")
                        edit_decision: Optional[DialogueDecision] = None
                        edit_profile: Optional[Dict[str, str]] = None
                        edit_form_payload: Optional[Dict[str, Any]] = None
                        edit_err_payload: Optional[Dict[str, Any]] = None
                        edit_lang = "eng"

                        async with ws_session.async_lock():
                            st = ws_session.state
                            edit_lang = st.language if st.language in ("eng", "hin", "spa") else "eng"
                            btype = st.booking_type
                            schema = BOOKING_SLOT_SCHEMAS.get(btype or "", {})
                            valid_schema_slots = set(schema.get("required", []) + schema.get("optional", []))

                            if not btype or not isinstance(slot_name, str) or slot_name not in valid_schema_slots:
                                edit_err_payload = {
                                    "type": "form_error",
                                    "slot": slot_name,
                                    "code": "unknown_slot",
                                    "message": localized_error_message("unknown_slot", edit_lang),
                                }
                            else:
                                turn_today = today_for(ws_session)
                                is_empty_edit = raw_edit_val is None or (isinstance(raw_edit_val, str) and not raw_edit_val.strip())
                                if is_empty_edit:
                                    if slot_name in st.derived_slots:
                                        edit_err_payload = {
                                            "type": "form_error",
                                            "slot": slot_name,
                                            "code": "cannot_clear_derived",
                                            "message": localized_error_message("cannot_clear_derived", edit_lang),
                                        }
                                    else:
                                        st.clear_slot(slot_name)
                                        if st.active_intent == "confirming":
                                            st.active_intent = "booking"
                                        st.turn_counter += 1
                                        st.summary_presented_turn = None
                                        st.last_turn_had_progress = True
                                        st.last_update_result = None
                                        st.last_extract_telemetry = {
                                            "llm_extract_used": False,
                                            "llm_extract_ms": 0.0,
                                            "llm_extract_slots": [],
                                            "llm_extract_failed": False,
                                            "llm_extract_rejected": [],
                                        }
                                        edit_form_payload = form_payload(st, lang=edit_lang, today=turn_today)
                                        edit_decision = DialogueManager.decide(st, today=turn_today)
                                        edit_profile = resolve_voice_profile(edit_lang, preferred_voice)
                                else:
                                    # Snapshot mutable fields so failed validation or cross-conflict leaves state untouched
                                    snap_slots = dict(st.slots)
                                    snap_statuses = dict(st.slot_statuses)
                                    snap_confirmed = set(st.confirmed_slots)
                                    snap_derived = set(st.derived_slots)
                                    snap_conflicts = list(st.conflicts)
                                    snap_corr_hist = list(st.correction_history)
                                    snap_ask_counts = dict(st.ask_counts)
                                    snap_slot_errors = dict(st.last_slot_errors)
                                    snap_summary_turn = st.summary_presented_turn

                                    edit_val: Any = raw_edit_val
                                    if slot_name in ("nights", "passengers", "guests") and isinstance(raw_edit_val, str):
                                        s_stripped = raw_edit_val.strip()
                                        if s_stripped.lstrip("+-").isdigit():
                                            edit_val = int(s_stripped)

                                    st.validation_errors.clear()
                                    ok = st.update_slot(
                                        slot_name,
                                        edit_val,
                                        confirmed=True,
                                        verified=True,
                                        confidence=1.0,
                                        is_correction=True,
                                        today=turn_today,
                                        run_derive=True,
                                    )
                                    err_code: Optional[str] = None
                                    err_reason: Optional[str] = None
                                    if not ok:
                                        v_err = st.validation_errors[-1] if st.validation_errors else None
                                        err_code = (v_err.code if v_err else None) or "invalid_value"
                                        err_reason = v_err.reason if v_err else None
                                    else:
                                        cross = SlotValidator.detect_cross_slot_conflicts(st.get_collected_slots(), btype)
                                        if cross:
                                            err_code = "same_origin_destination"
                                            err_reason = cross[0].message
                                            ok = False

                                    if not ok:
                                        st.slots = snap_slots
                                        st.slot_statuses = snap_statuses
                                        st.confirmed_slots = snap_confirmed
                                        st.derived_slots = snap_derived
                                        st.conflicts = snap_conflicts
                                        st.correction_history = snap_corr_hist
                                        st.ask_counts = snap_ask_counts
                                        st.last_slot_errors = snap_slot_errors
                                        st.summary_presented_turn = snap_summary_turn
                                        st.validation_errors.clear()
                                        edit_err_payload = {
                                            "type": "form_error",
                                            "slot": slot_name,
                                            "code": err_code or "invalid_value",
                                            "message": localized_error_message(err_code, edit_lang, err_reason),
                                        }
                                    else:
                                        if st.active_intent == "confirming":
                                            st.active_intent = "booking"
                                        st.turn_counter += 1
                                        st.summary_presented_turn = None
                                        st.last_turn_had_progress = True
                                        st.last_update_result = None
                                        st.last_extract_telemetry = {
                                            "llm_extract_used": False,
                                            "llm_extract_ms": 0.0,
                                            "llm_extract_slots": [],
                                            "llm_extract_failed": False,
                                            "llm_extract_rejected": [],
                                        }
                                        edit_form_payload = form_payload(st, lang=edit_lang, today=turn_today)
                                        edit_decision = DialogueManager.decide(st, today=turn_today)
                                        edit_profile = resolve_voice_profile(edit_lang, preferred_voice)

                        if edit_err_payload is not None:
                            await safe_send_json(edit_err_payload)
                        elif edit_form_payload is not None and edit_decision is not None and edit_profile is not None:
                            await safe_send_json(edit_form_payload)
                            await spawn_verbatim_turn(f"Updated {slot_name}", edit_lang, edit_profile, edit_decision)
                    elif msg_type == "form_confirm":
                        conf_form_payload: Optional[Dict[str, Any]] = None
                        conf_decision: Optional[DialogueDecision] = None
                        conf_profile: Optional[Dict[str, str]] = None
                        conf_err_payload: Optional[Dict[str, Any]] = None
                        conf_lang = "eng"
                        async with ws_session.async_lock():
                            st = ws_session.state
                            conf_lang = st.language if st.language in ("eng", "hin", "spa") else "eng"
                            if not st.confirm_from_ui():
                                conf_err_payload = {
                                    "type": "form_error",
                                    "slot": None,
                                    "code": "incomplete",
                                    "message": localized_error_message("incomplete", conf_lang),
                                }
                            else:
                                st.turn_counter += 1
                                turn_today = today_for(ws_session)
                                conf_form_payload = form_payload(st, lang=conf_lang, today=turn_today)
                                conf_decision = DialogueManager.decide(st, today=turn_today)
                                conf_profile = resolve_voice_profile(conf_lang, preferred_voice)
                        if conf_err_payload is not None:
                            await safe_send_json(conf_err_payload)
                        elif conf_form_payload is not None and conf_decision is not None and conf_profile is not None:
                            await safe_send_json(conf_form_payload)
                            await spawn_verbatim_turn("Confirm booking", conf_lang, conf_profile, conf_decision)
                    elif msg_type == "form_cancel":
                        async with ws_session.async_lock():
                            cancel_lang = ws_session.state.language if ws_session.state.language in ("eng", "hin", "spa") else "eng"
                            ws_session.state.reset()
                            ws_session.state.active_intent = "canceling"
                            cancel_decision = DialogueManager.decide(ws_session.state, today=today_for(ws_session))
                            cancel_profile = resolve_voice_profile(cancel_lang, preferred_voice)
                        await safe_send_json({"type": "form_clear"})
                        await spawn_verbatim_turn("Cancel booking", cancel_lang, cancel_profile, cancel_decision)
        except WebSocketDisconnect:
            client_closed = True
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug(f"Browser receive loop ended: {e}")
            client_closed = True

    async def deepgram_to_browser() -> None:
        nonlocal pending_commit_task, last_interim_snapshot, last_interim_ts, speech_started_ts, last_speech_end_sec, last_preview_ts, last_preview_text
        if dg_ws is None:
            return
        try:
            async for raw_msg in dg_ws:
                if isinstance(raw_msg, bytes):
                    continue
                try:
                    data = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue

                dg_type = data.get("type")

                if dg_type == "SpeechStarted":
                    # Record speech onset for fallback STT timing; do not barge-in on raw VAD alone.
                    if speech_started_ts is None:
                        speech_started_ts = time.perf_counter()
                    continue

                if dg_type == "UtteranceEnd":
                    if final_utterance_parts:
                        await cancel_task(pending_commit_task)
                        pending_commit_task = None
                        await commit_accumulated_utterance()
                    continue

                if dg_type != "Results":
                    continue

                alternatives = data.get("channel", {}).get("alternatives", [])
                transcript = (alternatives[0].get("transcript") or "").strip() if alternatives else ""
                confidence = float(alternatives[0].get("confidence", 1.0) or 0.0) if alternatives else 1.0
                is_final = bool(data.get("is_final", False))
                has_speech_final = "speech_final" in data
                speech_final = bool(data.get("speech_final", False))

                if transcript and not is_final:
                    await cancel_task(pending_commit_task)
                    pending_commit_task = None

                    combined = " ".join(final_utterance_parts + [transcript]).strip()
                    is_busy = (active_turn_task is not None and not active_turn_task.done()) or client_agent_playing
                    if is_busy and _is_meaningful_barge_in(
                        combined, is_final=False, confidence=confidence, active_agent_text=active_agent_text
                    ):
                        await trigger_barge_in()

                    now = time.perf_counter()
                    if combined != last_interim_snapshot:
                        last_interim_snapshot = combined
                        last_interim_ts = now

                    await safe_send_json({"type": "transcript", "text": combined, "is_final": False})

                    if (
                        FORM_PREVIEW_ENABLED
                        and combined
                        and combined != last_preview_text
                        and (now - last_preview_ts) >= 0.3
                    ):
                        last_preview_ts = now
                        last_preview_text = combined
                        preview_lang = ws_session.state.language
                        preview_state = copy.deepcopy(ws_session.state)
                        prev_ext = IntentSlotExtractor.extract(
                            combined,
                            state=preview_state,
                            language=preview_lang,
                            today=today_for(ws_session),
                        )
                        if prev_ext.slot_updates:
                            preview_slots = {
                                upd.slot: format_slot_display(upd.slot, upd.value, preview_lang)
                                for upd in prev_ext.slot_updates
                            }
                            await safe_send_json({"type": "form_preview", "slots": preview_slots})

                elif is_final:
                    if transcript:
                        final_utterance_parts.append(transcript)
                        combined = " ".join(final_utterance_parts).strip()
                        last_interim_snapshot = combined
                        if data.get("start") is not None and data.get("duration") is not None:
                            last_speech_end_sec = float(data["start"]) + float(data["duration"])
                        is_busy = (active_turn_task is not None and not active_turn_task.done()) or client_agent_playing
                        if is_busy and not speech_final and _is_meaningful_barge_in(
                            combined, is_final=True, confidence=confidence, active_agent_text=active_agent_text
                        ):
                            await trigger_barge_in()

                    should_commit = speech_final or (not has_speech_final and bool(final_utterance_parts))
                    if should_commit:
                        await cancel_task(pending_commit_task)
                        pending_commit_task = None
                        if final_utterance_parts:
                            await commit_accumulated_utterance()
                    elif final_utterance_parts:
                        await safe_send_json(
                            {
                                "type": "transcript",
                                "text": " ".join(final_utterance_parts).strip(),
                                "is_final": False,
                            }
                        )
                        await cancel_task(pending_commit_task)
                        pending_commit_task = asyncio.create_task(delayed_fallback_commit())
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug(f"Deepgram receive loop ended: {e}")

    async def deepgram_keepalive() -> None:
        if dg_ws is None:
            return
        try:
            while not client_closed:
                await asyncio.sleep(8.0)
                if last_audio_ts is None or (time.perf_counter() - last_audio_ts) >= 5.0:
                    try:
                        await dg_ws.send(json.dumps({"type": "KeepAlive"}))
                    except Exception:
                        break
        except asyncio.CancelledError:
            raise

    tasks: List[asyncio.Task] = [asyncio.create_task(browser_to_deepgram())]
    if dg_ws is not None:
        tasks.append(asyncio.create_task(deepgram_to_browser()))
        tasks.append(asyncio.create_task(deepgram_keepalive()))

    try:
        _done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if not client_closed and tasks[0] in pending:
            await tasks[0]
    except asyncio.CancelledError:
        pass
    finally:
        client_closed = True
        cur_conn = _active_ws_conns.get(ws_sid)
        if cur_conn is not None and cur_conn.get("token") == conn_token:
            _active_ws_conns.pop(ws_sid, None)
        for task in tasks:
            await cancel_task(task)
        await cancel_task(pending_commit_task)
        await cancel_task(active_turn_task)

        if dg_ws is not None:
            try:
                await dg_ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass
            try:
                await dg_ws.close()
            except Exception:
                pass

        try:
            await websocket.close()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# REST Endpoints (Fallback & Supporting Tabs)
# -----------------------------------------------------------------------------
@app.post("/api/concierge/chat")
async def handle_concierge_chat(req: ChatRequest):
    """REST fallback for text chat when /ws/voice is closed."""
    turn_start = time.perf_counter()
    user_text = req.text.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty text")
    if not req.session_id or not req.session_id.strip():
        raise HTTPException(status_code=400, detail="Missing session_id")

    session = session_manager.get_session(req.session_id)
    detected_key, profile, _decision, agent_reply, llm_ms, llm_ttft_ms, tel_details = await _generate_rest_reply(
        session, user_text, req.voice
    )
    speaker = profile["speaker"]
    rime_lang = profile["lang"]

    tts_res = await run_tts_async(
        text=agent_reply,
        speaker=speaker,
        model_id=profile["model"],
        lang=rime_lang,
    )

    async with session.async_lock():
        session.append_history(user_text, agent_reply)

    latency_breakdown = {
        "stt_ms": 0.0,
        "llm_ms": llm_ms,
        "llm_ttft_ms": llm_ttft_ms,
        "tts_ms": tts_res["latency_ms"],
        "total_ms": round((time.perf_counter() - turn_start) * 1000, 1),
    }

    form_state = tel_details.pop("form_state", None)
    record_log(
        log_type="Voice Concierge",
        action="Text Chat Turn",
        user_input=user_text,
        agent_output=agent_reply,
        latency=latency_breakdown,
        details={"speaker": speaker, "model": GROQ_MODEL, "lang": rime_lang, **tel_details},
    )

    return {
        "user_transcript": user_text,
        "agent_reply": agent_reply,
        "audio_base64": tts_res["audio_base64"],
        "detected_language": detected_key,
        "speaker": speaker,
        "form_state": form_state,
        "latency": latency_breakdown,
    }


@app.post("/api/concierge/audio-turn")
async def handle_audio_turn(
    audio: UploadFile = File(...),
    voice: Optional[str] = Form("astra"),
    session_id: Optional[str] = Form(None),
):
    turn_start = time.perf_counter()
    if not session_id or not session_id.strip():
        raise HTTPException(status_code=400, detail="Missing session_id")
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio")

    stt_res = await run_stt_async(audio_bytes, content_type=audio.content_type or "audio/webm")
    user_transcript = stt_res["transcript"]
    stt_ms = stt_res["latency_ms"]

    if not user_transcript.strip():
        return {
            "user_transcript": "",
            "agent_reply": "",
            "audio_base64": "",
            "no_speech": True,
            "latency": {"stt_ms": stt_ms, "llm_ms": 0.0, "tts_ms": 0.0, "total_ms": stt_ms},
        }

    session = session_manager.get_session(session_id)
    detected_key, profile, _decision, agent_reply, llm_ms, llm_ttft_ms, tel_details = await _generate_rest_reply(
        session, user_transcript, voice
    )
    speaker = profile["speaker"]
    rime_lang = profile["lang"]

    tts_res = await run_tts_async(
        text=agent_reply,
        speaker=speaker,
        model_id=profile["model"],
        lang=rime_lang,
    )

    async with session.async_lock():
        session.append_history(user_transcript, agent_reply)

    latency_breakdown = {
        "stt_ms": stt_ms,
        "llm_ms": llm_ms,
        "llm_ttft_ms": llm_ttft_ms,
        "tts_ms": tts_res["latency_ms"],
        "total_ms": round((time.perf_counter() - turn_start) * 1000, 1),
    }

    form_state = tel_details.pop("form_state", None)
    record_log(
        log_type="Voice Concierge",
        action="Audio Turn",
        user_input=user_transcript,
        agent_output=agent_reply,
        latency=latency_breakdown,
        details={"speaker": speaker, "model": GROQ_MODEL, "lang": rime_lang, **tel_details},
    )

    return {
        "user_transcript": user_transcript,
        "agent_reply": agent_reply,
        "audio_base64": tts_res["audio_base64"],
        "detected_language": detected_key,
        "speaker": speaker,
        "form_state": form_state,
        "latency": latency_breakdown,
    }


@app.post("/api/tts/synthesize")
async def handle_tts_synthesize(req: SynthesizeRequest):
    start = time.perf_counter()
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")

    profile = VOICE_PROFILES.get(req.lang or "eng", VOICE_PROFILES["eng"])
    speaker = req.speaker or profile["speaker"]
    model_id = req.model or profile["model"]

    tts_res = await run_tts_async(
        text=req.text,
        speaker=speaker,
        model_id=model_id,
        lang=profile["lang"],
        speed=req.speed_alpha or 1.0,
    )
    actual_total = round((time.perf_counter() - start) * 1000, 1)

    return {
        "text": req.text,
        "speaker": speaker,
        "model": model_id,
        "audio_base64": tts_res["audio_base64"],
        "latency_ms": tts_res["latency_ms"],
        "total_ms": actual_total,
    }


@app.post("/api/stt/transcribe")
async def handle_stt_transcribe(
    audio: UploadFile = File(...),
    language: Optional[str] = Form("multi"),
):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio")

    stt_res = await run_stt_async(audio_bytes, content_type=audio.content_type or "audio/webm")
    return {
        "transcript": stt_res["transcript"],
        "language": stt_res.get("language", "en"),
        "confidence": stt_res.get("confidence", 0.0),
        "latency_ms": stt_res["latency_ms"],
    }


@app.get("/api/logs")
async def get_logs(filter_type: Optional[str] = None, limit: int = 50):
    return get_log_summary(filter_type=filter_type, limit=limit)


@app.delete("/api/logs")
async def clear_logs():
    service_logs.clear()
    return {"success": True, "message": "Logs cleared"}


# -----------------------------------------------------------------------------
# Google OAuth 2.0 Endpoints (Fallback Redirect Flow)
# -----------------------------------------------------------------------------
@app.get("/api/auth/config")
async def get_auth_config():
    return {"google_client_id": GOOGLE_CLIENT_ID}


@app.get("/api/auth/google/login")
async def google_login(request: Request):
    base_url = str(request.base_url).rstrip("/")
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": f"{base_url}/api/auth/google/callback",
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "offline",
        "prompt": "select_account",
    }
    return RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params))


@app.get("/api/auth/google/callback")
async def google_callback(request: Request, code: Optional[str] = None, error: Optional[str] = None):
    if error:
        return RedirectResponse(f"/?auth_error={urllib.parse.quote(error)}")
    if not code:
        return RedirectResponse("/?auth_error=No+authorization+code+received")

    if GOOGLE_CLIENT_SECRET:
        try:
            base_url = str(request.base_url).rstrip("/")
            oauth_client = get_oauth_client()
            token_res = await oauth_client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "code": code,
                    "client_id": GOOGLE_CLIENT_ID,
                    "client_secret": GOOGLE_CLIENT_SECRET,
                    "redirect_uri": f"{base_url}/api/auth/google/callback",
                    "grant_type": "authorization_code",
                },
            )
            access_token = token_res.json().get("access_token")
            if access_token:
                user_res = await oauth_client.get(
                    "https://www.googleapis.com/oauth2/v3/userinfo",
                    headers={"Authorization": f"Bearer {access_token}"},
                )
                user_data = user_res.json()
                profile = {
                    "name": user_data.get("name") or (user_data.get("email", "").split("@")[0] if user_data.get("email") else "User"),
                    "email": user_data.get("email"),
                    "picture": user_data.get("picture"),
                    "id": user_data.get("sub"),
                    "provider": "google",
                }
                b64_data = base64.urlsafe_b64encode(json.dumps(profile).encode()).decode()
                return RedirectResponse(f"/?auth_data={b64_data}")
        except Exception as e:
            logger.error(f"Google OAuth callback exception: {e}")
            return RedirectResponse(f"/?auth_error={urllib.parse.quote(str(e))}")

    return RedirectResponse("/?auth_error=Server+OAuth+client+secret+not+configured.+Please+use+GIS+client+popup.")


# -----------------------------------------------------------------------------
# Frontend Static Asset Serving (Single Source of Truth: frontend/)
# -----------------------------------------------------------------------------
@app.get("/")
async def serve_dashboard():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return JSONResponse({"message": "Saarthi API active. frontend/index.html not found."})


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

if __name__ == "__main__":
    import uvicorn

    print(f"Starting Saarthi Unified Voice Agent on http://localhost:{PORT}")
    uvicorn.run("backend.final:app", host=HOST, port=PORT, reload=True)
