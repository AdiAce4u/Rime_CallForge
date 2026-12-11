"""
Phase 2 LLM-mode Replay Harness (no network, no audio).

Feeds scenarios M through S through Session + IntentSlotExtractor + ConversationState +
DialogueManager + build_response_messages + scripted FakeGroqClient (via stream_groq_clauses) +
OutputGuard, printing per-turn mode, spoken reply, and which guard/fallback fired.
"""

from __future__ import annotations

import asyncio
from datetime import date
import json
import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.clients import stream_groq_clauses
from backend.config import load_system_prompt
from backend.conversation_state import Session
from backend.dialogue_manager import DialogueManager, build_response_messages
from backend.guard import OutputGuard
from backend.text_utils import build_language_directive, clean_tts_text, detect_language_from_text

FROZEN_TODAY = date(2026, 12, 11)


def _sse(tokens: List[str]) -> List[str]:
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": t}}]}) for t in tokens]
    lines.append("data: [DONE]")
    return lines


class ScriptedGroqClient:
    """In-memory mock Groq streaming client returning scripted SSE batches."""

    def __init__(self, batches: List[List[str]]) -> None:
        self._batches = list(batches)
        self.calls = 0

    def stream(self, method: str, url: str, json: Any = None, timeout: Any = None):
        self.calls += 1
        batch = self._batches.pop(0) if self._batches else ["data: [DONE]"]

        class _Resp:
            status_code = 200

            async def __aenter__(self_r):
                return self_r

            async def __aexit__(self_r, *a):
                return False

            async def aread(self_r):
                return b""

            async def aiter_lines(self_r):
                for line in batch:
                    yield line

        return _Resp()


async def _run_turn_async(
    sess: Session,
    user_text: str,
    fake_groq: ScriptedGroqClient,
    today: date = FROZEN_TODAY,
) -> Dict[str, Any]:
    is_fresh = len(sess.history) == 0 and sess.state.last_extraction is None
    detected_key = detect_language_from_text(
        user_text,
        default_language=sess.state.language,
        min_margin=1 if is_fresh else 2,
    )
    sess.state.process_user_utterance(user_text, language=detected_key, today=today)
    decision = DialogueManager.decide(sess.state, today=today)
    msgs = build_response_messages(
        session=sess,
        user_text=user_text,
        decision=decision,
        system_prompt=load_system_prompt(),
        language_directive=build_language_directive(detected_key),
        today=today,
    )

    guard = OutputGuard(decision=decision, state=sess.state, today=today)
    llm_called = False
    guard_rejected = False
    guard_reason: Optional[str] = None
    fallback_used = False
    llm_empty = False
    llm_timeout = False

    if decision.mode == "verbatim":
        spoken_text = clean_tts_text(decision.question or "")
    elif decision.mode == "templated":
        spoken_text = clean_tts_text(DialogueManager.build_fallback_response(decision, sess.state, today=today))
    else:
        llm_called = True
        q: asyncio.Queue[Optional[str]] = asyncio.Queue()
        tel: Dict[str, Any] = {}
        await stream_groq_clauses(
            msgs,
            q,
            tel,
            groq_client=fake_groq,
            fallback_text=guard.fallback_full,
            language=detected_key,
        )
        llm_empty = bool(tel.get("llm_empty", False))
        llm_timeout = bool(tel.get("llm_timeout", False))
        fallback_used = bool(tel.get("fallback_used", False))

        spoken_parts: List[str] = []
        while True:
            item = await q.get()
            if item is None:
                break
            if fallback_used:
                spoken_parts.append(clean_tts_text(item))
            else:
                ok, out = guard.check_clause(item)
                if ok:
                    if out:
                        spoken_parts.append(out)
                else:
                    guard_rejected = True
                    guard_reason = guard.reason
                    fallback_used = True
                    if out:
                        spoken_parts.append(out)
                    # drain remaining queued items without speaking
                    while True:
                        rem = await q.get()
                        if rem is None:
                            break
                    break
        spoken_text = clean_tts_text(" ".join(spoken_parts))

    sess.append_history(user_text, spoken_text)
    return {
        "user_text": user_text,
        "action": decision.action,
        "mode": decision.mode,
        "spoken": spoken_text,
        "llm_called": llm_called,
        "llm_empty": llm_empty,
        "llm_timeout": llm_timeout,
        "guard_rejected": guard_rejected,
        "guard_reason": guard_reason,
        "fallback_used": fallback_used,
        "state": sess.state,
    }


def replay_scenario(
    name: str,
    description: str,
    turns: List[str],
    sse_batches: List[List[str]],
    validator: Optional[Callable[[List[Dict[str, Any]], ScriptedGroqClient], None]] = None,
    verbose: bool = True,
) -> bool:
    sess = Session(session_id=f"replay_llm_{name}")
    fake_groq = ScriptedGroqClient(sse_batches)
    results: List[Dict[str, Any]] = []
    if verbose:
        print(f"=== {name} ({description}) ===")
    for idx, text in enumerate(turns, start=1):
        res = asyncio.run(_run_turn_async(sess, text, fake_groq, today=FROZEN_TODAY))
        results.append(res)
        if verbose:
            flags = []
            if res["llm_empty"]:
                flags.append("llm_empty")
            if res["llm_timeout"]:
                flags.append("llm_timeout")
            if res["guard_rejected"]:
                flags.append(f"guard_rejected({res['guard_reason']})")
            if res["fallback_used"]:
                flags.append("fallback_used")
            if not res["llm_called"]:
                flags.append("llm_skipped")
            flag_str = ", ".join(flags) if flags else "clean_llm"
            print(f"  Turn {idx}: {text!r}")
            print(f"    mode={res['mode']} action={res['action']} flags=[{flag_str}]")
            print(f"    spoken={res['spoken']!r}")
    if validator is not None:
        validator(results, fake_groq)
    if verbose:
        print()
    return True


def _validate_M(res: List[Dict[str, Any]], fake: ScriptedGroqClient) -> None:
    r = res[0]
    assert r["mode"] == "llm_phrase"
    assert r["llm_called"] is True
    assert "Goa" in r["spoken"]
    assert "which city" not in r["spoken"].lower()
    assert r["guard_rejected"] is False


def _validate_N(res: List[Dict[str, Any]], fake: ScriptedGroqClient) -> None:
    r = res[0]
    assert r["mode"] == "verbatim"
    assert r["llm_called"] is False
    assert fake.calls == 0
    assert "Hotel in Goa" in r["spoken"]
    assert "Shall I confirm?" in r["spoken"]


def _validate_O(res: List[Dict[str, Any]], fake: ScriptedGroqClient) -> None:
    r2 = res[1]
    assert r2["action"] == "answer_then_return"
    assert r2["mode"] == "llm_phrase"
    assert not re.search(r"[$₹€£]\s*\d+", r2["spoken"])
    assert "flying from" in r2["spoken"].lower() or "which city" in r2["spoken"].lower()


def _validate_P(res: List[Dict[str, Any]], fake: ScriptedGroqClient) -> None:
    r = res[0]
    assert r["guard_rejected"] is True
    assert r["guard_reason"] == "wrong_language"
    assert r["fallback_used"] is True
    # Strictly Devanagari (no ASCII Latin words leaked)
    assert not re.search(r"[A-Za-z]", r["spoken"])
    assert "गोवा" in r["spoken"]


def _validate_Q(res: List[Dict[str, Any]], fake: ScriptedGroqClient) -> None:
    r = res[0]
    assert r["llm_empty"] is True
    assert r["fallback_used"] is True
    assert "Goa" in r["spoken"]


def _validate_R(res: List[Dict[str, Any]], fake: ScriptedGroqClient) -> None:
    r = res[0]
    assert r["action"] == "ask_slot"
    assert r["guard_rejected"] is True
    assert r["guard_reason"] == "booking_claim"
    assert r["fallback_used"] is True
    assert "booked" not in r["spoken"].lower()


def _validate_S(res: List[Dict[str, Any]], fake: ScriptedGroqClient) -> None:
    st = res[-1]["state"]
    # Two consecutive filler turns use templated mode (no LLM call, no llm_empty/fallback flags, no ack)
    assert fake.calls == 1
    assert st.ask_counts.get("check_in", 0) == 1
    for r_fill in res[1:]:
        assert r_fill["mode"] == "templated"
        assert r_fill["llm_called"] is False
        assert r_fill["llm_empty"] is False
        assert r_fill["fallback_used"] is False
        assert not r_fill["spoken"].startswith(("Got it,", "Noted,", "Sure,"))
        assert r_fill["spoken"] == "What is your check-in date?"


def run_all_scenarios(verbose: bool = True) -> bool:
    scenarios: List[Tuple[str, str, List[str], List[List[str]], Callable[[List[Dict[str, Any]], ScriptedGroqClient], None]]] = [
        (
            "M_hotel_goa_ack_and_ask_checkin",
            "Hotel in Goa acknowledges Goa and asks only for check-in date",
            ["I need a hotel in Goa"],
            [_sse(["Got it, Goa. ", "What is your check-in date?"])],
            _validate_M,
        ),
        (
            "N_hotel_complete_verbatim_no_llm",
            "Complete hotel info produces verbatim summary without calling LLM",
            ["Hotel in Goa from 12th to 15th December"],
            [],
            _validate_N,
        ),
        (
            "O_offscript_answer_then_return",
            "Off-script question mid-flight booking answers once without prices then returns to pending question",
            ["flight to Mumbai", "which is cheaper, train or flight?"],
            [
                _sse(["Got it, flying to Mumbai. ", "Which city are you flying from?"]),
                _sse(["Trains are usually more economical than flights, though I cannot check live fares yet. ", "Which city are you flying from?"]),
            ],
            _validate_O,
        ),
        (
            "P_hindi_guard_rejects_english_contamination",
            "English-contaminated Hindi LLM reply is rejected by guard and replaced by Devanagari Hindi fallback",
            ["मुझे गोवा में होटल चाहिए"],
            [_sse(["ठीक है, आपका होटल Goa में check-in कब का है?"])],
            _validate_P,
        ),
        (
            "Q_think_only_empty_fallback",
            "LLM returning only <think>...</think> triggers templated fallback",
            ["I need a hotel in Goa"],
            [_sse(["<think>User wants Goa hotel. Ask check-in date.</think>"])],
            _validate_Q,
        ),
        (
            "R_guard_rejects_booking_claim",
            "LLM claiming 'Your flight is booked' during ask_slot is rejected by guard and swapped to fallback",
            ["flight to Mumbai"],
            [_sse(["Your flight is booked!"])],
            _validate_R,
        ),
        (
            "S_two_fillers_no_ack_no_reask_advance",
            "Two filler turns in a row speak templated question directly without calling LLM or incrementing ask_counts",
            ["I need a hotel in Goa", "um", "hmm"],
            [
                _sse(["Got it, Goa. ", "What is your check-in date?"]),
            ],
            _validate_S,
        ),
    ]
    for name, desc, turns, batches, val in scenarios:
        replay_scenario(name, desc, turns, batches, val, verbose=verbose)
    return True


if __name__ == "__main__":
    run_all_scenarios(verbose=True)
