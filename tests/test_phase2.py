"""
Phase 2 tests: Conversational Replies (2A-2F) with frozen dates and mocked LLMs.
"""

from datetime import date
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.conversation_state import ConversationState, Session
from backend.dialogue_manager import DialogueDecision, DialogueManager, build_response_messages
from backend.text_utils import build_language_directive

FROZEN_TODAY = date(2026, 12, 11)


# ---------------------------------------------------------------------------
# 2A. Decision Metadata & answer_then_return
# ---------------------------------------------------------------------------

def test_2a_decision_metadata_captured_derived_question_slot():
    st = ConversationState(session_id="p2_2a_meta")
    st.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    d1 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d1.action == "ask_slot"
    assert d1.mode == "llm_phrase"
    assert d1.captured == [("city", "Goa")]
    assert d1.derived == []
    assert d1.question_slot == "check_in"
    assert d1.return_question is None

    st.process_user_utterance("from 12th to 15th December", today=FROZEN_TODAY)
    d2 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d2.action == "confirm_booking"
    assert d2.mode == "verbatim"
    assert ("check_in", "2026-12-12") in d2.captured
    assert ("check_out", "2026-12-15") in d2.captured
    assert ("nights", 3) in d2.captured
    assert "nights" in d2.derived
    assert "check_in" not in d2.derived

    # Explicitly providing check_in + nights derives check_out and marks only check_out derived
    st2 = ConversationState(session_id="p2_2a_meta2")
    st2.process_user_utterance("book a room in Goa for 3 nights from December 20th", today=FROZEN_TODAY)
    d3 = DialogueManager.decide(st2, today=FROZEN_TODAY)
    assert ("nights", 3) in d3.captured
    assert ("check_out", "2026-12-23") in d3.captured
    assert d3.derived == ["check_out"]


def test_2a_mode_map_all_actions():
    # clarify_booking_type -> verbatim
    s_clarify = ConversationState(session_id="m_clarify")
    s_clarify.process_user_utterance("I want to book something", today=FROZEN_TODAY)
    assert DialogueManager.decide(s_clarify, today=FROZEN_TODAY).action == "clarify_booking_type"
    assert DialogueManager.decide(s_clarify, today=FROZEN_TODAY).mode == "verbatim"

    # greet_or_assist -> llm_phrase
    s_greet = ConversationState(session_id="m_greet")
    s_greet.process_user_utterance("hello", today=FROZEN_TODAY)
    d_greet = DialogueManager.decide(s_greet, today=FROZEN_TODAY)
    assert d_greet.action == "greet_or_assist"
    assert d_greet.mode == "llm_phrase"

    # report_validation_error -> verbatim
    s_val = ConversationState(session_id="m_val")
    s_val.process_user_utterance("flight from Delhi to Mumbai on 2026-12-01", today=FROZEN_TODAY)
    d_val = DialogueManager.decide(s_val, today=FROZEN_TODAY)
    assert d_val.action == "report_validation_error"
    assert d_val.mode == "verbatim"

    # resolve_conflict -> verbatim
    s_conf = ConversationState(session_id="m_conf")
    s_conf.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow", today=FROZEN_TODAY)
    s_conf.process_user_utterance("Book a flight to Pune", today=FROZEN_TODAY)
    d_conf = DialogueManager.decide(s_conf, today=FROZEN_TODAY)
    assert d_conf.action == "resolve_conflict"
    assert d_conf.mode == "verbatim"

    # confirm_booking + complete_booking -> verbatim
    s_done = ConversationState(session_id="m_done")
    s_done.process_user_utterance("flight from Delhi to Mumbai tomorrow", today=FROZEN_TODAY)
    d_confirm = DialogueManager.decide(s_done, today=FROZEN_TODAY)
    assert d_confirm.action == "confirm_booking"
    assert d_confirm.mode == "verbatim"
    s_done.process_user_utterance("yes", today=FROZEN_TODAY)
    d_complete = DialogueManager.decide(s_done, today=FROZEN_TODAY)
    assert d_complete.action == "complete_booking"
    assert d_complete.mode == "verbatim"

    # handle_cancellation -> verbatim
    s_cancel = ConversationState(session_id="m_cancel")
    s_cancel.process_user_utterance("cancel everything", today=FROZEN_TODAY)
    d_cancel = DialogueManager.decide(s_cancel, today=FROZEN_TODAY)
    assert d_cancel.action == "handle_cancellation"
    assert d_cancel.mode == "verbatim"


def test_2a_answer_then_return_trigger_and_cap():
    st = ConversationState(session_id="p2_atr")
    st.process_user_utterance("flight to Mumbai", today=FROZEN_TODAY)
    d0 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d0.action == "ask_slot"
    assert d0.target_slot == "origin"

    # Turn 1 off-script question
    st.process_user_utterance("which is cheaper, train or flight?", today=FROZEN_TODAY)
    d1 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d1.action == "answer_then_return"
    assert d1.mode == "llm_phrase"
    assert d1.question_slot == "origin"
    assert d1.return_question == "Which city are you flying from?"

    # Turn 2 consecutive off-script question
    st.process_user_utterance("how much luggage is allowed?", today=FROZEN_TODAY)
    d2 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d2.action == "answer_then_return"
    assert d2.question_slot == "origin"
    assert d2.return_question == "Which city are you flying from?"

    # Turn 3 consecutive -> capped at 2, falls back to ask_slot
    st.process_user_utterance("what about meals onboard?", today=FROZEN_TODAY)
    d3 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d3.action == "ask_slot"
    assert d3.target_slot == "origin"

    # Providing origin resets the cap
    st.process_user_utterance("Delhi", today=FROZEN_TODAY)
    d4 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d4.action == "ask_slot"
    assert d4.target_slot == "date"

    st.process_user_utterance("is morning flight better?", today=FROZEN_TODAY)
    d5 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d5.action == "answer_then_return"
    assert d5.question_slot == "date"

    # Filler alone never triggers answer_then_return
    st_fill = ConversationState(session_id="p2_atr_fill")
    st_fill.process_user_utterance("flight to Mumbai", today=FROZEN_TODAY)
    DialogueManager.decide(st_fill, today=FROZEN_TODAY)
    st_fill.process_user_utterance("um", today=FROZEN_TODAY)
    d_fill = DialogueManager.decide(st_fill, today=FROZEN_TODAY)
    assert d_fill.action == "ask_slot"

    # Hindi & Spanish off-script triggers
    st_hi = ConversationState(session_id="p2_atr_hi")
    st_hi.process_user_utterance("मुझे दिल्ली से फ़्लाइट चाहिए", today=FROZEN_TODAY)
    DialogueManager.decide(st_hi, today=FROZEN_TODAY)
    st_hi.process_user_utterance("क्या ट्रेन सस्ती है?", today=FROZEN_TODAY)
    assert DialogueManager.decide(st_hi, today=FROZEN_TODAY).action == "answer_then_return"

    st_es = ConversationState(session_id="p2_atr_es")
    st_es.process_user_utterance("Quiero un vuelo a Madrid", today=FROZEN_TODAY)
    DialogueManager.decide(st_es, today=FROZEN_TODAY)
    st_es.process_user_utterance("¿cuál es más barato?", today=FROZEN_TODAY)
    assert DialogueManager.decide(st_es, today=FROZEN_TODAY).action == "answer_then_return"


# ---------------------------------------------------------------------------
# 2B. Prompt Builder & Language Directives
# ---------------------------------------------------------------------------

def test_2b_prompt_builder_humanized_slots_no_iso_and_history_window():
    sess = Session(session_id="p2_2b")
    for idx in range(7):
        sess.append_history(f"user turn {idx}", f"agent turn {idx}")
    assert len(sess.history) == 14

    sess.state.process_user_utterance("hotel in Goa from December 12th", today=FROZEN_TODAY)
    decision = DialogueManager.decide(sess.state, today=FROZEN_TODAY)
    assert decision.action == "ask_slot"
    assert decision.question_slot == "nights"

    msgs = build_response_messages(
        session=sess,
        user_text="hotel in Goa from December 12th",
        decision=decision,
        system_prompt="BASE SYSTEM",
        language_directive=build_language_directive("eng"),
        today=FROZEN_TODAY,
    )

    # 1 system + 10 history + 1 current user = 12 messages
    assert len(msgs) == 12
    assert msgs[1]["content"] == "user turn 2"

    sys_msg = msgs[0]["content"]
    assert "[KNOWN SLOTS]" in sys_msg
    assert "[JUST_CAPTURED]" in sys_msg
    assert "[QUESTION]" in sys_msg
    assert "Goa" in sys_msg
    assert "12 December" in sys_msg
    assert decision.question in sys_msg
    # Zero ISO date strings leaked into LLM prompt
    assert not re.search(r"\b20\d{2}-\d{2}-\d{2}\b", sys_msg)
    # Must not instruct asking for already known city or check_in
    assert "QUESTION_SLOT: nights" in sys_msg or "target_slot: nights" in sys_msg

    # Language directives differ across eng / hin / spa and allow ~30-35 words
    d_en = build_language_directive("eng")
    d_hi = build_language_directive("hin")
    d_es = build_language_directive("spa")
    assert d_en != d_hi and d_hi != d_es and d_en != d_es
    assert "35" in d_en or "30" in d_en
    assert "Devanagari" in d_hi
    assert "Spanish" in d_es

    # answer_then_return populates [RETURN_QUESTION]
    sess_atr = Session(session_id="p2_2b_atr")
    sess_atr.state.process_user_utterance("flight to Mumbai", today=FROZEN_TODAY)
    DialogueManager.decide(sess_atr.state, today=FROZEN_TODAY)
    sess_atr.state.process_user_utterance("which is cheaper, train or flight?", today=FROZEN_TODAY)
    dec_atr = DialogueManager.decide(sess_atr.state, today=FROZEN_TODAY)
    msgs_atr = build_response_messages(
        session=sess_atr,
        user_text="which is cheaper, train or flight?",
        decision=dec_atr,
        system_prompt="BASE SYSTEM",
        language_directive=build_language_directive("eng"),
        today=FROZEN_TODAY,
    )
    assert "[RETURN_QUESTION]" in msgs_atr[0]["content"]
    assert dec_atr.return_question in msgs_atr[0]["content"]


# ---------------------------------------------------------------------------
# 2C. LLM Call Hygiene (reasoning params, lang max_tokens, timeouts, retry, fallback)
# ---------------------------------------------------------------------------

def _sse_chunk(content=None, finish_reason=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    choice = {"delta": delta}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    return "data: " + json.dumps({"choices": [choice]})


def test_2c_reasoning_params_max_tokens_and_temperature():
    import asyncio
    import json
    import backend.clients as clients
    import backend.config as cfg

    class MockStreamResp:
        status_code = 200
        def __init__(self, lines):
            self._lines = lines
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def aread(self): return b""
        async def aiter_lines(self):
            for l in self._lines:
                yield l

    class MockClient:
        def __init__(self):
            self.payloads = []
            self.timeouts = []
        def stream(self, method, url, json=None, timeout=None):
            self.payloads.append(json)
            self.timeouts.append(timeout)
            return MockStreamResp([_sse_chunk("Hello!"), "data: [DONE]"])

    async def _run():
        mc = MockClient()
        for lang, expected_tokens in (("eng", 120), ("spa", 160), ("hin", 280)):
            q = asyncio.Queue()
            tel = {}
            await clients.stream_groq_clauses(
                [{"role": "user", "content": "hi"}],
                q,
                tel,
                groq_client=mc,
                fallback_text="fallback",
                language=lang,
            )
            payload = mc.payloads[-1]
            assert payload["temperature"] == 0.5
            assert payload["max_tokens"] == expected_tokens
            assert payload["stream"] is True
            assert payload["reasoning_effort"] == cfg.GROQ_REASONING_EFFORT
            assert payload["reasoning_format"] == cfg.GROQ_REASONING_FORMAT

    asyncio.run(_run())


def test_2c_think_only_fallback_length_trim_timeout_and_429_retry(monkeypatch):
    import asyncio
    import json
    import httpx
    import backend.clients as clients

    class Resp:
        def __init__(self, status_code=200, lines=None, delay=0.0):
            self.status_code = status_code
            self._lines = lines or []
            self._delay = delay
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def aread(self): return b"rate limited"
        async def aiter_lines(self):
            for l in self._lines:
                if self._delay:
                    await asyncio.sleep(self._delay)
                yield l

    class ScriptedClient:
        def __init__(self, responses):
            self._resps = list(responses)
            self.calls = 0
        def stream(self, method, url, json=None, timeout=None):
            self.calls += 1
            nxt = self._resps.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    async def _drain(q):
        items = []
        while True:
            x = await q.get()
            if x is None:
                break
            items.append(x)
        return items

    async def _run():
        # 1. Only <think>...</think> -> empty output fallback + llm_empty telemetry
        c_think = ScriptedClient([Resp(200, [_sse_chunk("<think>internal plan</think>"), "data: [DONE]"])])
        q1, tel1 = asyncio.Queue(), {}
        await clients.stream_groq_clauses(
            [{"role": "user", "content": "hi"}], q1, tel1, groq_client=c_think, fallback_text="Got it, Goa. Check-in date?"
        )
        out1 = await _drain(q1)
        assert out1 == ["Got it, Goa. Check-in date?"]
        assert tel1["llm_empty"] is True
        assert tel1["fallback_used"] is True

        # 2. finish_reason == "length" trims trailing incomplete clause back to complete sentence
        c_len = ScriptedClient([
            Resp(200, [
                _sse_chunk("Got it, Goa. Which check-in"),
                _sse_chunk(" date do", finish_reason="length"),
                "data: [DONE]",
            ])
        ])
        q2, tel2 = asyncio.Queue(), {}
        await clients.stream_groq_clauses(
            [{"role": "user", "content": "hi"}], q2, tel2, groq_client=c_len, fallback_text="fallback"
        )
        out2 = await _drain(q2)
        assert out2 == ["Got it, Goa."]

        # 3. First-token timeout -> emits fallback + llm_timeout telemetry
        monkeypatch.setattr(clients, "GROQ_FIRST_TOKEN_TIMEOUT_SEC", 0.05)
        monkeypatch.setattr(clients, "GROQ_TOTAL_TIMEOUT_SEC", 0.2)
        c_to = ScriptedClient([Resp(200, [_sse_chunk("Too late."), "data: [DONE]"], delay=0.25)])
        q3, tel3 = asyncio.Queue(), {}
        await clients.stream_groq_clauses(
            [{"role": "user", "content": "hi"}], q3, tel3, groq_client=c_to, fallback_text="Fallback after timeout."
        )
        out3 = await _drain(q3)
        assert out3 == ["Fallback after timeout."]
        assert tel3["llm_timeout"] is True
        assert tel3["fallback_used"] is True

        # 4. 429 retried once, then succeeds
        monkeypatch.setattr(clients, "GROQ_FIRST_TOKEN_TIMEOUT_SEC", 4.0)
        monkeypatch.setattr(clients, "GROQ_TOTAL_TIMEOUT_SEC", 8.0)
        c_429 = ScriptedClient([
            Resp(429, []),
            Resp(200, [_sse_chunk("Recovered reply."), "data: [DONE]"]),
        ])
        q4, tel4 = asyncio.Queue(), {}
        await clients.stream_groq_clauses(
            [{"role": "user", "content": "hi"}], q4, tel4, groq_client=c_429, fallback_text="fallback"
        )
        out4 = await _drain(q4)
        assert c_429.calls == 2
        assert out4 == ["Recovered reply."]

        # 5. ConnectError after first token is NOT retried
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        c_ce = ScriptedClient([
            Resp(200, [_sse_chunk("First sentence. "), _sse_chunk("More")]),
        ])
        # Simulate error mid-stream directly by raising ConnectError inside aiter_lines after 1 token
        class MidStreamFailResp(Resp):
            async def aiter_lines(self):
                yield _sse_chunk("First sentence. ")
                raise httpx.ConnectError("dropped mid-stream", request=req)

        c_mid = ScriptedClient([MidStreamFailResp(200), Resp(200, [_sse_chunk("Should not run")])])
        q5, tel5 = asyncio.Queue(), {}
        await clients.stream_groq_clauses(
            [{"role": "user", "content": "hi"}], q5, tel5, groq_client=c_mid, fallback_text="fallback"
        )
        out5 = await _drain(q5)
        assert c_mid.calls == 1
        assert out5 == ["First sentence."]

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2D. Templated Fallback + Localized Acknowledgement Rotation
# ---------------------------------------------------------------------------

def test_2d_localized_ack_join_rotation_and_skip_on_filler():
    # English single slot + multi-slot date range join
    st = ConversationState(session_id="2d_en")
    st.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    d1 = DialogueManager.decide(st, today=FROZEN_TODAY)
    fb1 = DialogueManager.build_fallback_response(d1, st, today=FROZEN_TODAY)
    assert "Goa" in fb1
    assert d1.question in fb1

    # Rotation across 3 variants deterministically by turn_counter
    variants = set()
    for tc in (0, 1, 2):
        st_rot = ConversationState(session_id=f"2d_rot_{tc}")
        st_rot.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
        st_rot.turn_counter = tc
        d_rot = DialogueManager.decide(st_rot, today=FROZEN_TODAY)
        variants.add(DialogueManager.build_fallback_response(d_rot, st_rot, today=FROZEN_TODAY))
    assert len(variants) == 3

    # Multi-slot join ("Goa, 12 to 15 December") on an ask_slot turn
    st_multi = ConversationState(session_id="2d_multi")
    st_multi.process_user_utterance("flight from Delhi for 2 people on 12 to 15 December", today=FROZEN_TODAY)
    d_multi = DialogueManager.decide(st_multi, today=FROZEN_TODAY)
    assert d_multi.mode == "llm_phrase"
    fb_multi = DialogueManager.build_fallback_response(d_multi, st_multi, today=FROZEN_TODAY)
    assert "Delhi" in fb_multi
    assert "12 to 15 December" in fb_multi

    # Hotel range-only before city ("hotel from 12th to 15th December") also joins range + nights
    st_hotel_r = ConversationState(session_id="2d_hotel_r")
    st_hotel_r.process_user_utterance("hotel from 12th to 15th December", today=FROZEN_TODAY)
    d_hr = DialogueManager.decide(st_hotel_r, today=FROZEN_TODAY)
    fb_hr = DialogueManager.build_fallback_response(d_hr, st_hotel_r, today=FROZEN_TODAY)
    assert "12 to 15 December" in fb_hr
    assert "3 nights" in fb_hr

    # Hindi & Spanish fallbacks
    st_hi = ConversationState(session_id="2d_hi")
    st_hi.process_user_utterance("मुझे गोवा में होटल चाहिए", today=FROZEN_TODAY)
    d_hi = DialogueManager.decide(st_hi, today=FROZEN_TODAY)
    fb_hi = DialogueManager.build_fallback_response(d_hi, st_hi, today=FROZEN_TODAY)
    assert "गोवा" in fb_hi
    assert d_hi.question in fb_hi

    st_es = ConversationState(session_id="2d_es")
    st_es.process_user_utterance("Quiero un hotel en Madrid", today=FROZEN_TODAY)
    d_es = DialogueManager.decide(st_es, today=FROZEN_TODAY)
    fb_es = DialogueManager.build_fallback_response(d_es, st_es, today=FROZEN_TODAY)
    assert "Madrid" in fb_es
    assert d_es.question in fb_es

    # Filler/repeat skips ack
    st_fill = ConversationState(session_id="2d_fill")
    st_fill.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    DialogueManager.decide(st_fill, today=FROZEN_TODAY)
    st_fill.process_user_utterance("um", today=FROZEN_TODAY)
    d_fill = DialogueManager.decide(st_fill, today=FROZEN_TODAY)
    fb_fill = DialogueManager.build_fallback_response(d_fill, st_fill, today=FROZEN_TODAY)
    assert fb_fill == d_fill.question
