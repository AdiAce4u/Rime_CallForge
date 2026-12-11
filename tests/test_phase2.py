"""
Phase 2 tests: Conversational Replies (2A-2F) with frozen dates and mocked LLMs.
"""

from datetime import date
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
