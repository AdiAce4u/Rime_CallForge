from datetime import timedelta
from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.conversation_state import ConversationState  # noqa: E402
from backend.dates import today_for  # noqa: E402
from backend.dialogue_manager import DialogueManager  # noqa: E402
import backend.final as final  # noqa: E402


def test_dialogue_manager_single_question_progression_all_booking_types():
    # 1. Flight: origin -> destination -> date (skips optional passengers, cabin_class, return_date)
    st = ConversationState(session_id="dm_flight")
    d0 = DialogueManager.decide(st)
    assert d0.action == "greet_or_assist"
    assert d0.is_complete is False

    st.process_user_utterance("Book a flight")
    d1 = DialogueManager.decide(st)
    assert d1.action == "ask_slot"
    assert d1.target_slot == "origin"
    assert d1.missing_mandatory_slots == ["origin", "destination", "date"]
    assert set(d1.skipped_optional_slots) == {"passengers", "cabin_class", "return_date"}
    assert d1.question.count("?") == 1

    st.process_user_utterance("Delhi")
    d2 = DialogueManager.decide(st)
    assert d2.action == "ask_slot"
    assert d2.target_slot == "destination"  # never re-asks origin
    assert d2.missing_mandatory_slots == ["destination", "date"]

    st.process_user_utterance("Mumbai")
    d3 = DialogueManager.decide(st)
    assert d3.action == "ask_slot"
    assert d3.target_slot == "date"
    assert d3.missing_mandatory_slots == ["date"]

    st.process_user_utterance("tomorrow")
    d4 = DialogueManager.decide(st)
    assert d4.action == "confirm_booking"
    assert d4.is_complete is True
    assert d4.ready_to_book is False
    # Optional fields remain skipped even when booking is complete
    assert set(d4.skipped_optional_slots) == {"passengers", "cabin_class", "return_date"}

    st.process_user_utterance("Yes, confirm")
    d5 = DialogueManager.decide(st)
    assert d5.action == "complete_booking"
    assert d5.is_complete is True
    assert d5.ready_to_book is True

    # 2. Train
    tr = ConversationState(session_id="dm_train")
    tr.process_user_utterance("Book a train to Agra")
    dt = DialogueManager.decide(tr)
    assert dt.booking_type == "train"
    assert dt.target_slot == "origin"
    assert set(dt.skipped_optional_slots) == {"passengers", "travel_class"}

    # 3. Hotel
    ho = ConversationState(session_id="dm_hotel")
    ho.process_user_utterance("Reserve a hotel in Bangalore")
    dh = DialogueManager.decide(ho)
    assert dh.booking_type == "hotel"
    assert dh.target_slot == "check_in"
    assert set(dh.skipped_optional_slots) == {"check_out", "guests", "room_type"}

    # 4. Cab
    cb = ConversationState(session_id="dm_cab")
    cb.process_user_utterance("Book a cab from Connaught Place")
    dc = DialogueManager.decide(cb)
    assert dc.booking_type == "cab"
    assert dc.target_slot == "dropoff"
    assert set(dc.skipped_optional_slots) == {"pickup_date", "vehicle_type", "passengers"}


def test_dialogue_manager_intent_change_preserves_relevant_and_archived_state():
    st = ConversationState(session_id="dm_switch")
    tomorrow_iso = (today_for(st) + timedelta(days=1)).isoformat()
    st.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow")
    assert st.slots == {"origin": "Delhi", "destination": "Mumbai", "date": tomorrow_iso}

    # Switch intent to hotel -> preserves compatible destination->city and date->check_in
    st.process_user_utterance("Actually book a hotel instead")
    assert st.booking_type == "hotel"
    assert st.slots["city"] == "Mumbai"
    assert st.slots["check_in"] == tomorrow_iso
    d_hotel = DialogueManager.decide(st)
    assert d_hotel.action == "ask_slot"
    assert d_hotel.target_slot == "nights"  # only asks missing mandatory slot

    # Switch back to flight -> archived 'origin' ("Delhi") is restored!
    st.process_user_utterance("Switch back to flight")
    assert st.booking_type == "flight"
    assert st.slots["origin"] == "Delhi"
    assert st.slots["destination"] == "Mumbai"
    assert st.slots["date"] == tomorrow_iso
    d_flight = DialogueManager.decide(st)
    assert d_flight.is_complete is True


def test_dialogue_manager_multilingual_and_conflict_resolution():
    # Hindi
    hi = ConversationState(session_id="dm_hi")
    hi.process_user_utterance("मुझे दिल्ली से फ़्लाइट चाहिए")
    d_hi = DialogueManager.decide(hi)
    assert d_hi.language == "hin"
    assert d_hi.action == "ask_slot"
    assert d_hi.target_slot == "destination"
    assert d_hi.question.endswith("?")

    # Spanish
    es = ConversationState(session_id="dm_es")
    es.process_user_utterance("Quiero reservar un hotel en Madrid")
    d_es = DialogueManager.decide(es)
    assert d_es.language == "spa"
    assert d_es.action == "ask_slot"
    assert d_es.target_slot == "check_in"
    assert d_es.question.startswith("¿")

    # Conflict resolution takes priority over completion
    cf = ConversationState(session_id="dm_conflict")
    cf.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow")
    cf.process_user_utterance("Yes")
    cf.process_user_utterance("Book a flight to Pune")
    d_cf = DialogueManager.decide(cf)
    assert d_cf.action == "resolve_conflict"
    assert d_cf.target_slot == "destination"
    assert d_cf.is_complete is False


def test_dialogue_manager_no_extra_llm_calls(monkeypatch):
    final.service_logs.clear()
    final.session_manager.clear_all()

    llm_call_count = 0
    captured_system_prompts = []

    async def fake_llm(messages):
        nonlocal llm_call_count
        llm_call_count += 1
        captured_system_prompts.append(messages[0]["content"])
        return {"text": "Where would you like to fly to?", "latency_ms": 40.0, "ttft_ms": 15.0}

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 20.0}

    monkeypatch.setattr(final, "run_llm_async", fake_llm)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        res = client.post("/api/concierge/chat", json={"text": "Book a flight from Delhi", "session_id": "dm_rest"})
        assert res.status_code == 200

    # Strictly 1 LLM call for the turn; DialogueManager added zero extra LLM calls
    assert llm_call_count == 1
    assert "[DIALOGUE MANAGER]" in captured_system_prompts[0]
    assert "next_action: ask_slot" in captured_system_prompts[0]
    assert "target_slot: destination" in captured_system_prompts[0]


def test_response_generation_context_continuity_and_grounding(monkeypatch):
    from backend.dialogue_manager import build_response_messages
    from backend.conversation_state import Session
    from backend.text_utils import detect_language_from_text

    final.service_logs.clear()
    final.session_manager.clear_all()

    # Language continuity across neutral follow-ups (e.g., "Mumbai" during Hindi session)
    sess = Session(session_id="resp_1")
    sess.state.process_user_utterance("मुझे दिल्ली से फ़्लाइट चाहिए")
    assert sess.state.language == "hin"
    neutral_lang = detect_language_from_text("Mumbai", default_language=sess.state.language)
    assert neutral_lang == "hin"

    sess.append_history("मुझे दिल्ली से फ़्लाइट चाहिए", "आप किस शहर के लिए उड़ान बुक करना चाहते हैं?")
    sess.state.process_user_utterance("Mumbai", language=neutral_lang)
    decision = DialogueManager.decide(sess.state)

    msgs = build_response_messages(
        session=sess,
        user_text="Mumbai",
        decision=decision,
        system_prompt="System Base",
        language_directive="Hindi directive",
    )

    sys_msg = msgs[0]["content"]
    assert "[CONVERSATION STATE]" in sys_msg
    assert "[DIALOGUE MANAGER]" in sys_msg
    assert "Do NOT greet again" in sys_msg
    assert "Do NOT re-ask already collected fields" in sys_msg
    assert "Never invent" in sys_msg
    assert "Never claim a booking has succeeded" in sys_msg
    assert decision.question in sys_msg
    assert msgs[-1] == {"role": "user", "content": "Mumbai"}
    assert len(msgs) == 4  # system + 2 history messages + latest user utterance


def test_dialogue_manager_pending_modification_slot_and_correction_prompt():
    from backend.dialogue_manager import build_response_messages
    from backend.conversation_state import Session

    sess = Session(session_id="dm_mod_1")
    sess.state.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow")

    # User asks to change origin without naming the new city yet
    sess.state.process_user_utterance("I want to change the origin")
    d_ask = DialogueManager.decide(sess.state)
    assert d_ask.action == "ask_slot"
    assert d_ask.target_slot == "origin"
    assert d_ask.is_complete is False

    # User supplies the new city on the next turn
    sess.state.process_user_utterance("Hyderabad")
    assert sess.state.slots["origin"] == "Hyderabad"
    assert sess.state.slots["destination"] == "Mumbai"

    d_done = DialogueManager.decide(sess.state)
    assert d_done.action == "confirm_booking"

    msgs = build_response_messages(
        session=sess,
        user_text="Hyderabad",
        decision=d_done,
        system_prompt="System Base",
        language_directive="English directive",
    )
    sys_content = msgs[0]["content"]
    assert "latest_correction: origin changed from 'Delhi' to 'Hyderabad'" in sys_content
    assert "Location/detail updated: 'origin' changed from 'Delhi' to 'Hyderabad'" in sys_content
