import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import json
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
from backend.text_utils import detect_language_from_text  # noqa: E402
from tests.test_voice_pipeline import FakeDeepgramWS, FakeGroqClient, _make_sse  # noqa: E402


def test_1_multiturn_booking_all_four_types_end_to_end():
    # Flight
    fl = ConversationState(session_id="mt_flight")
    fl.process_user_utterance("Book a flight")
    assert DialogueManager.decide(fl).target_slot == "origin"
    fl.process_user_utterance("Delhi")
    assert DialogueManager.decide(fl).target_slot == "destination"
    fl.process_user_utterance("Mumbai")
    assert DialogueManager.decide(fl).target_slot == "date"
    fl.process_user_utterance("2026-12-28")
    d_fl = DialogueManager.decide(fl)
    assert d_fl.action == "confirm_booking"
    assert d_fl.is_complete is True
    fl.process_user_utterance("Yes")
    assert DialogueManager.decide(fl).action == "complete_booking"

    # Train
    tr = ConversationState(session_id="mt_train")
    tr.process_user_utterance("I need a train")
    assert DialogueManager.decide(tr).target_slot == "origin"
    tr.process_user_utterance("New Delhi")
    assert DialogueManager.decide(tr).target_slot == "destination"
    tr.process_user_utterance("Agra")
    assert DialogueManager.decide(tr).target_slot == "date"
    tr.process_user_utterance("tomorrow")
    assert DialogueManager.decide(tr).action == "confirm_booking"

    # Hotel
    ho = ConversationState(session_id="mt_hotel")
    ho.process_user_utterance("Reserve a hotel")
    assert DialogueManager.decide(ho).target_slot == "city"
    ho.process_user_utterance("Jaipur")
    assert DialogueManager.decide(ho).target_slot == "check_in"
    ho.process_user_utterance("tomorrow")
    assert DialogueManager.decide(ho).target_slot == "nights"
    ho.process_user_utterance("3")
    assert ho.slots["nights"] == 3
    assert DialogueManager.decide(ho).action == "confirm_booking"

    # Cab
    cb = ConversationState(session_id="mt_cab")
    cb.process_user_utterance("Book a cab")
    assert DialogueManager.decide(cb).target_slot == "pickup"
    cb.process_user_utterance("Connaught Place")
    assert DialogueManager.decide(cb).target_slot == "dropoff"
    cb.process_user_utterance("Delhi Airport")
    assert DialogueManager.decide(cb).target_slot == "pickup_time"
    cb.process_user_utterance("now")
    assert DialogueManager.decide(cb).action == "confirm_booking"


def test_2_user_corrections_to_previously_provided_details():
    st = ConversationState(session_id="corr_e2e")
    st.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow for 2 passengers")
    DialogueManager.decide(st)
    st.process_user_utterance("Yes, confirm")
    assert set(st.get_confirmed_slots().keys()) == {"origin", "destination", "date", "passengers"}

    # Correct origin, destination, date, and passengers incrementally
    st.process_user_utterance("change from Delhi to Bangalore")
    assert st.slots["origin"] == "Bangalore"
    assert "origin" in st.get_confirmed_slots()
    assert st.slots["destination"] == "Mumbai"

    st.process_user_utterance("actually change destination to Pune")
    assert st.slots["destination"] == "Pune"

    st.process_user_utterance("actually change date to 2026-12-30")
    assert st.slots["date"] == "2026-12-30"

    st.process_user_utterance("actually 4 passengers")
    assert st.slots["passengers"] == 4
    assert len(st.correction_history) == 4


def test_3_switching_between_booking_intents_preserves_state():
    st = ConversationState(session_id="switch_e2e")
    st.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow")

    # Switch to hotel -> carries Mumbai -> city, tomorrow -> check_in; archives origin=Delhi
    tomorrow_iso = (today_for(st) + timedelta(days=1)).isoformat()
    st.process_user_utterance("Actually reserve a hotel instead")
    assert st.booking_type == "hotel"
    assert st.slots["city"] == "Mumbai"
    assert st.slots["check_in"] == tomorrow_iso
    st.process_user_utterance("2 nights")
    assert DialogueManager.decide(st).is_complete is True

    # Switch to cab -> hotel->cab carries city->pickup only (NO date transfer)
    assert st.slots["check_in"] == tomorrow_iso
    st.process_user_utterance("Book a cab instead")
    assert st.booking_type == "cab"
    assert st.slots["pickup"] == "Mumbai"
    assert "pickup_time" not in st.slots

    # Switch back to flight -> restores archived origin=Delhi
    st.process_user_utterance("Switch back to flight")
    assert st.booking_type == "flight"
    assert st.slots["origin"] == "Delhi"
    assert st.slots["destination"] == "Mumbai"
    assert st.slots["date"] == tomorrow_iso
    assert DialogueManager.decide(st).is_complete is True


def test_4_english_hindi_and_spanish_multiturn_conversations():
    # English
    en = ConversationState(session_id="lang_en")
    en.process_user_utterance("Book a cab from Terminal 3 to Noida at 6 pm")
    assert en.language == "eng"
    assert DialogueManager.decide(en).action == "confirm_booking"

    # Hindi with neutral follow-up preserving Hindi language
    hi = ConversationState(session_id="lang_hi")
    hi.process_user_utterance("मुझे दिल्ली से फ़्लाइट चाहिए")
    assert hi.language == "hin"
    lang_turn2 = detect_language_from_text("Mumbai", default_language=hi.language)
    hi.process_user_utterance("Mumbai", language=lang_turn2)
    assert hi.language == "hin"
    assert hi.slots["destination"] == "Mumbai"
    hi.process_user_utterance("कल")
    assert hi.language == "hin"
    assert hi.slots["date"] == (today_for(hi) + timedelta(days=1)).isoformat()
    assert DialogueManager.decide(hi).action == "confirm_booking"
    hi.process_user_utterance("हाँ")
    d_hi = DialogueManager.decide(hi)
    assert d_hi.action == "complete_booking"
    assert d_hi.language == "hin"

    # Spanish multi-turn hotel with correction
    es = ConversationState(session_id="lang_es")
    es.process_user_utterance("Quiero reservar un hotel en Madrid")
    assert es.language == "spa"
    assert DialogueManager.decide(es).target_slot == "check_in"
    es.process_user_utterance("mañana", language=detect_language_from_text("mañana", default_language=es.language))
    assert DialogueManager.decide(es).target_slot == "nights"
    es.process_user_utterance("tres noches")
    assert es.slots["nights"] == 3
    es.process_user_utterance("No, mejor cuatro noches")
    assert es.slots["nights"] == 4
    assert DialogueManager.decide(es).action == "confirm_booking"
    es.process_user_utterance("Sí")
    d_es = DialogueManager.decide(es)
    assert d_es.action == "complete_booking"
    assert d_es.language == "spa"


def test_5_and_6_ws_duplicates_and_llm_tts_interruptions(monkeypatch):
    final.service_logs.clear()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "dg_test_key")

    fake_dg = FakeDeepgramWS([])

    async def fake_connect_dg(url):
        return fake_dg

    fake_groq = FakeGroqClient(
        [
            _make_sse(["Where are you ", "traveling from?"]),
            _make_sse(["Got it, from Delhi ", "to Mumbai."]),
            _make_sse(["Updated destination ", "to Pune."]),
        ],
        delay_per_line=0.05,
    )

    tts_calls = []

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        tts_calls.append(text)
        await asyncio.sleep(0.06)
        return {"audio_base64": base64.b64encode(f"WAV:{text}".encode()).decode(), "latency_ms": 60.0}

    monkeypatch.setattr(final, "_connect_deepgram_ws", fake_connect_dg)
    monkeypatch.setattr(final, "get_groq_client", lambda: fake_groq)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            # Turn 1 + immediate duplicate STT final transcript
            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "Book a flight to Mumbai"}]},
            })
            assert ws.receive_json() == {"type": "transcript", "text": "Book a flight to Mumbai", "is_final": True}

            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "book a flight to mumbai."}]},
            })

            # Interrupt during Turn 1 LLM generation
            assert ws.receive_json()["type"] == "form_state"
            fake_dg.push_message({
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "From Delhi"}]},
            })
            barge1 = ws.receive_json()
            assert barge1["type"] == "barge_in"
            assert ws.receive_json() == {"type": "transcript", "text": "From Delhi", "is_final": False}

            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "From Delhi"}]},
            })
            assert ws.receive_json() == {"type": "transcript", "text": "From Delhi", "is_final": True}

            assert ws.receive_json()["type"] == "form_state"
            c2 = ws.receive_json()
            assert c2["type"] == "audio_chunk"
            assert c2["turn_seq"] >= barge1["min_turn_seq"]
            d2 = ws.receive_json()
            assert d2["type"] == "turn_complete"

            # Now simulate TTS playback active on client and interrupt mid-playback
            ws.send_json({"type": "playback_state", "playing": True})
            ws.send_bytes(b"\x00\x00")
            fake_dg.push_message({
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "Actually change to Pune"}]},
            })
            barge2 = ws.receive_json()
            assert barge2["type"] == "barge_in"
            assert ws.receive_json() == {"type": "transcript", "text": "Actually change to Pune", "is_final": False}

            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "Actually change to Pune"}]},
            })
            assert ws.receive_json() == {"type": "transcript", "text": "Actually change to Pune", "is_final": True}
            assert ws.receive_json()["type"] == "form_state"
            c3 = ws.receive_json()
            assert c3["type"] == "audio_chunk"
            assert c3["turn_seq"] >= barge2["min_turn_seq"]
            assert ws.receive_json()["type"] == "turn_complete"

    # Final Groq call sees preserved origin=Delhi and corrected destination=Pune
    last_sys = fake_groq.recorded_payloads[-1]["messages"][0]["content"]
    assert "'origin': 'Delhi'" in last_sys
    assert "'destination': 'Pune'" in last_sys
    assert len(fake_groq.recorded_payloads) == 3


def test_7_missing_invalid_and_conflicting_booking_information():
    st = ConversationState(session_id="missing_conflict")
    st.process_user_utterance("Book a flight")
    assert DialogueManager.decide(st).target_slot == "origin"

    # Non-place noise and invalid fields are rejected cleanly
    st.process_user_utterance("attraction")
    assert "origin" not in st.slots
    assert st.update_slot("date", "2026-02-30") is False
    assert st.update_slot("passengers", 0) is False

    # Same origin & destination triggers cross_slot_conflict and report_validation_error
    st.process_user_utterance("from Delhi to Delhi tomorrow")
    assert any(c.conflict_type == "cross_slot_conflict" for c in st.conflicts)
    d_conf = DialogueManager.decide(st)
    assert d_conf.action == "report_validation_error"
    assert d_conf.is_complete is False

    # Fix conflict via explicit correction -> conflict clears, booking completes
    st.process_user_utterance("Actually change destination to Mumbai")
    assert st.conflicts == []
    assert DialogueManager.decide(st).action == "confirm_booking"


def test_8_multiple_simultaneous_user_sessions(monkeypatch):
    final.service_logs.clear()
    final.session_manager.clear_all()

    async def fake_llm(messages):
        return {"text": "Noted.", "latency_ms": 15.0, "ttft_ms": 5.0}

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 10.0}

    monkeypatch.setattr(final, "run_llm_async", fake_llm)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        def _run_session(payload):
            return client.post("/api/concierge/chat", json=payload)

        requests_batch = [
            {"text": "Book a flight from Delhi to Mumbai tomorrow", "session_id": "user_alpha"},
            {"text": "मुझे जयपुर में दो रात के लिए होटल चाहिए", "session_id": "user_beta"},
            {"text": "Quiero un taxi a Atocha ahora", "session_id": "user_gamma"},
            {"text": "Actually change destination to Pune", "session_id": "user_alpha"},
            {"text": "कल", "session_id": "user_beta"},
        ]

        # Run initial and follow-up turns across concurrent threads/sessions
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_init = [pool.submit(_run_session, req) for req in requests_batch[:3]]
            for fut in f_init:
                assert fut.result().status_code == 200
            f_next = [pool.submit(_run_session, req) for req in requests_batch[3:]]
            for fut in f_next:
                assert fut.result().status_code == 200

    s_a = final.session_manager.get_session("user_alpha").state
    s_b = final.session_manager.get_session("user_beta").state
    s_c = final.session_manager.get_session("user_gamma").state

    tomorrow_a = (today_for(s_a) + timedelta(days=1)).isoformat()
    tomorrow_b = (today_for(s_b) + timedelta(days=1)).isoformat()
    checkout_b = (today_for(s_b) + timedelta(days=3)).isoformat()
    assert s_a.booking_type == "flight" and s_a.slots == {"origin": "Delhi", "destination": "Pune", "date": tomorrow_a}
    assert s_b.booking_type == "hotel" and s_b.language == "hin" and s_b.slots == {
        "city": "जयपुर",
        "nights": 2,
        "check_in": tomorrow_b,
        "check_out": checkout_b,
    }
    assert s_c.booking_type == "cab" and s_c.language == "spa" and s_c.slots == {"dropoff": "Atocha", "pickup_time": "ahora"}
