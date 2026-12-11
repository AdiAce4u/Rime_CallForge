from datetime import timedelta
from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.conversation_state import ConversationState, Session, SessionManager  # noqa: E402
from backend.dates import today_for  # noqa: E402
import backend.final as final  # noqa: E402


def test_supported_booking_types_missing_collected_confirmed():
    # Flight
    flight = ConversationState(session_id="u1")
    flight.process_user_utterance("Find flights from Delhi to Mumbai tomorrow")
    assert flight.booking_type == "flight"
    assert flight.active_intent == "booking"
    assert flight.get_collected_slots() == {
        "origin": "Delhi",
        "destination": "Mumbai",
        "date": (today_for(flight) + timedelta(days=1)).isoformat(),
    }
    assert flight.get_missing_slots() == []
    flight.process_user_utterance("Yes, confirm")
    assert flight.active_intent == "confirming"
    assert sorted(flight.get_confirmed_slots().keys()) == ["date", "destination", "origin"]

    # Train
    train = ConversationState(session_id="u2")
    train.process_user_utterance("Book a train from Delhi to Agra")
    assert train.booking_type == "train"
    assert train.get_missing_slots() == ["date"]

    # Hotel
    hotel = ConversationState(session_id="u3")
    hotel.process_user_utterance("Reserve a hotel in Bangalore for two nights")
    assert hotel.booking_type == "hotel"
    assert hotel.get_collected_slots() == {"city": "Bangalore", "nights": 2}
    assert hotel.get_missing_slots() == ["check_in"]

    # Cab
    cab = ConversationState(session_id="u4")
    cab.process_user_utterance("Book a cab to Delhi Airport now")
    assert cab.booking_type == "cab"
    assert cab.get_collected_slots() == {"dropoff": "Delhi Airport", "pickup_time": "now"}
    assert cab.get_missing_slots() == ["pickup"]


def test_update_and_correction_unconfirms_modified_slot():
    state = ConversationState(session_id="u_corr")
    state.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow")
    state.process_user_utterance("Yes")
    assert "destination" in state.confirmed_slots

    # User corrects destination
    state.process_user_utterance("Actually change destination to Pune")
    assert state.active_intent == "modifying"
    assert state.slots["destination"] == "Pune"
    assert "destination" not in state.confirmed_slots
    assert "origin" in state.confirmed_slots
    assert state.correction_history == [{"slot": "destination", "old_value": "Mumbai", "new_value": "Pune"}]


def test_session_isolation_and_independent_history():
    mgr = SessionManager()
    s1 = mgr.get_session("alice")
    s2 = mgr.get_session("bob")

    s1.state.process_user_utterance("Book a flight from Delhi to Goa tomorrow")
    s2.state.process_user_utterance("Reserve a hotel in Jaipur for 3 nights")

    assert s1.state.booking_type == "flight"
    assert s2.state.booking_type == "hotel"
    assert s1.state.slots["destination"] == "Goa"
    assert "destination" not in s2.state.slots

    # State persists independently even if LLM history is cleared or truncated
    s1.history.clear()
    assert s1.state.get_collected_slots() == {
        "origin": "Delhi",
        "destination": "Goa",
        "date": (today_for(s1) + timedelta(days=1)).isoformat(),
    }

    # Full Session clear resets both
    s1.clear()
    assert s1.state.booking_type is None
    assert s1.state.get_collected_slots() == {}


def test_rest_session_state_injected_into_llm_and_isolated(monkeypatch):
    final.service_logs.clear()
    final.session_manager.clear_all()

    captured_calls = []

    async def fake_llm(messages):
        captured_calls.append(messages)
        return {"text": "Got it, continuing your booking.", "latency_ms": 50.0, "ttft_ms": 20.0}

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 30.0}

    monkeypatch.setattr(final, "run_llm_async", fake_llm)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        r1 = client.post("/api/concierge/chat", json={"text": "Book a flight from Delhi to Mumbai", "session_id": "s_a"})
        assert r1.status_code == 200
        r2 = client.post("/api/concierge/chat", json={"text": "Book a cab to Airport", "session_id": "s_b"})
        assert r2.status_code == 200

    assert "booking_type: flight" in captured_calls[0][0]["content"]
    assert "booking_type: cab" in captured_calls[1][0]["content"]
    assert final.session_manager.get_session("s_a").state.slots["destination"] == "Mumbai"
    assert final.session_manager.get_session("s_b").state.slots["dropoff"] == "Airport"


def test_incremental_multiturn_extraction():
    from backend.extraction import ExtractionResult

    state = ConversationState(session_id="inc_1")

    res1 = state.extract_and_update("I want to book a flight")
    assert isinstance(res1, ExtractionResult)
    assert res1.intent == "booking"
    assert res1.booking_type == "flight"
    assert state.get_missing_slots() == ["origin", "destination", "date"]

    # Turn 2: bare origin reply fills first missing slot ("origin")
    res2 = state.extract_and_update("Delhi")
    assert res2.slots == {"origin": "Delhi"}
    assert state.get_missing_slots() == ["destination", "date"]

    # Turn 3: bare destination reply fills next missing slot ("destination")
    res3 = state.extract_and_update("Mumbai")
    assert res3.slots == {"destination": "Mumbai"}
    assert state.get_missing_slots() == ["date"]

    # Turn 4: date + optional passenger count
    res4 = state.extract_and_update("tomorrow for 2 passengers")
    assert res4.slots == {"date": (today_for(state) + timedelta(days=1)).isoformat(), "passengers": 2}
    assert state.get_missing_slots() == []
    assert state.is_ready_to_confirm() is True


def test_multilingual_extraction_hindi_and_spanish():
    # Hindi (Devanagari)
    hi_state = ConversationState(session_id="hi_1")
    hi_res = hi_state.extract_and_update("मुझे दिल्ली से मुंबई के लिए कल की फ़्लाइट चाहिए")
    assert hi_res.language == "hin"
    assert hi_res.intent == "booking"
    assert hi_res.booking_type == "flight"
    assert hi_res.slots["origin"] == "दिल्ली"
    assert hi_res.slots["destination"] == "मुंबई"
    assert hi_res.slots["date"] == (today_for(hi_state) + timedelta(days=1)).isoformat()

    # Hindi hotel + nights
    hi_hotel = ConversationState(session_id="hi_2")
    hi_hotel_res = hi_hotel.extract_and_update("जयपुर में दो रात के लिए होटल")
    assert hi_hotel_res.language == "hin"
    assert hi_hotel_res.booking_type == "hotel"
    assert hi_hotel_res.slots["city"] == "जयपुर"
    assert hi_hotel_res.slots["nights"] == 2

    # Spanish flight
    es_state = ConversationState(session_id="es_1")
    es_res = es_state.extract_and_update("Quiero reservar un vuelo de Madrid a Barcelona mañana")
    assert es_res.language == "spa"
    assert es_res.intent == "booking"
    assert es_res.booking_type == "flight"
    assert es_res.slots["origin"] == "Madrid"
    assert es_res.slots["destination"] == "Barcelona"
    assert es_res.slots["date"] == (today_for(es_state) + timedelta(days=1)).isoformat()

    # Spanish correction
    es_corr = es_state.extract_and_update("No, mejor a Sevilla")
    assert es_corr.intent == "modifying"
    assert es_corr.slots["destination"] == "Sevilla"
    assert es_corr.corrections[0].old_value == "Barcelona"
    assert es_corr.corrections[0].new_value == "Sevilla"


def test_never_overwrite_with_null_or_unverified_and_intent_types():
    from backend.extraction import ExtractedSlotUpdate, ExtractionResult

    state = ConversationState(session_id="safe_1")
    state.extract_and_update("Book a cab from Connaught Place to Delhi Airport now")
    assert state.get_collected_slots() == {
        "pickup": "Connaught Place",
        "dropoff": "Delhi Airport",
        "pickup_time": "now",
    }

    # Direct null / empty / unverified updates must be rejected
    assert state.update_slot("dropoff", None) is False
    assert state.update_slot("dropoff", "   ") is False
    assert state.update_slot("dropoff", "Noida", verified=False) is False
    assert state.update_slot("dropoff", "Noida", confidence=0.3) is False
    assert state.slots["dropoff"] == "Delhi Airport"

    # Unverified extraction payload cannot overwrite existing slots
    unverified_result = ExtractionResult(
        intent="booking",
        language="eng",
        slot_updates=[ExtractedSlotUpdate(slot="dropoff", value="Gurgaon", confidence=0.3, verified=False)],
    )
    state.apply_extraction(unverified_result)
    assert state.slots["dropoff"] == "Delhi Airport"

    # Greeting / non-booking noise does not wipe collected slots
    res_hi = state.extract_and_update("hello")
    assert res_hi.intent == "inquiry"
    assert state.slots["dropoff"] == "Delhi Airport"

    # "not X, Y" correction works
    res_corr = state.extract_and_update("not Delhi Airport, Terminal 3")
    assert res_corr.intent == "modifying"
    assert state.slots["dropoff"] == "Terminal 3"

    # Cancel intent clears booking state
    res_cancel = state.extract_and_update("cancel booking")
    assert res_cancel.intent == "canceling"
    assert state.get_collected_slots() == {}


def test_state_validation_layer_dates_pax_and_fields():
    state = ConversationState(session_id="val_1")
    state.set_booking_type("flight")

    # Reject invalid calendar dates, past dates, invalid times, and out-of-bounds passenger counts
    assert state.update_slot("date", "2026-02-30") is False
    assert state.update_slot("date", "2020-01-01") is False
    assert state.update_slot("date", "February 30") is False
    assert state.update_slot("date", "25:00") is False
    assert state.update_slot("passengers", 0) is False
    assert state.update_slot("passengers", 25) is False
    assert state.update_slot("passengers", True) is False
    assert state.update_slot("origin", "1") is False
    assert state.update_slot("cabin_class", "spaceship") is False
    assert len(state.validation_errors) == 9

    # Valid values pass cleanly
    assert state.update_slot("origin", "Delhi") is True
    assert state.update_slot("destination", "Mumbai") is True
    assert state.update_slot("date", "2026-12-25") is True
    assert state.update_slot("passengers", 3) is True
    assert state.update_slot("cabin_class", "Business") is True
    assert state.slots["cabin_class"] == "business"


def test_inferred_vs_confirmed_conflicts_and_unrelated_preservation():
    state = ConversationState(session_id="conf_1")

    # Turn 1: Extracted values start as 'inferred' (not confirmed)
    tomorrow_iso = (today_for(state) + timedelta(days=1)).isoformat()
    state.extract_and_update("Book a flight from Delhi to Mumbai tomorrow")
    assert state.get_inferred_slots() == {
        "origin": "Delhi",
        "destination": "Mumbai",
        "date": tomorrow_iso,
    }
    assert state.get_confirmed_slots() == {}

    # Turn 2: User confirms collected values -> transitions to 'confirmed'
    state.extract_and_update("Yes, confirm")
    assert state.get_inferred_slots() == {}
    assert state.get_confirmed_slots() == {
        "date": tomorrow_iso,
        "destination": "Mumbai",
        "origin": "Delhi",
    }

    # Turn 3: Contradiction without explicit correction -> conflict detected, confirmed value preserved
    state.extract_and_update("Book a flight to Pune")
    assert state.slots["destination"] == "Mumbai"
    assert any(c.conflict_type == "confirmed_slot_conflict" and c.slot == "destination" for c in state.conflicts)
    assert state.last_update_result.preserved_slots["origin"] == "Delhi"
    assert state.last_update_result.preserved_slots["date"] == tomorrow_iso

    # Turn 4: Explicit correction -> updates destination to 'inferred', clears conflict, preserves unrelated confirmed slots
    state.extract_and_update("Actually change destination to Pune")
    assert state.slots["destination"] == "Pune"
    assert "destination" in state.get_inferred_slots()
    assert state.get_confirmed_slots() == {"date": tomorrow_iso, "origin": "Delhi"}
    assert state.conflicts == []

    # Turn 5: Cross-slot conflict (origin == destination)
    state.extract_and_update("Actually change destination to Delhi")
    assert any(c.conflict_type == "cross_slot_conflict" for c in state.conflicts)
    assert state.is_ready_to_confirm() is False


def test_duplicate_transcript_suppression():
    state = ConversationState(session_id="dup_1")

    state.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow", dedup_window_sec=5.0)
    assert state.last_update_result.duplicate_skipped is False
    assert state.slots["destination"] == "Mumbai"

    # Identical / punctuation-variant duplicate within window is skipped without re-processing
    state.process_user_utterance("book a flight from delhi to mumbai tomorrow!", dedup_window_sec=5.0)
    assert state.last_update_result.duplicate_skipped is True
    assert state.correction_history == []
    assert state.conflicts == []


def test_non_place_noise_rejected_and_location_changes_resolved():
    st = ConversationState(session_id="loc_fix_1")
    st.process_user_utterance("Book a flight")

    # Non-place phrases like "attraction", "tourist attraction", or questions must never fill origin
    for noise in ("attraction", "tourist attraction", "go to a nice attraction", "I don't know", "show me options"):
        res = st.extract_and_update(noise)
        assert "origin" not in st.slots
        assert res.slots == {}

    # Provide real route
    st.process_user_utterance("from Delhi to Mumbai tomorrow")
    assert st.slots == {
        "origin": "Delhi",
        "destination": "Mumbai",
        "date": (today_for(st) + timedelta(days=1)).isoformat(),
    }

    # "change from Delhi to Bangalore" must update origin -> Bangalore, keeping destination -> Mumbai
    res_change_origin = st.extract_and_update("change from Delhi to Bangalore")
    assert res_change_origin.intent == "modifying"
    assert st.slots["origin"] == "Bangalore"
    assert st.slots["destination"] == "Mumbai"

    # "replace Mumbai with Pune" updates destination -> Pune
    st.extract_and_update("replace Mumbai with Pune")
    assert st.slots["origin"] == "Bangalore"
    assert st.slots["destination"] == "Pune"

    # "instead of Bangalore, Jaipur" updates origin -> Jaipur
    st.extract_and_update("instead of Bangalore, Jaipur")
    assert st.slots["origin"] == "Jaipur"
    assert st.slots["destination"] == "Pune"
