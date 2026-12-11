from datetime import date
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.conversation_state import ConversationState  # noqa: E402
from backend.dialogue_manager import DialogueManager  # noqa: E402
from backend.extraction import IntentSlotExtractor, _clean_place, _verify_place  # noqa: E402

FROZEN_TODAY = date(2026, 12, 11)  # Friday


def test_outcome_a_hotel_en_date_range_two_turns():
    st = ConversationState(session_id="p1_a")
    st.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    assert st.language == "eng"
    assert st.booking_type == "hotel"
    assert st.slots["city"] == "Goa"

    st.process_user_utterance("from 12th to 15th December", today=FROZEN_TODAY)
    assert st.slots["city"] == "Goa"
    assert st.slots["check_in"] == "2026-12-12"
    assert st.slots["check_out"] == "2026-12-15"
    assert st.slots["nights"] == 3
    assert st.get_missing_slots() == []

    decision = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert decision.action == "confirm_booking"
    assert decision.target_slot is None
    assert "nights" in decision.question.lower()
    assert "Goa" in decision.question
    assert ":" not in decision.question
    assert "2026-" not in decision.question


def test_outcome_b_hotel_en_single_turn_derives_checkout():
    st = ConversationState(session_id="p1_b")
    st.process_user_utterance("book a room in Goa for 3 nights from December 20th", today=FROZEN_TODAY)
    assert st.booking_type == "hotel"
    assert st.slots["city"] == "Goa"
    assert st.slots["check_in"] == "2026-12-20"
    assert st.slots["nights"] == 3
    assert st.slots["check_out"] == "2026-12-23"
    assert "check_out" in st.get_inferred_slots()
    assert DialogueManager.decide(st, today=FROZEN_TODAY).action == "confirm_booking"


def test_outcome_c_hotel_hindi_date_range():
    st = ConversationState(session_id="p1_c")
    st.process_user_utterance("मुझे गोवा में होटल चाहिए", today=FROZEN_TODAY)
    assert st.language == "hin"
    assert st.slots["city"] == "गोवा"

    st.process_user_utterance("20 दिसंबर से 23 दिसंबर तक", today=FROZEN_TODAY)
    assert st.language == "hin"
    assert st.slots["check_in"] == "2026-12-20"
    assert st.slots["check_out"] == "2026-12-23"
    assert st.slots["nights"] == 3

    decision = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert decision.action == "confirm_booking"
    assert "गोवा" in decision.question
    assert "20 से 23 दिसंबर" in decision.question
    assert ":" not in decision.question
    assert "2026-" not in decision.question


def test_outcome_d_hotel_spanish_date_range():
    st = ConversationState(session_id="p1_d")
    st.process_user_utterance("Quiero un hotel en Madrid del 12 al 15 de diciembre", today=FROZEN_TODAY)
    assert st.language == "spa"
    assert st.booking_type == "hotel"
    assert st.slots["city"] == "Madrid"
    assert st.slots["check_in"] == "2026-12-12"
    assert st.slots["check_out"] == "2026-12-15"
    assert st.slots["nights"] == 3

    decision = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert decision.action == "confirm_booking"
    assert "Madrid" in decision.question
    assert ":" not in decision.question


def test_outcome_e_flight_natural_summary():
    st = ConversationState(session_id="p1_e")
    st.process_user_utterance("flight from Delhi to Mumbai tomorrow for 2 people", today=FROZEN_TODAY)
    assert st.booking_type == "flight"
    assert st.slots["origin"] == "Delhi"
    assert st.slots["destination"] == "Mumbai"
    assert st.slots["date"] == "2026-12-12"
    assert st.slots["passengers"] == 2

    decision = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert decision.action == "confirm_booking"
    assert "tomorrow, 12 December" in decision.question
    assert "Delhi" in decision.question
    assert "Mumbai" in decision.question
    assert ":" not in decision.question
    assert "2026-" not in decision.question


def test_outcome_f_corrections_recompute_derived_and_preserve_others():
    # Hotel correction after A
    st_h = ConversationState(session_id="p1_f_hotel")
    st_h.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    st_h.process_user_utterance("from 12th to 15th December", today=FROZEN_TODAY)
    assert st_h.slots["nights"] == 3

    st_h.process_user_utterance("make it the 16th", today=FROZEN_TODAY)
    assert st_h.slots["check_in"] == "2026-12-12"
    assert st_h.slots["check_out"] == "2026-12-16"
    assert st_h.slots["nights"] == 4

    # Flight correction after E
    st_f = ConversationState(session_id="p1_f_flight")
    st_f.process_user_utterance("flight from Delhi to Mumbai tomorrow for 2 people", today=FROZEN_TODAY)
    st_f.process_user_utterance("change destination to Pune", today=FROZEN_TODAY)
    assert st_f.slots["origin"] == "Delhi"
    assert st_f.slots["destination"] == "Pune"
    assert st_f.slots["date"] == "2026-12-12"
    assert st_f.slots["passengers"] == 2


def test_outcome_g_edge_cases_and_validation_reask():
    # New Year rollover: "28 to 2 January"
    st_ny = ConversationState(session_id="p1_g_ny")
    st_ny.process_user_utterance("hotel in Goa from 28 to 2 January", today=FROZEN_TODAY)
    assert st_ny.slots["check_in"] == "2026-12-28"
    assert st_ny.slots["check_out"] == "2027-01-02"
    assert st_ny.slots["nights"] == 5

    # "3 to 5 people" must never create dates
    st_pax = ConversationState(session_id="p1_g_pax")
    res_pax = st_pax.extract_and_update("3 to 5 people", today=FROZEN_TODAY)
    assert "date" not in res_pax.slots
    assert "check_in" not in res_pax.slots
    assert "check_out" not in res_pax.slots

    # "hotel in Goa for a week from December 20" -> nights=7, check_out=2026-12-27
    st_wk = ConversationState(session_id="p1_g_wk")
    st_wk.process_user_utterance("hotel in Goa for a week from December 20", today=FROZEN_TODAY)
    assert st_wk.slots["city"] == "Goa"
    assert st_wk.slots["check_in"] == "2026-12-20"
    assert st_wk.slots["nights"] == 7
    assert st_wk.slots["check_out"] == "2026-12-27"

    # "check out on the 10th" after check_in=2026-12-12 -> checkout_before_checkin, state unchanged, spoken re-ask
    st_err = ConversationState(session_id="p1_g_err")
    st_err.process_user_utterance("hotel in Goa from December 12", today=FROZEN_TODAY)
    assert st_err.slots["check_in"] == "2026-12-12"
    st_err.process_user_utterance("check out on the 10th", today=FROZEN_TODAY)
    assert "check_out" not in st_err.slots
    assert st_err.slots["check_in"] == "2026-12-12"
    assert any(e.code == "checkout_before_checkin" for e in st_err.validation_errors)
    decision = DialogueManager.decide(st_err, today=FROZEN_TODAY)
    assert decision.action == "report_validation_error"
    assert "after check-in" in decision.question.lower()


def test_date_range_patterns_pending_and_monthless_rules():
    # Various EN / ES / HI range formats
    for text in (
        "hotel in Goa 12-15 Dec",
        "hotel in Goa December 12 to 15",
        "hotel in Goa 12 to 15 Dec",
        "hotel in Goa from the 12th till the 15th of December",
        "hotel en Goa desde el 12 hasta el 15 de diciembre",
        "गोवा में होटल 12 से 15 दिसंबर",
        "hotel in Goa 12 se 15 December",
    ):
        st = ConversationState(session_id="rng_var")
        st.process_user_utterance(text, today=FROZEN_TODAY)
        assert st.slots["check_in"] == "2026-12-12", f"Failed on {text}"
        assert st.slots["check_out"] == "2026-12-15", f"Failed on {text}"
        assert st.slots["nights"] == 3, f"Failed on {text}"

    # Flight maps range -> date + return_date; cab ignores second date
    fl = ConversationState(session_id="rng_fl")
    fl.process_user_utterance("flight from Delhi to Mumbai from 12th to 15th December", today=FROZEN_TODAY)
    assert fl.slots["date"] == "2026-12-12"
    assert fl.slots["return_date"] == "2026-12-15"

    # Unknown booking type holds pending dates and applies once type is set
    unk = ConversationState(session_id="rng_unk")
    unk.process_user_utterance("from 12th to 15th December", today=FROZEN_TODAY)
    assert unk.pending_date_range == ("2026-12-12", "2026-12-15")
    unk.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    assert unk.slots["check_in"] == "2026-12-12"
    assert unk.slots["check_out"] == "2026-12-15"
    assert unk.slots["nights"] == 3
    assert unk.pending_date_range is None

    # Monthless range "12 to 15": ignored when type is unknown and no date slot pending, accepted for hotel or pending date
    st_ignore = ConversationState(session_id="rng_ml_no")
    res_ignore = st_ignore.extract_and_update("12 to 15", today=FROZEN_TODAY)
    assert res_ignore.slots == {}

    st_accept_flight_date = ConversationState(session_id="rng_ml_fl")
    st_accept_flight_date.process_user_utterance("flight from Delhi to Mumbai", today=FROZEN_TODAY)
    assert st_accept_flight_date.get_missing_slots() == ["date"]
    st_accept_flight_date.process_user_utterance("12 to 15", today=FROZEN_TODAY)
    assert st_accept_flight_date.slots["date"] == "2026-12-12"
    assert st_accept_flight_date.slots["return_date"] == "2026-12-15"

    # "2 to 3 nights" and prices never parse as dates
    st_nights = ConversationState(session_id="rng_nights_only")
    st_nights.process_user_utterance("hotel in Goa 2 to 3 nights", today=FROZEN_TODAY)
    assert "check_in" not in st_nights.slots
    st_price = ConversationState(session_id="rng_price")
    st_price.process_user_utterance("hotel in Goa $100 to $200", today=FROZEN_TODAY)
    assert "check_in" not in st_price.slots


def test_duration_phrases_all_languages():
    cases = [
        ("hotel in Goa for 3 nights", 3),
        ("hotel in Goa for a week", 7),
        ("hotel in Goa a week", 7),
        ("hotel in Goa for the weekend", 2),
        ("hotel in Goa for two weeks", 14),
        ("गोवा में तीन रात के लिए होटल", 3),
        ("गोवा में तीन दिन के लिए होटल", 3),
        ("गोवा में एक हफ्ते के लिए होटल", 7),
        ("Goa mein do raat ke liye hotel", 2),
        ("Goa mein ek hafte ke liye hotel", 7),
        ("hotel en Madrid tres noches", 3),
        ("hotel en Madrid una semana", 7),
        ("hotel en Madrid un fin de semana", 2),
        ("hotel en Madrid dos semanas", 14),
    ]
    for phrase, expected_nights in cases:
        st = ConversationState(session_id="dur_test")
        st.process_user_utterance(phrase, today=FROZEN_TODAY)
        assert st.slots.get("nights") == expected_nights, f"Failed duration on {phrase}: got {st.slots}"
        assert "check_in" not in st.slots
        assert "check_out" not in st.slots


def test_place_cleaning_and_protected_cities():
    assert _clean_place("Madrid del 12 al 15") == "Madrid"
    assert _clean_place("Goa for 3 nights") == "Goa"
    assert _verify_place("12th") is None
    assert _verify_place("December") is None
    assert _verify_place("weekend") is None
    assert _verify_place("Rio de Janeiro") == "Rio de Janeiro"
    assert _verify_place("Santiago de Chile") == "Santiago de Chile"
    assert _verify_place("Buenos Aires") == "Buenos Aires"
    assert _verify_place("San Francisco") == "San Francisco"
    assert _verify_place("New Delhi") == "New Delhi"
    assert _verify_place("Navi Mumbai") == "Navi Mumbai"

    # End-to-end extraction keeps Rio de Janeiro intact
    res = IntentSlotExtractor.extract("I need a hotel in Rio de Janeiro from 12th to 15th December", today=FROZEN_TODAY)
    assert res.slots["city"] == "Rio de Janeiro"


def test_4a_last_question_context():
    # pending=nights, "three" -> nights=3
    st_n = ConversationState(session_id="4a_nights")
    st_n.process_user_utterance("hotel in Goa from December 12", today=FROZEN_TODAY)
    d_n = DialogueManager.decide(st_n, today=FROZEN_TODAY)
    assert d_n.target_slot == "nights"
    assert st_n.last_question_slot == "nights"
    st_n.process_user_utterance("three", today=FROZEN_TODAY)
    assert st_n.slots["nights"] == 3

    # pending=city, "Goa" -> city=Goa
    st_c = ConversationState(session_id="4a_city")
    st_c.process_user_utterance("I need a hotel", today=FROZEN_TODAY)
    d_c = DialogueManager.decide(st_c, today=FROZEN_TODAY)
    assert d_c.target_slot == "city"
    assert st_c.last_question_slot == "city"
    st_c.process_user_utterance("Goa", today=FROZEN_TODAY)
    assert st_c.slots["city"] == "Goa"

    # pending=passengers, "5" -> passengers=5 and NOT a date
    st_p = ConversationState(session_id="4a_pax")
    st_p.set_booking_type("flight")
    st_p.last_question_slot = "passengers"
    st_p.process_user_utterance("5", today=FROZEN_TODAY)
    assert st_p.slots["passengers"] == 5
    assert "date" not in st_p.slots

    # After "Is that for 2 guests?", "no, 3" -> guests=3
    st_g = ConversationState(session_id="4a_guests_no3")
    st_g.set_booking_type("hotel")
    st_g.update_slot("guests", 2, confirmed=False, today=FROZEN_TODAY)
    st_g.last_question_slot = "guests"
    st_g.last_question_value = 2
    st_g.process_user_utterance("no, 3", today=FROZEN_TODAY)
    assert st_g.slots["guests"] == 3

    # Bare "yes" confirms last_question_value; bare "no" clears it and re-asks
    st_y = ConversationState(session_id="4a_guests_yes")
    st_y.set_booking_type("hotel")
    st_y.update_slot("guests", 2, confirmed=False, today=FROZEN_TODAY)
    st_y.last_question_slot = "guests"
    st_y.last_question_value = 2
    st_y.process_user_utterance("yes", today=FROZEN_TODAY)
    assert "guests" in st_y.confirmed_slots
    assert st_y.last_question_slot is None

    st_no = ConversationState(session_id="4a_guests_no")
    st_no.set_booking_type("hotel")
    st_no.update_slot("city", "Goa", confirmed=True, today=FROZEN_TODAY)
    st_no.update_slot("check_in", "2026-12-12", confirmed=True, today=FROZEN_TODAY)
    st_no.update_slot("nights", 2, confirmed=True, today=FROZEN_TODAY)
    st_no.update_slot("guests", 2, confirmed=False, today=FROZEN_TODAY)
    st_no.last_question_slot = "guests"
    st_no.last_question_value = 2
    st_no.process_user_utterance("no", today=FROZEN_TODAY)
    assert "guests" not in st_no.slots
    assert DialogueManager.decide(st_no, today=FROZEN_TODAY).target_slot == "guests"


def test_4b_confirmed_vs_inferred():
    st = ConversationState(session_id="4b_conf")
    st.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    st.process_user_utterance("from 12th to 15th December", today=FROZEN_TODAY)
    assert st.slot_statuses["city"] == "confirmed"
    assert st.slot_statuses["check_in"] == "confirmed"
    assert st.slot_statuses["check_out"] == "confirmed"
    assert st.slot_statuses["nights"] == "inferred"

    # Offhand later date without correction cue does NOT overwrite confirmed check_in
    st.process_user_utterance("December 14th", today=FROZEN_TODAY)
    assert st.slots["check_in"] == "2026-12-12"
    assert any(c.conflict_type == "confirmed_slot_conflict" and c.slot == "check_in" for c in st.conflicts)

    # Explicit correction wins and recomputes derived nights
    st.process_user_utterance("change check-in to the 14th", today=FROZEN_TODAY)
    assert st.slots["check_in"] == "2026-12-14"
    assert st.slots["nights"] == 1
    assert st.slots["check_out"] == "2026-12-15"


def test_4c_speak_validation_errors_and_g3_followup():
    # 1. ISO past date -> report_validation_error in session language (eng / hin / spa), cleared after spoken once
    for lang_utter, bad_date, expected_sub in (
        ("Book a flight from Delhi to Mumbai", "2026-12-01", "passed"),
        ("मुझे दिल्ली से मुंबई के लिए फ़्लाइट चाहिए", "2026-12-01", "बीत"),
        ("Quiero reservar un vuelo de Madrid a Barcelona", "2026-12-01", "pasó"),
    ):
        st = ConversationState(session_id=f"4c_past_{expected_sub}")
        st.process_user_utterance(lang_utter, today=FROZEN_TODAY)
        st.process_user_utterance(bad_date, today=FROZEN_TODAY)
        assert any(e.code == "date_in_past" for e in st.last_update_result.validation_errors)
        d_err = DialogueManager.decide(st, today=FROZEN_TODAY)
        assert d_err.action == "report_validation_error"
        assert d_err.target_slot == "date"
        assert expected_sub in d_err.question.lower() or expected_sub in d_err.question
        # Cleared after being spoken once
        d_next = DialogueManager.decide(st, today=FROZEN_TODAY)
        assert d_next.action == "ask_slot"

    # 2. origin == destination -> same_origin_destination
    st_same = ConversationState(session_id="4c_same")
    st_same.process_user_utterance("flight from Delhi to Delhi tomorrow", today=FROZEN_TODAY)
    assert any(e.code == "same_origin_destination" for e in st_same.last_update_result.validation_errors)
    d_same = DialogueManager.decide(st_same, today=FROZEN_TODAY)
    assert d_same.action == "report_validation_error"
    assert d_same.target_slot == "destination"

    # 3. Invalid date / invalid count / unknown_place_format
    st_inv = ConversationState(session_id="4c_inv")
    st_inv.process_user_utterance("Book a flight from Delhi to Mumbai on 2026-02-30", today=FROZEN_TODAY)
    assert any(e.code == "invalid_date" for e in st_inv.last_update_result.validation_errors)
    assert DialogueManager.decide(st_inv, today=FROZEN_TODAY).action == "report_validation_error"

    st_cnt = ConversationState(session_id="4c_cnt")
    st_cnt.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow for 0 passengers", today=FROZEN_TODAY)
    assert any(e.code == "invalid_count" for e in st_cnt.last_update_result.validation_errors)
    assert DialogueManager.decide(st_cnt, today=FROZEN_TODAY).action == "report_validation_error"

    st_plc = ConversationState(session_id="4c_plc")
    st_plc.set_booking_type("hotel")
    assert st_plc.update_slot("city", "1", today=FROZEN_TODAY) is False
    assert st_plc.validation_errors[-1].code == "unknown_place_format"
    assert DialogueManager.decide(st_plc, today=FROZEN_TODAY).action == "report_validation_error"

    # 4. G3 follow-up: rejected "check out on the 10th", then "the 16th" -> check_out=2026-12-16, nights=4, confirm_booking
    st_g3 = ConversationState(session_id="4c_g3")
    st_g3.process_user_utterance("hotel in Goa from December 12", today=FROZEN_TODAY)
    st_g3.process_user_utterance("check out on the 10th", today=FROZEN_TODAY)
    d_rej = DialogueManager.decide(st_g3, today=FROZEN_TODAY)
    assert d_rej.action == "report_validation_error"
    assert d_rej.target_slot == "check_out"

    st_g3.process_user_utterance("the 16th", today=FROZEN_TODAY)
    assert st_g3.slots["check_out"] == "2026-12-16"
    assert st_g3.slots["nights"] == 4
    assert st_g3.get_missing_slots() == []
    d_done = DialogueManager.decide(st_g3, today=FROZEN_TODAY)
    assert d_done.action == "confirm_booking"


def test_4d_reask_cap_and_conflict_deadlock():
    # Three consecutive substantive empty extractions for check_in give three different question texts
    st = ConversationState(session_id="4d_reask")
    st.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    d1 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d1.target_slot == "check_in"

    # Filler/backchannel utterances do NOT increment ask_counts; repeat 1st-ask normal question
    for filler in ("um", "uh", "hmm", "ok", "haan"):
        st.process_user_utterance(filler, today=FROZEN_TODAY)
        d_fill = DialogueManager.decide(st, today=FROZEN_TODAY)
        assert d_fill.question == d1.question
        assert st.ask_counts.get("check_in", 0) == 1

    # Substantive utterances that fail to extract check_in advance ask_counts (2nd -> example, 3rd -> difficulty/form)
    st.process_user_utterance("I am not sure yet", today=FROZEN_TODAY)
    d2 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d2.target_slot == "check_in"
    st.process_user_utterance("let me check my calendar", today=FROZEN_TODAY)
    d3 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d3.target_slot == "check_in"
    assert len({d1.question, d2.question, d3.question}) == 3
    assert "for example" in d2.question.lower()
    assert "trouble" in d3.question.lower() or "form" in d3.question.lower()

    # Conflict deadlock exits after 2 unanswered resolve_conflict attempts
    cf = ConversationState(session_id="4d_conflict")
    cf.process_user_utterance("Book a flight from Delhi to Mumbai tomorrow", today=FROZEN_TODAY)
    cf.process_user_utterance("Book a flight to Pune", today=FROZEN_TODAY)
    c1 = DialogueManager.decide(cf, today=FROZEN_TODAY)
    assert c1.action == "resolve_conflict"
    cf.process_user_utterance("I am not sure yet", today=FROZEN_TODAY)
    c2 = DialogueManager.decide(cf, today=FROZEN_TODAY)
    assert c2.action == "resolve_conflict"
    cf.process_user_utterance("let me think about it", today=FROZEN_TODAY)
    c3 = DialogueManager.decide(cf, today=FROZEN_TODAY)
    assert cf.conflicts == []
    assert cf.slots["destination"] == "Mumbai"
    assert c3.action == "confirm_booking"
    assert "Mumbai" in c3.question


def test_4e_commit_before_reply_task_and_ordered_commits(monkeypatch):
    import asyncio
    from fastapi.testclient import TestClient
    import backend.final as final

    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "")
    captured_sessions = []
    orig_commit = final._commit_turn_state

    async def spy_commit(session, user_text, preferred_voice):
        if session not in captured_sessions:
            captured_sessions.append(session)
        return await orig_commit(session, user_text, preferred_voice)

    monkeypatch.setattr(final, "_commit_turn_state", spy_commit)

    # 1. Cancelling a really running reply task right after commit preserves state
    reply_running = asyncio.Event()
    reply_cancelled = asyncio.Event()

    async def running_then_cancellable_stream(messages, clause_queue, telemetry, groq_client=None, fallback_text=None):
        reply_running.set()
        try:
            await clause_queue.put("First chunk.")
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            reply_cancelled.set()
            raise
        finally:
            await clause_queue.put(None)

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 5.0}

    monkeypatch.setattr(final, "stream_groq_clauses", running_then_cancellable_stream)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json({"type": "text_input", "text": "Book a flight from Delhi to Mumbai 2026-12-20"})
            chunk = ws.receive_json()
            assert chunk["type"] == "audio_chunk"
            assert reply_running.is_set()
            ws.send_json({"type": "barge_in"})
            barge = ws.receive_json()
            assert barge["type"] == "barge_in"

    assert reply_cancelled.is_set()
    ws_sess = captured_sessions[0]
    assert ws_sess.state.booking_type == "flight"
    assert ws_sess.state.slots["origin"] == "Delhi"
    assert ws_sess.state.slots["destination"] == "Mumbai"
    assert ws_sess.state.slots["date"] == "2026-12-20"

    # 2. Submitting two utterances back-to-back over WS applies both in order
    captured_sessions.clear()

    async def fast_stream(messages, clause_queue, telemetry, groq_client=None, fallback_text=None):
        await clause_queue.put("Noted.")
        await clause_queue.put(None)

    monkeypatch.setattr(final, "stream_groq_clauses", fast_stream)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json({"type": "text_input", "text": "Book a flight from Delhi"})
            ws.send_json({"type": "text_input", "text": "to Mumbai 2026-12-20"})
            # Receive until turn_complete for the second utterance
            completed = 0
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "turn_complete":
                    completed += 1
                    if "Mumbai" in str(captured_sessions[0].state.slots) and completed >= 1:
                        break

    ordered_sess = captured_sessions[0]
    assert ordered_sess.state.slots["origin"] == "Delhi"
    assert ordered_sess.state.slots["destination"] == "Mumbai"
    assert ordered_sess.state.slots["date"] == "2026-12-20"


def test_4f_domain_switch_transfer_and_cab_pickup_date_time():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    # 1. Flight -> Cab transfer: origin->pickup, destination->dropoff, NO date->pickup_time
    st = ConversationState(session_id="4f_switch")
    st.process_user_utterance("flight from Delhi to Mumbai tomorrow for 2 people", today=FROZEN_TODAY)
    st.process_user_utterance("actually book a cab", today=FROZEN_TODAY)
    assert st.booking_type == "cab"
    assert st.slots["pickup"] == "Delhi"
    assert st.slots["dropoff"] == "Mumbai"
    assert st.slot_statuses["pickup"] == "inferred"
    assert st.slot_statuses["dropoff"] == "inferred"
    assert "pickup_time" not in st.slots

    d_cab = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d_cab.action == "ask_slot"
    assert d_cab.target_slot == "pickup_time"
    assert "carried over" in d_cab.question.lower()
    assert "Delhi" in d_cab.question and "Mumbai" in d_cab.question
    # Mentioned only once
    d_cab_again = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert "carried over" not in d_cab_again.question.lower()

    # Switching back to flight restores archived values
    st.process_user_utterance("switch back to flight", today=FROZEN_TODAY)
    assert st.booking_type == "flight"
    assert st.slots["origin"] == "Delhi"
    assert st.slots["destination"] == "Mumbai"
    assert st.slots["date"] == "2026-12-12"
    assert st.slots["passengers"] == 2

    # 2. Multilingual cab pickup_date + 24h pickup_time parsing
    for text in (
        "cab to Airport tomorrow at 5 pm",
        "taxi al aeropuerto mañana a las 5",
        "कल शाम 5 बजे एयरपोर्ट के लिए कैब चाहिए",
    ):
        cb = ConversationState(session_id="4f_cab_time")
        cb.process_user_utterance(text, today=FROZEN_TODAY)
        assert cb.slots["pickup_date"] == "2026-12-12", f"Failed pickup_date on {text}: {cb.slots}"
        assert cb.slots["pickup_time"] == "17:00", f"Failed pickup_time on {text}: {cb.slots}"

    # 3. Time alone implies today, or tomorrow if already passed in user's timezone
    now_ist = datetime(2026, 12, 11, 10, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
    cb_future = ConversationState(session_id="4f_future_t")
    cb_future.process_user_utterance("cab from Delhi to Noida at 6 pm", today=FROZEN_TODAY, now=now_ist)
    assert cb_future.slots["pickup_date"] == "2026-12-11"
    assert cb_future.slots["pickup_time"] == "18:00"
    d_sum = DialogueManager.decide(cb_future, today=FROZEN_TODAY)
    assert "today, 11 December" in d_sum.question
    assert "18:00" in d_sum.question

    cb_passed = ConversationState(session_id="4f_passed_t")
    cb_passed.process_user_utterance("cab from Delhi to Noida at 8 am", today=FROZEN_TODAY, now=now_ist)
    assert cb_passed.slots["pickup_date"] == "2026-12-12"
    assert cb_passed.slots["pickup_time"] == "08:00"


def test_4g_confirmation_gate_and_confirm_from_ui():
    st = ConversationState(session_id="4g_gate")
    st.process_user_utterance("flight to Mumbai", today=FROZEN_TODAY)
    DialogueManager.decide(st, today=FROZEN_TODAY)
    # Early "ok" before any summary does NOT confirm
    st.process_user_utterance("ok", today=FROZEN_TODAY)
    assert st.active_intent != "confirming"

    st.process_user_utterance("from Delhi tomorrow", today=FROZEN_TODAY)
    # Even when slots are complete, "yes" BEFORE summary is presented does not confirm
    st.process_user_utterance("yes", today=FROZEN_TODAY)
    assert st.active_intent != "confirming"

    # Present summary -> sets summary_presented_turn
    d_sum = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d_sum.action == "confirm_booking"
    assert st.summary_presented_turn == st.turn_counter

    # Summary then "yes, make it Friday" updates date and resets summary_presented_turn (does NOT confirm)
    st.process_user_utterance("yes, make it Friday", today=FROZEN_TODAY)
    assert st.active_intent != "confirming"
    assert st.slots["date"] == "2026-12-18"
    assert st.summary_presented_turn is None

    # Present fresh summary, then bare "yes" -> confirms!
    d_sum2 = DialogueManager.decide(st, today=FROZEN_TODAY)
    assert d_sum2.action == "confirm_booking"
    st.process_user_utterance("yes", today=FROZEN_TODAY)
    assert st.active_intent == "confirming"
    assert DialogueManager.decide(st, today=FROZEN_TODAY).action == "complete_booking"

    # confirm_from_ui() works only when complete
    ui_inc = ConversationState(session_id="4g_ui_inc")
    ui_inc.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    assert ui_inc.confirm_from_ui() is False
    ui_inc.process_user_utterance("from 12th to 15th December", today=FROZEN_TODAY)
    assert ui_inc.confirm_from_ui() is True
    assert ui_inc.active_intent == "confirming"


def test_4h_summary_wording_ranges_vs_single_dates():
    # Scenario A range summary: no "tomorrow", no weekday names
    st_a = ConversationState(session_id="4h_a")
    st_a.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    st_a.process_user_utterance("from 12th to 15th December", today=FROZEN_TODAY)
    q_a = DialogueManager.decide(st_a, today=FROZEN_TODAY).question
    assert "12 to 15 December" in q_a
    for forbidden in ("tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"):
        assert forbidden not in q_a.lower()

    # Scenario D Spanish range summary: no "mañana", no weekday names
    st_d = ConversationState(session_id="4h_d")
    st_d.process_user_utterance("Quiero un hotel en Madrid del 12 al 15 de diciembre", today=FROZEN_TODAY)
    q_d = DialogueManager.decide(st_d, today=FROZEN_TODAY).question
    assert "del 12 al 15 de diciembre" in q_d
    for forbidden in ("mañana", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"):
        assert forbidden not in q_d.lower()

    # Cross-month range summary
    st_ny = ConversationState(session_id="4h_ny")
    st_ny.process_user_utterance("hotel in Goa from 28 to 2 January", today=FROZEN_TODAY)
    q_ny = DialogueManager.decide(st_ny, today=FROZEN_TODAY).question
    assert "28 December to 2 January" in q_ny

    # Single-date flight summary keeps "tomorrow, 12 December"
    st_fl = ConversationState(session_id="4h_fl")
    st_fl.process_user_utterance("flight from Delhi to Mumbai tomorrow for 2 people", today=FROZEN_TODAY)
    q_fl = DialogueManager.decide(st_fl, today=FROZEN_TODAY).question
    assert "tomorrow, 12 December" in q_fl


def test_outcomes_h_to_l():
    # H) Language stickiness + no carry-over notice when nothing was collected
    st_h = ConversationState(session_id="out_h")
    st_h.process_user_utterance("I need a flight", today=FROZEN_TODAY)
    assert st_h.language == "eng"
    st_h.process_user_utterance("hotel", today=FROZEN_TODAY)
    assert st_h.language == "eng"
    assert st_h.pending_transfer_notice is None
    dh = DialogueManager.decide(st_h, today=FROZEN_TODAY)
    assert "carried over" not in dh.question.lower()

    # I) Hotel flow with context answers
    st_i = ConversationState(session_id="out_i")
    st_i.process_user_utterance("I want a hotel", today=FROZEN_TODAY)
    d1 = DialogueManager.decide(st_i, today=FROZEN_TODAY)
    assert d1.target_slot == "city"
    st_i.process_user_utterance("Goa", today=FROZEN_TODAY)
    d2 = DialogueManager.decide(st_i, today=FROZEN_TODAY)
    assert d2.target_slot == "check_in"
    st_i.process_user_utterance("from 12th to 15th", today=FROZEN_TODAY)
    assert st_i.slots["city"] == "Goa"
    assert st_i.slots["check_in"] == "2026-12-12"
    assert st_i.slots["check_out"] == "2026-12-15"
    assert st_i.slots["nights"] == 3
    d3 = DialogueManager.decide(st_i, today=FROZEN_TODAY)
    assert d3.action == "confirm_booking"
    assert "12 to 15 December" in d3.question
    assert st_i.active_intent != "confirming"
    st_i.process_user_utterance("yes", today=FROZEN_TODAY)
    assert DialogueManager.decide(st_i, today=FROZEN_TODAY).action == "complete_booking"

    # J) Hindi hotel flow with bare answers
    st_j = ConversationState(session_id="out_j")
    st_j.process_user_utterance("होटल बुक करना है", today=FROZEN_TODAY)
    assert st_j.language == "hin"
    assert DialogueManager.decide(st_j, today=FROZEN_TODAY).target_slot == "city"
    st_j.process_user_utterance("गोवा", today=FROZEN_TODAY)
    assert st_j.slots["city"] == "गोवा"
    assert DialogueManager.decide(st_j, today=FROZEN_TODAY).target_slot == "check_in"
    st_j.process_user_utterance("20 दिसंबर से 23 दिसंबर तक", today=FROZEN_TODAY)
    d_j_sum = DialogueManager.decide(st_j, today=FROZEN_TODAY)
    assert d_j_sum.action == "confirm_booking"
    assert "20 से 23 दिसंबर" in d_j_sum.question
    st_j.process_user_utterance("हाँ", today=FROZEN_TODAY)
    assert DialogueManager.decide(st_j, today=FROZEN_TODAY).action == "complete_booking"

    # K) Flight flow with noise in the middle: filler repeats normal 1st-ask (no "For example")
    st_k = ConversationState(session_id="out_k")
    st_k.process_user_utterance("flight to Mumbai", today=FROZEN_TODAY)
    dk1 = DialogueManager.decide(st_k, today=FROZEN_TODAY)
    assert dk1.target_slot == "origin"
    st_k.process_user_utterance("um", today=FROZEN_TODAY)
    dk2 = DialogueManager.decide(st_k, today=FROZEN_TODAY)
    assert dk2.target_slot == "origin"
    assert dk2.question == dk1.question
    assert "for example" not in dk2.question.lower()
    st_k.process_user_utterance("tomorrow from Delhi", today=FROZEN_TODAY)
    assert st_k.slots["origin"] == "Delhi"
    assert st_k.slots["destination"] == "Mumbai"
    assert st_k.slots["date"] == "2026-12-12"
    assert DialogueManager.decide(st_k, today=FROZEN_TODAY).action == "confirm_booking"

    # L) Early "ok" before any summary does not confirm and repeats normal 1st-ask (no "For example")
    st_l = ConversationState(session_id="out_l")
    st_l.process_user_utterance("flight to Mumbai", today=FROZEN_TODAY)
    dl1 = DialogueManager.decide(st_l, today=FROZEN_TODAY)
    st_l.process_user_utterance("ok", today=FROZEN_TODAY)
    assert st_l.active_intent != "confirming"
    dl2 = DialogueManager.decide(st_l, today=FROZEN_TODAY)
    assert dl2.action == "ask_slot"
    assert dl2.question == dl1.question
    assert "for example" not in dl2.question.lower()


def test_bare_numeric_slots_and_frozen_cab_5pm():
    # pending=nights + "5" -> nights=5 (not parsed as a date)
    st_n = ConversationState(session_id="bare_nights_5")
    st_n.set_booking_type("hotel", today=FROZEN_TODAY)
    st_n.last_question_slot = "nights"
    st_n.process_user_utterance("5", today=FROZEN_TODAY)
    assert st_n.slots["nights"] == 5
    assert "check_in" not in st_n.slots

    # pending=guests + "2" -> guests=2 (not parsed as a date)
    st_g = ConversationState(session_id="bare_guests_2")
    st_g.set_booking_type("hotel", today=FROZEN_TODAY)
    st_g.last_question_slot = "guests"
    st_g.process_user_utterance("2", today=FROZEN_TODAY)
    assert st_g.slots["guests"] == 2
    assert "check_in" not in st_g.slots

    # "cab tomorrow at 5 pm" -> pickup_date=2026-12-12, pickup_time=17:00
    st_c = ConversationState(session_id="cab_tmrw_5pm")
    st_c.process_user_utterance("cab tomorrow at 5 pm", today=FROZEN_TODAY)
    assert st_c.booking_type == "cab"
    assert st_c.slots["pickup_date"] == "2026-12-12"
    assert st_c.slots["pickup_time"] == "17:00"
