"""
Phase 3 tests: Live Booking Form (3A-3D) with frozen today and mocked LLMs.
"""

from datetime import date
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.conversation_state import ConversationState
from backend.extraction import BOOKING_SLOT_SCHEMAS

FROZEN_TODAY = date(2026, 12, 11)


# ---------------------------------------------------------------------------
# 3A. Form Payload (backend/form.py)
# ---------------------------------------------------------------------------

def test_3a_form_payload_returns_none_without_booking_type():
    from backend.form import form_payload

    st = ConversationState(session_id="p3_none")
    assert st.booking_type is None
    assert form_payload(st, "eng", FROZEN_TODAY) is None


def test_3a_all_schema_slots_and_types_have_localized_labels_and_titles():
    from backend.form import SLOT_LABELS, BOOKING_TITLES, form_payload

    for btype, schema in BOOKING_SLOT_SCHEMAS.items():
        assert btype in BOOKING_TITLES
        for lang in ("eng", "hin", "spa"):
            assert BOOKING_TITLES[btype].get(lang), f"Missing title for {btype}/{lang}"
        for slot in schema["required"] + schema["optional"]:
            assert slot in SLOT_LABELS, f"Missing SLOT_LABELS entry for {slot}"
            for lang in ("eng", "hin", "spa"):
                assert SLOT_LABELS[slot].get(lang), f"Missing label for {slot}/{lang}"

    # Verify pickup_date is present for cab and labels change cleanly per language
    st = ConversationState(session_id="p3_cab_labels")
    st.set_booking_type("cab", today=FROZEN_TODAY)
    p_en = form_payload(st, "eng", FROZEN_TODAY)
    p_hi = form_payload(st, "hin", FROZEN_TODAY)
    p_es = form_payload(st, "spa", FROZEN_TODAY)
    assert p_en["title"] != p_hi["title"] != p_es["title"]
    cab_slots = [f["slot"] for f in p_en["fields"]]
    assert "pickup_date" in cab_slots
    assert cab_slots == BOOKING_SLOT_SCHEMAS["cab"]["required"] + BOOKING_SLOT_SCHEMAS["cab"]["optional"]


def test_3a_form_payload_order_statuses_derived_active_progress_and_seq():
    from backend.form import form_payload

    st = ConversationState(session_id="p3_hotel")
    # Outcome T: "I need a hotel in Goa"
    st.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    p1 = form_payload(st, "eng", FROZEN_TODAY)
    assert p1["type"] == "form_state"
    assert p1["booking_type"] == "hotel"
    assert [f["slot"] for f in p1["fields"]] == ["city", "check_in", "check_out", "nights", "guests", "room_type"]

    by_slot = {f["slot"]: f for f in p1["fields"]}
    assert by_slot["city"]["value"] == "Goa"
    assert by_slot["city"]["status"] == "confirmed"
    assert by_slot["city"]["required"] is True
    assert by_slot["city"]["active"] is False
    assert by_slot["check_in"]["status"] == "empty"
    assert by_slot["check_in"]["active"] is True
    assert by_slot["check_in"]["kind"] == "date"
    assert by_slot["nights"]["kind"] == "number"
    assert by_slot["room_type"]["required"] is False
    assert p1["progress"] == {"done": 1, "total": 3}
    assert p1["complete"] is False
    assert p1["seq"] == 1

    # Outcome U: "from 12th to 15th December"
    st.process_user_utterance("from 12th to 15th December", today=FROZEN_TODAY)
    p2 = form_payload(st, "eng", FROZEN_TODAY)
    assert p2["seq"] == 2
    assert p2["progress"] == {"done": 3, "total": 3}
    assert p2["complete"] is True
    by2 = {f["slot"]: f for f in p2["fields"]}
    assert by2["check_in"]["value"] == "2026-12-12"
    assert by2["check_in"]["display"] == "12 December"
    assert by2["check_in"]["status"] == "confirmed"
    assert by2["check_out"]["value"] == "2026-12-15"
    assert by2["nights"]["value"] == 3
    assert by2["nights"]["display"] == "3 nights"
    assert by2["nights"]["derived"] is True
    assert by2["nights"]["status"] == "inferred"
    assert all(not f["active"] for f in p2["fields"])


def test_3a_select_options_time_kind_inferred_transfer_and_error():
    from backend.form import form_payload

    st = ConversationState(session_id="p3_switch")
    st.process_user_utterance("flight from Delhi to Mumbai tomorrow", today=FROZEN_TODAY)
    p_flight = form_payload(st, "eng", FROZEN_TODAY)
    f_map = {f["slot"]: f for f in p_flight["fields"]}
    assert f_map["cabin_class"]["kind"] == "select"
    assert "economy" in f_map["cabin_class"]["options"]
    assert f_map["origin"]["options"] is None

    # Switch to cab -> carried-over slots marked inferred, pickup_time active
    st.process_user_utterance("actually book a cab", today=FROZEN_TODAY)
    p_cab = form_payload(st, "eng", FROZEN_TODAY)
    c_map = {f["slot"]: f for f in p_cab["fields"]}
    assert c_map["pickup"]["value"] == "Delhi"
    assert c_map["pickup"]["status"] == "inferred"
    assert c_map["dropoff"]["value"] == "Mumbai"
    assert c_map["dropoff"]["status"] == "inferred"
    assert c_map["pickup_time"]["kind"] == "time"
    assert c_map["pickup_time"]["active"] is True
    assert c_map["vehicle_type"]["kind"] == "select"
    assert "sedan" in c_map["vehicle_type"]["options"]

    # Validation error shows localized error on that slot
    st_err = ConversationState(session_id="p3_err")
    st_err.process_user_utterance("flight from Delhi to Mumbai on 2026-12-01", today=FROZEN_TODAY)
    p_err = form_payload(st_err, "spa", FROZEN_TODAY)
    e_map = {f["slot"]: f for f in p_err["fields"]}
    assert e_map["date"]["error"] is not None
    assert "fecha" in e_map["date"]["error"].lower()


# ---------------------------------------------------------------------------
# 3B-3D. Server Emission, Client Messages, Form Sync, Preview (mocked LLM/TTS)
# ---------------------------------------------------------------------------

def _recv_until(ws, expected_type, max_reads=12):
    seen = []
    for _ in range(max_reads):
        msg = ws.receive_json()
        seen.append(msg)
        if msg.get("type") == expected_type:
            return msg, seen
    raise AssertionError(f"Expected {expected_type}, got {[m.get('type') for m in seen]}")


def test_3b_ws_form_state_before_audio_and_rest_responses(monkeypatch):
    from fastapi.testclient import TestClient
    import backend.final as final
    from backend.dates import today_for

    final.service_logs.clear()
    final.session_manager.clear_all()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "")
    monkeypatch.setattr(final, "today_for", lambda *a, **kw: FROZEN_TODAY)

    llm_calls = 0

    class FakeGroq:
        def stream(self, method, url, json=None, timeout=None):
            nonlocal llm_calls
            llm_calls += 1
            class _R:
                status_code = 200
                async def __aenter__(self): return self
                async def __aexit__(self, *a): return False
                async def aread(self): return b""
                async def aiter_lines(self):
                    yield 'data: {"choices":[{"delta":{"content":"Got it, Goa. What is your check-in date?"}}]}'
                    yield "data: [DONE]"
            return _R()

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 5.0}

    async def fake_stt(audio_bytes, content_type="audio/webm"):
        return {"transcript": "I need a hotel in Goa", "language": "en", "confidence": 0.99, "latency_ms": 5.0}

    monkeypatch.setattr(final, "get_groq_client", lambda: FakeGroq())
    monkeypatch.setattr(final, "run_tts_async", fake_tts)
    monkeypatch.setattr(final, "run_stt_async", fake_stt)

    with TestClient(final.app) as client:
        # REST /api/concierge/chat includes form_state
        r_chat = client.post("/api/concierge/chat", json={"text": "I need a hotel in Goa", "session_id": "rest_3b"})
        assert r_chat.status_code == 200
        j_chat = r_chat.json()
        assert j_chat["form_state"]["type"] == "form_state"
        assert j_chat["form_state"]["booking_type"] == "hotel"
        assert j_chat["form_state"]["progress"] == {"done": 1, "total": 3}

        # REST /api/concierge/audio-turn includes form_state
        r_aud = client.post(
            "/api/concierge/audio-turn",
            data={"voice": "astra", "session_id": "aud_3b"},
            files={"audio": ("a.webm", b"RIFF1234", "audio/webm")},
        )
        assert r_aud.status_code == 200
        assert r_aud.json()["form_state"]["booking_type"] == "hotel"

        # WS emits form_state BEFORE first audio_chunk
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json({"type": "text_input", "text": "I need a hotel in Goa"})
            m1 = ws.receive_json()
            m2 = ws.receive_json()
            assert m1["type"] == "form_state"
            assert m2["type"] == "audio_chunk"
            _recv_until(ws, "turn_complete")

            # form_sync returns current form_state
            ws.send_json({"type": "form_sync"})
            sync_msg = ws.receive_json()
            assert sync_msg["type"] == "form_state"
            assert sync_msg["seq"] >= m1["seq"]

            # clear_history sends form_clear
            ws.send_json({"type": "clear_history"})
            clr_msg = ws.receive_json()
            assert clr_msg["type"] == "form_clear"


def test_3c_slot_edit_confirm_cancel_and_domain_switch(monkeypatch):
    from fastapi.testclient import TestClient
    import backend.final as final

    final.service_logs.clear()
    final.session_manager.clear_all()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "")
    monkeypatch.setattr(final, "today_for", lambda *a, **kw: FROZEN_TODAY)

    llm_calls = 0

    class FakeGroq:
        def stream(self, method, url, json=None, timeout=None):
            nonlocal llm_calls
            llm_calls += 1
            class _R:
                status_code = 200
                async def __aenter__(self): return self
                async def __aexit__(self, *a): return False
                async def aread(self): return b""
                async def aiter_lines(self):
                    yield 'data: {"choices":[{"delta":{"content":"Okay."}}]}'
                    yield "data: [DONE]"
            return _R()

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 5.0}

    monkeypatch.setattr(final, "get_groq_client", lambda: FakeGroq())
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            # Start hotel in Goa, complete 12-15 Dec (verbatim confirm_booking, llm_calls stays 0 or 1 from turn 1)
            ws.send_json({"type": "text_input", "text": "I need a hotel in Goa"})
            _recv_until(ws, "turn_complete")
            calls_after_t1 = llm_calls

            ws.send_json({"type": "text_input", "text": "from 12th to 15th December"})
            fs_u, _ = _recv_until(ws, "form_state")
            assert fs_u["complete"] is True
            _recv_until(ws, "turn_complete")

            # Outcome V: slot_edit check_out to 2026-12-16 -> derives nights=4, emits form_state + verbatim summary without calling LLM
            ws.send_json({"type": "slot_edit", "slot": "check_out", "value": "2026-12-16"})
            fs_v = ws.receive_json()
            assert fs_v["type"] == "form_state"
            v_map = {f["slot"]: f for f in fs_v["fields"]}
            assert v_map["check_out"]["value"] == "2026-12-16"
            assert v_map["check_out"]["status"] == "confirmed"
            assert v_map["nights"]["value"] == 4
            assert v_map["nights"]["derived"] is True
            chunk_v = ws.receive_json()
            assert chunk_v["type"] == "audio_chunk"
            assert "4 nights" in chunk_v["text"]
            assert ws.receive_json()["type"] == "turn_complete"
            assert llm_calls == calls_after_t1  # verbatim! LLM not called on slot_edit or confirm_booking

            # Outcome Y: invalid edit (check_out before check_in) -> form_error, state unchanged
            ws.send_json({"type": "slot_edit", "slot": "check_out", "value": "2026-12-10"})
            err_y = ws.receive_json()
            assert err_y["type"] == "form_error"
            assert err_y["slot"] == "check_out"
            assert err_y["code"] == "checkout_before_checkin"

            # Verify unchanged via form_sync
            ws.send_json({"type": "form_sync"})
            fs_sync = ws.receive_json()
            assert {f["slot"]: f for f in fs_sync["fields"]}["check_out"]["value"] == "2026-12-16"

            # Unknown slot -> form_error code unknown_slot
            ws.send_json({"type": "slot_edit", "slot": "origin", "value": "Delhi"})
            err_unk = ws.receive_json()
            assert err_unk["type"] == "form_error"
            assert err_unk["code"] == "unknown_slot"

            # Empty edit clears non-derived slot (guests/check_out or city) and becomes incomplete
            ws.send_json({"type": "slot_edit", "slot": "city", "value": ""})
            fs_cleared = ws.receive_json()
            assert fs_cleared["type"] == "form_state"
            assert fs_cleared["complete"] is False
            chunk_ask = ws.receive_json()
            assert chunk_ask["type"] == "audio_chunk"
            assert "city" in chunk_ask["text"].lower()
            assert ws.receive_json()["type"] == "turn_complete"

            # form_confirm when incomplete -> form_error code incomplete
            ws.send_json({"type": "form_confirm"})
            err_inc = ws.receive_json()
            assert err_inc["type"] == "form_error"
            assert err_inc["code"] == "incomplete"

            # Fill city back via slot_edit, then form_confirm succeeds -> complete_booking verbatim
            ws.send_json({"type": "slot_edit", "slot": "city", "value": "Goa"})
            _recv_until(ws, "turn_complete")
            ws.send_json({"type": "form_confirm"})
            fs_conf = ws.receive_json()
            assert fs_conf["type"] == "form_state"
            c_conf = ws.receive_json()
            assert c_conf["type"] == "audio_chunk"
            assert "not connected yet" in c_conf["text"].lower()
            assert ws.receive_json()["type"] == "turn_complete"
            assert llm_calls == calls_after_t1

            # Domain switch W: flight -> "actually book a cab" -> cab form with inferred pickup/dropoff
            ws.send_json({"type": "clear_history"})
            assert ws.receive_json()["type"] == "form_clear"
            ws.send_json({"type": "text_input", "text": "flight from Delhi to Mumbai tomorrow"})
            _recv_until(ws, "turn_complete")
            ws.send_json({"type": "text_input", "text": "actually book a cab"})
            fs_cab = ws.receive_json()
            assert fs_cab["type"] == "form_state"
            assert fs_cab["booking_type"] == "cab"
            cab_map = {f["slot"]: f for f in fs_cab["fields"]}
            assert cab_map["pickup"]["value"] == "Delhi"
            assert cab_map["pickup"]["status"] == "inferred"
            assert cab_map["dropoff"]["value"] == "Mumbai"
            assert cab_map["dropoff"]["status"] == "inferred"
            assert cab_map["pickup_time"]["active"] is True
            _recv_until(ws, "turn_complete")

            # form_cancel -> form_clear + verbatim cancellation turn
            ws.send_json({"type": "form_cancel"})
            msgs = []
            for _ in range(4):
                msgs.append(ws.receive_json())
                if any(m["type"] == "form_clear" for m in msgs) and any(m["type"] == "turn_complete" for m in msgs):
                    break
            assert any(m["type"] == "form_clear" for m in msgs)
            assert any(m["type"] == "audio_chunk" for m in msgs)
            assert any(m["type"] == "turn_complete" for m in msgs)


def test_3b_barge_in_does_not_lose_or_duplicate_form_state_and_3d_preview(monkeypatch):
    import asyncio
    from fastapi.testclient import TestClient
    import backend.final as final
    from tests.test_voice_pipeline import FakeDeepgramWS

    final.service_logs.clear()
    final.session_manager.clear_all()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "dg_test_key")
    monkeypatch.setattr(final, "today_for", lambda *a, **kw: FROZEN_TODAY)
    monkeypatch.setattr(final, "FORM_PREVIEW_ENABLED", True)

    fake_dg = FakeDeepgramWS([])
    monkeypatch.setattr(final, "_connect_deepgram_ws", lambda url: asyncio.sleep(0, result=fake_dg))

    async def slow_stream(messages, clause_queue, telemetry, groq_client=None, fallback_text=None, language="eng"):
        await asyncio.sleep(0.2)
        await clause_queue.put("Where are you flying from?")
        await clause_queue.put(None)

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 5.0}

    monkeypatch.setattr(final, "stream_groq_clauses", slow_stream)
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            # 3D preview on interim transcript
            fake_dg.push_message({
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "flight to Mumbai"}]},
            })
            t_ev = ws.receive_json()
            assert t_ev["type"] == "transcript"
            prev_ev = ws.receive_json()
            assert prev_ev["type"] == "form_preview"
            assert prev_ev["slots"].get("destination") == "Mumbai"

            # Final transcript emits exactly ONE form_state before slow stream begins
            fake_dg.push_message({
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": "flight to Mumbai"}]},
            })
            assert ws.receive_json()["type"] == "transcript"
            fs1 = ws.receive_json()
            assert fs1["type"] == "form_state"
            assert fs1["progress"] == {"done": 1, "total": 3}

            # Immediate barge_in cancels slow stream, form_state already committed & sent once (not duplicated)
            ws.send_json({"type": "barge_in"})
            barge = ws.receive_json()
            assert barge["type"] == "barge_in"

            # Next turn emits updated seq form_state
            ws.send_json({"type": "text_input", "text": "from Delhi"})
            fs2, seen2 = _recv_until(ws, "form_state")
            assert fs2["seq"] > fs1["seq"]
            assert {f["slot"]: f for f in fs2["fields"]}["destination"]["value"] == "Mumbai"
            assert {f["slot"]: f for f in fs2["fields"]}["origin"]["value"] == "Delhi"
            _recv_until(ws, "turn_complete")


def test_outcomes_t_through_y_via_replay():
    from tests.replay import REPLAY_SCENARIOS, replay_utterances

    res_t = replay_utterances(REPLAY_SCENARIOS["T_form_hotel_open"]["utterances"], session_id="rep_t", verbose=False)
    fs_t = res_t[0]["form_state"]
    mt = {f["slot"]: f for f in fs_t["fields"]}
    assert mt["city"]["value"] == "Goa" and mt["city"]["status"] == "confirmed"
    assert mt["check_in"]["active"] is True
    assert fs_t["progress"] == {"done": 1, "total": 3}

    res_u = replay_utterances(REPLAY_SCENARIOS["U_form_hotel_range_complete"]["utterances"], session_id="rep_u", verbose=False)
    fs_u = res_u[-1]["form_state"]
    mu = {f["slot"]: f for f in fs_u["fields"]}
    assert mu["check_in"]["value"] == "2026-12-12"
    assert mu["check_out"]["value"] == "2026-12-15"
    assert mu["nights"]["derived"] is True and mu["nights"]["value"] == 3
    assert fs_u["progress"] == {"done": 3, "total": 3} and fs_u["complete"] is True

    res_v = replay_utterances(REPLAY_SCENARIOS["V_form_slot_edit_checkout"]["utterances"], session_id="rep_v", verbose=False)
    assert res_v[2]["decision"].action == "confirm_booking"
    assert "4 nights" in res_v[2]["decision"].question
    assert res_v[3]["decision"].action == "complete_booking"

    res_w = replay_utterances(REPLAY_SCENARIOS["W_form_domain_switch_cab"]["utterances"], session_id="rep_w", verbose=False)
    fs_w = res_w[-1]["form_state"]
    mw = {f["slot"]: f for f in fs_w["fields"]}
    assert fs_w["booking_type"] == "cab"
    assert mw["pickup"]["status"] == "inferred" and mw["dropoff"]["status"] == "inferred"
    assert mw["pickup_time"]["active"] is True

    res_x = replay_utterances(REPLAY_SCENARIOS["X_form_hindi_flow"]["utterances"], session_id="rep_x", verbose=False)
    fs_x = res_x[-1]["form_state"]
    assert fs_x["language"] == "hin"
    assert "होटल" in fs_x["title"]
    assert fs_x["progress"] == {"done": 3, "total": 3}

    res_y = replay_utterances(REPLAY_SCENARIOS["Y_form_invalid_edit_checkout"]["utterances"], session_id="rep_y", verbose=False)
    assert res_y[-1]["form_error"]["code"] == "checkout_before_checkin"
    my = {f["slot"]: f for f in res_y[-1]["form_state"]["fields"]}
    assert my["check_out"]["value"] == "2026-12-15"
