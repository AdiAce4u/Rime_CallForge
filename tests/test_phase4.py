"""
Phase 4 tests: Form Payload Checks (4-PRE-A), Session Continuity (4-PRE-B),
Hybrid LLM Extraction & Merge Rules (4A-4D), and Outcomes Z1-Z6.
"""

from datetime import date
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.conversation_state import ConversationState
from backend.extraction import BOOKING_SLOT_SCHEMAS
from backend.form import form_payload

FROZEN_TODAY = date(2026, 12, 11)


# ---------------------------------------------------------------------------
# 4-PRE-A. Form Payload Field Coverage & Hotel Ordering
# ---------------------------------------------------------------------------

def test_4pre_a_form_payload_includes_every_schema_field_and_hotel_order():
    for btype, schema in BOOKING_SLOT_SCHEMAS.items():
        st = ConversationState(session_id=f"4prea_{btype}")
        st.set_booking_type(btype, today=FROZEN_TODAY)
        payload = form_payload(st, "eng", FROZEN_TODAY)
        assert payload is not None
        expected_count = len(schema["required"]) + len(schema["optional"])
        assert len(payload["fields"]) == expected_count
        slot_names = [f["slot"] for f in payload["fields"]]
        assert set(slot_names) == set(schema["required"] + schema["optional"])
        if btype == "hotel":
            assert slot_names == ["city", "check_in", "check_out", "nights", "guests", "room_type"]
        else:
            assert slot_names == schema["required"] + schema["optional"]


# ---------------------------------------------------------------------------
# 4-PRE-B. Session Continuity, Single Active WS, Expiry & SID Validation
# ---------------------------------------------------------------------------

def test_4pre_b_session_manager_sid_expiry_and_lru_cap():
    from backend.conversation_state import SessionManager

    mgr = SessionManager(ttl_seconds=1800.0, max_sessions=3)
    valid_a = "a" * 32
    valid_b = "b" * 32
    valid_c = "c" * 32
    valid_d = "d" * 32

    assert SessionManager.is_valid_sid(valid_a) is True
    assert SessionManager.is_valid_sid("A" * 32) is True
    assert SessionManager.is_valid_sid("short") is False
    assert SessionManager.is_valid_sid("g" * 32) is False
    assert SessionManager.is_valid_sid(None) is False

    # Re-attach preserves state, history, form_seq
    s_a = mgr.get_or_create(valid_a, now=100.0)
    s_a.state.process_user_utterance("I need a hotel in Goa", today=FROZEN_TODAY)
    p1 = form_payload(s_a.state, "eng", FROZEN_TODAY)
    assert p1["seq"] == 1
    s_a.append_history("I need a hotel in Goa", "Check-in date?")

    s_a_re = mgr.get_or_create(valid_a, now=200.0)
    assert s_a_re is s_a
    assert s_a_re.state.slots["city"] == "Goa"
    assert s_a_re.state.form_seq == 1
    assert len(s_a_re.history) == 2

    # Cap of max_sessions evicts oldest idle
    mgr.get_or_create(valid_b, now=300.0)
    mgr.get_or_create(valid_c, now=400.0)
    # Touch a at 450 so b becomes oldest idle
    mgr.get_or_create(valid_a, now=450.0)
    mgr.get_or_create(valid_d, now=500.0)
    assert valid_a in mgr._sessions
    assert valid_b not in mgr._sessions
    assert len(mgr._sessions) == 3

    # Expired session starts fresh after TTL (1800s)
    s_a_fresh = mgr.get_or_create(valid_a, now=2500.0)
    assert s_a_fresh.state.booking_type is None
    assert s_a_fresh.history == []


def test_4pre_b_rest_missing_sid_returns_400_and_ws_continuity(monkeypatch):
    import asyncio
    from fastapi.testclient import TestClient
    import starlette.websockets as sws
    import backend.final as final

    final.service_logs.clear()
    final.session_manager.clear_all()
    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "")
    monkeypatch.setattr(final, "today_for", lambda *a, **kw: FROZEN_TODAY)

    class FakeGroq:
        def stream(self, method, url, json=None, timeout=None):
            class _R:
                status_code = 200
                async def __aenter__(self): return self
                async def __aexit__(self, *a): return False
                async def aread(self): return b""
                async def aiter_lines(self):
                    yield 'data: {"choices":[{"delta":{"content":"What is your check-in date?"}}]}'
                    yield "data: [DONE]"
            return _R()

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 5.0}

    monkeypatch.setattr(final, "get_groq_client", lambda: FakeGroq())
    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    with TestClient(final.app) as client:
        # REST without session_id -> 400
        r_no_sid = client.post("/api/concierge/chat", json={"text": "Book a hotel"})
        assert r_no_sid.status_code == 400

        r_aud_no_sid = client.post(
            "/api/concierge/audio-turn",
            data={"voice": "astra"},
            files={"audio": ("a.webm", b"RIFF1234", "audio/webm")},
        )
        assert r_aud_no_sid.status_code == 400

        # Bad WS sid rejected
        bad_rejected = False
        try:
            with client.websocket_connect("/ws/voice?sid=not_valid_hex"):
                pass
        except sws.WebSocketDisconnect:
            bad_rejected = True
        assert bad_rejected is True

        # Connect with valid sid1, collect slot, disconnect
        sid1 = "0123456789abcdef0123456789abcdef"
        sid2 = "fedcba9876543210fedcba9876543210"
        with client.websocket_connect(f"/ws/voice?sid={sid1}") as ws1:
            ws1.send_json({"type": "text_input", "text": "I need a hotel in Goa"})
            fs1 = ws1.receive_json()
            assert fs1["type"] == "form_state"
            assert {f["slot"]: f for f in fs1["fields"]}["city"]["value"] == "Goa"
            while ws1.receive_json()["type"] != "turn_complete":
                pass

        # Reconnect with same sid1 -> form_sync restores form_state with collected slots
        with client.websocket_connect(f"/ws/voice?sid={sid1}") as ws1_re:
            ws1_re.send_json({"type": "form_sync"})
            fs_re = ws1_re.receive_json()
            assert fs_re["type"] == "form_state"
            assert {f["slot"]: f for f in fs_re["fields"]}["city"]["value"] == "Goa"
            assert fs_re["seq"] > fs1["seq"]

        # Different sid2 is isolated
        with client.websocket_connect(f"/ws/voice?sid={sid2}") as ws2:
            ws2.send_json({"type": "form_sync"})
            assert ws2.receive_json() == {"type": "form_clear"}

        # Single active WS per session: second WS with sid1 closes older with code 4000
        with client.websocket_connect(f"/ws/voice?sid={sid1}") as ws_old:
            with client.websocket_connect(f"/ws/voice?sid={sid1}") as ws_new:
                ws_new.send_json({"type": "form_sync"})
                assert ws_new.receive_json()["type"] == "form_state"
                # Old socket receives close frame code 4000
                closed_code = None
                try:
                    ws_old.receive_json()
                except sws.WebSocketDisconnect as exc:
                    closed_code = exc.code
                assert closed_code == 4000

                # clear_history resets state while keeping sid1
                ws_new.send_json({"type": "clear_history"})
                assert ws_new.receive_json() == {"type": "form_clear"}
                assert sid1 in final.session_manager._sessions
                assert final.session_manager._sessions[sid1].state.booking_type is None
