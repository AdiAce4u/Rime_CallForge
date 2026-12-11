from datetime import date, datetime, timezone
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.conversation_state import ConversationState, Session  # noqa: E402
from backend.dates import resolve_date, spoken_date, today_for, validate_timezone  # noqa: E402

FROZEN_TODAY = date(2026, 12, 11)  # Friday


def test_resolve_date_month_day_and_rollover():
    assert resolve_date("december 20th", FROZEN_TODAY, "eng") == "2026-12-20"
    assert resolve_date("20 December", FROZEN_TODAY, "eng") == "2026-12-20"
    assert resolve_date("12th of December", FROZEN_TODAY, "eng") == "2026-12-12"
    assert resolve_date("5 January", FROZEN_TODAY, "eng") == "2027-01-05"
    assert resolve_date("December 1", FROZEN_TODAY, "eng") == "2027-12-01"
    # Feb 29: rolls forward up to 4 years to the next valid leap year (2028)
    assert resolve_date("February 29", FROZEN_TODAY, "eng") == "2028-02-29"
    assert resolve_date("February 29", date(2027, 3, 1), "eng") == "2028-02-29"
    assert resolve_date("February 30", FROZEN_TODAY, "eng") is None
    assert resolve_date("April 31", FROZEN_TODAY, "eng") is None
    assert resolve_date("2026-12-25", FROZEN_TODAY, "eng") == "2026-12-25"
    assert resolve_date("2026-02-30", FROZEN_TODAY, "eng") is None


def test_resolve_date_multilingual_months_and_devanagari_digits():
    assert resolve_date("२० दिसंबर", FROZEN_TODAY, "hin") == "2026-12-20"
    assert resolve_date("20 दिसंबर", FROZEN_TODAY, "hin") == "2026-12-20"
    assert resolve_date("5 जनवरी", FROZEN_TODAY, "hin") == "2027-01-05"
    assert resolve_date("20 disambar", FROZEN_TODAY, "hin") == "2026-12-20"
    assert resolve_date("20 de diciembre", FROZEN_TODAY, "spa") == "2026-12-20"
    assert resolve_date("5 de enero", FROZEN_TODAY, "spa") == "2027-01-05"


def test_resolve_date_relative_days_and_weekdays():
    assert resolve_date("today", FROZEN_TODAY, "eng") == "2026-12-11"
    assert resolve_date("tomorrow", FROZEN_TODAY, "eng") == "2026-12-12"
    assert resolve_date("कल", FROZEN_TODAY, "hin") == "2026-12-12"
    assert resolve_date("mañana", FROZEN_TODAY, "spa") == "2026-12-12"
    assert resolve_date("day after tomorrow", FROZEN_TODAY, "eng") == "2026-12-13"
    assert resolve_date("परसों", FROZEN_TODAY, "hin") == "2026-12-13"
    assert resolve_date("pasado mañana", FROZEN_TODAY, "spa") == "2026-12-13"

    # FROZEN_TODAY is Friday 2026-12-11
    assert resolve_date("Saturday", FROZEN_TODAY, "eng") == "2026-12-12"
    assert resolve_date("next Friday", FROZEN_TODAY, "eng") == "2026-12-18"
    assert resolve_date("Friday", FROZEN_TODAY, "eng") == "2026-12-18"
    assert resolve_date("शनिवार", FROZEN_TODAY, "hin") == "2026-12-12"
    assert resolve_date("अगले शुक्रवार", FROZEN_TODAY, "hin") == "2026-12-18"
    assert resolve_date("sábado", FROZEN_TODAY, "spa") == "2026-12-12"
    assert resolve_date("próximo viernes", FROZEN_TODAY, "spa") == "2026-12-18"


def test_spoken_date_all_languages():
    assert spoken_date("2026-12-20", "eng", today=FROZEN_TODAY) == "20 December"
    assert spoken_date("2026-12-20", "hin", today=FROZEN_TODAY) == "20 दिसंबर"
    assert spoken_date("2026-12-20", "spa", today=FROZEN_TODAY) == "20 de diciembre"

    # Within 7 days includes relative label / weekday
    assert spoken_date("2026-12-12", "eng", today=FROZEN_TODAY) == "tomorrow, 12 December"
    assert spoken_date("2026-12-12", "hin", today=FROZEN_TODAY) == "कल, 12 दिसंबर"
    assert spoken_date("2026-12-12", "spa", today=FROZEN_TODAY) == "mañana, 12 de diciembre"
    assert spoken_date("2026-12-14", "eng", today=FROZEN_TODAY) == "Monday, 14 December"


def test_today_for_midnight_boundary_and_timezone_validation():
    sess = Session(session_id="tz_test")
    assert sess.tz == "Asia/Kolkata"
    utc_late = datetime(2026, 12, 11, 23, 30, tzinfo=timezone.utc)
    assert today_for(sess, now=utc_late) == date(2026, 12, 12)
    assert today_for("UTC", now=utc_late) == date(2026, 12, 11)

    assert validate_timezone("America/New_York") == "America/New_York"
    assert validate_timezone("Mars/Olympus") == "Asia/Kolkata"


def test_validator_rejects_past_iso_and_unparseable_with_codes():
    state = ConversationState(session_id="val_codes")
    state.set_booking_type("hotel")

    # Month-day "December 1" rolls to 2027-12-01 and succeeds
    assert state.update_slot("check_in", "December 1", today=FROZEN_TODAY) is True
    assert state.slots["check_in"] == "2027-12-01"

    # Explicit past ISO "2026-12-01" is rejected with code date_in_past
    assert state.update_slot("check_in", "2026-12-01", today=FROZEN_TODAY) is False
    assert state.validation_errors[-1].code == "date_in_past"

    # Unparseable string is rejected with code invalid_date
    assert state.update_slot("check_in", "not a real date", today=FROZEN_TODAY) is False
    assert state.validation_errors[-1].code == "invalid_date"


def test_extraction_normalizes_dates_to_iso_and_keeps_cab_pickup_time():
    hotel_state = ConversationState(session_id="ext_hotel")
    hotel_state.process_user_utterance(
        "book a room in Goa for 3 nights from December 20th",
        today=FROZEN_TODAY,
    )
    assert hotel_state.slots["check_in"] == "2026-12-20"
    assert hotel_state.slots["nights"] == 3

    flight_state = ConversationState(session_id="ext_flight")
    flight_state.process_user_utterance(
        "flight from Delhi to Mumbai tomorrow for 2 people",
        today=FROZEN_TODAY,
    )
    assert flight_state.slots["date"] == "2026-12-12"

    cab_state = ConversationState(session_id="ext_cab")
    cab_state.process_user_utterance(
        "Book a cab to Delhi Airport at 6 pm",
        today=FROZEN_TODAY,
    )
    assert cab_state.slots["pickup_time"] == "18:00"


def test_ws_config_timezone_validation_and_fallback(monkeypatch):
    from fastapi.testclient import TestClient
    import backend.final as final
    from tests.test_voice_pipeline import FakeGroqClient, _make_sse

    monkeypatch.setattr(final, "DEEPGRAM_API_KEY", "")
    fake_groq = FakeGroqClient([_make_sse(["OK."]), _make_sse(["OK."])])
    monkeypatch.setattr(final, "get_groq_client", lambda: fake_groq)

    async def fake_tts(text, speaker="astra", model_id="coda", lang="eng", speed=1.0):
        return {"audio_base64": "UklGRg==", "latency_ms": 5.0}

    monkeypatch.setattr(final, "run_tts_async", fake_tts)

    captured_sys = []
    orig_build = final.build_response_messages

    def spy_build(**kwargs):
        msgs = orig_build(**kwargs)
        captured_sys.append((kwargs["session"].tz, msgs[0]["content"]))
        return msgs

    monkeypatch.setattr(final, "build_response_messages", spy_build)

    with TestClient(final.app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json({"type": "config", "timezone": "America/New_York"})
            ws.send_json({"type": "text_input", "text": "Book a flight from Delhi to Mumbai tomorrow"})
            assert ws.receive_json()["type"] == "form_state"
            assert ws.receive_json()["type"] == "audio_chunk"
            assert ws.receive_json()["type"] == "turn_complete"

            ws.send_json({"type": "config", "timezone": "Not/A_Timezone"})
            ws.send_json({"type": "text_input", "text": "Actually change destination to Pune"})
            assert ws.receive_json()["type"] == "form_state"
            assert ws.receive_json()["type"] == "audio_chunk"
            assert ws.receive_json()["type"] == "turn_complete"

    assert captured_sys[0][0] == "America/New_York"
    assert captured_sys[1][0] == "Asia/Kolkata"
