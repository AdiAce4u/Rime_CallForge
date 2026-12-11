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
    assert [f["slot"] for f in p1["fields"]] == ["city", "check_in", "nights", "check_out", "guests", "room_type"]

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
