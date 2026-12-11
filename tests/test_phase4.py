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
