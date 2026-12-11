"""
Offline dialogue replay harness for Saarthi Phase 0 diagnostics.

Feeds utterances through IntentSlotExtractor + ConversationState + DialogueManager
(no network, no audio) and prints extraction, state updates/errors, and the
DialogueManager decision after each turn.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from backend.conversation_state import ConversationState  # noqa: E402
from backend.dialogue_manager import DialogueDecision, DialogueManager  # noqa: E402
from backend.extraction import BOOKING_SLOT_SCHEMAS, ExtractionResult, IntentSlotExtractor  # noqa: E402
from backend.form import form_payload, localized_error_message  # noqa: E402
from backend.state_validator import SlotValidator, StateUpdateResult  # noqa: E402

REPLAY_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "A_hotel_en_date_range": {
        "description": "hotel: expect NO question about nights or city after date range",
        "utterances": [
            "I need a hotel in Goa",
            "from 12th to 15th December",
        ],
    },
    "B_hotel_en_single_turn": {
        "description": "hotel: expect asks nothing already given",
        "utterances": [
            "book a room in Goa for 3 nights from December 20th",
        ],
    },
    "C_hotel_hi_date_range": {
        "description": "Hindi hotel: city + Devanagari date range",
        "utterances": [
            "मुझे गोवा में होटल चाहिए",
            "20 दिसंबर से 23 दिसंबर तक",
        ],
    },
    "D_hotel_es_date_range": {
        "description": "Spanish hotel: city + date range",
        "utterances": [
            "Quiero un hotel en Madrid del 12 al 15 de diciembre",
        ],
    },
    "E_flight_en_all_required": {
        "description": "flight: only a missing slot may be asked",
        "utterances": [
            "flight from Delhi to Mumbai tomorrow for 2 people",
        ],
    },
    "F1_hotel_correction_checkout": {
        "description": "hotel correction: make it the 16th recomputes nights=4",
        "utterances": [
            "I need a hotel in Goa",
            "from 12th to 15th December",
            "make it the 16th",
        ],
    },
    "F2_flight_correction_dest": {
        "description": "flight correction: change destination to Pune",
        "utterances": [
            "flight from Delhi to Mumbai tomorrow for 2 people",
            "change destination to Pune",
        ],
    },
    "G1_new_year_rollover": {
        "description": "hotel: 28 to 2 January -> 2026-12-28 to 2027-01-02, nights=5",
        "utterances": [
            "hotel in Goa from 28 to 2 January",
        ],
    },
    "G2_week_duration": {
        "description": "hotel: for a week from December 20 -> nights=7, check_out=2026-12-27",
        "utterances": [
            "hotel in Goa for a week from December 20",
        ],
    },
    "G3_checkout_before_checkin": {
        "description": "hotel: check out on the 10th after Dec 12 -> validation error + spoken re-ask",
        "utterances": [
            "hotel in Goa from December 12",
            "check out on the 10th",
        ],
    },
    "H_language_stickiness": {
        "description": "language stickiness: 'hotel' alone in an English session stays eng",
        "utterances": [
            "I need a flight",
            "hotel",
        ],
    },
    "I_hotel_context_answers": {
        "description": "hotel flow with context answers -> summary -> yes",
        "utterances": [
            "I want a hotel",
            "Goa",
            "from 12th to 15th",
            "yes",
        ],
    },
    "J_hindi_hotel_bare_answers": {
        "description": "Hindi hotel flow with bare answers -> Hindi summary -> हाँ",
        "utterances": [
            "होटल बुक करना है",
            "गोवा",
            "20 दिसंबर से 23 दिसंबर तक",
            "हाँ",
        ],
    },
    "K_flight_noise_in_middle": {
        "description": "flight flow with filler noise in the middle",
        "utterances": [
            "flight to Mumbai",
            "um",
            "tomorrow from Delhi",
        ],
    },
    "L_early_ok_no_confirm": {
        "description": "early 'ok' before any summary does not confirm",
        "utterances": [
            "flight to Mumbai",
            "ok",
        ],
    },
    "T_form_hotel_open": {
        "description": "Outcome T: hotel in Goa opens form, city confirmed, check_in active, 1/3",
        "utterances": [
            "I need a hotel in Goa",
        ],
    },
    "U_form_hotel_range_complete": {
        "description": "Outcome U: range fills check_in+check_out, nights derived, 3/3 complete",
        "utterances": [
            "I need a hotel in Goa",
            "from 12th to 15th December",
        ],
    },
    "V_form_slot_edit_checkout": {
        "description": "Outcome V: slot_edit check_out=2026-12-16 derives nights=4, re-speaks summary, then 'yes' confirms",
        "utterances": [
            "I need a hotel in Goa",
            "from 12th to 15th December",
            {"type": "slot_edit", "slot": "check_out", "value": "2026-12-16"},
            "yes",
        ],
    },
    "W_form_domain_switch_cab": {
        "description": "Outcome W: flight -> actually book a cab marks pickup/dropoff inferred and pickup_time active",
        "utterances": [
            "flight from Delhi to Mumbai tomorrow",
            "actually book a cab",
        ],
    },
    "X_form_hindi_flow": {
        "description": "Outcome X: Hindi flow emits Hindi labels, title, and progress",
        "utterances": [
            "मुझे गोवा में होटल चाहिए",
            "20 दिसंबर से 23 दिसंबर तक",
        ],
    },
    "Y_form_invalid_edit_checkout": {
        "description": "Outcome Y: invalid slot_edit check_out before check_in produces form_error and keeps state",
        "utterances": [
            "I need a hotel in Goa",
            "from 12th to 15th December",
            {"type": "slot_edit", "slot": "check_out", "value": "2026-12-10"},
        ],
    },
}


def replay_utterances(
    utterances: Sequence[Any],
    session_id: str = "replay_session",
    verbose: bool = True,
    today: Optional[date] = date(2026, 12, 11),
) -> List[Dict[str, Any]]:
    """Run utterances or form slot_edit actions through Extractor/Validator -> ConversationState -> DialogueManager -> form_payload."""
    state = ConversationState(session_id=session_id)
    results: List[Dict[str, Any]] = []

    for idx, step in enumerate(utterances, start=1):
        eff_today = today or date(2026, 12, 11)
        form_error: Optional[Dict[str, Any]] = None
        extraction: Optional[ExtractionResult] = None
        update_result: Optional[StateUpdateResult] = None
        err_list: List[str] = []
        conflict_list: List[str] = []

        if isinstance(step, dict) and step.get("type") == "slot_edit":
            text = f"[slot_edit {step.get('slot')}={step.get('value')!r}]"
            slot_name = step.get("slot")
            raw_val = step.get("value")
            btype = state.booking_type or ""
            lang = state.language if state.language in ("eng", "hin", "spa") else "eng"
            schema = BOOKING_SLOT_SCHEMAS.get(btype, {})
            valid_slots = set(schema.get("required", []) + schema.get("optional", []))
            if not btype or slot_name not in valid_slots:
                form_error = {"type": "form_error", "slot": slot_name, "code": "unknown_slot", "message": localized_error_message("unknown_slot", lang)}
            else:
                snap_slots = dict(state.slots)
                snap_statuses = dict(state.slot_statuses)
                snap_confirmed = set(state.confirmed_slots)
                snap_derived = set(state.derived_slots)
                snap_summary = state.summary_presented_turn
                state.validation_errors.clear()
                ok = state.update_slot(
                    str(slot_name), raw_val, confirmed=True, verified=True, confidence=1.0, is_correction=True, today=eff_today, run_derive=True
                )
                if not ok:
                    verr = state.validation_errors[-1] if state.validation_errors else None
                    code = (verr.code if verr else None) or "invalid_value"
                    state.slots = snap_slots
                    state.slot_statuses = snap_statuses
                    state.confirmed_slots = snap_confirmed
                    state.derived_slots = snap_derived
                    state.summary_presented_turn = snap_summary
                    state.validation_errors.clear()
                    form_error = {"type": "form_error", "slot": slot_name, "code": code, "message": localized_error_message(code, lang, verr.reason if verr else None)}
                else:
                    if state.active_intent == "confirming":
                        state.active_intent = "booking"
                    state.turn_counter += 1
                    state.summary_presented_turn = None
                    state.last_turn_had_progress = True
                    state.last_update_result = None
            decision = DialogueManager.decide(state, today=eff_today)
            if decision.mode != "verbatim":
                decision.mode = "verbatim"
        else:
            text = str(step)
            extraction = IntentSlotExtractor.extract(text, state=state, today=eff_today)
            update_result = state.apply_extraction(extraction, today=eff_today)
            err_list = [
                f"{e.slot}={e.value!r} ({e.reason})"
                for e in state.validation_errors[-3:]
            ]
            conflict_list = [
                f"{c.conflict_type}:{c.slot}({c.existing_value!r} vs {c.incoming_value!r})"
                for c in state.conflicts
            ]
            decision = DialogueManager.decide(state, today=eff_today)

        f_state = form_payload(state, lang=state.language, today=eff_today)

        record = {
            "turn": idx,
            "utterance": text,
            "extraction": extraction,
            "update_result": update_result,
            "state_snapshot": state.to_dict(),
            "decision": decision,
            "form_state": f_state,
            "form_error": form_error,
        }
        results.append(record)

        if verbose:
            print(f"  Turn {idx}: {text!r}")
            if extraction is not None and update_result is not None:
                extracted_pairs = [(u.slot, u.value) for u in extraction.slot_updates]
                applied_pairs = list(update_result.applied_slots.items())
                print(
                    f"    extracted: intent={extraction.intent}, lang={extraction.language}, "
                    f"booking_type={extraction.booking_type}, slot_updates={extracted_pairs}"
                )
                print(
                    f"    state:     booking_type={state.booking_type}, applied={applied_pairs}, "
                    f"collected={state.get_collected_slots()}, missing={state.get_missing_slots()}"
                )
            else:
                print(
                    f"    state:     booking_type={state.booking_type}, "
                    f"collected={state.get_collected_slots()}, missing={state.get_missing_slots()}"
                )
            if form_error:
                print(f"    form_err:  {form_error}")
            if err_list:
                print(f"    val_errs:  {err_list}")
            if conflict_list:
                print(f"    conflicts: {conflict_list}")
            if f_state:
                f_summary = [
                    f"{f['slot']}[{f['label']}]={f['value']!r}({f['status']}"
                    + (",derived" if f["derived"] else "")
                    + (",ACTIVE" if f["active"] else "")
                    + ")"
                    for f in f_state["fields"]
                    if f["value"] is not None or f["active"]
                ]
                print(
                    f"    form_state: title={f_state['title']!r} seq={f_state['seq']} "
                    f"progress={f_state['progress']['done']}/{f_state['progress']['total']} "
                    f"complete={f_state['complete']} | fields={f_summary}"
                )
            else:
                print("    form_state: None")
            print(
                f"    decision:  action={decision.action}, target_slot={decision.target_slot}, "
                f"question={decision.question!r}"
            )

    return results


def main() -> None:
    for name, cfg in REPLAY_SCENARIOS.items():
        print(f"\n=== {name} ({cfg['description']}) ===")
        replay_utterances(cfg["utterances"], session_id=name, verbose=True)


if __name__ == "__main__":
    main()
