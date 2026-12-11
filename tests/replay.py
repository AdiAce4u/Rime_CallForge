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
from backend.extraction import ExtractionResult, IntentSlotExtractor  # noqa: E402
from backend.state_validator import StateUpdateResult  # noqa: E402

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
}


def replay_utterances(
    utterances: Sequence[str],
    session_id: str = "replay_session",
    verbose: bool = True,
    today: Optional[date] = date(2026, 12, 11),
) -> List[Dict[str, Any]]:
    """Run utterances through IntentSlotExtractor -> ConversationState -> DialogueManager."""
    state = ConversationState(session_id=session_id)
    results: List[Dict[str, Any]] = []

    for idx, text in enumerate(utterances, start=1):
        extraction: ExtractionResult = IntentSlotExtractor.extract(text, state=state, today=today)
        update_result: StateUpdateResult = state.apply_extraction(extraction, today=today)
        err_list = [
            f"{e.slot}={e.value!r} ({e.reason})"
            for e in state.validation_errors[-3:]
        ]
        conflict_list = [
            f"{c.conflict_type}:{c.slot}({c.existing_value!r} vs {c.incoming_value!r})"
            for c in state.conflicts
        ]
        decision: DialogueDecision = DialogueManager.decide(state, today=today)

        record = {
            "turn": idx,
            "utterance": text,
            "extraction": extraction,
            "update_result": update_result,
            "state_snapshot": state.to_dict(),
            "decision": decision,
        }
        results.append(record)

        if verbose:
            extracted_pairs = [(u.slot, u.value) for u in extraction.slot_updates]
            applied_pairs = list(update_result.applied_slots.items())
            print(f"  Turn {idx}: {text!r}")
            print(
                f"    extracted: intent={extraction.intent}, lang={extraction.language}, "
                f"booking_type={extraction.booking_type}, slot_updates={extracted_pairs}"
            )
            print(
                f"    state:     booking_type={state.booking_type}, applied={applied_pairs}, "
                f"collected={state.get_collected_slots()}, missing={state.get_missing_slots()}"
            )
            if err_list:
                print(f"    val_errs:  {err_list}")
            if conflict_list:
                print(f"    conflicts: {conflict_list}")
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
