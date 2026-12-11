"""
Extraction Evaluation Harness (Phase 4E).

Runs labelled utterances in `tests/data/utterances.jsonl` across three modes:
  --mode regex         (default, zero network, offline)
  --mode hybrid-mock   (uses row mock_llm proposals through extract_hybrid + SlotValidator)
  --mode hybrid-live   (calls real Groq via extract_hybrid when GROQ_API_KEY is set)

Reports per-slot precision/recall, per-language accuracy, and failure diagnostics.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from datetime import date, datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from backend.config import GROQ_API_KEY  # noqa: E402
from backend.conversation_state import ConversationState  # noqa: E402
from backend.extraction import IntentSlotExtractor  # noqa: E402
from backend.llm_extract import extract_hybrid  # noqa: E402

FROZEN_TODAY = date(2026, 12, 11)
FROZEN_NOW = datetime(2026, 12, 11, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
DEFAULT_DATASET = ROOT_DIR / "tests" / "data" / "utterances.jsonl"


def _norm_val(v: Any) -> Any:
    if isinstance(v, str):
        return v.strip().lower()
    return v


def load_rows(path: Path = DEFAULT_DATASET) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


async def evaluate_dataset(
    mode: str = "regex",
    dataset_path: Path = DEFAULT_DATASET,
) -> Dict[str, Any]:
    rows = load_rows(dataset_path)

    tp_by_slot: Dict[str, int] = defaultdict(int)
    fp_by_slot: Dict[str, int] = defaultdict(int)
    fn_by_slot: Dict[str, int] = defaultdict(int)
    lang_total: Dict[str, int] = defaultdict(int)
    lang_exact: Dict[str, int] = defaultdict(int)
    failures: List[Dict[str, Any]] = []

    for row in rows:
        st = ConversationState(session_id=f"eval_{row['id']}", tz="Asia/Kolkata")
        setup = row.get("state") or {}
        if setup.get("booking_type"):
            st.set_booking_type(setup["booking_type"], today=FROZEN_TODAY)
        for k, v in (setup.get("known") or {}).items():
            st.update_slot(k, v, confirmed=True, today=FROZEN_TODAY, run_derive=True)
        st.last_question_slot = setup.get("pending")
        st.language = row.get("lang", "eng")
        st.turn_counter = 1

        utterance = row["utterance"]
        if mode == "regex":
            ext = IntentSlotExtractor.extract(utterance, state=st, today=FROZEN_TODAY, now=FROZEN_NOW)
        elif mode == "hybrid-mock":
            mock_payload = row.get("mock_llm") or {
                "booking_type": None,
                "slots": {},
                "is_correction": False,
                "is_confirmation": False,
            }

            async def _mock_call(messages, **kwargs):
                return json.dumps(mock_payload, ensure_ascii=False)

            ext, _ = await extract_hybrid(st, utterance, today=FROZEN_TODAY, now=FROZEN_NOW, llm_call_fn=_mock_call)
        elif mode == "hybrid-live":
            if not GROQ_API_KEY:
                raise RuntimeError("GROQ_API_KEY is required for --mode hybrid-live")
            ext, _ = await extract_hybrid(st, utterance, today=FROZEN_TODAY, now=FROZEN_NOW)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        predicted = {u.slot: u.value for u in ext.slot_updates}
        expected = dict(row.get("expected") or {})

        lang = row.get("lang", "eng")
        lang_total[lang] += 1

        row_ok = True
        all_keys = set(predicted.keys()) | set(expected.keys())
        for slot in all_keys:
            has_p = slot in predicted
            has_e = slot in expected
            if has_p and has_e and _norm_val(predicted[slot]) == _norm_val(expected[slot]):
                tp_by_slot[slot] += 1
            else:
                row_ok = False
                if has_p and not has_e:
                    fp_by_slot[slot] += 1
                elif has_e and not has_p:
                    fn_by_slot[slot] += 1
                else:
                    # Value mismatch counts as both FP and FN for precision/recall clarity
                    fp_by_slot[slot] += 1
                    fn_by_slot[slot] += 1

        if row_ok:
            lang_exact[lang] += 1
        else:
            failures.append({
                "id": row["id"],
                "cat": row.get("cat"),
                "lang": lang,
                "utterance": utterance,
                "expected": expected,
                "predicted": predicted,
            })

    total_tp = sum(tp_by_slot.values())
    total_fp = sum(fp_by_slot.values())
    total_fn = sum(fn_by_slot.values())
    overall_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 1.0
    overall_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 1.0

    per_slot: Dict[str, Dict[str, Any]] = {}
    for slot in sorted(set(tp_by_slot) | set(fp_by_slot) | set(fn_by_slot)):
        tp = tp_by_slot[slot]
        fp = fp_by_slot[slot]
        fn = fn_by_slot[slot]
        per_slot[slot] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(tp / (tp + fp), 3) if (tp + fp) else 1.0,
            "recall": round(tp / (tp + fn), 3) if (tp + fn) else 1.0,
        }

    per_lang = {
        lg: {
            "exact": lang_exact[lg],
            "total": lang_total[lg],
            "accuracy": round(lang_exact[lg] / lang_total[lg], 3) if lang_total[lg] else 1.0,
        }
        for lg in sorted(lang_total)
    }

    return {
        "mode": mode,
        "rows": len(rows),
        "exact_rows": sum(lang_exact.values()),
        "exact_accuracy": round(sum(lang_exact.values()) / len(rows), 3) if rows else 1.0,
        "overall_precision": round(overall_p, 3),
        "overall_recall": round(overall_r, 3),
        "per_slot": per_slot,
        "per_lang": per_lang,
        "failures": failures,
    }


def print_report(rep: Dict[str, Any]) -> None:
    print(f"=== Extraction Eval ({rep['mode']}) ===")
    print(
        f"Rows: {rep['exact_rows']}/{rep['rows']} exact ({rep['exact_accuracy']:.1%}) | "
        f"Slot Precision={rep['overall_precision']:.3f}, Recall={rep['overall_recall']:.3f}"
    )
    print("Per-Language Accuracy:")
    for lg, stats in rep["per_lang"].items():
        print(f"  {lg}: {stats['exact']}/{stats['total']} ({stats['accuracy']:.1%})")
    print("Per-Slot Precision / Recall:")
    for slot, stats in rep["per_slot"].items():
        print(
            f"  {slot:14s} P={stats['precision']:.3f} R={stats['recall']:.3f} "
            f"(tp={stats['tp']}, fp={stats['fp']}, fn={stats['fn']})"
        )
    print(f"Failures ({len(rep['failures'])}):")
    for f in rep["failures"]:
        print(
            f"  [{f['id']}/{f['cat']}/{f['lang']}] {f['utterance']!r} "
            f"-> expected={f['expected']} vs got={f['predicted']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Saarthi Extraction Eval Harness")
    parser.add_argument("--mode", choices=["regex", "hybrid-mock", "hybrid-live"], default="regex")
    args = parser.parse_args()
    rep = asyncio.run(evaluate_dataset(mode=args.mode))
    print_report(rep)


if __name__ == "__main__":
    main()
