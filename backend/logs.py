"""
In-memory service telemetry and audit log store.
"""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any, Dict, List, Optional

service_logs: List[Dict[str, Any]] = []


def record_log(
    log_type: str,
    action: str,
    user_input: str,
    agent_output: str,
    latency: Dict[str, float],
    status_str: str = "SUCCESS",
    details: Optional[Dict[str, Any]] = None,
) -> None:
    """Insert a completed turn or synthesis event at the front of the log store (capped at 500)."""
    log_entry = {
        "id": f"log_{int(time.time() * 1000)}_{len(service_logs) + 1}",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "type": log_type,
        "action": action,
        "input": user_input,
        "output": agent_output,
        "latency_ms": latency.get("total_ms", 0.0),
        "latency_breakdown": latency,
        "status": status_str,
        "details": details or {},
    }
    service_logs.insert(0, log_entry)
    if len(service_logs) > 500:
        service_logs.pop()


def get_log_summary(filter_type: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
    """Return filtered service logs and real aggregate latency statistics."""
    filtered = service_logs
    if filter_type and filter_type != "all":
        filtered = [entry for entry in service_logs if entry["type"].lower() == filter_type.lower()]

    total = len(service_logs)
    if total > 0:
        avg_lat = round(sum(entry["latency_ms"] for entry in service_logs) / total, 1)
        stt_vals = [e["latency_breakdown"].get("stt_ms", 0) for e in service_logs if e["latency_breakdown"].get("stt_ms", 0) > 0]
        llm_vals = [e["latency_breakdown"].get("llm_ms", 0) for e in service_logs if e["latency_breakdown"].get("llm_ms", 0) > 0]
        tts_vals = [e["latency_breakdown"].get("tts_ms", 0) for e in service_logs if e["latency_breakdown"].get("tts_ms", 0) > 0]

        avg_stt = round(sum(stt_vals) / len(stt_vals), 1) if stt_vals else 0.0
        avg_llm = round(sum(llm_vals) / len(llm_vals), 1) if llm_vals else 0.0
        avg_tts = round(sum(tts_vals) / len(tts_vals), 1) if tts_vals else 0.0
    else:
        avg_lat = 0.0
        avg_stt = 0.0
        avg_llm = 0.0
        avg_tts = 0.0

    return {
        "logs": filtered[:limit],
        "stats": {
            "total_requests": total,
            "avg_latency_ms": avg_lat,
            "avg_stt_ms": avg_stt,
            "avg_llm_ms": avg_llm,
            "avg_tts_ms": avg_tts,
        },
    }
