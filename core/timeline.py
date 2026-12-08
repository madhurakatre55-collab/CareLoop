"""Longitudinal recovery timeline builder and sorting helpers."""

from __future__ import annotations

from datetime import datetime
from typing import Any


def build_longitudinal_timeline(patient: dict[str, Any]) -> list[dict[str, Any]]:
    """Return patient recovery events sorted newest-first with normalized categories."""
    events = list(patient.get("timeline_events", []))
    return sorted(events, key=lambda e: e.get("timestamp", ""), reverse=True)


def append_timeline_event(
    patient: dict[str, Any],
    category: str,
    title: str,
    detail: str,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Append a structured recovery timeline entry to the patient record."""
    event = {
        "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M"),
        "category": category,
        "title": title,
        "detail": detail,
    }
    patient.setdefault("timeline_events", []).append(event)
    return event
