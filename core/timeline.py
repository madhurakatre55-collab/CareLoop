"""Longitudinal recovery timeline builder with RBAC scoping and raw-document privacy filtering."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from core.authz import ActorContext, authorize_action, is_strict_auth_mode


def build_longitudinal_timeline(
    patient: dict[str, Any],
    *,
    actor: ActorContext | None = None,
) -> list[dict[str, Any]]:
    """Return patient recovery events sorted newest-first after verifying role authorization."""
    if actor is not None or is_strict_auth_mode():
        cap = "view_own_timeline"
        if isinstance(actor, ActorContext):
            if actor.role_key == "doctor":
                cap = "view_clinical_handoff"
            elif actor.role_key == "caregiver":
                cap = "view_care_tasks"
        authorize_action(actor, patient, cap)

    events = list(patient.get("timeline_events", []))
    raw_shared_doc = bool(patient.get("sharing_permissions", {}).get("share_raw_docs_with_doctor", False))
    if isinstance(actor, ActorContext) and actor.role_key == "doctor" and not raw_shared_doc:
        filtered: list[dict[str, Any]] = []
        for ev in events:
            item = dict(ev)
            if item.get("category") == "document":
                item["title"] = "Medical record validated"
                item["detail"] = "Structured recovery items extracted (raw document withheld by patient)."
            filtered.append(item)
        events = filtered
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
