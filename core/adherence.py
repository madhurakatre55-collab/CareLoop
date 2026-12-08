"""Medication adherence tracking and dose confirmation helpers with RBAC & input sanitization."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from core.authz import ActorContext, authorize_action, is_strict_auth_mode
from core.validation import sanitize_plain_text


@dataclass
class AdherenceSummary:
    """Daily adherence metrics across scheduled doses."""

    total_doses: int
    taken_count: int
    missed_count: int
    pending_count: int
    needs_help_count: int
    adherence_pct: float
    overdue_critical_doses: list[dict[str, Any]] = field(default_factory=list)


def compute_adherence_summary(patient: dict[str, Any]) -> AdherenceSummary:
    """Compute today's adherence percentages and highlight overdue critical doses."""
    schedule = patient.get("dose_schedule", [])
    meds_by_id = {m["med_id"]: m for m in patient.get("medications", [])}

    taken = sum(1 for d in schedule if d.get("status") == "taken")
    missed = sum(1 for d in schedule if d.get("status") == "missed")
    pending = sum(1 for d in schedule if d.get("status") == "pending")
    needs_help = sum(1 for d in schedule if d.get("status") == "needs_help")

    decided = taken + missed + needs_help
    pct = round((taken / decided) * 100.0, 1) if decided > 0 else 100.0

    overdue_critical: list[dict[str, Any]] = []
    for d in schedule:
        if d.get("status") in {"missed", "needs_help"}:
            med = meds_by_id.get(d.get("med_id", ""), {})
            if med.get("critical", False):
                overdue_critical.append(
                    {
                        "dose_id": d["dose_id"],
                        "med_name": med.get("clinical_name", d.get("med_id")),
                        "slot_label": d.get("slot_label", ""),
                        "status": d.get("status"),
                        "note": d.get("note", ""),
                    }
                )

    return AdherenceSummary(
        total_doses=len(schedule),
        taken_count=taken,
        missed_count=missed,
        pending_count=pending,
        needs_help_count=needs_help,
        adherence_pct=pct,
        overdue_critical_doses=overdue_critical,
    )


def update_dose_status(
    patient: dict[str, Any],
    dose_id: str,
    new_status: str,
    actor_role: str = "patient",
    note: str = "",
    timestamp: str | None = None,
    actor: ActorContext | None = None,
) -> dict[str, Any] | None:
    """Update a scheduled dose status after checking role authorization and sanitizing notes."""
    if new_status not in {"taken", "missed", "needs_help", "pending"}:
        raise ValueError(f"Invalid dose status '{new_status}'.")

    if actor is not None or is_strict_auth_mode():
        cap = "confirm_own_doses" if isinstance(actor, ActorContext) and actor.role_key == "patient" else "log_doses_for_patient"
        authorize_action(actor, patient, cap)

    safe_note = sanitize_plain_text(note, max_len=200) if note else ""
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M")
    meds_by_id = {m["med_id"]: m for m in patient.get("medications", [])}
    updated_dose = None

    for dose in patient.get("dose_schedule", []):
        if dose.get("dose_id") == dose_id:
            dose["status"] = new_status
            dose["confirmed_by"] = actor_role
            dose["confirmed_at"] = ts
            if safe_note:
                dose["note"] = safe_note
            updated_dose = dose
            break

    if not updated_dose:
        return None

    summary = compute_adherence_summary(patient)
    history = patient.setdefault("adherence_history", [])
    if history:
        history[-1]["adherence_pct"] = round(summary.adherence_pct)

    med_name = meds_by_id.get(updated_dose.get("med_id", ""), {}).get("clinical_name", updated_dose.get("med_id"))
    patient.setdefault("timeline_events", []).append(
        {
            "timestamp": ts,
            "category": "adherence",
            "title": f"{med_name} marked '{new_status}' ({updated_dose.get('slot_label', '')})",
            "detail": f"Confirmed by {actor_role}." + (f" Note: {safe_note}" if safe_note else ""),
        }
    )
    return updated_dose
