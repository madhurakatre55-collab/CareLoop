"""Local rule-based roadmap helpers: appointments, refills, snapshots, and audit exports."""

from __future__ import annotations

from datetime import datetime
from typing import Any


def build_ics_calendar(patient: dict[str, Any]) -> str:
    """Build an .ics appointment calendar from booked and unbooked follow-ups."""
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//CareLoop//Recovery Calendar//EN"]
    for followup in patient.get("followups", []):
        due_date = str(followup.get("due_date", "")).replace("-", "")
        if len(due_date) != 8:
            continue
        title = str(followup.get("specialty", "CareLoop follow-up")).replace("\\", "\\\\").replace("\n", " ")
        clinician = str(followup.get("clinician", "")).replace("\\", "\\\\")
        lines.extend([
            "BEGIN:VEVENT",
            f"UID:{followup.get('followup_id', due_date)}@careloop.local",
            f"DTSTART;VALUE=DATE:{due_date}",
            f"DTEND;VALUE=DATE:{due_date}",
            f"SUMMARY:{title}",
            f"DESCRIPTION:Human review: confirm this appointment with {clinician}.",
            "STATUS:CONFIRMED" if followup.get("booked") else "STATUS:TENTATIVE",
            "END:VEVENT",
        ])
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def build_refill_review(patient: dict[str, Any]) -> list[dict[str, str]]:
    """List medicines for pharmacist review without inventing refill dates or changing doses."""
    return [
        {
            "med_id": str(med.get("med_id", "")),
            "name": str(med.get("clinical_name", "Medicine")),
            "regimen": str(med.get("clinical_regimen", "Review current instructions")),
            "action": "Request pharmacist review",
        }
        for med in patient.get("medications", [])
    ]


def build_readmission_snapshot(patient: dict[str, Any], cycle: Any) -> dict[str, Any]:
    """Summarize existing rule-based risk signals; this is not a prediction or diagnosis."""
    sentinel = getattr(cycle, "sentinel", None)
    adherence = getattr(sentinel, "adherence", None)
    triage = getattr(sentinel, "triage", None)
    care_gaps = getattr(sentinel, "care_gaps", [])
    safety_alerts = getattr(sentinel, "safety_alerts", [])
    missed_count = int(getattr(adherence, "missed_count", 0) or 0)
    return {
        "risk_level": str(getattr(triage, "risk_level", "unknown")),
        "adherence_pct": float(getattr(adherence, "adherence_pct", 0.0) or 0.0),
        "missed_doses": missed_count,
        "open_care_gaps": len(care_gaps),
        "safety_alerts": len(safety_alerts),
        "unbooked_followups": sum(1 for f in patient.get("followups", []) if not f.get("booked", False)),
        "disclaimer": "A transparent recovery summary, not a readmission prediction.",
    }


def build_audit_text(patient: dict[str, Any]) -> str:
    """Export timeline, notifications, and handoff actions as readable session audit text."""
    lines = ["CareLoop Session Audit", "Generated: " + datetime.now().strftime("%Y-%m-%d %H:%M"), ""]
    timeline = patient.get("timeline_events", [])
    if timeline:
        lines.append("Timeline")
        for event in timeline[-100:]:
            lines.append(f"- {event.get('timestamp', '')}: {event.get('title', '')} - {event.get('detail', '')}")
    else:
        lines.append("Timeline: no events recorded")
    lines.extend(["", "Safety: no diagnosis or dose change is made by CareLoop.", "Emergency: 108 / 112 / 911"])
    return "\n".join(lines)
