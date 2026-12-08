"""Generate short rule-based questions for the next clinical visit."""

from __future__ import annotations

from typing import Any


def generate_pre_visit_questions(
    patient: dict[str, Any],
    safety_alerts: list[Any] | None = None,
    care_gaps: list[Any] | None = None,
) -> list[str]:
    """Generate up to five human-review questions from unresolved flags and missed doses."""
    questions: list[str] = []

    for alert in safety_alerts or []:
        if isinstance(alert, dict):
            severity = str(alert.get("severity", "")).lower()
            title = str(alert.get("title", "safety flag") or "safety flag")
            review_required = alert.get("requires_human_review", True)
        else:
            severity = str(getattr(alert, "severity", "")).lower()
            title = str(getattr(alert, "title", "safety flag") or "safety flag")
            review_required = getattr(alert, "requires_human_review", False)
        if severity == "high" or review_required:
            questions.append(f"Should we review this safety flag: {title}?")

    for gap in care_gaps or []:
        if getattr(gap, "gap_type", "") == "missed_dose":
            title = str(getattr(gap, "title", "a missed dose") or "a missed dose")
            questions.append(f"What should I do about {title.lower()}?")

    for dose in patient.get("dose_schedule", []):
        if dose.get("status") in {"missed", "needs_help"}:
            med_name = str(dose.get("med_name", "this medicine") or "this medicine")
            questions.append(f"How should I handle the missed or uncertain dose of {med_name}?")

    # Preserve order and remove duplicate questions.
    unique: list[str] = []
    for question in questions:
        if question not in unique:
            unique.append(question)
        if len(unique) == 5:
            break
    return unique
