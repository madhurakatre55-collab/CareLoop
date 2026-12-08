"""Care-gap detection for overdue follow-ups, missing lab reports, and unverified medicines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.adherence import AdherenceSummary


@dataclass
class CareGap:
    """Actionable care gap requiring patient, caregiver, or clinician coordination."""

    gap_id: str
    gap_type: str  # "unbooked_followup" | "missing_lab" | "unverified_med" | "missed_dose" | "pending_clinician_review"
    priority: str  # "high" | "medium" | "low"
    title: str
    detail: str
    owner: str  # "caregiver" | "patient" | "doctor"
    action_checklist: list[str] = field(default_factory=list)


def detect_care_gaps(
    patient: dict[str, Any],
    rules: dict[str, Any],
    adherence: AdherenceSummary,
) -> list[CareGap]:
    """Scan follow-ups, labs, flagged medications, missed doses, and clinician drafts."""
    gaps: list[CareGap] = []
    warn_days = int(rules.get("thresholds", {}).get("followup_booking_warning_days", 4))

    # 1. Unbooked follow-ups soon
    for fu in patient.get("followups", []):
        days = int(fu.get("days_remaining", 99))
        if not fu.get("booked", False) and days <= warn_days:
            gaps.append(
                CareGap(
                    gap_id=f"gap_fu_{fu['followup_id']}",
                    gap_type="unbooked_followup",
                    priority="high" if days <= 3 else "medium",
                    title=f"Follow-up in {days} day(s) is not booked: {fu.get('specialty', 'Clinic visit')}",
                    detail=f"Due on {fu.get('due_date', 'soon')} with {fu.get('clinician', 'clinic')}. Slot not yet confirmed.",
                    owner="caregiver",
                    action_checklist=list(fu.get("prep_checklist", [])),
                )
            )

    # 2. Missing lab reports
    for lab in patient.get("lab_orders", []):
        if lab.get("status") == "missing":
            gaps.append(
                CareGap(
                    gap_id=f"gap_lab_{lab['lab_id']}",
                    gap_type="missing_lab",
                    priority="high",
                    title=f"Missing lab report: {lab.get('test_name', 'Blood test')}",
                    detail=lab.get("summary") or f"Due by {lab.get('due_date', 'next visit')}. Upload requested from patient/caregiver.",
                    owner="patient",
                    action_checklist=[
                        "Upload PDF or photo of completed lab report in 'Upload records'",
                        "Share printed copy with doctor if results were collected offline",
                    ],
                )
            )

    # 3. Unverified / flagged-hold medications
    for med in patient.get("medications", []):
        if med.get("flagged_hold"):
            gaps.append(
                CareGap(
                    gap_id=f"gap_med_{med['med_id']}",
                    gap_type="unverified_med",
                    priority="high",
                    title=f"Medication awaiting doctor confirmation: {med.get('clinical_name')}",
                    detail=f"Flagged from {med.get('source_doc', 'external note')}. Requires human prescriber/pharmacist verification.",
                    owner="doctor",
                    action_checklist=[
                        "Do not alter or self-start; confirm with prescribing clinician",
                    ],
                )
            )

    # 4. Missed / help-needed critical doses
    for d in adherence.overdue_critical_doses:
        gaps.append(
            CareGap(
                gap_id=f"gap_dose_{d['dose_id']}",
                gap_type="missed_dose",
                priority="high",
                title=f"Unconfirmed critical dose: {d['med_name']} ({d['slot_label']})",
                detail=d.get("note") or "Caregiver follow-up check needed before next scheduled dose.",
                owner="caregiver",
                action_checklist=[
                    "Check gently with patient whether tablet was taken",
                    "Confirm in Caregiver View or mark 'Needs help' if side effects occurred",
                ],
            )
        )

    # 5. Unreviewed clinician drafts
    pending_drafts = [d for d in patient.get("clinician_drafts", []) if d.get("status") == "pending_review"]
    if pending_drafts:
        gaps.append(
            CareGap(
                gap_id="gap_clinician_drafts",
                gap_type="pending_clinician_review",
                priority="medium",
                title=f"{len(pending_drafts)} AI-prepared safety/escalation draft(s) awaiting doctor review",
                detail="Clinician review needed in Doctor View before any clinical decision.",
                owner="doctor",
                action_checklist=["Review flagged alerts and approve or hold escalation note in Doctor View"],
            )
        )

    return gaps
