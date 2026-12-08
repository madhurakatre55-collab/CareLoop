"""Transparent symptom and recovery risk triage engine (Green / Yellow / Red)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.adherence import AdherenceSummary
from core.safety_engine import SafetyAlert


@dataclass
class TriageResult:
    """Non-diagnostic urgency assessment used to prepare human escalation drafts."""

    risk_level: str  # "green" | "yellow" | "red"
    reasons: list[str] = field(default_factory=list)
    recommended_human_action: str = ""
    escalation_draft_needed: bool = False
    emergency_notice: str = ""


def assess_recovery_risk(
    patient: dict[str, Any],
    rules: dict[str, Any],
    safety_alerts: list[SafetyAlert],
    adherence: AdherenceSummary,
) -> TriageResult:
    """
    Determine Green / Yellow / Red recovery status using transparent rules.

    Never diagnoses or prescribes; only flags urgency for human clinician or emergency contact.
    """
    red_codes = {c.lower() for c in rules.get("symptom_red_flags", [])}
    yellow_codes = {c.lower() for c in rules.get("symptom_yellow_flags", [])}
    thresholds = rules.get("thresholds", {})
    repeat_cutoff = int(thresholds.get("repeated_yellow_symptom_count", 2))
    adherence_caution = float(thresholds.get("adherence_caution_percent", 80))

    symptoms = patient.get("symptom_logs", [])
    red_hits: list[str] = []
    yellow_counts: dict[str, int] = {}
    severe_symptom_hits: list[str] = []

    for sym in symptoms:
        code = (sym.get("code") or "").strip().lower()
        sev = (sym.get("severity") or "mild").strip().lower()
        label = sym.get("label") or code
        if code in red_codes:
            red_hits.append(label)
        elif code in yellow_codes or sev == "moderate":
            yellow_counts[code or label] = yellow_counts.get(code or label, 0) + 1
        if sev == "severe":
            severe_symptom_hits.append(label)

    reasons: list[str] = []

    # Red criteria: any red-flag emergency symptom or severe symptom
    if red_hits or severe_symptom_hits:
        all_urgent = sorted(set(red_hits + severe_symptom_hits))
        reasons.append(f"Urgent warning symptom reported: {', '.join(all_urgent)}.")
        if any(a.severity == "high" for a in safety_alerts):
            reasons.append("High-priority medication/allergy conflict also awaits human review.")
        return TriageResult(
            risk_level="red",
            reasons=reasons,
            recommended_human_action=(
                "Seek immediate medical attention or call emergency services (108 / 112 / local ER) right now. "
                "Do not wait for routine clinic hours."
            ),
            escalation_draft_needed=True,
            emergency_notice=(
                "Urgent symptom reported. CareLoop is not an emergency service — call 108 / 112 or go to the nearest emergency department immediately."
            ),
        )

    # Yellow criteria: high-priority allergy/interaction alert, repeated caution symptoms,
    # missed critical doses, or low adherence.
    high_alerts = [a for a in safety_alerts if a.severity == "high"]
    medium_alerts = [a for a in safety_alerts if a.severity == "medium"]
    repeated_yellow = [k for k, cnt in yellow_counts.items() if cnt >= repeat_cutoff]

    if high_alerts:
        reasons.append(
            f"{len(high_alerts)} high-priority medication/allergy alert(s) awaiting doctor or pharmacist review."
        )
    if medium_alerts:
        reasons.append(f"{len(medium_alerts)} medication caution flag(s) detected.")
    if repeated_yellow:
        pretty = ", ".join(s.replace("_", " ") for s in repeated_yellow)
        reasons.append(f"Caution symptom reported {repeat_cutoff}+ times: {pretty}.")
    elif yellow_counts:
        pretty = ", ".join(s.replace("_", " ") for s in yellow_counts.keys())
        reasons.append(f"Caution symptom logged: {pretty}.")
    if adherence.overdue_critical_doses:
        names = ", ".join(d["med_name"] for d in adherence.overdue_critical_doses)
        reasons.append(f"Missed or unconfirmed critical dose(s): {names}.")
    elif adherence.adherence_pct < adherence_caution:
        reasons.append(f"Today's adherence ({adherence.adherence_pct:.0f}%) is below {adherence_caution:.0f}% target.")

    if reasons:
        return TriageResult(
            risk_level="yellow",
            reasons=reasons,
            recommended_human_action=(
                "Clinician escalation draft prepared. Contact your care team or clinic today for human guidance before any medicine changes."
            ),
            escalation_draft_needed=bool(high_alerts or repeated_yellow or adherence.overdue_critical_doses),
        )

    return TriageResult(
        risk_level="green",
        reasons=["All confirmed medicines, symptom logs, and safety checks are currently on track."],
        recommended_human_action="Continue following your home recovery plan and attend scheduled follow-ups.",
        escalation_draft_needed=False,
    )
