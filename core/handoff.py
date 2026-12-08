"""Doctor visit handoff brief generation and compact QR code encoding."""

from __future__ import annotations

import io
import json
import urllib.parse
from datetime import datetime
from typing import Any

import qrcode

from core.adherence import AdherenceSummary
from core.care_gaps import CareGap
from core.safety_engine import SafetyAlert
from core.triage import TriageResult


def build_handoff_brief(
    patient: dict[str, Any],
    adherence: AdherenceSummary,
    safety_alerts: list[SafetyAlert],
    triage: TriageResult,
    care_gaps: list[CareGap],
) -> dict[str, Any]:
    """Assemble structured clinical handoff brief for the reviewing clinician."""
    recent_symptoms = patient.get("symptom_logs", [])[-5:]
    active_meds = [
        {
            "clinical_name": m.get("clinical_name"),
            "clinical_regimen": m.get("clinical_regimen"),
            "source_doc": m.get("source_doc"),
            "flagged_hold": bool(m.get("flagged_hold", False)),
        }
        for m in patient.get("medications", [])
    ]
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "disclaimer": "AI-organized recovery brief for clinician review only. Not a diagnosis or autonomous order.",
        "patient_id": patient.get("patient_id"),
        "patient_name": patient.get("name"),
        "age_sex": f"{patient.get('age')}Y / {patient.get('sex')}",
        "discharge_date": patient.get("discharge_date"),
        "hospital": patient.get("hospital_name"),
        "clinical_summary": patient.get("primary_condition_clinical"),
        "risk_level": triage.risk_level.upper(),
        "triage_reasons": triage.reasons,
        "allergies": [f"{a.get('allergen')} ({a.get('reaction')})" for a in patient.get("allergies", [])],
        "adherence": {
            "today_pct": adherence.adherence_pct,
            "taken": adherence.taken_count,
            "missed": adherence.missed_count,
            "needs_help": adherence.needs_help_count,
            "pending": adherence.pending_count,
            "overdue_critical": [d["med_name"] for d in adherence.overdue_critical_doses],
        },
        "medications": active_meds,
        "safety_alerts": [
            {
                "severity": a.severity.upper(),
                "title": a.title,
                "explanation": a.explanation,
                "recommended_action": a.recommended_action,
            }
            for a in safety_alerts
        ],
        "recent_symptoms": [
            f"{s.get('timestamp')}: {s.get('label')} ({s.get('severity')}) — {s.get('notes', '')}"
            for s in recent_symptoms
        ],
        "recent_vitals": list(patient.get("vitals_logs", []))[-5:],
        "care_gaps": [f"[{g.priority.upper()}] {g.title}: {g.detail}" for g in care_gaps],
        "patient_caregiver_questions": list(patient.get("doctor_questions", [])),
        "clinician_drafts": list(patient.get("clinician_drafts", [])),
    }


def format_handoff_markdown(brief: dict[str, Any]) -> str:
    """Render concise clinical handoff brief as clean Markdown for export or quick reading."""
    lines = [
        f"# CareLoop Clinician Handoff Brief — {brief['patient_name']} ({brief['age_sex']})",
        f"> {brief['disclaimer']}",
        "",
        f"- **Generated:** {brief['generated_at']}",
        f"- **Discharge:** {brief['discharge_date']} | {brief['hospital']}",
        f"- **Clinical Context:** {brief['clinical_summary']}",
        f"- **Recovery Risk Tier:** {brief['risk_level']}",
        f"- **Known Allergies:** {', '.join(brief['allergies']) or 'None recorded'}",
        "",
        "## Medication Adherence Snapshot",
        f"- **Today's Confirmed Adherence:** {brief['adherence']['today_pct']:.0f}% "
        f"({brief['adherence']['taken']} taken, {brief['adherence']['missed']} missed, "
        f"{brief['adherence']['needs_help']} needs help, {brief['adherence']['pending']} pending)",
    ]
    if brief["adherence"]["overdue_critical"]:
        lines.append(f"- **Overdue Critical Doses:** {', '.join(brief['adherence']['overdue_critical'])}")

    lines.extend(["", "## Reconciled Medication List"])
    for m in brief["medications"]:
        flag = " **[HOLD FOR REVIEW]**" if m["flagged_hold"] else ""
        lines.append(f"- {m['clinical_name']} — {m['clinical_regimen']} _(Source: {m['source_doc']})_ {flag}")

    lines.extend(["", "## Safety Alerts for Human Review"])
    if brief["safety_alerts"]:
        for a in brief["safety_alerts"]:
            lines.append(f"- **[{a['severity']}] {a['title']}**: {a['explanation']} -> _{a['recommended_action']}_")
    else:
        lines.append("- No medication or allergy conflicts detected.")

    lines.extend(["", "## Recent Symptoms"])
    for sym in brief["recent_symptoms"] or ["No symptoms logged."]:
        lines.append(f"- {sym}")

    if brief.get("recent_vitals"):
        lines.extend(["", "## Home Vitals"])
        for v in brief["recent_vitals"]:
            lines.append(
                f"- {v.get('timestamp')}: BP {v.get('bp') or '—'}, Sugar {v.get('sugar') or '—'}, "
                f"Temp {v.get('temp') or '—'}, SpO2 {v.get('spo2') or '—'}"
            )

    lines.extend(["", "## Open Care Gaps"])
    for gap in brief["care_gaps"] or ["No open care gaps."]:
        lines.append(f"- {gap}")

    lines.extend(["", "## Patient & Caregiver Questions for Visit"])
    for q in brief["patient_caregiver_questions"] or ["None added yet."]:
        lines.append(f"- {q}")

    return "\n".join(lines)


def build_compact_handoff_payload(brief: dict[str, Any]) -> tuple[str, str]:
    """
    Create a compact JSON summary (suitable for QR encoding) and a shareable query-link fragment.
    """
    compact = {
        "app": "CareLoop",
        "pt": brief["patient_name"],
        "age_sex": brief["age_sex"],
        "risk": brief["risk_level"],
        "adh_pct": brief["adherence"]["today_pct"],
        "allergies": brief["allergies"],
        "alerts": [a["title"] for a in brief["safety_alerts"]],
        "gaps": len(brief["care_gaps"]),
        "questions": brief["patient_caregiver_questions"][:3],
        "gen": brief["generated_at"],
    }
    compact_json = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    encoded = urllib.parse.quote(compact_json)
    pid = urllib.parse.quote(str(brief.get("patient_id", "")))
    share_link = f"?active_role=Doctor+view&active_patient_id={pid}&handoff={encoded[:400]}"
    return compact_json, share_link


def generate_handoff_qr_bytes(payload_text: str) -> bytes:
    """Render a high-contrast PNG QR code for the compact handoff summary."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(payload_text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#102A43", back_color="#FFFFFF")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
