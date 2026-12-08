"""Doctor visit handoff brief generation, sanitization, and non-PHI QR/token linking."""

from __future__ import annotations

import io
import json
import secrets
from datetime import datetime
from typing import Any

import qrcode

from core.adherence import AdherenceSummary
from core.care_gaps import CareGap
from core.safety_engine import SafetyAlert
from core.triage import TriageResult
from core.validation import sanitize_markdown_text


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
            "clinical_name": sanitize_markdown_text(m.get("clinical_name", ""), 120),
            "clinical_regimen": sanitize_markdown_text(m.get("clinical_regimen", ""), 160),
            "source_doc": sanitize_markdown_text(m.get("source_doc", ""), 120),
            "flagged_hold": bool(m.get("flagged_hold", False)),
        }
        for m in patient.get("medications", [])
    ]
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "disclaimer": "AI-organized recovery brief for clinician review only. Not a diagnosis or autonomous order.",
        "patient_id": patient.get("patient_id"),
        "patient_name": sanitize_markdown_text(patient.get("name", ""), 100),
        "age_sex": f"{patient.get('age')}Y / {patient.get('sex')}",
        "discharge_date": patient.get("discharge_date"),
        "hospital": sanitize_markdown_text(patient.get("hospital_name", ""), 140),
        "clinical_summary": sanitize_markdown_text(patient.get("primary_condition_clinical", ""), 260),
        "risk_level": triage.risk_level.upper(),
        "triage_reasons": [sanitize_markdown_text(r, 200) for r in triage.reasons],
        "allergies": [
            sanitize_markdown_text(f"{a.get('allergen')} ({a.get('reaction')})", 180)
            for a in patient.get("allergies", [])
        ],
        "adherence": {
            "today_pct": adherence.adherence_pct,
            "taken": adherence.taken_count,
            "missed": adherence.missed_count,
            "needs_help": adherence.needs_help_count,
            "pending": adherence.pending_count,
            "overdue_critical": [sanitize_markdown_text(d["med_name"], 120) for d in adherence.overdue_critical_doses],
        },
        "medications": active_meds,
        "safety_alerts": [
            {
                "severity": a.severity.upper(),
                "title": sanitize_markdown_text(a.title, 160),
                "explanation": sanitize_markdown_text(a.explanation, 260),
                "recommended_action": sanitize_markdown_text(a.recommended_action, 240),
            }
            for a in safety_alerts
        ],
        "recent_symptoms": [
            sanitize_markdown_text(
                f"{s.get('timestamp')}: {s.get('label')} ({s.get('severity')}) — {s.get('notes', '')}", 260
            )
            for s in recent_symptoms
        ],
        "recent_vitals": list(patient.get("vitals_logs", []))[-5:],
        "care_gaps": [sanitize_markdown_text(f"[{g.priority.upper()}] {g.title}: {g.detail}", 260) for g in care_gaps],
        "patient_caregiver_questions": [sanitize_markdown_text(q, 240) for q in patient.get("doctor_questions", [])],
        "clinician_drafts": list(patient.get("clinician_drafts", [])),
    }


def format_handoff_markdown(brief: dict[str, Any]) -> str:
    """Render concise clinical handoff brief as neutralized Markdown without injectable links."""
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
                f"- {v.get('timestamp')}: BP {sanitize_markdown_text(str(v.get('bp') or '—'), 30)}, "
                f"Sugar {sanitize_markdown_text(str(v.get('sugar') or '—'), 30)}, "
                f"Temp {sanitize_markdown_text(str(v.get('temp') or '—'), 30)}, "
                f"SpO2 {sanitize_markdown_text(str(v.get('spo2') or '—'), 30)}"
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
    Create a compact JSON summary (for in-clinic offline QR scanning) and a non-PHI opaque share reference.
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
    # Opaque reference token prevents leaking patient names, IDs, or allergies in URLs / server logs
    opaque_ref = secrets.token_urlsafe(18)
    share_link = f"?handoff_ref={opaque_ref}"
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
