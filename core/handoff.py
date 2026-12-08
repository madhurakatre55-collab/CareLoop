"""Doctor visit handoff brief generation, PHI minimization, and expiring session-bound QR tokens."""

from __future__ import annotations

from datetime import datetime
import io
import json
import secrets
import time
from typing import Any

import qrcode

from core.adherence import AdherenceSummary
from core.authz import ActorContext, authorize_action, is_strict_auth_mode
from core.care_gaps import CareGap
from core.safety_engine import SafetyAlert
from core.triage import TriageResult
from core.validation import (
    mask_person_initials,
    mask_sensitive_identifiers,
    sanitize_markdown_text,
)

DEFAULT_HANDOFF_TTL_SECONDS = 1800  # 30 minutes max validity per session
_SESSION_HANDOFF_TOKENS: dict[str, dict[str, Any]] = {}


def _clean_brief_text(value: Any, max_len: int = 240) -> str:
    return mask_sensitive_identifiers(sanitize_markdown_text(str(value or ""), max_len=max_len))


def _prune_expired_tokens(now_ts: float | None = None) -> None:
    now = now_ts if now_ts is not None else time.time()
    expired = [tok for tok, meta in _SESSION_HANDOFF_TOKENS.items() if now >= float(meta.get("expires_at", 0))]
    for tok in expired:
        _SESSION_HANDOFF_TOKENS.pop(tok, None)


def is_handoff_token_active(
    opaque_ref: str,
    *,
    session_id: str | None = None,
    now_ts: float | None = None,
) -> bool:
    """Return True only if QR handoff token exists, matches session_id (when set), and is unexpired."""
    now = now_ts if now_ts is not None else time.time()
    _prune_expired_tokens(now)
    entry = _SESSION_HANDOFF_TOKENS.get(opaque_ref)
    if not entry:
        return False
    if now >= float(entry.get("expires_at", 0)):
        _SESSION_HANDOFF_TOKENS.pop(opaque_ref, None)
        return False
    if session_id is not None and entry.get("session_id") != session_id:
        return False
    return True


def revoke_session_handoff_tokens(session_id: str) -> int:
    """Immediately invalidate all QR handoff tokens belonging to `session_id`."""
    if not session_id:
        return 0
    matching = [tok for tok, meta in _SESSION_HANDOFF_TOKENS.items() if meta.get("session_id") == session_id]
    for tok in matching:
        _SESSION_HANDOFF_TOKENS.pop(tok, None)
    return len(matching)


def build_handoff_brief(
    patient: dict[str, Any],
    adherence: AdherenceSummary,
    safety_alerts: list[SafetyAlert],
    triage: TriageResult,
    care_gaps: list[CareGap],
    *,
    actor: ActorContext | None = None,
) -> dict[str, Any]:
    """Assemble minimum-necessary clinical handoff brief after enforcing RBAC & sharing consent."""
    if actor is not None or is_strict_auth_mode():
        cap = "generate_own_handoff" if isinstance(actor, ActorContext) and actor.role_key == "patient" else "view_clinical_handoff"
        authorize_action(actor, patient, cap)

    hide_raw_source = (
        isinstance(actor, ActorContext)
        and actor.role_key == "doctor"
        and not bool(patient.get("sharing_permissions", {}).get("share_raw_docs_with_doctor", False))
    )
    recent_symptoms = patient.get("symptom_logs", [])[-5:]
    active_meds = [
        {
            "clinical_name": _clean_brief_text(m.get("clinical_name", ""), 120),
            "clinical_regimen": _clean_brief_text(m.get("clinical_regimen", ""), 160),
            "source_doc": (
                "Shared medication record (raw upload not shared)"
                if hide_raw_source
                else _clean_brief_text(m.get("source_doc", ""), 120)
            ),
            "flagged_hold": bool(m.get("flagged_hold", False)),
        }
        for m in patient.get("medications", [])
    ]
    age_val = patient.get("age")
    sex_val = sanitize_markdown_text(str(patient.get("sex", "—")), 20)
    age_sex = f"{age_val}Y / {sex_val}" if age_val is not None else "Cleared"
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "disclaimer": "AI-organized recovery brief for clinician review only. Not a diagnosis or autonomous order.",
        "patient_id": patient.get("patient_id"),
        "patient_name": sanitize_markdown_text(patient.get("name", ""), 100),
        "age_sex": age_sex,
        "discharge_date": sanitize_markdown_text(str(patient.get("discharge_date", "—")), 30),
        "hospital": _clean_brief_text(patient.get("hospital_name", ""), 140),
        "clinical_summary": _clean_brief_text(patient.get("primary_condition_clinical", ""), 260),
        "risk_level": triage.risk_level.upper(),
        "triage_reasons": [_clean_brief_text(r, 200) for r in triage.reasons],
        "allergies": [
            _clean_brief_text(f"{a.get('allergen')} ({a.get('reaction')})", 180)
            for a in patient.get("allergies", [])
        ],
        "adherence": {
            "today_pct": adherence.adherence_pct,
            "taken": adherence.taken_count,
            "missed": adherence.missed_count,
            "needs_help": adherence.needs_help_count,
            "pending": adherence.pending_count,
            "overdue_critical": [_clean_brief_text(d["med_name"], 120) for d in adherence.overdue_critical_doses],
        },
        "medications": active_meds,
        "safety_alerts": [
            {
                "severity": a.severity.upper(),
                "title": _clean_brief_text(a.title, 160),
                "explanation": _clean_brief_text(a.explanation, 260),
                "recommended_action": _clean_brief_text(a.recommended_action, 240),
            }
            for a in safety_alerts
        ],
        "recent_symptoms": [
            _clean_brief_text(
                f"{s.get('timestamp')}: {s.get('label')} ({s.get('severity')}) — {s.get('notes', '')}", 260
            )
            for s in recent_symptoms
        ],
        "recent_vitals": list(patient.get("vitals_logs", []))[-5:],
        "care_gaps": [_clean_brief_text(f"[{g.priority.upper()}] {g.title}: {g.detail}", 260) for g in care_gaps],
        "patient_caregiver_questions": [_clean_brief_text(q, 240) for q in patient.get("doctor_questions", [])],
        "clinician_drafts": [
            {
                "draft_id": str(d.get("draft_id", "")),
                "title": _clean_brief_text(d.get("title", ""), 140),
                "status": str(d.get("status", "pending_review")),
                "created_at": str(d.get("created_at", "")),
                "clinician_note": _clean_brief_text(d.get("clinician_note", ""), 240),
            }
            for d in patient.get("clinician_drafts", [])
        ],
    }


def format_handoff_markdown(
    brief: dict[str, Any],
    *,
    actor: ActorContext | None = None,
    patient: dict[str, Any] | None = None,
) -> str:
    """Render concise clinical handoff brief as masked, neutralized Markdown without raw identifiers."""
    if actor is not None or (is_strict_auth_mode() and patient is not None):
        authorize_action(actor, patient, "export_handoff")
    lines = [
        f"# CareLoop Clinician Handoff Brief — {mask_person_initials(brief['patient_name'])} ({brief['age_sex']})",
        f"> {brief['disclaimer']}",
        "",
        f"- **Generated:** {brief['generated_at']}",
        f"- **Discharge:** {brief['discharge_date']} | {brief['hospital']}",
        f"- **Clinical Context:** {mask_sensitive_identifiers(brief['clinical_summary'])}",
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
        lines.append(f"- {mask_sensitive_identifiers(sym)}")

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
        lines.append(f"- {mask_sensitive_identifiers(gap)}")

    lines.extend(["", "## Patient & Caregiver Questions for Visit"])
    for q in brief["patient_caregiver_questions"] or ["None added yet."]:
        lines.append(f"- {mask_sensitive_identifiers(q)}")

    return "\n".join(lines)


def build_export_handoff_json(
    brief: dict[str, Any],
    *,
    actor: ActorContext | None = None,
    patient: dict[str, Any] | None = None,
) -> str:
    """Serialize minimum-necessary masked JSON export omitting internal patient IDs and raw identifiers."""
    if actor is not None or (is_strict_auth_mode() and patient is not None):
        authorize_action(actor, patient, "export_handoff")
    export_obj = {
        "disclaimer": brief.get("disclaimer"),
        "generated_at": brief.get("generated_at"),
        "patient_initials": mask_person_initials(str(brief.get("patient_name", ""))),
        "age_sex": brief.get("age_sex"),
        "discharge_date": brief.get("discharge_date"),
        "hospital": mask_sensitive_identifiers(str(brief.get("hospital", ""))),
        "risk_level": brief.get("risk_level"),
        "allergies": [mask_sensitive_identifiers(a) for a in brief.get("allergies", [])],
        "adherence": brief.get("adherence", {}),
        "medications": brief.get("medications", []),
        "safety_alerts": brief.get("safety_alerts", []),
        "recent_symptoms": [mask_sensitive_identifiers(s) for s in brief.get("recent_symptoms", [])],
        "recent_vitals": brief.get("recent_vitals", []),
        "care_gaps": [mask_sensitive_identifiers(g) for g in brief.get("care_gaps", [])],
        "patient_caregiver_questions": [
            mask_sensitive_identifiers(q) for q in brief.get("patient_caregiver_questions", [])
        ],
    }
    return json.dumps(export_obj, indent=2, ensure_ascii=False)


def build_compact_handoff_payload(
    brief: dict[str, Any],
    *,
    session_id: str = "",
    ttl_seconds: int = DEFAULT_HANDOFF_TTL_SECONDS,
    actor: ActorContext | None = None,
    patient: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """
    Create a strict minimum-necessary QR payload (initials + risk + adherence counts + expiry)
    and a session-bound expiring opaque reference token with zero PHI in URL or QR identifiers.
    """
    if actor is not None or (is_strict_auth_mode() and patient is not None):
        cap = "generate_own_handoff" if isinstance(actor, ActorContext) and actor.role_key == "patient" else "export_handoff"
        authorize_action(actor, patient, cap)
    now_ts = int(time.time())
    expires_ts = now_ts + max(1, int(ttl_seconds))
    opaque_ref = secrets.token_urlsafe(18)

    _prune_expired_tokens(now_ts)
    _SESSION_HANDOFF_TOKENS[opaque_ref] = {
        "session_id": session_id,
        "expires_at": expires_ts,
    }

    compact = {
        "app": "CareLoop",
        "ref": opaque_ref,
        "pt_initials": mask_person_initials(str(brief.get("patient_name", ""))),
        "age_sex": brief.get("age_sex", ""),
        "risk": brief.get("risk_level", ""),
        "adh_pct": brief.get("adherence", {}).get("today_pct", 0),
        "allergy_count": len(brief.get("allergies", [])),
        "alert_count": len(brief.get("safety_alerts", [])),
        "gap_count": len(brief.get("care_gaps", [])),
        "issued_at": now_ts,
        "expires_at": expires_ts,
        "session_bound": bool(session_id),
    }
    compact_json = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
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
