"""Centralized Role-Based Access Control (RBAC), tenant scoping, consent checks, and IDOR-safe accessors."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from typing import Any

from core import ROLE_PERMISSIONS
from core.validation import sanitize_plain_text

ACCESS_DENIED_MESSAGE = "Access denied."

ROLE_LABEL_TO_KEY = {
    "Patient view": "patient",
    "Caregiver view": "caregiver",
    "Doctor view": "doctor",
}


@dataclass(frozen=True)
class ActorContext:
    """Authenticated or demo-scoped actor identity bound to a linked patient/care-circle boundary."""

    actor_id: str
    role_label: str
    role_key: str
    allowed_patient_ids: frozenset[str]
    caregiver_id: str = ""
    clinician_id: str = ""


def get_auth_mode() -> str:
    """Return configured auth mode: 'demo_rbac' (hackathon demo) or 'strict' (locked principal)."""
    return os.getenv("CARELOOP_AUTH_MODE", "demo_rbac").strip().lower()


def is_strict_auth_mode() -> bool:
    """Return True when production strict authentication is enforced."""
    return get_auth_mode() == "strict"


def get_permission_matrix() -> dict[str, list[str]]:
    """Return read-only snapshot of allowed backend capabilities per role."""
    return {role: list(cfg["capabilities"]) for role, cfg in ROLE_PERMISSIONS.items()}


def build_demo_actor(role_label: str, patient: dict[str, Any]) -> ActorContext:
    """Build a care-circle-scoped ActorContext matching the selected demo role and linked patient."""
    role_key = ROLE_LABEL_TO_KEY.get(role_label, "patient")
    circle = patient.get("care_circle", {})
    pid = str(patient.get("patient_id", ""))
    field_map = {
        "patient": ("patient_actor_id", "patient_actor_id"),
        "caregiver": ("caregiver_id", "caregiver_actor_id"),
        "doctor": ("clinician_id", "clinician_actor_id"),
    }
    primary_key, legacy_key = field_map[role_key]
    actor_id = str(circle.get(primary_key) or circle.get(legacy_key) or f"demo_{role_key}_{pid}")
    return ActorContext(
        actor_id=actor_id,
        role_label=role_label,
        role_key=role_key,
        allowed_patient_ids=frozenset([pid]) if pid else frozenset(),
        caregiver_id=str(circle.get("caregiver_id") or circle.get("caregiver_actor_id") or ""),
        clinician_id=str(circle.get("clinician_id") or circle.get("clinician_actor_id") or ""),
    )


def resolve_session_actor(
    role_label: str,
    active_patient: dict[str, Any],
    *,
    pinned_actor: ActorContext | None = None,
    lock_identity: bool = False,
) -> ActorContext:
    """
    Resolve current actor for the request.

    In strict auth mode or when identity lock is enabled (e.g. testing cross-patient IDOR),
    retains the authenticated `pinned_actor` so changing `active_patient_id` or role UI
    cannot bypass backend access checks.
    """
    if (is_strict_auth_mode() or lock_identity) and isinstance(pinned_actor, ActorContext):
        return pinned_actor
    return build_demo_actor(role_label, active_patient)


def _linked_principal_ids(patient: dict[str, Any], role_key: str) -> set[str]:
    circle = patient.get("care_circle", {})
    if role_key == "patient":
        return {
            str(x)
            for x in (circle.get("patient_actor_id"), f"demo_patient_{patient.get('patient_id', '')}")
            if x
        }
    if role_key == "caregiver":
        return {
            str(x)
            for x in (
                circle.get("caregiver_id"),
                circle.get("caregiver_actor_id"),
                f"demo_caregiver_{patient.get('patient_id', '')}",
            )
            if x
        }
    if role_key == "doctor":
        return {
            str(x)
            for x in (
                circle.get("clinician_id"),
                circle.get("clinician_actor_id"),
                f"demo_doctor_{patient.get('patient_id', '')}",
            )
            if x
        }
    return set()


def _check_sharing_permission(patient: dict[str, Any], actor: ActorContext, capability: str) -> bool:
    sharing = patient.get("sharing_permissions")
    if not isinstance(sharing, dict):
        # Default safe policy when cleared/uninitialized: deny unshared raw doctor docs, allow care circle if linked.
        sharing = {
            "share_with_caregiver": True,
            "share_handoff_with_doctor": True,
            "share_raw_docs_with_doctor": False,
        }
    if actor.role_key == "patient":
        return True
    if actor.role_key == "caregiver":
        return bool(sharing.get("share_with_caregiver", True))
    if actor.role_key == "doctor":
        if capability == "view_raw_documents":
            return bool(sharing.get("share_raw_docs_with_doctor", False))
        return bool(sharing.get("share_handoff_with_doctor", True))
    return False


def authorize_action(
    actor: ActorContext | None,
    patient: dict[str, Any] | None,
    capability: str,
) -> None:
    """
    Enforce vertical capability RBAC, horizontal care-circle scoping, and explicit consent flags.

    Always raises generic `PermissionError("Access denied.")` on any denial so callers cannot
    infer whether a patient ID, link, or capability exists.
    """
    if not isinstance(actor, ActorContext) or not isinstance(patient, dict):
        raise PermissionError(ACCESS_DENIED_MESSAGE)

    role_cfg = ROLE_PERMISSIONS.get(actor.role_key)
    if not role_cfg or capability not in role_cfg["capabilities"]:
        raise PermissionError(ACCESS_DENIED_MESSAGE)

    patient_id = str(patient.get("patient_id", ""))
    if not patient_id or patient_id not in actor.allowed_patient_ids:
        raise PermissionError(ACCESS_DENIED_MESSAGE)

    # Cleared empty profile allows patient view only cleanly; unlinked actors denied.
    if patient_id == "cleared_session" and actor.role_key != "patient":
        raise PermissionError(ACCESS_DENIED_MESSAGE)

    linked_ids = _linked_principal_ids(patient, actor.role_key)
    if linked_ids and actor.actor_id not in linked_ids:
        raise PermissionError(ACCESS_DENIED_MESSAGE)

    if not _check_sharing_permission(patient, actor, capability):
        raise PermissionError(ACCESS_DENIED_MESSAGE)


def get_authorized_patient(
    patients_by_id: dict[str, dict[str, Any]],
    patient_id: str,
    actor: ActorContext | None,
    capability: str,
) -> dict[str, Any]:
    """
    Centralized IDOR-safe lookup: validates actor authorization and existence uniformly,
    raising identical generic `Access denied.` for nonexistent IDs and unauthorized access.
    """
    if not isinstance(patients_by_id, dict) or not patient_id:
        raise PermissionError(ACCESS_DENIED_MESSAGE)
    patient = patients_by_id.get(patient_id)
    authorize_action(actor, patient, capability)
    assert patient is not None
    return patient


def authorized_read_recovery_plan(
    patients_by_id: dict[str, dict[str, Any]],
    patient_id: str,
    actor: ActorContext | None,
) -> dict[str, Any]:
    """Return authorized plain-language recovery plan view for owning patient or linked caregiver."""
    cap = "view_care_tasks" if isinstance(actor, ActorContext) and actor.role_key == "caregiver" else "view_plain_recovery_plan"
    pt = get_authorized_patient(patients_by_id, patient_id, actor, cap)
    return {
        "patient_id": pt.get("patient_id"),
        "medications": list(pt.get("medications", [])),
        "dose_schedule": list(pt.get("dose_schedule", [])),
        "followups": list(pt.get("followups", [])),
        "diet_and_lifestyle": dict(pt.get("diet_and_lifestyle", {})),
        "warning_signs": dict(pt.get("warning_signs", {})),
    }


def authorized_read_raw_documents(
    patients_by_id: dict[str, dict[str, Any]],
    patient_id: str,
    actor: ActorContext | None,
) -> list[dict[str, Any]]:
    """
    Read uploaded document metadata/records strictly when authorized.

    - Patient: own uploaded document records.
    - Caregiver: blocked (`Access denied.`) from raw file dumps unless permitted (not in caregiver raw doc access).
    - Doctor: strictly blocked unless `sharing_permissions["share_raw_docs_with_doctor"]` is explicitly True.
    """
    pt = get_authorized_patient(patients_by_id, patient_id, actor, "view_raw_documents")
    docs = pt.get("uploaded_documents", [])
    return [dict(d) for d in docs] if isinstance(docs, list) else []


def authorized_update_sharing_permissions(
    patients_by_id: dict[str, dict[str, Any]],
    patient_id: str,
    actor: ActorContext | None,
    *,
    share_with_caregiver: bool | None = None,
    share_handoff_with_doctor: bool | None = None,
    share_raw_docs_with_doctor: bool | None = None,
) -> dict[str, bool]:
    """Allow ONLY the patient (`manage_sharing_consent`) to modify care-circle sharing consents."""
    pt = get_authorized_patient(patients_by_id, patient_id, actor, "manage_sharing_consent")
    sharing = pt.setdefault(
        "sharing_permissions",
        {
            "share_with_caregiver": True,
            "share_handoff_with_doctor": True,
            "share_raw_docs_with_doctor": False,
        },
    )
    if share_with_caregiver is not None:
        sharing["share_with_caregiver"] = bool(share_with_caregiver)
    if share_handoff_with_doctor is not None:
        sharing["share_handoff_with_doctor"] = bool(share_handoff_with_doctor)
    if share_raw_docs_with_doctor is not None:
        sharing["share_raw_docs_with_doctor"] = bool(share_raw_docs_with_doctor)
    return {k: bool(v) for k, v in sharing.items()}


def authorized_review_draft(
    patients_by_id: dict[str, dict[str, Any]],
    patient_id: str,
    draft_id: str,
    decision: str,
    clinician_note: str,
    actor: ActorContext | None,
) -> dict[str, Any]:
    """Approve or hold an AI clinician draft strictly under Doctor clinical decision authorization."""
    pt = get_authorized_patient(patients_by_id, patient_id, actor, "approve_or_hold_escalations")
    if decision not in {"approved", "held"}:
        raise ValueError("Decision must be 'approved' or 'held'.")
    safe_note = sanitize_plain_text(clinician_note, max_len=300)
    for draft in pt.get("clinician_drafts", []):
        if draft.get("draft_id") == draft_id:
            draft["status"] = decision
            draft["clinician_note"] = safe_note
            pt.setdefault("timeline_events", []).append(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "category": "clinician_review",
                    "title": f"Clinician {decision} draft: {draft.get('title', '')}",
                    "detail": safe_note or f"Marked as {decision} by clinician.",
                }
            )
            return dict(draft)
    raise PermissionError(ACCESS_DENIED_MESSAGE)


def authorized_modify_prescription(
    patients_by_id: dict[str, dict[str, Any]],
    patient_id: str,
    actor: ActorContext | None,
) -> None:
    """Explicit guardrail blocking non-prescribers (and autonomous edits) from changing prescriptions."""
    # Neither Patient, Caregiver, nor AI holds an autonomous `modify_prescriptions` capability.
    get_authorized_patient(patients_by_id, patient_id, actor, "modify_prescriptions")
