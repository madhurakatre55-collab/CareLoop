"""Server-side Role-Based Access Control (RBAC) and care-circle tenant scoping."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from core import ROLE_PERMISSIONS

ROLE_LABEL_TO_KEY = {
    "Patient view": "patient",
    "Caregiver view": "caregiver",
    "Doctor view": "doctor",
}


@dataclass(frozen=True)
class ActorContext:
    """Authenticated or demo-scoped actor identity with explicit patient boundary."""

    actor_id: str
    role_label: str
    role_key: str
    allowed_patient_ids: frozenset[str]


def get_auth_mode() -> str:
    """Return configured auth mode: 'demo_rbac' (default prototype) or 'strict'."""
    return os.getenv("CARELOOP_AUTH_MODE", "demo_rbac").strip().lower()


def is_strict_auth_mode() -> bool:
    """Return True when production strict authentication is enforced."""
    return get_auth_mode() == "strict"


def build_demo_actor(role_label: str, patient: dict[str, Any]) -> ActorContext:
    """Build a care-circle-scoped ActorContext matching the selected role in demo RBAC mode."""
    role_key = ROLE_LABEL_TO_KEY.get(role_label, "patient")
    circle = patient.get("care_circle", {})
    field_map = {
        "patient": "patient_actor_id",
        "caregiver": "caregiver_actor_id",
        "doctor": "clinician_actor_id",
    }
    actor_id = circle.get(field_map[role_key], f"demo_{role_key}_{patient.get('patient_id', '')}")
    return ActorContext(
        actor_id=actor_id,
        role_label=role_label,
        role_key=role_key,
        allowed_patient_ids=frozenset([str(patient.get("patient_id", ""))]),
    )


def authorize_action(
    actor: ActorContext,
    patient: dict[str, Any],
    capability: str,
) -> None:
    """
    Enforce vertical RBAC capabilities and horizontal care-circle patient scoping.

    Raises PermissionError on any unauthorized role or cross-patient access attempt.
    """
    role_cfg = ROLE_PERMISSIONS.get(actor.role_key)
    if not role_cfg or capability not in role_cfg["capabilities"]:
        raise PermissionError(
            f"Access denied: role '{actor.role_key}' is not permitted to perform '{capability}'."
        )

    patient_id = str(patient.get("patient_id", ""))
    if patient_id not in actor.allowed_patient_ids:
        raise PermissionError(
            f"Access denied: actor '{actor.actor_id}' is not scoped to patient '{patient_id}'."
        )

    circle = patient.get("care_circle", {})
    expected_field = {
        "patient": "patient_actor_id",
        "caregiver": "caregiver_actor_id",
        "doctor": "clinician_actor_id",
    }.get(actor.role_key, "")
    expected_actor = circle.get(expected_field)
    if expected_actor and actor.actor_id != expected_actor:
        raise PermissionError(
            f"Access denied: actor '{actor.actor_id}' does not match authorized '{expected_field}'."
        )
