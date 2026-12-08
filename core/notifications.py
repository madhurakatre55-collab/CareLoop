"""Simulated in-app notification generator and prioritization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from core.care_gaps import CareGap
from core.safety_engine import SafetyAlert
from core.triage import TriageResult


@dataclass
class NotificationItem:
    """In-app notification routed to patient, caregiver, or doctor."""

    notif_id: str
    recipient_role: str  # "patient" | "caregiver" | "doctor"
    priority: str  # "urgent" | "high" | "medium" | "info"
    title: str
    message: str
    reason: str
    created_at: str
    channel_note: str = "Simulated in-app alert (no external SMS/WhatsApp/email sent)"
    acknowledged: bool = False


def build_prioritized_notifications(
    patient: dict[str, Any],
    safety_alerts: list[SafetyAlert],
    triage: TriageResult,
    care_gaps: list[CareGap],
    existing_acked: set[str] | None = None,
) -> list[NotificationItem]:
    """Build deterministic, prioritized in-app notifications from live patient state."""
    acked = existing_acked or set()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    items: list[NotificationItem] = []

    if triage.risk_level == "red":
        items.append(
            NotificationItem(
                notif_id="notif_triage_red",
                recipient_role="caregiver",
                priority="urgent",
                title="URGENT: Emergency warning symptom reported",
                message=triage.recommended_human_action,
                reason="; ".join(triage.reasons),
                created_at=now_str,
                acknowledged="notif_triage_red" in acked,
            )
        )
        items.append(
            NotificationItem(
                notif_id="notif_triage_red_pat",
                recipient_role="patient",
                priority="urgent",
                title="Please get urgent medical help now",
                message=triage.emergency_notice or triage.recommended_human_action,
                reason="; ".join(triage.reasons),
                created_at=now_str,
                acknowledged="notif_triage_red_pat" in acked,
            )
        )

    for alert in safety_alerts:
        prio = "urgent" if alert.severity == "high" else "high"
        items.append(
            NotificationItem(
                notif_id=f"notif_{alert.alert_id}",
                recipient_role="doctor",
                priority=prio,
                title=f"Clinician Review Needed: {alert.title}",
                message=f"{alert.explanation} {alert.recommended_action}",
                reason=f"Rule {alert.rule_id}",
                created_at=now_str,
                acknowledged=f"notif_{alert.alert_id}" in acked,
            )
        )
        items.append(
            NotificationItem(
                notif_id=f"notif_cg_{alert.alert_id}",
                recipient_role="caregiver",
                priority=prio,
                title=f"Medication Safety Alert: {alert.title}",
                message=alert.recommended_action,
                reason=alert.explanation,
                created_at=now_str,
                acknowledged=f"notif_cg_{alert.alert_id}" in acked,
            )
        )

    if triage.risk_level == "yellow":
        items.append(
            NotificationItem(
                notif_id="notif_triage_yellow",
                recipient_role="caregiver",
                priority="high",
                title="Recovery risk shifted to Yellow (Caution)",
                message=triage.recommended_human_action,
                reason="; ".join(triage.reasons),
                created_at=now_str,
                acknowledged="notif_triage_yellow" in acked,
            )
        )

    for gap in care_gaps:
        prio = "high" if gap.priority == "high" else "medium"
        items.append(
            NotificationItem(
                notif_id=f"notif_{gap.gap_id}",
                recipient_role=gap.owner,
                priority=prio,
                title=gap.title,
                message=gap.detail,
                reason=f"Care gap: {gap.gap_type}",
                created_at=now_str,
                acknowledged=f"notif_{gap.gap_id}" in acked,
            )
        )

    priority_rank = {"urgent": 0, "high": 1, "medium": 2, "info": 3}
    items.sort(key=lambda n: (n.acknowledged, priority_rank.get(n.priority, 9)))
    return items
