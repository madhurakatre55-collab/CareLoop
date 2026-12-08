"""Care Coordinator Agent: orchestrates the closed loop across all agents and roles."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from agents import AgentActivityEntry
from agents.record_intelligence_agent import RecordIntelligenceAgent
from agents.recovery_planner_agent import RecoveryPlannerAgent
from agents.safety_sentinel_agent import SafetySentinelAgent, SentinelReport
from core.authz import ActorContext, authorize_action, is_strict_auth_mode
from core.handoff import build_handoff_brief
from core.ingestion import IngestedDocument
from core.notifications import NotificationItem, build_prioritized_notifications


@dataclass
class GuardianCycleResult:
    """Unified output of running the CareLoop multi-agent guardian cycle."""

    sentinel: SentinelReport
    notifications: list[NotificationItem]
    handoff_brief: dict[str, Any]
    activity_feed: list[AgentActivityEntry]
    spoken_summary: str


class CareCoordinatorAgent:
    """Coordinates Record Intelligence, Recovery Planner, Safety Sentinel, and Doctor Handoff."""

    agent_name = "Care Coordinator Agent"

    def __init__(self) -> None:
        self.record_agent = RecordIntelligenceAgent()
        self.planner_agent = RecoveryPlannerAgent()
        self.sentinel_agent = SafetySentinelAgent()

    def run_guardian_cycle(
        self,
        patient: dict[str, Any],
        rules: dict[str, Any],
        lang: str = "en",
        acked_notifs: set[str] | None = None,
        extra_entries: list[AgentActivityEntry] | None = None,
        actor: ActorContext | None = None,
    ) -> GuardianCycleResult:
        """Evaluate full patient state, route alerts, prepare handoff brief, and log activity."""
        if actor is not None or is_strict_auth_mode():
            if actor is None:
                authorize_action(None, patient, "view_plain_recovery_plan")
            elif actor.role_key == "caregiver":
                authorize_action(actor, patient, "view_care_tasks")
                authorize_action(actor, patient, "view_adherence_and_alerts")
            elif actor.role_key == "doctor":
                authorize_action(actor, patient, "view_clinical_handoff")
            else:
                authorize_action(actor, patient, "view_plain_recovery_plan")

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        sentinel = self.sentinel_agent.evaluate(patient, rules)
        notifications = build_prioritized_notifications(
            patient=patient,
            safety_alerts=sentinel.safety_alerts,
            triage=sentinel.triage,
            care_gaps=sentinel.care_gaps,
            existing_acked=acked_notifs,
        )
        if actor is not None and actor.role_key == "caregiver":
            handoff_brief = {
                "restricted": True,
                "risk_level": sentinel.triage.risk_level.upper(),
                "adherence": {"today_pct": sentinel.adherence.adherence_pct},
                "safety_alerts": [],
                "care_gaps": [],
                "patient_caregiver_questions": [],
            }
        else:
            handoff_brief = build_handoff_brief(
                patient=patient,
                adherence=sentinel.adherence,
                safety_alerts=sentinel.safety_alerts,
                triage=sentinel.triage,
                care_gaps=sentinel.care_gaps,
                actor=actor,
            )
        spoken_summary = self.planner_agent.build_spoken_summary(patient, lang=lang)

        feed: list[AgentActivityEntry] = []
        if extra_entries:
            feed.extend(extra_entries)

        feed.append(self.planner_agent.summarize_plan_status(patient, lang=lang))
        feed.extend(sentinel.activity_entries)
        feed.append(
            AgentActivityEntry(
                entry_id=f"act_handoff_{patient.get('patient_id')}_{now_str}",
                timestamp=now_str,
                agent_name=self.agent_name,
                action_title="Doctor handoff brief & alert center synchronized",
                reasoning=(
                    f"Updated clinician brief with {sentinel.adherence.adherence_pct:.0f}% today's adherence, "
                    f"{len(sentinel.safety_alerts)} safety alert(s), {len(sentinel.care_gaps)} care gap(s), "
                    f"and {len(notifications)} prioritized in-app notifications."
                ),
                severity="success" if sentinel.triage.risk_level == "green" else "info",
                evidence=[
                    f"Risk tier: {sentinel.triage.risk_level.upper()}",
                    f"Pending drafts for clinician: {sum(1 for d in patient.get('clinician_drafts', []) if d.get('status') == 'pending_review')}",
                ],
            )
        )

        return GuardianCycleResult(
            sentinel=sentinel,
            notifications=notifications,
            handoff_brief=handoff_brief,
            activity_feed=feed,
            spoken_summary=spoken_summary,
        )

    def ingest_and_reconcile(
        self,
        patient: dict[str, Any],
        doc: IngestedDocument,
        rules: dict[str, Any],
        lang: str = "en",
        acked_notifs: set[str] | None = None,
        cloud_consent_granted: bool = True,
        redact_cloud_pii: bool = True,
        actor: ActorContext | None = None,
    ) -> tuple[dict[str, Any], GuardianCycleResult, Optional[str]]:
        """Process a newly uploaded medical document and immediately run the Guardian safety cycle."""
        merge_stats, doc_entries, warning_note = self.record_agent.process_document(
            patient=patient,
            doc=doc,
            rules=rules,
            cloud_consent_granted=cloud_consent_granted,
            redact_cloud_pii=redact_cloud_pii,
            actor=actor,
        )
        cycle = self.run_guardian_cycle(
            patient=patient,
            rules=rules,
            lang=lang,
            acked_notifs=acked_notifs,
            extra_entries=doc_entries,
            actor=actor,
        )
        return merge_stats, cycle, warning_note
