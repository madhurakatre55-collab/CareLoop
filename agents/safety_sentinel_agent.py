"""Safety Sentinel Agent: detects medication conflicts, missed doses, care gaps, and risk shifts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from agents import AgentActivityEntry
from core.adherence import AdherenceSummary, compute_adherence_summary
from core.care_gaps import CareGap, detect_care_gaps
from core.safety_engine import SafetyAlert, evaluate_medication_safety
from core.triage import TriageResult, assess_recovery_risk


@dataclass
class SentinelReport:
    """Complete safety, adherence, triage, and care-gap assessment."""

    adherence: AdherenceSummary
    safety_alerts: list[SafetyAlert]
    triage: TriageResult
    care_gaps: list[CareGap]
    activity_entries: list[AgentActivityEntry]


class SafetySentinelAgent:
    """Cross-checks history, allergies, medications, adherence, and symptoms using transparent rules."""

    agent_name = "Safety Sentinel Agent"

    def evaluate(self, patient: dict[str, Any], rules: dict[str, Any]) -> SentinelReport:
        """Run all safety, adherence, triage, and care-gap checks and return structured reasoning."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        adherence = compute_adherence_summary(patient)
        safety_alerts = evaluate_medication_safety(patient, rules)
        triage = assess_recovery_risk(patient, rules, safety_alerts, adherence)
        care_gaps = detect_care_gaps(patient, rules, adherence)

        entries: list[AgentActivityEntry] = []

        # 1. Log medication/allergy safety findings
        for alert in safety_alerts:
            entries.append(
                AgentActivityEntry(
                    entry_id=f"act_{alert.alert_id}",
                    timestamp=now_str,
                    agent_name=self.agent_name,
                    action_title=f"{alert.title} — flagged for human review",
                    reasoning=f"{alert.explanation} {alert.recommended_action}",
                    severity="urgent" if alert.severity == "high" else "warning",
                    evidence=[f"Rule: {alert.rule_id}", *alert.conflicting_items],
                )
            )
            self._ensure_draft(
                patient=patient,
                draft_id=f"drf_{alert.alert_id}",
                title=f"Human Review Required: {alert.title}",
                severity=alert.severity,
                draft_text=f"{alert.explanation} Suggested human action: {alert.recommended_action} (No dose or medicine changed autonomously.)",
                now_str=now_str,
            )

        # 2. Log missed critical doses
        for missed in adherence.overdue_critical_doses:
            entries.append(
                AgentActivityEntry(
                    entry_id=f"act_dose_{missed['dose_id']}",
                    timestamp=now_str,
                    agent_name=self.agent_name,
                    action_title=f"Dose alert: {missed['med_name']} ({missed['slot_label']}) {missed['status']}",
                    reasoning=missed.get("note") or "Caregiver reminder prepared for unconfirmed critical medicine.",
                    severity="warning",
                    evidence=[f"Dose ID: {missed['dose_id']}", f"Status: {missed['status']}"],
                )
            )

        # 3. Log triage risk escalation
        if triage.risk_level in {"red", "yellow"}:
            sev = "urgent" if triage.risk_level == "red" else "warning"
            entries.append(
                AgentActivityEntry(
                    entry_id=f"act_triage_{triage.risk_level}_{len(patient.get('symptom_logs', []))}",
                    timestamp=now_str,
                    agent_name=self.agent_name,
                    action_title=f"Recovery risk evaluated as {triage.risk_level.upper()}",
                    reasoning=" ".join(triage.reasons) + " " + triage.recommended_human_action,
                    severity=sev,
                    evidence=[f"Symptoms logged: {len(patient.get('symptom_logs', []))}", f"Adherence: {adherence.adherence_pct:.0f}%"],
                )
            )
            if triage.escalation_draft_needed:
                self._ensure_draft(
                    patient=patient,
                    draft_id=f"drf_triage_{triage.risk_level}_{len(patient.get('symptom_logs', []))}",
                    title=f"Clinician Escalation Draft ({triage.risk_level.upper()} Risk)",
                    severity="high" if triage.risk_level == "red" else "medium",
                    draft_text=f"Reasons: {'; '.join(triage.reasons)} Recommended human review: {triage.recommended_human_action}",
                    now_str=now_str,
                )

        # 4. Log detected care gaps
        for gap in care_gaps:
            if gap.gap_type in {"unbooked_followup", "missing_lab"}:
                entries.append(
                    AgentActivityEntry(
                        entry_id=f"act_{gap.gap_id}",
                        timestamp=now_str,
                        agent_name=self.agent_name,
                        action_title=gap.title,
                        reasoning=gap.detail,
                        severity="warning" if gap.priority == "high" else "info",
                        evidence=[f"Owner: {gap.owner}", f"Checklist items: {len(gap.action_checklist)}"],
                    )
                )

        return SentinelReport(
            adherence=adherence,
            safety_alerts=safety_alerts,
            triage=triage,
            care_gaps=care_gaps,
            activity_entries=entries,
        )

    @staticmethod
    def _ensure_draft(
        patient: dict[str, Any],
        draft_id: str,
        title: str,
        severity: str,
        draft_text: str,
        now_str: str,
    ) -> None:
        """Add an AI clinician review draft if an identical draft ID is not already present."""
        drafts = patient.setdefault("clinician_drafts", [])
        if any(d.get("draft_id") == draft_id for d in drafts):
            return
        # Also avoid duplicating initial seeded drafts with same topic
        if any(title[:28].lower() in d.get("title", "").lower() for d in drafts):
            return
        drafts.append(
            {
                "draft_id": draft_id,
                "title": title,
                "severity": severity,
                "status": "pending_review",
                "created_at": now_str,
                "draft_text": draft_text,
                "clinician_note": "",
            }
        )
