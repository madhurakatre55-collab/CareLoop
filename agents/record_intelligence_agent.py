"""Record Intelligence Agent: extracts structured recovery facts with prompt-injection monitoring."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from agents import AgentActivityEntry
from core.authz import ActorContext, authorize_action, is_strict_auth_mode
from core.extraction import (
    DEFAULT_GEMINI_MODEL,
    extract_medical_document,
)
from core.extraction_validator import validate_extracted_payload
from core.gemini_client import detect_prompt_injection
from core.ingestion import IngestedDocument, sanitize_filename
from core.recovery_plan import apply_extracted_record
from core.validation import sanitize_markdown_text


class RecordIntelligenceAgent:
    """Reads and structures hospital discharge summaries, prescriptions, and lab reports."""

    agent_name = "Record Intelligence Agent"

    def process_document(
        self,
        patient: dict[str, Any],
        doc: IngestedDocument,
        model: str = DEFAULT_GEMINI_MODEL,
        rules: dict[str, Any] | None = None,
        cloud_consent_granted: bool = True,
        redact_cloud_pii: bool = True,
        actor: ActorContext | None = None,
    ) -> tuple[dict[str, Any], list[AgentActivityEntry], Optional[str]]:
        """Extract structured JSON from `doc`, validate all fields, stage confirmations, and log actions."""
        if actor is not None or is_strict_auth_mode():
            authorize_action(actor, patient, "upload_records")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        safe_name = sanitize_filename(doc.filename)
        injection_detected = detect_prompt_injection(doc.raw_text) or detect_prompt_injection(safe_name)

        record, engine_used, warning_note = extract_medical_document(
            doc,
            model=model,
            cloud_consent_granted=cloud_consent_granted,
            redact_cloud_pii=redact_cloud_pii,
        )

        if engine_used == "security-rejected" or injection_detected:
            entries = [
                AgentActivityEntry(
                    entry_id=f"act_inj_{len(patient.get('timeline_events', []))}_{now_str}",
                    timestamp=now_str,
                    agent_name=self.agent_name,
                    action_title=f"Security guardrail: rejected unsafe document '{safe_name}'",
                    reasoning=sanitize_markdown_text(
                        warning_note
                        or "Document contained instruction-override, safety-bypass, or prompt-exfiltration content and was blocked before AI or plan updates.",
                        max_len=360,
                    ),
                    severity="urgent",
                    evidence=[f"File: {safe_name}", "0 cloud AI calls sent; care plan unchanged"],
                )
            ]
            rejected_stats = {
                "document_type": "rejected",
                "summary": entries[0].reasoning,
                "added_meds": 0,
                "resolved_labs": 0,
                "added_labs": 0,
                "added_followups": 0,
                "staged_confirmations": 0,
                "low_confidence_fields": [],
                "flagged_warnings": [],
                "validation_debug": None,
                "engine_used": "security-rejected",
                "rejected": True,
            }
            return rejected_stats, entries, entries[0].reasoning

        validation_result = validate_extracted_payload(
            record,
            engine_used=engine_used,
            source_filename=safe_name,
        )

        merge_stats = apply_extracted_record(
            patient=patient,
            record=record,
            filename=safe_name,
            engine_used=engine_used,
            timestamp=now_str,
            rules=rules,
            validation_result=validation_result,
        )

        evidence = [
            f"Document: {safe_name} ({doc.modality})",
            f"Extraction engine: {engine_used}",
        ]
        if merge_stats["added_meds"]:
            evidence.append(f"Added {merge_stats['added_meds']} medicine(s)")
        if merge_stats["resolved_labs"]:
            evidence.append(f"Resolved {merge_stats['resolved_labs']} pending lab care gap(s)")
        if merge_stats["added_followups"]:
            evidence.append(f"Added {merge_stats['added_followups']} follow-up task(s)")
        if merge_stats["staged_confirmations"]:
            evidence.append(f"Staged {merge_stats['staged_confirmations']} item(s) requiring confirmation")
        if merge_stats["low_confidence_fields"]:
            evidence.append(f"Flagged {len(merge_stats['low_confidence_fields'])} low-confidence field(s)")

        entries = [
            AgentActivityEntry(
                entry_id=f"act_rec_{len(patient.get('timeline_events', []))}_{now_str}",
                timestamp=now_str,
                agent_name=self.agent_name,
                action_title=f"{record.document_type.replace('_', ' ').title()} processed: {safe_name}",
                reasoning=sanitize_markdown_text(record.summary_plain_en, max_len=360),
                severity="warning" if merge_stats["low_confidence_fields"] else ("success" if merge_stats["resolved_labs"] else "info"),
                evidence=evidence,
            )
        ]
        return merge_stats, entries, warning_note
