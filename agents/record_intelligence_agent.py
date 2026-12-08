"""Record Intelligence Agent: extracts structured recovery facts from medical records."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from agents import AgentActivityEntry
from core.extraction import DEFAULT_GEMINI_MODEL, extract_medical_document
from core.ingestion import IngestedDocument
from core.recovery_plan import apply_extracted_record


class RecordIntelligenceAgent:
    """Reads and structures hospital discharge summaries, prescriptions, and lab reports."""

    agent_name = "Record Intelligence Agent"

    def process_document(
        self,
        patient: dict[str, Any],
        doc: IngestedDocument,
        api_key: Optional[str] = None,
        model: str = DEFAULT_GEMINI_MODEL,
    ) -> tuple[dict[str, Any], list[AgentActivityEntry], Optional[str]]:
        """Extract structured JSON from `doc`, merge into `patient`, and log agent reasoning."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        record, engine_used, warning_note = extract_medical_document(doc, api_key=api_key, model=model)
        merge_stats = apply_extracted_record(
            patient=patient,
            record=record,
            filename=doc.filename,
            engine_used=engine_used,
            timestamp=now_str,
        )

        evidence = [
            f"Document: {doc.filename} ({doc.modality})",
            f"Extraction engine: {engine_used}",
        ]
        if merge_stats["added_meds"]:
            evidence.append(f"Added {merge_stats['added_meds']} medicine(s)")
        if merge_stats["resolved_labs"]:
            evidence.append(f"Resolved {merge_stats['resolved_labs']} pending lab care gap(s)")
        if merge_stats["added_followups"]:
            evidence.append(f"Added {merge_stats['added_followups']} follow-up task(s)")

        entries = [
            AgentActivityEntry(
                entry_id=f"act_rec_{len(patient.get('timeline_events', []))}_{now_str}",
                timestamp=now_str,
                agent_name=self.agent_name,
                action_title=f"{record.document_type.replace('_', ' ').title()} processed: {doc.filename}",
                reasoning=record.summary_plain_en,
                severity="success" if merge_stats["resolved_labs"] else "info",
                evidence=evidence,
            )
        ]
        return merge_stats, entries, warning_note
