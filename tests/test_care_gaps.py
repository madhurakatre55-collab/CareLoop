"""Unit tests for CareLoop care-gap detection and end-to-end document reconciliation."""

from __future__ import annotations

import copy

from agents.care_coordinator_agent import CareCoordinatorAgent
from core.adherence import compute_adherence_summary
from core.care_gaps import detect_care_gaps
from core.handoff import build_compact_handoff_payload, generate_handoff_qr_bytes
from core.ingestion import (
    get_sample_documents,
    ingest_text_note,
    load_demo_patients,
    load_safety_rules,
)


def test_ramesh_initial_care_gaps_detected() -> None:
    patients = {p["patient_id"]: p for p in load_demo_patients()}
    ramesh = copy.deepcopy(patients["pat_ramesh_01"])
    rules = load_safety_rules()

    adherence = compute_adherence_summary(ramesh)
    gaps = detect_care_gaps(ramesh, rules, adherence)
    gap_types = {g.gap_type for g in gaps}

    assert "unbooked_followup" in gap_types
    assert "missing_lab" in gap_types
    assert "unverified_med" in gap_types
    assert "missed_dose" in gap_types


def test_uploading_lab_report_resolves_missing_lab_gap() -> None:
    patients = {p["patient_id"]: p for p in load_demo_patients()}
    ramesh = copy.deepcopy(patients["pat_ramesh_01"])
    rules = load_safety_rules()
    coordinator = CareCoordinatorAgent()

    lab_sample = get_sample_documents()["lab_report_upload"]
    doc = ingest_text_note(lab_sample["text"], title=lab_sample["filename"])

    stats, cycle, _ = coordinator.ingest_and_reconcile(
        patient=ramesh,
        doc=doc,
        rules=rules,
        lang="en",
    )

    assert stats["resolved_labs"] == 1
    remaining_gap_types = {g.gap_type for g in cycle.sentinel.care_gaps}
    assert "missing_lab" not in remaining_gap_types


def test_qr_handoff_generates_valid_png_bytes() -> None:
    patients = {p["patient_id"]: p for p in load_demo_patients()}
    ramesh = copy.deepcopy(patients["pat_ramesh_01"])
    rules = load_safety_rules()
    coordinator = CareCoordinatorAgent()

    cycle = coordinator.run_guardian_cycle(ramesh, rules, lang="en")
    compact_json, share_link = build_compact_handoff_payload(cycle.handoff_brief)
    png_bytes = generate_handoff_qr_bytes(compact_json)

    assert "R. K." in compact_json and "Ramesh Kulkarni" not in compact_json and "expires_at" in compact_json
    assert share_link.startswith("?handoff_ref=") and "Ramesh" not in share_link
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
