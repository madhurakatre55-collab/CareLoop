"""Unit tests for CareLoop's non-diagnostic risk triage engine."""

from __future__ import annotations

import copy

from core.adherence import compute_adherence_summary
from core.ingestion import load_demo_patients, load_safety_rules
from core.safety_engine import evaluate_medication_safety
from core.triage import assess_recovery_risk


def test_clean_patient_is_green() -> None:
    patients = {p["patient_id"]: p for p in load_demo_patients()}
    aarav = copy.deepcopy(patients["pat_aarav_03"])
    rules = load_safety_rules()

    adherence = compute_adherence_summary(aarav)
    alerts = evaluate_medication_safety(aarav, rules)
    triage = assess_recovery_risk(aarav, rules, alerts, adherence)

    assert triage.risk_level == "green"
    assert triage.escalation_draft_needed is False


def test_repeated_dizziness_triggers_yellow_escalation() -> None:
    patients = {p["patient_id"]: p for p in load_demo_patients()}
    ramesh = copy.deepcopy(patients["pat_ramesh_01"])
    rules = load_safety_rules()

    adherence = compute_adherence_summary(ramesh)
    alerts = evaluate_medication_safety(ramesh, rules)
    triage = assess_recovery_risk(ramesh, rules, alerts, adherence)

    assert triage.risk_level == "yellow"
    assert triage.escalation_draft_needed is True
    assert any("dizziness" in r.lower() for r in triage.reasons)


def test_red_flag_symptom_triggers_red_and_emergency_notice() -> None:
    patients = {p["patient_id"]: p for p in load_demo_patients()}
    aarav = copy.deepcopy(patients["pat_aarav_03"])
    aarav["symptom_logs"].append(
        {
            "symptom_id": "sym_red",
            "code": "chest_pain",
            "label": "Chest pain",
            "severity": "severe",
            "timestamp": "2026-12-08 19:00",
            "reported_by": "patient",
            "notes": "Tightness in chest",
        }
    )
    rules = load_safety_rules()
    adherence = compute_adherence_summary(aarav)
    alerts = evaluate_medication_safety(aarav, rules)
    triage = assess_recovery_risk(aarav, rules, alerts, adherence)

    assert triage.risk_level == "red"
    assert triage.escalation_draft_needed is True
    assert "108" in triage.emergency_notice
