"""Unit tests for CareLoop's transparent medication and allergy safety engine."""

from __future__ import annotations

from core.ingestion import load_demo_patients, load_safety_rules
from core.safety_engine import evaluate_medication_safety


def test_penicillin_allergy_flags_augmentin() -> None:
    patients = {p["patient_id"]: p for p in load_demo_patients()}
    ramesh = patients["pat_ramesh_01"]
    rules = load_safety_rules()

    alerts = evaluate_medication_safety(ramesh, rules)
    rule_ids = {a.rule_id for a in alerts}
    assert "ALLERGY_PENICILLIN" in rule_ids
    pen_alert = next(a for a in alerts if a.rule_id == "ALLERGY_PENICILLIN")
    assert pen_alert.severity == "high"
    assert pen_alert.requires_human_review is True


def test_intentional_dapt_is_not_flagged_as_duplicate() -> None:
    patients = {p["patient_id"]: p for p in load_demo_patients()}
    ramesh = patients["pat_ramesh_01"]
    rules = load_safety_rules()

    alerts = evaluate_medication_safety(ramesh, rules)
    assert not any(a.rule_id == "DUPLICATE_ANTIPLATELET" for a in alerts)


def test_duplicate_nsaid_and_anticoagulant_interaction_detected() -> None:
    rules = load_safety_rules()
    patient = {
        "allergies": [],
        "medications": [
            {"med_id": "m1", "clinical_name": "Apixaban 2.5 mg", "drug_class": "anticoagulant", "source_doc": "Discharge"},
            {"med_id": "m2", "clinical_name": "Ibuprofen 400 mg", "drug_class": "nsaid", "source_doc": "Walk-in"},
            {"med_id": "m3", "clinical_name": "Diclofenac 50 mg", "drug_class": "nsaid", "source_doc": "Pharmacy"},
        ],
    }

    alerts = evaluate_medication_safety(patient, rules)
    rule_ids = {a.rule_id for a in alerts}
    assert "DUPLICATE_NSAID" in rule_ids
    assert "BLEEDING_NSAID_ANTICOAGULANT" in rule_ids
