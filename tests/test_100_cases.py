"""100-case ephemeral test matrix for CareLoop (no dummy data persisted on disk)."""

from __future__ import annotations

import copy
import hashlib
import io
from pathlib import Path

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from agents.care_coordinator_agent import CareCoordinatorAgent
from agents.recovery_planner_agent import RecoveryPlannerAgent
from core.adherence import compute_adherence_summary, update_dose_status
from core.care_gaps import detect_care_gaps
from core.extraction import extract_medical_document
from core.handoff import (
    build_compact_handoff_payload,
    build_handoff_brief,
    format_handoff_markdown,
    generate_handoff_qr_bytes,
)
from core.ingestion import (
    DATA_DIR,
    get_sample_documents,
    ingest_text_note,
    ingest_uploaded_file,
    load_demo_patients,
    load_safety_rules,
)
from core.language import TRANSLATIONS, pick_localized, symptom_label, t
from core.notifications import build_prioritized_notifications
from core.safety_engine import evaluate_medication_safety
from core.timeline import append_timeline_event, build_longitudinal_timeline
from core.triage import assess_recovery_risk

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
RULES = load_safety_rules()
BASE_PATIENTS = {p["patient_id"]: p for p in load_demo_patients()}


def _blank_patient() -> dict:
    return {
        "patient_id": "ephemeral_test_patient",
        "name": "Test Ephemeral",
        "age": 60,
        "sex": "Female",
        "discharge_date": "2026-12-06",
        "hospital_name": "Test General Hospital",
        "primary_condition_clinical": "Post-op recovery",
        "primary_condition_plain": {"en": "Recovering at home", "hi": "घर पर आराम", "mr": "घरी विश्रांती"},
        "allergies": [],
        "medications": [],
        "dose_schedule": [],
        "adherence_history": [{"day": "Day 1", "adherence_pct": 100}],
        "symptom_logs": [],
        "vitals_logs": [],
        "followups": [],
        "lab_orders": [],
        "diet_and_lifestyle": {"en": ["Stay hydrated"]},
        "warning_signs": {"en": ["Chest pain"]},
        "doctor_questions": [],
        "timeline_events": [],
        "clinician_drafts": [],
    }


# ---------------------------------------------------------------------------
# Cases 001 - 020: Medication Safety & Allergy Cross-Reactivity
# ---------------------------------------------------------------------------
ALLERGY_CASES = [
    ("case_001_pen_amox", "Penicillin", "Amoxicillin 500 mg", "penicillin_antibiotic", "ALLERGY_PENICILLIN"),
    ("case_002_pen_aug", "Penicillin", "Augmentin 625 mg", "penicillin_antibiotic", "ALLERGY_PENICILLIN"),
    ("case_003_pen_amp", "Penicillin", "Ampicillin 500 mg", "penicillin_antibiotic", "ALLERGY_PENICILLIN"),
    ("case_004_pen_pip", "Penicillin", "Piperacillin-Tazobactam", "penicillin_antibiotic", "ALLERGY_PENICILLIN"),
    ("case_005_pen_clox", "Penicillin", "Cloxacillin 500 mg", "penicillin_antibiotic", "ALLERGY_PENICILLIN"),
    ("case_006_sulfa_smx", "Sulfa", "Sulfamethoxazole 400 mg", "other", "ALLERGY_SULFA"),
    ("case_007_sulfa_bactrim", "Sulfa drugs", "Bactrim DS", "other", "ALLERGY_SULFA"),
    ("case_008_sulfa_septran", "Sulfonamide", "Septran DS", "other", "ALLERGY_SULFA"),
    ("case_009_nsaid_ibu", "NSAID", "Ibuprofen 400 mg", "nsaid", "ALLERGY_NSAID"),
    ("case_010_nsaid_diclo", "NSAID", "Diclofenac 50 mg", "nsaid", "ALLERGY_NSAID"),
    ("case_011_nsaid_nap", "NSAID", "Naproxen 250 mg", "nsaid", "ALLERGY_NSAID"),
    ("case_012_nsaid_keto", "NSAID", "Ketorolac 10 mg", "nsaid", "ALLERGY_NSAID"),
    ("case_013_ceph_cef", "Cephalosporin", "Cefixime 200 mg", "cephalosporin", "ALLERGY_CEPHALOSPORIN"),
    ("case_014_ceph_ceftri", "Cephalosporin", "Ceftriaxone 1g", "cephalosporin", "ALLERGY_CEPHALOSPORIN"),
    ("case_015_ceph_alex", "Cephalosporin", "Cephalexin 500 mg", "cephalosporin", "ALLERGY_CEPHALOSPORIN"),
]


@pytest.mark.parametrize("case_id,allergen,drug_name,drug_class,expected_rule", ALLERGY_CASES)
def test_cases_001_015_allergy_cross_reactivity(
    case_id: str, allergen: str, drug_name: str, drug_class: str, expected_rule: str
) -> None:
    pt = _blank_patient()
    pt["allergies"].append({"allergen": allergen, "reaction": "Rash", "severity": "high"})
    pt["medications"].append({"med_id": "m1", "clinical_name": drug_name, "drug_class": drug_class, "source_doc": case_id})
    alerts = evaluate_medication_safety(pt, RULES)
    assert any(a.rule_id == expected_rule and a.severity == "high" for a in alerts)


DUPLICATE_AND_INTERACTION_CASES = [
    ("case_016_dup_statin", [("Atorvastatin 40 mg", "statin"), ("Rosuvastatin 20 mg", "statin")], "DUPLICATE_STATIN", True),
    ("case_017_dup_ppi", [("Pantoprazole 40 mg", "ppi"), ("Omeprazole 20 mg", "ppi")], "DUPLICATE_PPI", True),
    ("case_018_dup_ace", [("Ramipril 2.5 mg", "ace_inhibitor"), ("Enalapril 5 mg", "ace_inhibitor")], "DUPLICATE_ACE_INHIBITOR", True),
    ("case_019_nsaid_antiplatelet", [("Aspirin 75 mg", "antiplatelet"), ("Ibuprofen 400 mg", "nsaid")], "BLEEDING_NSAID_ANTIPLATELET", True),
    ("case_020_safe_combo", [("Metformin 500 mg", "biguanide"), ("Atorvastatin 40 mg", "statin")], "ANY", False),
]


@pytest.mark.parametrize("case_id,meds,expected_rule,should_flag", DUPLICATE_AND_INTERACTION_CASES)
def test_cases_016_020_duplicates_and_interactions(
    case_id: str, meds: list[tuple[str, str]], expected_rule: str, should_flag: bool
) -> None:
    pt = _blank_patient()
    for idx, (cname, dclass) in enumerate(meds):
        pt["medications"].append({"med_id": f"m_{idx}", "clinical_name": cname, "drug_class": dclass, "source_doc": case_id})
    alerts = evaluate_medication_safety(pt, RULES)
    if should_flag:
        assert any(a.rule_id == expected_rule for a in alerts)
    else:
        assert alerts == []


# ---------------------------------------------------------------------------
# Cases 021 - 040: Clinical Safety Triage (Green / Yellow / Red) & Guardrails
# ---------------------------------------------------------------------------
TRIAGE_CASES = [
    ("case_021_red_chest", [("chest_pain", "moderate")], 100.0, "red", True),
    ("case_022_red_sob", [("shortness_of_breath", "moderate")], 100.0, "red", True),
    ("case_023_red_faint", [("fainting", "moderate")], 100.0, "red", True),
    ("case_024_red_bleed", [("severe_bleeding", "moderate")], 100.0, "red", True),
    ("case_025_red_stroke_face", [("facial_droop_or_slurred_speech", "moderate")], 100.0, "red", True),
    ("case_026_red_stroke_weak", [("one_sided_weakness", "moderate")], 100.0, "red", True),
    ("case_027_red_severe_generic", [("mild_fatigue", "severe")], 100.0, "red", True),
    ("case_028_yellow_dizzy_1x", [("dizziness", "moderate")], 100.0, "yellow", False),
    ("case_029_yellow_dizzy_2x", [("dizziness", "moderate"), ("dizziness", "moderate")], 100.0, "yellow", True),
    ("case_030_yellow_hypo_2x", [("sweating_or_shakiness", "moderate"), ("sweating_or_shakiness", "moderate")], 100.0, "yellow", True),
    ("case_031_yellow_conf_2x", [("confusion", "moderate"), ("confusion", "moderate")], 100.0, "yellow", True),
    ("case_032_yellow_fever_1x", [("fever", "mild")], 100.0, "yellow", False),
    ("case_033_yellow_fever_2x", [("fever", "moderate"), ("fever", "moderate")], 100.0, "yellow", True),
    ("case_034_yellow_wound_1x", [("wound_redness_or_oozing", "mild")], 100.0, "yellow", False),
    ("case_035_yellow_calf_1x", [("calf_swelling", "moderate")], 100.0, "yellow", False),
    ("case_036_yellow_stools_1x", [("dark_stools", "moderate")], 100.0, "yellow", False),
    ("case_037_yellow_vomit_2x", [("persistent_vomiting", "moderate"), ("persistent_vomiting", "moderate")], 100.0, "yellow", True),
    ("case_038_yellow_low_adh_75", [], 75.0, "yellow", False),
    ("case_039_green_mild_fatigue", [("mild_fatigue", "mild")], 100.0, "green", False),
    ("case_040_green_exact_80", [], 80.0, "green", False),
]


@pytest.mark.parametrize("case_id,sym_tuples,adh_pct,expected_tier,expected_draft", TRIAGE_CASES)
def test_cases_021_040_triage_and_guardrails(
    case_id: str, sym_tuples: list[tuple[str, str]], adh_pct: float, expected_tier: str, expected_draft: bool
) -> None:
    pt = _blank_patient()
    for idx, (code, sev) in enumerate(sym_tuples):
        pt["symptom_logs"].append(
            {"symptom_id": f"{case_id}_{idx}", "code": code, "label": code, "severity": sev, "timestamp": "2026-12-08 10:00"}
        )
    # Construct schedule matching adh_pct (4 decided doses -> 3/4 = 75%, 4/5 = 80%, 4/4 = 100%)
    if adh_pct == 75.0:
        statuses = ["taken", "taken", "taken", "missed"]
    elif adh_pct == 80.0:
        statuses = ["taken", "taken", "taken", "taken", "missed"]
    else:
        statuses = ["taken", "taken"]
    pt["medications"].append({"med_id": "m_noncrit", "clinical_name": "Vitamin D", "critical": False})
    for idx, st_val in enumerate(statuses):
        pt["dose_schedule"].append({"dose_id": f"d_{idx}", "med_id": "m_noncrit", "slot_label": "Day", "status": st_val})

    adh = compute_adherence_summary(pt)
    triage = assess_recovery_risk(pt, RULES, [], adh)
    assert triage.risk_level == expected_tier
    assert triage.escalation_draft_needed is expected_draft
    # Guardrail check: never output prohibited clinical autonomy
    combined = (triage.recommended_human_action + " " + triage.emergency_notice).lower()
    for forbidden in ("diagnosed with", "stop taking", "start taking", "increase dose", "prevented readmission"):
        assert forbidden not in combined


# ---------------------------------------------------------------------------
# Cases 041 - 060: Care-Gap Detection & Resolution Boundaries
# ---------------------------------------------------------------------------
FOLLOWUP_GAP_CASES = [
    ("case_041_fu_0d_unbooked", 0, False, True, "high"),
    ("case_042_fu_1d_unbooked", 1, False, True, "high"),
    ("case_043_fu_2d_unbooked", 2, False, True, "high"),
    ("case_044_fu_3d_unbooked", 3, False, True, "high"),
    ("case_045_fu_4d_unbooked", 4, False, True, "medium"),
    ("case_046_fu_5d_unbooked", 5, False, False, ""),
    ("case_047_fu_10d_unbooked", 10, False, False, ""),
    ("case_048_fu_2d_booked", 2, True, False, ""),
]


@pytest.mark.parametrize("case_id,days_rem,booked,expect_gap,expect_prio", FOLLOWUP_GAP_CASES)
def test_cases_041_048_followup_gap_boundaries(
    case_id: str, days_rem: int, booked: bool, expect_gap: bool, expect_prio: str
) -> None:
    pt = _blank_patient()
    pt["followups"].append(
        {"followup_id": case_id, "specialty": "Cardiology", "clinician": "Dr. X", "due_date": "2026-12-10", "days_remaining": days_rem, "booked": booked}
    )
    gaps = detect_care_gaps(pt, RULES, compute_adherence_summary(pt))
    fu_gaps = [g for g in gaps if g.gap_type == "unbooked_followup"]
    assert bool(fu_gaps) is expect_gap
    if expect_gap:
        assert fu_gaps[0].priority == expect_prio


OTHER_CARE_GAP_CASES = [
    ("case_049_missing_lab_hba1c", "lab", "missing", "missing_lab", True),
    ("case_050_uploaded_lab_hba1c", "lab", "uploaded", "missing_lab", False),
    ("case_051_missing_lab_crp", "lab", "missing", "missing_lab", True),
    ("case_052_held_med", "med_hold", True, "unverified_med", True),
    ("case_053_active_med", "med_hold", False, "unverified_med", False),
    ("case_054_missed_crit_dose", "dose", "missed", "missed_dose", True),
    ("case_055_help_crit_dose", "dose", "needs_help", "missed_dose", True),
    ("case_056_taken_crit_dose", "dose", "taken", "missed_dose", False),
    ("case_057_pending_crit_dose", "dose", "pending", "missed_dose", False),
    ("case_058_pending_draft", "draft", "pending_review", "pending_clinician_review", True),
    ("case_059_approved_draft", "draft", "approved", "pending_clinician_review", False),
    ("case_060_held_draft", "draft", "held", "pending_clinician_review", False),
]


@pytest.mark.parametrize("case_id,kind,val,expected_type,expect_present", OTHER_CARE_GAP_CASES)
def test_cases_049_060_care_gap_variants(
    case_id: str, kind: str, val: object, expected_type: str, expect_present: bool
) -> None:
    pt = _blank_patient()
    if kind == "lab":
        pt["lab_orders"].append({"lab_id": case_id, "test_name": "HbA1c", "status": val})
    elif kind == "med_hold":
        pt["medications"].append({"med_id": "m1", "clinical_name": "Augmentin", "flagged_hold": bool(val)})
    elif kind == "dose":
        pt["medications"].append({"med_id": "m1", "clinical_name": "Metformin", "critical": True})
        pt["dose_schedule"].append({"dose_id": "d1", "med_id": "m1", "slot_label": "Dinner", "status": val})
    elif kind == "draft":
        pt["clinician_drafts"].append({"draft_id": "dr1", "title": "Draft", "status": val})

    gaps = detect_care_gaps(pt, RULES, compute_adherence_summary(pt))
    found = [g for g in gaps if g.gap_type == expected_type]
    assert bool(found) is expect_present


# ---------------------------------------------------------------------------
# Cases 061 - 080: Document Ingestion, Extraction & Reconciliation
# ---------------------------------------------------------------------------
EXTRACTION_TEXT_CASES = [
    ("case_061_augmentin_rx", "Rx: Tab Augmentin 625 mg BD after food", "Amoxicillin-Clavulanate", 1),
    ("case_062_ibuprofen_note", "Advised Tab Ibuprofen 400 mg BD for knee ache", "Ibuprofen", 1),
    ("case_063_diclofenac_note", "Rx: Tab Diclofenac 50 mg BD", "Diclofenac", 1),
    ("case_064_paracetamol_note", "Tab Paracetamol 500 mg SOS fever", "Paracetamol", 1),
    ("case_065_pantoprazole_note", "Tab Pantoprazole 40 mg OD before breakfast", "Pantoprazole", 1),
    ("case_066_cefixime_note", "Tab Cefixime 200 mg BD x 5 days", "Cefixime", 1),
    ("case_067_metformin_note", "Tab Metformin 500 mg BD after meals", "Metformin", 1),
    ("case_068_multi_med_discharge", "Discharge Summary: Tab Pantoprazole 40 mg + Tab Paracetamol 650 mg + Tab Cefixime 200 mg", "Cefixime", 3),
    ("case_069_allergy_extract", "Known Allergies: Sulfa drugs and Penicillin", "", 0),
    ("case_070_empty_note", "   ", "", 0),
]


@pytest.mark.parametrize("case_id,raw_text,expected_med_substr,min_meds", EXTRACTION_TEXT_CASES)
def test_cases_061_070_text_extraction(
    case_id: str, raw_text: str, expected_med_substr: str, min_meds: int
) -> None:
    doc = ingest_text_note(raw_text, title=f"{case_id}.txt")
    rec, engine, warn = extract_medical_document(doc, cloud_consent_granted=False)
    assert engine == "offline-demo-parser"
    assert warn is None
    assert len(rec.medications) >= min_meds
    if expected_med_substr:
        assert any(expected_med_substr in m.clinical_name for m in rec.medications)
    if case_id == "case_069_allergy_extract":
        assert {"Sulfa", "Penicillin"}.issubset(set(rec.allergies_mentioned))


def _make_image_bytes(fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(15, 107, 117)).save(buf, format=fmt)
    return buf.getvalue()


BINARY_INGESTION_CASES = [
    ("case_071_png", "scan.png", _make_image_bytes("PNG"), "image", "image/png"),
    ("case_072_jpg", "rx.jpg", _make_image_bytes("JPEG"), "image", "image/jpeg"),
    ("case_073_jpeg", "lab.jpeg", _make_image_bytes("JPEG"), "image", "image/jpeg"),
    ("case_074_pdf", "discharge.pdf", b"%PDF-1.4\n1 0 obj <<>> endobj\ntrailer <<>>\n%%EOF", "pdf", "application/pdf"),
    ("case_075_txt", "notes.txt", b"Discharge\nTab Metformin 500 mg", "text", "text/plain"),
]


@pytest.mark.parametrize("case_id,fname,payload,exp_mod,exp_mime", BINARY_INGESTION_CASES)
def test_cases_071_075_file_ingestion_modalities(
    case_id: str, fname: str, payload: bytes, exp_mod: str, exp_mime: str
) -> None:
    doc = ingest_uploaded_file(fname, payload)
    assert doc.modality == exp_mod
    assert doc.mime_type == exp_mime
    assert len(doc.to_base64()) > 0
    rec, _, _ = extract_medical_document(doc, cloud_consent_granted=False)
    assert rec.summary_plain_en


def test_case_076_walkin_conflict_reconciliation() -> None:
    coord = CareCoordinatorAgent()
    samples = get_sample_documents()
    pt = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    pt["medications"] = [m for m in pt["medications"] if m["med_id"] != "med_augmentin"]
    doc = ingest_text_note(samples["walkin_conflict"]["text"], title=samples["walkin_conflict"]["filename"])
    stats, cycle, _ = coord.ingest_and_reconcile(pt, doc, RULES, lang="en")
    assert stats["added_meds"] == 2
    assert any(a.rule_id == "ALLERGY_PENICILLIN" for a in cycle.sentinel.safety_alerts)


def test_case_077_duplicate_upload_deduplication() -> None:
    coord = CareCoordinatorAgent()
    samples = get_sample_documents()
    pt = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    doc = ingest_text_note(samples["walkin_conflict"]["text"], title=samples["walkin_conflict"]["filename"])
    stats_dup, _, _ = coord.ingest_and_reconcile(pt, doc, RULES, lang="en")
    assert stats_dup["added_meds"] == 1  # Paracetamol added once; Augmentin deduped


def test_case_078_lab_report_closes_missing_lab_gap() -> None:
    coord = CareCoordinatorAgent()
    samples = get_sample_documents()
    pt = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    doc = ingest_text_note(samples["lab_report_upload"]["text"], title=samples["lab_report_upload"]["filename"])
    stats, cycle, _ = coord.ingest_and_reconcile(pt, doc, RULES, lang="en")
    assert stats["resolved_labs"] == 1
    assert not any(g.gap_type == "missing_lab" for g in cycle.sentinel.care_gaps)


def test_case_079_nsaid_note_triggers_bleeding_caution() -> None:
    coord = CareCoordinatorAgent()
    samples = get_sample_documents()
    pt = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    doc = ingest_text_note(samples["nsaid_bleed_risk"]["text"], title=samples["nsaid_bleed_risk"]["filename"])
    stats, cycle, _ = coord.ingest_and_reconcile(pt, doc, RULES, lang="en")
    assert stats["added_meds"] == 1
    assert any(a.rule_id == "BLEEDING_NSAID_ANTIPLATELET" for a in cycle.sentinel.safety_alerts)


def test_case_080_timeline_captures_sequential_documents() -> None:
    coord = CareCoordinatorAgent()
    samples = get_sample_documents()
    pt = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    before = len(pt["timeline_events"])
    for key in ("lab_report_upload", "nsaid_bleed_risk"):
        doc = ingest_text_note(samples[key]["text"], title=samples[key]["filename"])
        coord.ingest_and_reconcile(pt, doc, RULES, lang="en")
    assert len(build_longitudinal_timeline(pt)) == before + 2


# ---------------------------------------------------------------------------
# Cases 081 - 090: Adherence, Timeline, Notifications & QR Handoff
# ---------------------------------------------------------------------------
def test_case_081_initial_adherence_100() -> None:
    pt = copy.deepcopy(BASE_PATIENTS["pat_sunita_02"])
    s = compute_adherence_summary(pt)
    assert s.adherence_pct == 100.0 and s.pending_count == 1


def test_case_082_missed_critical_dose_lowers_adherence() -> None:
    pt = copy.deepcopy(BASE_PATIENTS["pat_sunita_02"])
    update_dose_status(pt, "dose_api_2000", "missed", actor_role="caregiver", note="Skipped")
    s = compute_adherence_summary(pt)
    assert s.adherence_pct == 80.0 and len(s.overdue_critical_doses) == 1


def test_case_083_correcting_dose_to_taken_restores_100() -> None:
    pt = copy.deepcopy(BASE_PATIENTS["pat_sunita_02"])
    update_dose_status(pt, "dose_api_2000", "missed", actor_role="caregiver")
    update_dose_status(pt, "dose_api_2000", "taken", actor_role="caregiver")
    s = compute_adherence_summary(pt)
    assert s.adherence_pct == 100.0 and s.overdue_critical_doses == []


def test_case_084_unknown_dose_returns_none() -> None:
    pt = copy.deepcopy(BASE_PATIENTS["pat_sunita_02"])
    assert update_dose_status(pt, "does_not_exist", "taken") is None


def test_case_085_timeline_sorts_newest_first() -> None:
    pt = _blank_patient()
    append_timeline_event(pt, "vitals", "Old", "110/70", timestamp="2026-12-01 08:00")
    append_timeline_event(pt, "vitals", "New", "122/78", timestamp="2099-01-01 08:00")
    tl = build_longitudinal_timeline(pt)
    assert tl[0]["title"] == "New" and tl[-1]["title"] == "Old"


def test_case_086_notifications_sorted_by_priority() -> None:
    ramesh = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    cycle = CareCoordinatorAgent().run_guardian_cycle(ramesh, RULES, lang="en")
    prio_ranks = {"urgent": 0, "high": 1, "medium": 2, "info": 3}
    ranks = [prio_ranks[n.priority] for n in cycle.notifications]
    assert ranks == sorted(ranks)


def test_case_087_acknowledged_notifications_sink() -> None:
    ramesh = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    cycle = CareCoordinatorAgent().run_guardian_cycle(ramesh, RULES, lang="en")
    first_id = cycle.notifications[0].notif_id
    notifs = build_prioritized_notifications(
        ramesh, cycle.sentinel.safety_alerts, cycle.sentinel.triage, cycle.sentinel.care_gaps, existing_acked={first_id}
    )
    assert any(n.notif_id == first_id and n.acknowledged for n in notifs)


def test_case_088_handoff_markdown_includes_vitals() -> None:
    ramesh = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    ramesh["vitals_logs"] = [{"timestamp": "2026-12-08 09:00", "bp": "126/80", "sugar": "142", "temp": "98.4", "spo2": "98%"}]
    cycle = CareCoordinatorAgent().run_guardian_cycle(ramesh, RULES, lang="en")
    md = format_handoff_markdown(cycle.handoff_brief)
    assert "Home Vitals" in md and "126/80" in md


def test_case_089_compact_handoff_share_link_format() -> None:
    ramesh = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    cycle = CareCoordinatorAgent().run_guardian_cycle(ramesh, RULES, lang="en")
    compact_json, share_link = build_compact_handoff_payload(cycle.handoff_brief)
    assert "R. K." in compact_json and "Ramesh Kulkarni" not in compact_json and "expires_at" in compact_json
    assert share_link.startswith("?handoff_ref=") and "Ramesh" not in share_link and "pat_ramesh_01" not in share_link


def test_case_090_qr_code_png_generation() -> None:
    ramesh = copy.deepcopy(BASE_PATIENTS["pat_ramesh_01"])
    cycle = CareCoordinatorAgent().run_guardian_cycle(ramesh, RULES, lang="en")
    compact_json, _ = build_compact_handoff_payload(cycle.handoff_brief)
    qr_bytes = generate_handoff_qr_bytes(compact_json)
    assert qr_bytes[:8] == b"\x89PNG\r\n\x1a\n" and len(qr_bytes) > 200


# ---------------------------------------------------------------------------
# Cases 091 - 100: Multilingual Translations, Live AppTest & Clean Disk Invariant
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lang_code", ["en", "hi", "mr"])
def test_cases_091_093_complete_translations(lang_code: str) -> None:
    for key in TRANSLATIONS:
        val = t(key, lang_code)
        assert isinstance(val, str) and len(val.strip()) > 0
    for code in ("dizziness", "chest_pain", "fever"):
        assert len(symptom_label(code, lang_code).strip()) > 0


@pytest.mark.parametrize("pid", ["pat_ramesh_01", "pat_sunita_02", "pat_aarav_03"])
def test_cases_094_096_spoken_summary_and_apptest_per_patient(pid: str) -> None:
    planner = RecoveryPlannerAgent()
    pt = BASE_PATIENTS[pid]
    for lang_code in ("en", "hi", "mr"):
        spoken = planner.build_spoken_summary(pt, lang=lang_code)
        assert pt["name"] in spoken
        assert pick_localized(pt["primary_condition_plain"], lang_code)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.selectbox(key="active_patient_id").set_value(pid).run()
    assert not at.exception


def test_case_097_patient_urgent_symptom_elevates_ui_to_red() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.segmented_control(key="pat_subnav_pat_ramesh_01").set_value("nav_symptoms").run()
    at.selectbox(key="pat_sym_code").set_value("chest_pain")
    at.segmented_control(key="pat_sym_severity").set_value("severe")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert any("108" in e.value or "Red" in e.value or "Urgent" in e.value for e in at.error)


def test_case_098_caregiver_vitals_and_booking_flow() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.button(key="hero_switch_Caregiver_view").click().run()
    at.segmented_control(key="cg_subnav_pat_ramesh_01").set_value("caregiver_vitals_heading").run()
    at.text_input(key="cg_bp").set_value("122/78")
    at.text_input(key="cg_sugar").set_value("138")
    at.form_submit_button[0].click().run()
    assert not at.exception

    at.segmented_control(key="cg_subnav_pat_ramesh_01").set_value("care_gaps_heading").run()
    at.button(key="book_fu_fu_cardio_01_0").click().run()
    assert not at.exception


def test_case_099_doctor_handoff_shows_vitals_and_qr() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.button(key="hero_switch_Caregiver_view").click().run()
    at.segmented_control(key="cg_subnav_pat_ramesh_01").set_value("caregiver_vitals_heading").run()
    at.text_input(key="cg_bp").set_value("122/78")
    at.form_submit_button[0].click().run()

    at.button(key="hero_switch_Doctor_view").click().run()
    assert not at.exception
    assert any("122/78" in c.value for c in at.caption)
    assert len(at.get("image")) >= 1


def test_case_100_no_dummy_data_persisted_on_disk() -> None:
    demo_path = DATA_DIR / "demo_patients.json"
    rules_path = DATA_DIR / "safety_rules.json"
    assert demo_path.is_file() and rules_path.is_file()
    assert len(load_demo_patients()) == 3
    assert not (DATA_DIR / "local_state.json").exists()
