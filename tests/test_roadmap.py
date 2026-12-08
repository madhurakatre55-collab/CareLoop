from core.roadmap import build_ics_calendar, build_readmission_snapshot, build_refill_review


def test_roadmap_helpers_are_rule_based_and_safe():
    patient = {
        "followups": [{"followup_id": "fu_1", "specialty": "Cardiology", "clinician": "Dr. Test", "due_date": "2026-12-11", "booked": False}],
        "medications": [{"med_id": "med_1", "clinical_name": "Metformin", "clinical_regimen": "Existing regimen"}],
    }
    ics = build_ics_calendar(patient)
    refills = build_refill_review(patient)
    assert "BEGIN:VCALENDAR" in ics and "STATUS:TENTATIVE" in ics
    assert refills[0]["name"] == "Metformin"

    class Obj:
        pass
    cycle = Obj()
    cycle.sentinel = Obj()
    cycle.sentinel.adherence = type("A", (), {"missed_count": 1, "adherence_pct": 80})()
    cycle.sentinel.triage = type("T", (), {"risk_level": "yellow"})()
    cycle.sentinel.care_gaps = []
    cycle.sentinel.safety_alerts = []
    snapshot = build_readmission_snapshot(patient, cycle)
    assert snapshot["disclaimer"].startswith("A transparent recovery summary")
