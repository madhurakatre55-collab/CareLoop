from core.red_flags import escalate_red_flags


def test_emergency_red_flag_tier():
    rules = {
        "symptom_red_flags": ["chest_pain"],
        "symptom_yellow_flags": ["dizziness"],
        "thresholds": {"repeated_yellow_symptom_count": 2},
    }
    result = escalate_red_flags({"symptom_logs": [{"code": "chest_pain"}], "dose_schedule": []}, rules)
    assert result["tier"] == "Emergency now"
    assert "108" in result["emergency_numbers"]
    assert "112" in result["emergency_numbers"]
    assert "911" in result["emergency_numbers"]
