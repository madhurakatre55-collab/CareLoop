from core.teach_back import evaluate_teach_back_answers, get_teach_back_questions


def test_teach_back_flags_missing_and_wrong_answers():
    patient = {"medications": [{"clinical_name": "Metformin"}], "followups": [{"specialty": "Cardiology"}]}
    answers = {"0": "", "1": "No symptoms", "2": "Cardiology"}
    missed = evaluate_teach_back_answers(patient, answers)
    assert len(get_teach_back_questions()) == 3
    assert len(missed) == 2
