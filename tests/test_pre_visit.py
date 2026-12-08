from core.pre_visit import generate_pre_visit_questions


def test_pre_visit_questions_limit_and_deduplicate():
    patient = {"dose_schedule": [
        {"status": "missed", "med_name": "Metformin"},
        {"status": "missed", "med_name": "Metformin"},
    ]}
    questions = generate_pre_visit_questions(patient)
    assert len(questions) <= 5
    assert questions
    assert len(questions) == len(set(questions))
