"""Plain-language teach-back checks for patient understanding."""

from __future__ import annotations

from typing import Any


TEACH_BACK_QUESTIONS = (
    "What is the main medicine you should take today?",
    "What warning symptom would make you seek emergency help?",
    "What is the next appointment or follow-up you need to book?",
)


def get_teach_back_questions() -> list[str]:
    return list(TEACH_BACK_QUESTIONS)


def evaluate_teach_back_answers(patient: dict[str, Any], answers: dict[str, str]) -> list[str]:
    """Flag missing or wrong answers; this does not diagnose or prescribe."""
    missing: list[str] = []
    med_names = {str(m.get("clinical_name", "")).lower() for m in patient.get("medications", [])}

    for index, question in enumerate(TEACH_BACK_QUESTIONS):
        answer = str(answers.get(str(index), "")).strip().lower()
        if not answer:
            missing.append(question)
            continue
        if index == 0 and med_names and not any(name and name in answer for name in med_names):
            missing.append(question)
        elif index == 1 and not any(word in answer for word in ("chest", "breath", "faint", "108", "112", "911", "emergency")):
            missing.append(question)
        elif index == 2 and not patient.get("followups"):
            continue
        elif index == 2:
            found = any(str(f.get("specialty", "")).lower() in answer for f in patient.get("followups", []))
            if not found:
                missing.append(question)
    return missing
