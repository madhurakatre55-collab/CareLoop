"""Core business logic and safety engines for CareLoop: Agentic Recovery Guardian."""

NON_MEDICAL_DEVICE_NOTICE = (
    "CareLoop is an educational hackathon prototype, not a medical device. "
    "It does not diagnose conditions, change prescribed doses, start or stop medicines, "
    "or replace doctors, pharmacists, nurses, or emergency care (call 108 / 112 / local ER in emergencies)."
)

ROLE_PERMISSIONS = {
    "patient": {
        "label_key": "role_patient",
        "capabilities": [
            "view_plain_recovery_plan",
            "confirm_own_doses",
            "report_symptoms",
            "upload_records",
            "add_doctor_questions",
        ],
    },
    "caregiver": {
        "label_key": "role_caregiver",
        "capabilities": [
            "view_care_tasks",
            "log_doses_for_patient",
            "log_symptoms_for_patient",
            "view_care_gaps",
            "prepare_doctor_update",
            "run_guardian_check",
        ],
    },
    "doctor": {
        "label_key": "role_doctor",
        "capabilities": [
            "view_clinical_handoff",
            "review_ai_drafts",
            "approve_or_hold_escalations",
            "add_clinician_notes",
        ],
    },
}
