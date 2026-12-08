"""Merge extracted medical documents cleanly into the patient's longitudinal recovery plan."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from core.extraction import ExtractedMedicalRecord


def apply_extracted_record(
    patient: dict[str, Any],
    record: ExtractedMedicalRecord,
    filename: str,
    engine_used: str,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """
    Merge extracted medications, allergies, follow-ups, labs, and instructions into patient state.

    Returns a compact summary dict describing what was added or resolved (e.g., closing a missing lab gap).
    """
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M")
    added_meds = 0
    resolved_labs = 0
    added_labs = 0
    added_followups = 0

    # Merge allergies
    existing_allergens = {a.get("allergen", "").strip().lower() for a in patient.get("allergies", [])}
    for alg in record.allergies_mentioned:
        if alg.strip() and alg.strip().lower() not in existing_allergens:
            patient.setdefault("allergies", []).append(
                {
                    "allergen": alg.strip(),
                    "reaction": "Extracted from uploaded document",
                    "severity": "high",
                    "source": filename,
                }
            )
            existing_allergens.add(alg.strip().lower())

    # Merge medications (dedupe by clinical base name)
    existing_med_keys = {m.get("clinical_name", "").strip().lower().split()[0] for m in patient.get("medications", []) if m.get("clinical_name")}
    meds_list = patient.setdefault("medications", [])
    schedule_list = patient.setdefault("dose_schedule", [])
    allergen_lower_set = {a.get("allergen", "").strip().lower() for a in patient.get("allergies", [])}

    for idx, em in enumerate(record.medications):
        first_word = em.clinical_name.strip().lower().split()[0]
        if first_word in existing_med_keys:
            continue
        med_id = f"med_ext_{len(meds_list) + 1}_{idx}"
        # Flag hold immediately if matches known penicillin allergy text
        flagged_hold = "penicillin" in allergen_lower_set and any(
            k in em.clinical_name.lower() or k in em.drug_class.lower()
            for k in ("amoxicillin", "augmentin", "penicillin", "ampicillin")
        )
        med_obj = {
            "med_id": med_id,
            "clinical_name": em.clinical_name,
            "clinical_regimen": em.clinical_regimen,
            "drug_class": em.drug_class,
            "source_doc": f"{filename} ({ts[:10]})",
            "plain_schedule": {
                "en": em.plain_schedule_en,
                "hi": em.plain_schedule_hi or em.plain_schedule_en,
                "mr": em.plain_schedule_mr or em.plain_schedule_en,
            },
            "why": {"en": em.why_en, "hi": em.why_en, "mr": em.why_en},
            "warning": {"en": em.warning_en, "hi": em.warning_en, "mr": em.warning_en},
            "times": em.times or ["09:00"],
            "critical": em.critical,
            "flagged_hold": flagged_hold,
        }
        meds_list.append(med_obj)
        existing_med_keys.add(first_word)
        added_meds += 1

        if not flagged_hold:
            for t_idx, time_str in enumerate(med_obj["times"]):
                schedule_list.append(
                    {
                        "dose_id": f"dose_{med_id}_{t_idx}",
                        "med_id": med_id,
                        "slot_label": f"Scheduled ({time_str})",
                        "scheduled_time": time_str,
                        "status": "pending",
                        "confirmed_by": "",
                        "confirmed_at": "",
                        "note": f"Added from {filename}",
                    }
                )

    # Merge labs & resolve matching missing lab orders when an uploaded lab report arrives
    lab_orders = patient.setdefault("lab_orders", [])
    for lab in record.labs:
        if lab.status == "uploaded":
            matched_missing = False
            for existing in lab_orders:
                if existing.get("status") == "missing":
                    existing_tokens = set(existing.get("test_name", "").lower().replace(",", " ").split())
                    incoming_tokens = set(lab.test_name.lower().replace(",", " ").split()) | set(lab.summary.lower().replace(":", " ").split())
                    if existing_tokens & incoming_tokens & {"hba1c", "glucose", "kidney", "creatinine", "potassium", "hemoglobin", "crp", "lft"}:
                        existing["status"] = "uploaded"
                        existing["summary"] = f"Resolved via {filename}: {lab.summary}"
                        resolved_labs += 1
                        matched_missing = True
                        break
            if not matched_missing:
                lab_orders.append(
                    {
                        "lab_id": f"lab_ext_{len(lab_orders) + 1}",
                        "test_name": lab.test_name,
                        "due_date": lab.due_date,
                        "status": "uploaded",
                        "summary": lab.summary,
                    }
                )
                added_labs += 1
        else:
            lab_orders.append(
                {
                    "lab_id": f"lab_ext_{len(lab_orders) + 1}",
                    "test_name": lab.test_name,
                    "due_date": lab.due_date,
                    "status": "missing",
                    "summary": lab.summary,
                }
            )
            added_labs += 1

    # Merge follow-ups
    existing_fu_specs = {f.get("specialty", "").lower() for f in patient.get("followups", [])}
    for fu in record.followups:
        if fu.specialty.lower() not in existing_fu_specs:
            patient.setdefault("followups", []).append(
                {
                    "followup_id": f"fu_ext_{len(patient.get('followups', [])) + 1}",
                    "specialty": fu.specialty,
                    "clinician": fu.clinician,
                    "due_date": fu.due_date,
                    "days_remaining": fu.days_remaining,
                    "booked": fu.booked,
                    "prep_checklist": fu.prep_checklist or ["Bring updated medicine list and reports"],
                }
            )
            existing_fu_specs.add(fu.specialty.lower())
            added_followups += 1

    # Append diet & warnings
    for tip in record.diet_and_lifestyle_en:
        en_tips = patient.setdefault("diet_and_lifestyle", {}).setdefault("en", [])
        if tip not in en_tips:
            en_tips.append(tip)
    for warn in record.warning_signs_en:
        en_warns = patient.setdefault("warning_signs", {}).setdefault("en", [])
        if warn not in en_warns:
            en_warns.append(warn)

    patient.setdefault("timeline_events", []).append(
        {
            "timestamp": ts,
            "category": "document",
            "title": f"Document processed: {filename}",
            "detail": f"[{engine_used}] {record.summary_plain_en}",
        }
    )

    return {
        "document_type": record.document_type,
        "summary": record.summary_plain_en,
        "added_meds": added_meds,
        "resolved_labs": resolved_labs,
        "added_labs": added_labs,
        "added_followups": added_followups,
        "engine_used": engine_used,
    }
