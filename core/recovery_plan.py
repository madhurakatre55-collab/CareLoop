"""Merge extracted medical documents cleanly into the patient's longitudinal recovery plan."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from core.extraction import ExtractedMedicalRecord
from core.ingestion import load_safety_rules, sanitize_filename
from core.safety_engine import evaluate_medication_safety
from core.validation import sanitize_markdown_text


def apply_extracted_record(
    patient: dict[str, Any],
    record: ExtractedMedicalRecord,
    filename: str,
    engine_used: str,
    timestamp: str | None = None,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Merge extracted medications, allergies, follow-ups, labs, and instructions into patient state.
    """
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M")
    safe_name = sanitize_filename(filename)
    active_rules = rules or load_safety_rules()
    added_meds = 0
    resolved_labs = 0
    added_labs = 0
    added_followups = 0

    existing_allergens = {a.get("allergen", "").strip().lower() for a in patient.get("allergies", [])}
    for alg in record.allergies_mentioned:
        cleaned_alg = sanitize_markdown_text(alg, max_len=80)
        if cleaned_alg and cleaned_alg.lower() not in existing_allergens:
            patient.setdefault("allergies", []).append(
                {
                    "allergen": cleaned_alg,
                    "reaction": "Extracted from uploaded document",
                    "severity": "high",
                    "source": safe_name,
                }
            )
            existing_allergens.add(cleaned_alg.lower())

    existing_med_keys = {
        m.get("clinical_name", "").strip().lower().split()[0]
        for m in patient.get("medications", [])
        if m.get("clinical_name")
    }
    meds_list = patient.setdefault("medications", [])
    schedule_list = patient.setdefault("dose_schedule", [])

    for idx, em in enumerate(record.medications):
        tokens = em.clinical_name.strip().lower().split()
        if not tokens or tokens[0] in existing_med_keys:
            continue
        med_id = f"med_ext_{len(meds_list) + 1}_{idx}"
        candidate_med = {
            "med_id": med_id,
            "clinical_name": sanitize_markdown_text(em.clinical_name, max_len=120),
            "clinical_regimen": sanitize_markdown_text(em.clinical_regimen, max_len=160),
            "drug_class": sanitize_markdown_text(em.drug_class, max_len=60),
            "source_doc": f"{safe_name} ({ts[:10]})",
            "plain_schedule": {
                "en": em.plain_schedule_en,
                "hi": em.plain_schedule_hi or em.plain_schedule_en,
                "mr": em.plain_schedule_mr or em.plain_schedule_en,
            },
            "why": {"en": em.why_en, "hi": em.why_en, "mr": em.why_en},
            "warning": {"en": em.warning_en, "hi": em.warning_en, "mr": em.warning_en},
            "times": em.times or ["09:00"],
            "critical": em.critical,
            "flagged_hold": False,
        }

        # Check candidate medication against ALL safety allergy rules (not just Penicillin)
        probe_patient = {
            "allergies": patient.get("allergies", []),
            "medications": [candidate_med],
        }
        allergy_hits = [
            a for a in evaluate_medication_safety(probe_patient, active_rules) if a.category == "allergy_conflict"
        ]
        flagged_hold = bool(allergy_hits)
        candidate_med["flagged_hold"] = flagged_hold

        meds_list.append(candidate_med)
        existing_med_keys.add(tokens[0])
        added_meds += 1

        if not flagged_hold:
            for t_idx, time_str in enumerate(candidate_med["times"]):
                schedule_list.append(
                    {
                        "dose_id": f"dose_{med_id}_{t_idx}",
                        "med_id": med_id,
                        "slot_label": f"Scheduled ({time_str})",
                        "scheduled_time": time_str,
                        "status": "pending",
                        "confirmed_by": "",
                        "confirmed_at": "",
                        "note": f"Added from {safe_name}",
                    }
                )

    lab_orders = patient.setdefault("lab_orders", [])
    for lab in record.labs:
        if lab.status == "uploaded":
            matched_missing = False
            for existing in lab_orders:
                if existing.get("status") == "missing":
                    existing_tokens = set(existing.get("test_name", "").lower().replace(",", " ").split())
                    incoming_tokens = set(lab.test_name.lower().replace(",", " ").split()) | set(
                        lab.summary.lower().replace(":", " ").split()
                    )
                    if existing_tokens & incoming_tokens & {
                        "hba1c",
                        "glucose",
                        "kidney",
                        "creatinine",
                        "potassium",
                        "hemoglobin",
                        "crp",
                        "lft",
                    }:
                        existing["status"] = "uploaded"
                        existing["summary"] = f"Resolved via {safe_name}: {lab.summary}"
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

    existing_fu_specs = {f.get("specialty", "").lower() for f in patient.get("followups", [])}
    for fu in record.followups:
        spec = sanitize_markdown_text(fu.specialty, max_len=120)
        if spec and spec.lower() not in existing_fu_specs:
            patient.setdefault("followups", []).append(
                {
                    "followup_id": f"fu_ext_{len(patient.get('followups', [])) + 1}",
                    "specialty": spec,
                    "clinician": sanitize_markdown_text(fu.clinician, max_len=120),
                    "due_date": fu.due_date,
                    "days_remaining": fu.days_remaining,
                    "booked": fu.booked,
                    "prep_checklist": [
                        sanitize_markdown_text(p, max_len=180) for p in (fu.prep_checklist or ["Bring updated medicine list and reports"])
                    ],
                }
            )
            existing_fu_specs.add(spec.lower())
            added_followups += 1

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
            "title": f"Document processed: {safe_name}",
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
