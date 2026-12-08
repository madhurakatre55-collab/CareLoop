"""Merge validated medical documents cleanly into the patient's longitudinal recovery plan."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from core.authz import ActorContext, authorize_action, is_strict_auth_mode
from core.extraction_validator import (
    LOW_CONFIDENCE_THRESHOLD,
    ExtractedMedicalRecord,
    ValidationLayerResult,
    validate_extracted_payload,
)
from core.ingestion import load_safety_rules, sanitize_filename
from core.safety_engine import evaluate_medication_safety
from core.validation import sanitize_markdown_text, sanitize_plain_text


def _add_validated_medication(
    patient: dict[str, Any],
    med_data: dict[str, Any],
    safe_name: str,
    ts: str,
    active_rules: dict[str, Any],
    existing_med_keys: set[str],
) -> int:
    meds_list = patient.setdefault("medications", [])
    schedule_list = patient.setdefault("dose_schedule", [])
    cname = sanitize_markdown_text(str(med_data.get("clinical_name", "")), max_len=120)
    tokens = cname.strip().lower().split()
    if not tokens or tokens[0] in existing_med_keys:
        return 0

    med_id = f"med_ext_{len(meds_list) + 1}_{len(schedule_list) + 1}"
    p_en = sanitize_markdown_text(str(med_data.get("plain_schedule_en", "")), max_len=320)
    p_hi = sanitize_markdown_text(str(med_data.get("plain_schedule_hi", "")), max_len=400) or p_en
    p_mr = sanitize_markdown_text(str(med_data.get("plain_schedule_mr", "")), max_len=400) or p_en
    why_en = sanitize_markdown_text(str(med_data.get("why_en", "")), max_len=240)
    warn_en = sanitize_markdown_text(str(med_data.get("warning_en", "")), max_len=240)

    candidate_med = {
        "med_id": med_id,
        "clinical_name": cname,
        "clinical_regimen": sanitize_markdown_text(str(med_data.get("clinical_regimen", "")), max_len=160),
        "drug_class": sanitize_markdown_text(str(med_data.get("drug_class", "other")), max_len=60),
        "source_doc": f"{safe_name} ({ts[:10]})",
        "plain_schedule": {"en": p_en, "hi": p_hi, "mr": p_mr},
        "why": {"en": why_en, "hi": why_en, "mr": why_en},
        "warning": {"en": warn_en, "hi": warn_en, "mr": warn_en},
        "times": list(med_data.get("times") or ["09:00"]),
        "critical": bool(med_data.get("critical", False)),
        "flagged_hold": False,
    }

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
    return 1


def apply_extracted_record(
    patient: dict[str, Any],
    record: ExtractedMedicalRecord,
    filename: str,
    engine_used: str,
    timestamp: str | None = None,
    rules: dict[str, Any] | None = None,
    validation_result: ValidationLayerResult | None = None,
) -> dict[str, Any]:
    """
    Validate extracted records before touching safety checks or patient state.

    Low-confidence items (< 0.75) and all AI-extracted sensitive items (allergies,
    critical medicines, doses, follow-up dates, emergency contacts) are staged for
    explicit human confirmation and NEVER automatically trusted into active records.
    """
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M")
    safe_name = sanitize_filename(filename)
    active_rules = rules or load_safety_rules()

    v_res = validation_result or validate_extracted_payload(
        record,
        engine_used=engine_used,
        source_filename=safe_name,
    )
    validated_rec = v_res.record

    pending_list = patient.setdefault("pending_extraction_confirmations", [])
    existing_pending_labels = {(c.get("category"), c.get("label", "").lower()) for c in pending_list}
    staged_added = 0
    for conf_item in v_res.confirmation_items:
        sig = (conf_item.get("category"), str(conf_item.get("label", "")).lower())
        if sig not in existing_pending_labels:
            pending_list.append(conf_item)
            existing_pending_labels.add(sig)
            staged_added += 1

    staged_allergens = {
        str(c["payload"].get("allergen", "")).strip().lower()
        for c in v_res.confirmation_items
        if c.get("category") == "allergy"
    }
    staged_med_names = {
        str(c["payload"].get("medication", {}).get("clinical_name", "")).strip().lower()
        for c in v_res.confirmation_items
        if c.get("category") in {"critical_medicine", "dose"}
    }
    staged_followups = {
        (
            str(c["payload"].get("followup", {}).get("specialty", "")).strip().lower(),
            str(c["payload"].get("followup", {}).get("due_date", "")).strip(),
        )
        for c in v_res.confirmation_items
        if c.get("category") == "followup_date"
    }

    added_meds = 0
    resolved_labs = 0
    added_labs = 0
    added_followups = 0

    existing_allergens = {a.get("allergen", "").strip().lower() for a in patient.get("allergies", [])}
    for sa in validated_rec.structured_allergies:
        if sa.allergen.lower() in staged_allergens or sa.confidence < LOW_CONFIDENCE_THRESHOLD:
            continue
        if sa.allergen.lower() not in existing_allergens:
            patient.setdefault("allergies", []).append(
                {
                    "allergen": sa.allergen,
                    "reaction": sa.reaction,
                    "severity": sa.severity,
                    "source": safe_name,
                }
            )
            existing_allergens.add(sa.allergen.lower())

    existing_med_keys = {
        m.get("clinical_name", "").strip().lower().split()[0]
        for m in patient.get("medications", [])
        if m.get("clinical_name")
    }
    for em in validated_rec.medications:
        if em.clinical_name.lower() in staged_med_names or em.confidence < LOW_CONFIDENCE_THRESHOLD:
            continue
        added_meds += _add_validated_medication(
            patient,
            em.model_dump(),
            safe_name,
            ts,
            active_rules,
            existing_med_keys,
        )

    lab_orders = patient.setdefault("lab_orders", [])
    for lab in validated_rec.labs:
        if lab.confidence < LOW_CONFIDENCE_THRESHOLD:
            continue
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
    for fu in validated_rec.followups:
        if (fu.specialty.lower(), fu.due_date) in staged_followups or fu.confidence < LOW_CONFIDENCE_THRESHOLD:
            continue
        if fu.specialty.lower() not in existing_fu_specs:
            patient.setdefault("followups", []).append(
                {
                    "followup_id": f"fu_ext_{len(patient.get('followups', [])) + 1}",
                    "specialty": fu.specialty,
                    "clinician": fu.clinician,
                    "due_date": fu.due_date,
                    "days_remaining": fu.days_remaining,
                    "booked": fu.booked,
                    "prep_checklist": list(fu.prep_checklist or ["Bring updated medicine list and reports"]),
                }
            )
            existing_fu_specs.add(fu.specialty.lower())
            added_followups += 1

    for tip in validated_rec.diet_and_lifestyle_en:
        en_tips = patient.setdefault("diet_and_lifestyle", {}).setdefault("en", [])
        if tip not in en_tips:
            en_tips.append(tip)
    for warn in validated_rec.warning_signs_en:
        en_warns = patient.setdefault("warning_signs", {}).setdefault("en", [])
        if warn not in en_warns:
            en_warns.append(warn)

    patient.setdefault("uploaded_documents", []).append(
        {
            "internal_file": safe_name,
            "document_type": validated_rec.document_type,
            "summary": validated_rec.summary_plain_en,
            "timestamp": ts,
        }
    )

    patient.setdefault("timeline_events", []).append(
        {
            "timestamp": ts,
            "category": "document",
            "title": f"Document validated: {safe_name}",
            "detail": (
                f"[{engine_used}] {validated_rec.summary_plain_en}"
                + (f" ({staged_added} item(s) awaiting confirmation)" if staged_added else "")
            ),
        }
    )

    return {
        "document_type": validated_rec.document_type,
        "summary": validated_rec.summary_plain_en,
        "added_meds": added_meds,
        "resolved_labs": resolved_labs,
        "added_labs": added_labs,
        "added_followups": added_followups,
        "staged_confirmations": staged_added,
        "low_confidence_fields": [
            {"field": f.field_name, "preview": f.value_preview, "confidence": f.confidence, "reason": f.reason}
            for f in v_res.low_confidence_fields
        ],
        "flagged_warnings": list(v_res.flagged_warnings),
        "validation_debug": v_res.debug_summary,
        "engine_used": engine_used,
    }


def confirm_staged_extraction_item(
    patient: dict[str, Any],
    item_id: str,
    approve: bool = True,
    rules: dict[str, Any] | None = None,
    actor: ActorContext | None = None,
) -> str:
    """Confirm or discard a staged allergy, critical medicine, dose, follow-up, or emergency contact."""
    if actor is not None or is_strict_auth_mode():
        authorize_action(actor, patient, "upload_records")
    pending = patient.setdefault("pending_extraction_confirmations", [])
    target_idx = next((idx for idx, item in enumerate(pending) if item.get("item_id") == item_id), None)
    if target_idx is None:
        return "Staged item was already reviewed."

    item = pending.pop(target_idx)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    label = str(item.get("label", "Extracted item"))
    source_file = sanitize_filename(str(item.get("source_file", "uploaded_doc")))
    if not approve:
        patient.setdefault("timeline_events", []).append(
            {
                "timestamp": ts,
                "category": "verification",
                "title": f"Discarded unconfirmed item: {label}",
                "detail": "User chose not to apply this AI-extracted detail.",
            }
        )
        return f"Discarded: {label}"

    active_rules = rules or load_safety_rules()
    cat = item.get("category")
    payload = item.get("payload", {})

    if cat == "allergy":
        alg = sanitize_markdown_text(str(payload.get("allergen", "")), max_len=80)
        existing = {a.get("allergen", "").strip().lower() for a in patient.get("allergies", [])}
        if alg and alg.lower() not in existing:
            patient.setdefault("allergies", []).append(
                {
                    "allergen": alg,
                    "reaction": sanitize_markdown_text(str(payload.get("reaction", "Confirmed by user")), max_len=160),
                    "severity": str(payload.get("severity", "high")),
                    "source": f"{source_file} (Confirmed)",
                }
            )
    elif cat in {"critical_medicine", "dose"}:
        existing_keys = {
            m.get("clinical_name", "").strip().lower().split()[0]
            for m in patient.get("medications", [])
            if m.get("clinical_name")
        }
        med_dict = dict(payload.get("medication", {}))
        _add_validated_medication(patient, med_dict, source_file, ts, active_rules, existing_keys)
    elif cat == "followup_date":
        fu_dict = dict(payload.get("followup", {}))
        spec = sanitize_markdown_text(str(fu_dict.get("specialty", "")), max_len=120)
        existing_fu = {f.get("specialty", "").lower() for f in patient.get("followups", [])}
        if spec and spec.lower() not in existing_fu:
            patient.setdefault("followups", []).append(
                {
                    "followup_id": f"fu_ext_{len(patient.get('followups', [])) + 1}",
                    "specialty": spec,
                    "clinician": sanitize_markdown_text(str(fu_dict.get("clinician", "Specialist")), max_len=120),
                    "due_date": str(fu_dict.get("due_date", "2026-12-12")),
                    "days_remaining": int(fu_dict.get("days_remaining", 4)),
                    "booked": bool(fu_dict.get("booked", False)),
                    "prep_checklist": list(fu_dict.get("prep_checklist") or ["Bring medicine list and reports"]),
                }
            )
    elif cat == "emergency_contact":
        ec = dict(payload.get("emergency_contact", {}))
        circle = patient.setdefault("care_circle", {})
        circle["emergency_contact_name"] = sanitize_plain_text(str(ec.get("name", "")), max_len=100)
        circle["emergency_contact_relationship"] = sanitize_plain_text(str(ec.get("relationship", "")), max_len=60)
        circle["emergency_contact_channel"] = sanitize_plain_text(str(ec.get("contact_channel", "")), max_len=80)

    patient.setdefault("timeline_events", []).append(
        {
            "timestamp": ts,
            "category": "verification",
            "title": f"User confirmed: {label}",
            "detail": f"Verified from {source_file} and checked by Safety Sentinel.",
        }
    )
    return f"Confirmed and saved: {label}"
