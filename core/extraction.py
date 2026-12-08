"""Structured medical document extraction via Gemini Interactions API + offline demo fallback."""

from __future__ import annotations

import os
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from core.ingestion import IngestedDocument

DEFAULT_GEMINI_MODEL = os.getenv("CARELOOP_GEMINI_MODEL", "gemini-4-hydrogen")


class ExtractedMedication(BaseModel):
    """Structured medication item extracted from a discharge note or prescription."""

    clinical_name: str = Field(description="Medicine name and strength, e.g. 'Metformin 500 mg'.")
    clinical_regimen: str = Field(description="Original prescription regimen, e.g. '500 mg BD after meals'.")
    drug_class: str = Field(
        description="Pharmacological class such as biguanide, nsaid, penicillin_antibiotic, antiplatelet, anticoagulant, statin, ppi, ace_inhibitor, analgesic, or other."
    )
    plain_schedule_en: str = Field(description="Warm, jargon-free instruction in English.")
    plain_schedule_hi: str = Field(default="", description="Plain-language instruction in Hindi.")
    plain_schedule_mr: str = Field(default="", description="Plain-language instruction in Marathi.")
    why_en: str = Field(description="Simple explanation of why the patient takes this medicine.")
    warning_en: str = Field(description="Simple warning signs to report to a doctor.")
    times: list[str] = Field(default_factory=lambda: ["09:00"], description="Suggested daily times in HH:MM.")
    critical: bool = Field(default=False, description="True if heart, clot, blood sugar, blood pressure, or infection-course medicine.")


class ExtractedFollowup(BaseModel):
    """Structured clinic follow-up instruction."""

    specialty: str = Field(description="Clinic or department name.")
    clinician: str = Field(default="Discharging clinician", description="Doctor name if present.")
    due_date: str = Field(default="2026-12-12", description="YYYY-MM-DD if stated, otherwise near-term date.")
    days_remaining: int = Field(default=4, description="Approximate days from today.")
    booked: bool = Field(default=False, description="Whether already booked.")
    prep_checklist: list[str] = Field(default_factory=list, description="Preparation items for the visit.")


class ExtractedLabItem(BaseModel):
    """Structured lab order or uploaded lab test result."""

    test_name: str = Field(description="Name of the lab test or panel.")
    status: Literal["uploaded", "missing"] = Field(description="'uploaded' if numeric results are reported, 'missing' if ordered for later.")
    summary: str = Field(description="Short neutral summary of findings or requirement.")
    due_date: str = Field(default="2026-12-10", description="Relevant report or due date.")


class ExtractedMedicalRecord(BaseModel):
    """Strict JSON schema for Gemini structured extraction."""

    document_type: Literal["discharge_summary", "prescription", "lab_report", "clinic_note"]
    summary_plain_en: str = Field(description="Clear, non-diagnostic plain-language summary of what this document contains.")
    allergies_mentioned: list[str] = Field(default_factory=list, description="Any allergies explicitly listed.")
    medications: list[ExtractedMedication] = Field(default_factory=list)
    followups: list[ExtractedFollowup] = Field(default_factory=list)
    labs: list[ExtractedLabItem] = Field(default_factory=list)
    diet_and_lifestyle_en: list[str] = Field(default_factory=list)
    warning_signs_en: list[str] = Field(default_factory=list)


EXTRACTION_SYSTEM_INSTRUCTION = (
    "You are CareLoop's Record Intelligence Agent. Extract and organize factual medical information "
    "from the provided discharge summary, prescription, or lab report into the required JSON schema. "
    "Translate prescription jargon into warm, simple plain language for patients. "
    "SAFETY GUARDRAILS: Never diagnose a disease, never suggest changing a dose, never recommend stopping "
    "or starting a medicine autonomously, and never claim to replace a clinician."
)


def resolve_gemini_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Check explicit UI key, environment variable, and optional Streamlit secrets safely."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "your_gemini_api_key_here":
        return env_key
    try:
        import streamlit as st  # local import keeps core decoupled when running pytest

        if "GEMINI_API_KEY" in st.secrets:
            sec_key = str(st.secrets["GEMINI_API_KEY"]).strip()
            if sec_key:
                return sec_key
    except Exception:
        pass
    return None


def _build_gemini_input(doc: IngestedDocument) -> str | list[dict[str, str]]:
    """Build Interactions API input payload for text, image, or PDF documents."""
    prompt = (
        f"Extract all structured recovery details from document '{doc.filename}'. "
        "Populate plain-language English, Hindi, and Marathi instructions when medications are present."
    )
    if doc.modality == "image":
        return [
            {"type": "text", "text": prompt},
            {"type": "image", "data": doc.to_base64(), "mime_type": doc.mime_type},
        ]
    if doc.modality == "pdf":
        return [
            {"type": "text", "text": prompt},
            {"type": "document", "data": doc.to_base64(), "mime_type": "application/pdf"},
        ]
    return f"{prompt}\n\nDocument content:\n{doc.raw_text}"


def extract_with_gemini(
    doc: IngestedDocument,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> ExtractedMedicalRecord:
    """Call Google GenAI Interactions API with strict JSON schema output."""
    from google import genai

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model=model,
        system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
        input=_build_gemini_input(doc),
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": ExtractedMedicalRecord.model_json_schema(),
        },
        generation_config={
            "temperature": 0.1,
            "max_output_tokens": 2048,
        },
    )
    return ExtractedMedicalRecord.model_validate_json(interaction.output_text)


def extract_offline_demo(doc: IngestedDocument) -> ExtractedMedicalRecord:
    """Deterministic fallback parser so CareLoop works seamlessly without an API key."""
    text = doc.raw_text or ""
    lower = text.lower()

    if doc.modality in {"image", "pdf"} and not text:
        return ExtractedMedicalRecord(
            document_type="clinic_note",
            summary_plain_en=(
                f"Uploaded {doc.modality.upper()} file '{doc.filename}' staged for multimodal Gemini extraction. "
                "Add a GEMINI_API_KEY to extract handwritten or scanned pages live, or paste text below for offline demo parsing."
            ),
            labs=[
                ExtractedLabItem(
                    test_name=f"Uploaded scan: {doc.filename}",
                    status="uploaded",
                    summary="File attached to recovery record; add Gemini API key for full OCR/multimodal parsing.",
                )
            ],
        )

    meds: list[ExtractedMedication] = []
    labs: list[ExtractedLabItem] = []
    followups: list[ExtractedFollowup] = []
    allergies: list[str] = []
    diet: list[str] = []
    warnings: list[str] = []

    known_drug_catalog = [
        (
            ("augmentin", "amoxicillin"),
            "Amoxicillin-Clavulanate 625 mg (Augmentin)",
            "625 mg BD after meals",
            "penicillin_antibiotic",
            "Morning and night after food: 1 antibiotic tablet (check allergy safety before starting).",
            "सुबह और रात भोजन के बाद: 1 एंटीबायोटिक गोली (लेने से पहले एलर्जी जांच जरूरी)।",
            "सकाळी आणि रात्री जेवणानंतर: १ अँटिबायोटिक गोळी (घेण्यापूर्वी अ‍ॅलर्जी तपासणी आवश्यक).",
            "Prescribed for bacterial throat or chest symptoms.",
            "Report rash, itching, swelling, or breathing trouble immediately.",
            ["09:00", "21:00"],
            True,
        ),
        (
            ("ibuprofen",),
            "Ibuprofen 400 mg",
            "400 mg BD after food",
            "nsaid",
            "Morning and evening with food: 1 pain-relief tablet (only if approved with your blood thinners).",
            "सुबह और शाम भोजन के साथ: दर्द की 1 गोली (खून पतला करने की दवा के साथ डॉक्टर से पूछें)।",
            "सकाळी आणि संध्याकाळी जेवणासोबत: वेदनेची १ गोळी (रक्त पातळ करणाऱ्या औषधासोबत डॉक्टरांना विचारा).",
            "Used for short-term joint or body pain.",
            "Report stomach pain, black stools, or unusual bruising.",
            ["09:00", "21:00"],
            False,
        ),
        (
            ("diclofenac",),
            "Diclofenac 50 mg",
            "50 mg BD after food",
            "nsaid",
            "After meals: 1 pain-relief tablet (check blood thinner and stomach safety first).",
            "भोजन के बाद: दर्द की 1 गोली (पहले पेट व खून पतला करने की दवा की सुरक्षा जांचें)।",
            "जेवणानंतर: वेदनेची १ गोळी (पोट आणि रक्त पातळ करणाऱ्या औषधांबाबत डॉक्टरांना विचारा).",
            "Pain and swelling relief medicine.",
            "Report acidity, swelling, or dark stools immediately.",
            ["09:00", "21:00"],
            False,
        ),
        (
            ("paracetamol", "acetaminophen"),
            "Paracetamol 500 mg",
            "500 mg SOS / TDS after food",
            "analgesic",
            "After food when needed for fever or mild pain: Take 1 tablet (leave at least 6 hours between doses).",
            "बुखार या हल्के दर्द में भोजन के बाद: 1 गोली लें (दो गोलियों के बीच कम से कम 6 घंटे का अंतर रखें)।",
            "ताप किंवा हलक्या वेदनेसाठी जेवणानंतर: १ गोळी घ्या (दोन गोळ्यांमध्ये किमान ६ तासांचे अंतर ठेवा).",
            "Helps lower fever and ease mild discomfort safely.",
            "Do not exceed 3 tablets in 24 hours without clinician advice.",
            ["14:00"],
            False,
        ),
        (
            ("pantoprazole",),
            "Pantoprazole 40 mg",
            "40 mg OD before breakfast",
            "ppi",
            "Morning before breakfast: Take 1 stomach-protection tablet.",
            "सुबह नाश्ते से पहले: पेट की सुरक्षा की 1 गोली लें।",
            "सकाळी नाश्त्यापूर्वी: पोटाच्या संरक्षणाची १ गोळी घ्या.",
            "Protects your stomach lining from acidity.",
            "Tell your doctor if stomach pain persists.",
            ["07:30"],
            False,
        ),
        (
            ("cefixime",),
            "Cefixime 200 mg",
            "200 mg BD after food",
            "cephalosporin",
            "Morning and evening after food: Take 1 antibiotic tablet.",
            "सुबह और शाम भोजन के बाद: 1 एंटीबायोटिक गोली लें।",
            "सकाळी आणि संध्याकाळी जेवणानंतर: १ अँटिबायोटिक गोळी घ्या.",
            "Treats post-surgery bacterial infection risk.",
            "Report rash, watery diarrhea, or severe stomach cramps.",
            ["09:00", "21:00"],
            True,
        ),
        (
            ("metformin",),
            "Metformin 500 mg",
            "500 mg BD after meals",
            "biguanide",
            "After breakfast and dinner: Take 1 diabetes tablet with food.",
            "नाश्ते और रात के खाने के बाद: शुगर की 1 गोली भोजन के साथ लें।",
            "नाश्त्यानंतर आणि रात्रीच्या जेवणानंतर: मधुमेहाची १ गोळी अन्नासोबत घ्या.",
            "Helps control blood sugar.",
            "Tell your doctor if you feel very weak, confused, sweaty, or shaky.",
            ["08:30", "20:30"],
            True,
        ),
    ]

    for keywords, cname, reg, dclass, p_en, p_hi, p_mr, why_en, warn_en, times, crit in known_drug_catalog:
        if any(k in lower for k in keywords):
            meds.append(
                ExtractedMedication(
                    clinical_name=cname,
                    clinical_regimen=reg,
                    drug_class=dclass,
                    plain_schedule_en=p_en,
                    plain_schedule_hi=p_hi,
                    plain_schedule_mr=p_mr,
                    why_en=why_en,
                    warning_en=warn_en,
                    times=times,
                    critical=crit,
                )
            )

    if "allergy" in lower or "allergies" in lower:
        for allergen in ("penicillin", "sulfa", "nsaid", "aspirin", "cephalosporin"):
            if allergen in lower:
                allergies.append(allergen.capitalize())

    is_lab_report = any(k in lower for k in ("hba1c", "creatinine", "potassium", "hemoglobin", "test results", "diagnostics"))
    if is_lab_report:
        findings = []
        for pattern, label in [
            (r"hba1c[^:\n]*:\s*([^\n]+)", "HbA1c"),
            (r"fasting blood glucose[^:\n]*:\s*([^\n]+)", "Fasting Blood Glucose"),
            (r"creatinine[^:\n]*:\s*([^\n]+)", "Serum Creatinine"),
            (r"potassium[^:\n]*:\s*([^\n]+)", "Serum Potassium"),
            (r"hemoglobin[^:\n]*:\s*([^\n]+)", "Hemoglobin"),
        ]:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                findings.append(f"{label}: {m.group(1).strip()}")
        labs.append(
            ExtractedLabItem(
                test_name="HbA1c, Fasting Glucose & Kidney Function (Uploaded Report)" if "hba1c" in lower else "Uploaded Laboratory Report",
                status="uploaded",
                summary="; ".join(findings) if findings else "Diagnostic lab report uploaded for doctor review.",
            )
        )
    elif "lft" in lower or "blood test" in lower:
        labs.append(
            ExtractedLabItem(
                test_name="Liver Function Test (LFT) blood test",
                status="missing",
                summary="Requested prior to follow-up review.",
            )
        )

    if "follow-up" in lower or "opd" in lower or "wound & suture" in lower:
        followups.append(
            ExtractedFollowup(
                specialty="Surgical / Clinic Follow-up",
                clinician="Treating Specialist",
                due_date="2026-12-12",
                days_remaining=4,
                booked=False,
                prep_checklist=["Carry discharge file and all current medicine strips", "Bring recent lab report"],
            )
        )

    if "low-fat" in lower or "gargle" in lower or "walk" in lower:
        if "gargle" in lower:
            diet.append("Warm saline gargles 3 times daily as advised for throat comfort.")
        if "low-fat" in lower:
            diet.append("Soft, low-fat meals for 2 weeks; avoid fried food and heavy lifting (>3 kg).")

    if "warning" in lower or "fever" in lower:
        warnings.append("Contact a doctor urgently for high fever, worsening pain, yellowing eyes, or incision redness.")

    doc_type: Literal["discharge_summary", "prescription", "lab_report", "clinic_note"] = "clinic_note"
    if "discharge summary" in lower:
        doc_type = "discharge_summary"
    elif is_lab_report:
        doc_type = "lab_report"
    elif "rx:" in lower or meds:
        doc_type = "prescription"

    summary_parts = []
    if meds:
        summary_parts.append(f"{len(meds)} medicine(s)")
    if labs:
        summary_parts.append(f"{len(labs)} lab item(s)")
    if followups:
        summary_parts.append(f"{len(followups)} follow-up(s)")
    summary = (
        f"Processed '{doc.filename}' ({doc_type.replace('_', ' ')}): identified "
        + (", ".join(summary_parts) if summary_parts else "general recovery notes")
        + "."
    )

    return ExtractedMedicalRecord(
        document_type=doc_type,
        summary_plain_en=summary,
        allergies_mentioned=allergies,
        medications=meds,
        followups=followups,
        labs=labs,
        diet_and_lifestyle_en=diet,
        warning_signs_en=warnings,
    )


def extract_medical_document(
    doc: IngestedDocument,
    api_key: Optional[str] = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[ExtractedMedicalRecord, str, Optional[str]]:
    """
    Extract structured recovery information from a document.

    Returns `(record, engine_used, warning_note)` so callers always show transparent provenance.
    """
    resolved_key = resolve_gemini_api_key(api_key)
    if resolved_key:
        try:
            record = extract_with_gemini(doc, resolved_key, model=model)
            return record, f"gemini ({model})", None
        except Exception as exc:
            fallback = extract_offline_demo(doc)
            return fallback, "offline-demo-fallback", f"Gemini API call fell back to offline demo parser: {exc}"
    return extract_offline_demo(doc), "offline-demo-parser", None
