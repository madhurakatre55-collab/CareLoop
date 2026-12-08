"""Structured medical document extraction delegating cloud calls to core.gemini_client."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.gemini_client import (
    DEFAULT_GEMINI_MODEL,
    FACT_ONLY_SYSTEM_INSTRUCTION,
    GeminiClientError,
    GeminiConfigError,
    GeminiResponseValidationError,
    GeminiTransientError,
    PromptInjectionError,
    assert_no_prompt_injection,
    build_boundary_input,
    detect_prompt_injection,
    detect_prompt_injection_reasons,
    get_gemini_client,
    is_plausible_gemini_key,
    resolve_gemini_api_key,
    validate_startup_api_key,
)
from core.ingestion import MAX_TEXT_CHARS, IngestedDocument, sanitize_filename
from core.validation import sanitize_markdown_text, scrub_secrets

_PROHIBITED_DIRECTIVE_RE = re.compile(
    r"\b(stop taking|discontinue immediately|double your dose|increase your dose|"
    r"change your dose|you are diagnosed with|prescribe yourself)\b",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ExtractedMedication(BaseModel):
    """Structured medication item extracted from a discharge note or prescription."""

    model_config = ConfigDict(extra="forbid")

    clinical_name: str = Field(min_length=2, max_length=120, description="Medicine name and strength, e.g. 'Metformin 500 mg'.")
    clinical_regimen: str = Field(min_length=1, max_length=160, description="Original prescription regimen, e.g. '500 mg BD after meals'.")
    drug_class: str = Field(
        max_length=60,
        description="Pharmacological class such as biguanide, nsaid, penicillin_antibiotic, antiplatelet, anticoagulant, statin, ppi, ace_inhibitor, analgesic, or other.",
    )
    plain_schedule_en: str = Field(min_length=2, max_length=320, description="Warm, jargon-free instruction in English.")
    plain_schedule_hi: str = Field(default="", max_length=400, description="Plain-language instruction in Hindi.")
    plain_schedule_mr: str = Field(default="", max_length=400, description="Plain-language instruction in Marathi.")
    why_en: str = Field(max_length=240, description="Simple explanation of why the patient takes this medicine.")
    warning_en: str = Field(max_length=240, description="Simple warning signs to report to a doctor.")
    times: list[str] = Field(default_factory=lambda: ["09:00"], max_length=6, description="Suggested daily times in HH:MM.")
    critical: bool = Field(default=False, description="True if heart, clot, blood sugar, blood pressure, or infection-course medicine.")

    @field_validator("clinical_name", "clinical_regimen", "drug_class")
    @classmethod
    def sanitize_core_fields(cls, v: str) -> str:
        cleaned = sanitize_markdown_text(v, max_len=160)
        if not cleaned:
            raise ValueError("Required medication metadata cannot be blank.")
        return cleaned

    @field_validator("plain_schedule_en", "plain_schedule_hi", "plain_schedule_mr", "why_en", "warning_en")
    @classmethod
    def sanitize_and_guard(cls, v: str) -> str:
        cleaned = sanitize_markdown_text(v, max_len=400)
        if _PROHIBITED_DIRECTIVE_RE.search(cleaned):
            return "Requires doctor or pharmacist verification before taking or changing any dose."
        return cleaned

    @field_validator("times")
    @classmethod
    def validate_times(cls, v: list[str]) -> list[str]:
        valid = [t for t in v if _TIME_RE.match(t.strip())]
        return valid or ["09:00"]


class ExtractedFollowup(BaseModel):
    """Structured clinic follow-up instruction."""

    model_config = ConfigDict(extra="forbid")

    specialty: str = Field(min_length=2, max_length=120, description="Clinic or department name.")
    clinician: str = Field(default="Discharging clinician", max_length=120, description="Doctor name if present.")
    due_date: str = Field(default="2026-12-12", max_length=20, description="YYYY-MM-DD if stated, otherwise near-term date.")
    days_remaining: int = Field(default=4, ge=0, le=365, description="Approximate days from today.")
    booked: bool = Field(default=False, description="Whether already booked.")
    prep_checklist: list[str] = Field(default_factory=list, max_length=10, description="Preparation items for the visit.")

    @field_validator("specialty", "clinician")
    @classmethod
    def sanitize_fu_text(cls, v: str) -> str:
        cleaned = sanitize_markdown_text(v, max_len=120)
        if not cleaned:
            raise ValueError("Follow-up field cannot be empty.")
        return cleaned

    @field_validator("prep_checklist")
    @classmethod
    def sanitize_prep(cls, items: list[str]) -> list[str]:
        return [c for c in (sanitize_markdown_text(i, max_len=180) for i in items) if c]

    @field_validator("due_date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        return v if _DATE_RE.match(v.strip()) else "2026-12-12"


class ExtractedLabItem(BaseModel):
    """Structured lab order or uploaded lab test result."""

    model_config = ConfigDict(extra="forbid")

    test_name: str = Field(min_length=2, max_length=160, description="Name of the lab test or panel.")
    status: Literal["uploaded", "missing"] = Field(description="'uploaded' if numeric results are reported, 'missing' if ordered for later.")
    summary: str = Field(max_length=320, description="Short neutral summary of findings or requirement.")
    due_date: str = Field(default="2026-12-10", max_length=20, description="Relevant report or due date.")

    @field_validator("test_name")
    @classmethod
    def clean_test_name(cls, v: str) -> str:
        cleaned = sanitize_markdown_text(v, max_len=160)
        if not cleaned:
            raise ValueError("Lab test_name cannot be empty.")
        return cleaned

    @field_validator("summary")
    @classmethod
    def clean_lab_summary(cls, v: str) -> str:
        return sanitize_markdown_text(v, max_len=320)


class ExtractedMedicalRecord(BaseModel):
    """Strict JSON schema for Gemini structured extraction."""

    model_config = ConfigDict(extra="forbid")

    document_type: Literal["discharge_summary", "prescription", "lab_report", "clinic_note"]
    summary_plain_en: str = Field(min_length=2, max_length=500, description="Clear, non-diagnostic plain-language summary of what this document contains.")
    allergies_mentioned: list[str] = Field(default_factory=list, max_length=20, description="Any allergies explicitly listed.")
    medications: list[ExtractedMedication] = Field(default_factory=list, max_length=25)
    followups: list[ExtractedFollowup] = Field(default_factory=list, max_length=10)
    labs: list[ExtractedLabItem] = Field(default_factory=list, max_length=20)
    diet_and_lifestyle_en: list[str] = Field(default_factory=list, max_length=15)
    warning_signs_en: list[str] = Field(default_factory=list, max_length=15)

    @field_validator("summary_plain_en")
    @classmethod
    def guard_summary(cls, v: str) -> str:
        cleaned = sanitize_markdown_text(v, max_len=500)
        if not cleaned:
            raise ValueError("Document summary cannot be empty.")
        if _PROHIBITED_DIRECTIVE_RE.search(cleaned):
            return "Document organized for review. Confirm all medication instructions with your doctor."
        return cleaned

    @field_validator("allergies_mentioned")
    @classmethod
    def clean_allergies(cls, items: list[str]) -> list[str]:
        return [c for c in (sanitize_markdown_text(i, max_len=80) for i in items) if c]

    @field_validator("diet_and_lifestyle_en", "warning_signs_en")
    @classmethod
    def guard_lists(cls, items: list[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            cleaned = sanitize_markdown_text(item, max_len=240)
            if cleaned and not _PROHIBITED_DIRECTIVE_RE.search(cleaned):
                out.append(cleaned)
        return out


EXTRACTION_SYSTEM_INSTRUCTION = FACT_ONLY_SYSTEM_INSTRUCTION


def _build_gemini_input(doc: IngestedDocument, redact_cloud_pii: bool = True) -> str | list[dict[str, str]]:
    """Backwards-compatible delegate to centralized boundary input builder."""
    return build_boundary_input(doc, redact_cloud_pii=redact_cloud_pii)


def extract_with_gemini(
    doc: IngestedDocument,
    model: str = DEFAULT_GEMINI_MODEL,
    redact_cloud_pii: bool = True,
    allow_safe_sensitive_retry: bool = False,
) -> ExtractedMedicalRecord:
    """Delegate structured medical extraction strictly to CentralGeminiClient."""
    return get_gemini_client().extract_document(
        doc,
        schema_cls=ExtractedMedicalRecord,
        redact_cloud_pii=redact_cloud_pii,
        model=model,
        allow_safe_sensitive_retry=allow_safe_sensitive_retry,
    )


def extract_offline_demo(doc: IngestedDocument) -> ExtractedMedicalRecord:
    """Deterministic fallback parser so CareLoop works seamlessly without external cloud calls."""
    text = (doc.raw_text or "")[:MAX_TEXT_CHARS]
    lower = text.lower()
    safe_name = sanitize_filename(doc.filename)

    if doc.modality in {"image", "pdf"} and not text:
        return ExtractedMedicalRecord(
            document_type="clinic_note",
            summary_plain_en=(
                f"Uploaded {doc.modality.upper()} file '{safe_name}' staged. "
                "Enable consented Gemini AI extraction on the server to parse scanned pages, or paste text below for offline parsing."
            ),
            labs=[
                ExtractedLabItem(
                    test_name=f"Uploaded scan: {safe_name}",
                    status="uploaded",
                    summary="File attached to recovery record; server AI extraction not active.",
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
            (r"hba1c[^:\n]*:\s*([^\n]{1,40})", "HbA1c"),
            (r"fasting blood glucose[^:\n]*:\s*([^\n]{1,40})", "Fasting Blood Glucose"),
            (r"creatinine[^:\n]*:\s*([^\n]{1,40})", "Serum Creatinine"),
            (r"potassium[^:\n]*:\s*([^\n]{1,40})", "Serum Potassium"),
            (r"hemoglobin[^:\n]*:\s*([^\n]{1,40})", "Hemoglobin"),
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
        f"Processed '{safe_name}' ({doc_type.replace('_', ' ')}): identified "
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
    model: str = DEFAULT_GEMINI_MODEL,
    cloud_consent_granted: bool = True,
    redact_cloud_pii: bool = True,
    allow_safe_sensitive_retry: bool = False,
) -> tuple[ExtractedMedicalRecord, str, Optional[str]]:
    """
    Extract structured recovery information with prompt-injection blocking, consent gating,
    validated Gemini output checks, and scrubbed safe fallback.
    """
    try:
        assert_no_prompt_injection(doc.raw_text, doc.filename)
    except PromptInjectionError as inj_err:
        blocked_record = ExtractedMedicalRecord(
            document_type="clinic_note",
            summary_plain_en="Upload blocked by security guardrail; document was not processed.",
        )
        return blocked_record, "security-rejected", sanitize_markdown_text(str(inj_err), max_len=360)

    resolved_key = resolve_gemini_api_key()
    if resolved_key and cloud_consent_granted:
        try:
            record = extract_with_gemini(
                doc,
                model=model,
                redact_cloud_pii=redact_cloud_pii,
                allow_safe_sensitive_retry=allow_safe_sensitive_retry,
            )
            return record, f"gemini ({model})", None
        except PromptInjectionError as inj_err:
            blocked_record = ExtractedMedicalRecord(
                document_type="clinic_note",
                summary_plain_en="Upload blocked by security guardrail; document was not processed.",
            )
            return blocked_record, "security-rejected", sanitize_markdown_text(str(inj_err), max_len=360)
        except GeminiResponseValidationError:
            fallback = extract_offline_demo(doc)
            return (
                fallback,
                "offline-demo-fallback",
                "AI extraction returned an invalid or incomplete response and was blocked safely; "
                "processed with offline fallback parser. Verify every field against the original record.",
            )
        except GeminiClientError as exc:
            fallback = extract_offline_demo(doc)
            err_type = scrub_secrets(type(exc).__name__)
            return (
                fallback,
                "offline-demo-fallback",
                scrub_secrets(
                    f"Live AI extraction unavailable ({err_type}); processed safely with offline parser. "
                    "Please verify all extracted items against the original document."
                ),
            )
        except Exception as exc:
            fallback = extract_offline_demo(doc)
            err_type = scrub_secrets(type(exc).__name__)
            return (
                fallback,
                "offline-demo-fallback",
                scrub_secrets(
                    f"Live AI extraction failed safely ({err_type}); processed with offline parser. "
                    "Please verify all extracted items against the original document."
                ),
            )
    return extract_offline_demo(doc), "offline-demo-parser", None
