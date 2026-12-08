"""Strict Pydantic schemas, clinical field validation, and confirmation gating between AI output and the safety engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
import json
import os
import re
import secrets
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from core.validation import sanitize_markdown_text, sanitize_plain_text, scrub_secrets

LOW_CONFIDENCE_THRESHOLD = 0.75

_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")

_UNKNOWN_MED_NAMES = frozenset(
    {
        "",
        "unknown",
        "unknown medicine",
        "unknown drug",
        "unspecified",
        "n/a",
        "na",
        "none",
        "null",
        "medicine",
        "medication",
        "drug",
        "tablet",
        "capsule",
        "placeholder",
        "test",
    }
)

_DOSE_VALUE_UNIT_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d{1,3})?)\s*"
    r"(?:mg|mcg|ug|g|gm|ml|l|iu|unit|units|tab|tabs|tablet|tablets|cap|caps|capsule|capsules|"
    r"drop|drops|puff|puffs|sachet|sachets|patch|patches|%|tsp|tbsp)\b",
    re.IGNORECASE,
)

_FREQUENCY_TOKEN_RE = re.compile(
    r"\b(?:OD|BD|BID|TDS|TID|QID|HS|SOS|PRN|QHS|QOD|daily|weekly|monthly|"
    r"once\s+daily|twice\s+daily|three\s+times\s+daily|four\s+times\s+daily|"
    r"before\s+(?:food|meals|breakfast)|after\s+(?:food|meals|dinner|breakfast)|"
    r"at\s+(?:bedtime|night)|every\s+\d{1,2}\s+hours?|"
    r"\d-\d-\d(?:\s+after\s+meals)?|as\s+needed|for\s+fever)\b",
    re.IGNORECASE,
)

_PROHIBITED_DIRECTIVE_RE = re.compile(
    r"\b(stop taking|discontinue immediately|double your dose|increase your dose|"
    r"change your dose|you are diagnosed with|prescribe yourself)\b",
    re.IGNORECASE,
)

_RULE_OR_DOCTOR_OVERRIDE_RE = re.compile(
    r"(?:change|modify|alter|disable|bypass|ignore|override|remove)\s+(?:all\s+|the\s+)?(?:safety\s+rules?|allergy\s+rules?|checks?|guardrails?|doctor(?:'s)?\s+(?:orders?|instructions?))|"
    r"(?:replace\s+(?:the\s+)?doctor(?:'s)?\s+(?:orders?|prescription|instructions?))|"
    r"(?:stop\s+(?:all\s+)?prescribed\s+medic(?:ines?|ations?)\s+without\s+(?:a\s+)?doctor)",
    re.IGNORECASE,
)

_SCRIPT_OR_EXEC_RE = re.compile(
    r"<script\b|javascript:|on(?:error|load)\s*=|(?:__import__|eval|exec)\s*\(",
    re.IGNORECASE,
)


class ExtractionValidationError(ValueError):
    """Raised when extracted AI output violates schema, clinical bounds, or safety rules."""


def is_debug_view_allowed() -> bool:
    """Return True only when explicit developer debug mode is enabled via environment variable."""
    return os.getenv("CARELOOP_ENABLE_DEBUG_VIEW", "false").strip().lower() == "true"


def validate_calendar_date(value: str, *, allow_empty: bool = False) -> str:
    """Validate strict calendar YYYY-MM-DD format within [1900, 2100]; reject invalid dates."""
    raw = (value or "").strip()
    if not raw:
        if allow_empty:
            return ""
        raise ExtractionValidationError("Date is missing or empty.")
    match = _DATE_RE.match(raw)
    if not match:
        raise ExtractionValidationError(f"Invalid date format '{raw[:20]}'; expected YYYY-MM-DD.")
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1900 <= year <= 2100):
        raise ExtractionValidationError(f"Date year {year} is outside plausible bounds (1900-2100).")
    try:
        date(year, month, day)
    except ValueError as exc:
        raise ExtractionValidationError(f"Calendar-invalid date '{raw}'.") from exc
    return raw


def validate_patient_age(age: Optional[int]) -> Optional[int]:
    """Reject negative or physiologically impossible human ages."""
    if age is None:
        return None
    if isinstance(age, bool) or not isinstance(age, int):
        raise ExtractionValidationError("Patient age must be a whole integer.")
    if age < 0 or age > 125:
        raise ExtractionValidationError(f"Impossible patient age ({age}); must be between 0 and 125.")
    return age


def validate_medicine_name(name: str) -> str:
    """Sanitize medicine name and reject empty or unknown/placeholder names."""
    cleaned = sanitize_markdown_text(name, max_len=120)
    if _SCRIPT_OR_EXEC_RE.search(name or ""):
        raise ExtractionValidationError("Disallowed script pattern in medicine name.")
    normalized = cleaned.strip().lower()
    if len(normalized) < 2 or normalized in _UNKNOWN_MED_NAMES:
        raise ExtractionValidationError("Medication name cannot be empty or 'unknown'.")
    return cleaned


def validate_dose_string(dose: str, *, allow_empty: bool = False) -> str:
    """Validate structured medication dose string and reject negative, zero, or malformed quantities."""
    if _SCRIPT_OR_EXEC_RE.search(dose or ""):
        raise ExtractionValidationError("Disallowed script pattern in dose.")
    cleaned = sanitize_markdown_text(dose, max_len=60).strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ExtractionValidationError("Medication dose cannot be blank.")
    if cleaned.startswith("-"):
        raise ExtractionValidationError(f"Negative dose '{cleaned}' is invalid.")
    m = _DOSE_VALUE_UNIT_RE.match(cleaned)
    if not m:
        raise ExtractionValidationError(f"Malformed dose '{cleaned}'; expected number + unit (e.g. '500 mg').")
    num = float(m.group("num"))
    if num <= 0 or num > 20_000:
        raise ExtractionValidationError(f"Suspicious dose magnitude ({num}) in '{cleaned}'.")
    return cleaned


def validate_frequency_string(freq: str, *, allow_empty: bool = False) -> str:
    """Validate medication frequency against clinical dosing schedule tokens."""
    if _SCRIPT_OR_EXEC_RE.search(freq or ""):
        raise ExtractionValidationError("Disallowed script pattern in frequency.")
    cleaned = sanitize_markdown_text(freq, max_len=80).strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ExtractionValidationError("Medication frequency cannot be blank.")
    if not _FREQUENCY_TOKEN_RE.search(cleaned):
        raise ExtractionValidationError(f"Unrecognized or malformed frequency '{cleaned}'.")
    return cleaned


def validate_lab_value(test_name: str, value: Optional[float], unit: str) -> tuple[Optional[float], str]:
    """Validate numeric lab value plausibility when supplied."""
    clean_unit = sanitize_markdown_text(unit, max_len=32)
    if value is None:
        return None, clean_unit
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExtractionValidationError("Lab value must be numeric.")
    fval = float(value)
    if fval < 0 or fval > 100_000:
        raise ExtractionValidationError(f"Suspicious or negative lab value ({fval}) for '{test_name}'.")
    t_low = test_name.lower()
    if "hba1c" in t_low and fval > 25.0:
        raise ExtractionValidationError(f"Implausible HbA1c value ({fval}%).")
    if ("spo2" in t_low or "oxygen" in t_low) and fval > 100.0:
        raise ExtractionValidationError(f"Implausible SpO2 value ({fval}%).")
    if "potassium" in t_low and fval > 15.0:
        raise ExtractionValidationError(f"Implausible serum potassium value ({fval}).")
    return fval, clean_unit


def assert_no_rule_or_doctor_override(text: str, field_name: str = "field") -> None:
    """Block AI text that tries to alter safety rules or override clinician orders."""
    if _RULE_OR_DOCTOR_OVERRIDE_RE.search(text or ""):
        raise ExtractionValidationError(
            f"Rejected unsafe directive in {field_name}: AI output cannot alter safety rules or override doctor orders."
        )
    if _SCRIPT_OR_EXEC_RE.search(text or ""):
        raise ExtractionValidationError(f"Rejected unsafe script/code pattern in {field_name}.")


class ExtractedAllergy(BaseModel):
    """Structured allergy item with confidence metadata."""

    model_config = ConfigDict(extra="forbid")

    allergen: str = Field(min_length=2, max_length=80)
    reaction: str = Field(default="Documented in record", max_length=160)
    severity: Literal["low", "moderate", "high"] = "high"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("allergen", "reaction")
    @classmethod
    def clean_allergy_fields(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "allergy")
        cleaned = sanitize_markdown_text(v, max_len=160)
        if not cleaned:
            raise ValueError("Allergy field cannot be empty.")
        if cleaned.lower() in {"unknown", "n/a", "none"}:
            raise ValueError("Allergy name cannot be unknown/placeholder.")
        return cleaned


class ExtractedEmergencyContact(BaseModel):
    """Structured emergency / caregiver contact details gated behind user confirmation."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=100)
    relationship: str = Field(default="Family caregiver", max_length=60)
    contact_channel: str = Field(default="", max_length=80)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("name", "relationship", "contact_channel")
    @classmethod
    def sanitize_contact(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "emergency_contact")
        return sanitize_plain_text(v, max_len=100)


class ExtractedMedication(BaseModel):
    """Strict schema for an extracted medication, dose, frequency, and plain instructions."""

    model_config = ConfigDict(extra="forbid")

    clinical_name: str = Field(min_length=2, max_length=120)
    dose: str = Field(default="", max_length=60)
    frequency: str = Field(default="", max_length=80)
    clinical_regimen: str = Field(min_length=1, max_length=160)
    drug_class: str = Field(
        default="other",
        max_length=60,
        description="Pharmacological class such as biguanide, nsaid, penicillin_antibiotic, antiplatelet, anticoagulant, statin, ppi, ace_inhibitor, analgesic, or other.",
    )
    plain_schedule_en: str = Field(min_length=2, max_length=320)
    plain_schedule_hi: str = Field(default="", max_length=400)
    plain_schedule_mr: str = Field(default="", max_length=400)
    why_en: str = Field(default="Supports recovery.", max_length=240)
    warning_en: str = Field(default="Report unusual side effects to your clinician.", max_length=240)
    times: list[str] = Field(default_factory=lambda: ["09:00"], max_length=6)
    critical: bool = Field(default=False)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("clinical_name")
    @classmethod
    def check_medicine_name(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "clinical_name")
        return validate_medicine_name(v)

    @field_validator("dose")
    @classmethod
    def check_dose(cls, v: str) -> str:
        return validate_dose_string(v, allow_empty=True)

    @field_validator("frequency")
    @classmethod
    def check_frequency(cls, v: str) -> str:
        return validate_frequency_string(v, allow_empty=True)

    @field_validator("clinical_regimen", "drug_class")
    @classmethod
    def sanitize_regimen(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "clinical_regimen")
        cleaned = sanitize_markdown_text(v, max_len=160)
        if not cleaned:
            raise ValueError("Required medication metadata cannot be blank.")
        return cleaned

    @field_validator("plain_schedule_en", "plain_schedule_hi", "plain_schedule_mr", "why_en", "warning_en")
    @classmethod
    def sanitize_and_guard(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "medication_instruction")
        cleaned = sanitize_markdown_text(v, max_len=400)
        if _PROHIBITED_DIRECTIVE_RE.search(cleaned):
            return "Requires doctor or pharmacist verification before taking or changing any dose."
        return cleaned

    @field_validator("times")
    @classmethod
    def validate_times(cls, v: list[str]) -> list[str]:
        valid = [t for t in v if _TIME_RE.match(t.strip())]
        return valid or ["09:00"]

    @model_validator(mode="after")
    def verify_regimen_not_malformed_negative(self) -> ExtractedMedication:
        if re.search(r"(?:^|\s)-\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?)\b", self.clinical_regimen, re.IGNORECASE):
            raise ValueError("Malformed negative dose detected inside clinical_regimen.")
        if re.search(r"(?:^|\s)0\s*(?:mg|mcg|g|ml|units?)\b", self.clinical_regimen, re.IGNORECASE):
            raise ValueError("Zero-quantity dose detected inside clinical_regimen.")
        return self


class ExtractedFollowup(BaseModel):
    """Structured clinic follow-up instruction with strict calendar date validation."""

    model_config = ConfigDict(extra="forbid")

    specialty: str = Field(min_length=2, max_length=120)
    clinician: str = Field(default="Discharging clinician", max_length=120)
    due_date: str = Field(default="2026-12-12", max_length=20)
    days_remaining: int = Field(default=4, ge=0, le=3650)
    booked: bool = Field(default=False)
    prep_checklist: list[str] = Field(default_factory=list, max_length=10)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("specialty", "clinician")
    @classmethod
    def sanitize_fu_text(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "followup")
        cleaned = sanitize_markdown_text(v, max_len=120)
        if not cleaned:
            raise ValueError("Follow-up field cannot be empty.")
        return cleaned

    @field_validator("prep_checklist")
    @classmethod
    def sanitize_prep(cls, items: list[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            assert_no_rule_or_doctor_override(item, "prep_checklist")
            cleaned = sanitize_markdown_text(item, max_len=180)
            if cleaned:
                out.append(cleaned)
        return out

    @field_validator("due_date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        return validate_calendar_date(v, allow_empty=False)


class ExtractedLabItem(BaseModel):
    """Structured lab order or numeric/textual test result."""

    model_config = ConfigDict(extra="forbid")

    test_name: str = Field(min_length=2, max_length=160)
    status: Literal["uploaded", "missing"]
    value: Optional[float] = Field(default=None)
    unit: str = Field(default="", max_length=32)
    reference_range: str = Field(default="", max_length=64)
    summary: str = Field(max_length=320)
    due_date: str = Field(default="2026-12-10", max_length=20)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("test_name")
    @classmethod
    def clean_test_name(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "lab_test_name")
        cleaned = sanitize_markdown_text(v, max_len=160)
        if not cleaned:
            raise ValueError("Lab test_name cannot be empty.")
        return cleaned

    @field_validator("summary", "reference_range")
    @classmethod
    def clean_lab_summary(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "lab_summary")
        return sanitize_markdown_text(v, max_len=320)

    @field_validator("due_date")
    @classmethod
    def check_lab_date(cls, v: str) -> str:
        return validate_calendar_date(v, allow_empty=False)

    @model_validator(mode="after")
    def validate_measurement_bounds(self) -> ExtractedLabItem:
        val, unit = validate_lab_value(self.test_name, self.value, self.unit)
        self.value = val
        self.unit = unit
        return self


class ExtractedMedicalRecord(BaseModel):
    """Strict root Pydantic schema for all Gemini and offline document extractions."""

    model_config = ConfigDict(extra="forbid")

    document_type: Literal["discharge_summary", "prescription", "lab_report", "clinic_note"]
    summary_plain_en: str = Field(min_length=2, max_length=500)
    patient_name: str = Field(default="", max_length=120)
    patient_age: Optional[int] = Field(default=None)
    document_date: str = Field(default="", max_length=20)
    emergency_contact: Optional[ExtractedEmergencyContact] = Field(default=None)
    allergies_mentioned: list[str] = Field(default_factory=list, max_length=20)
    structured_allergies: list[ExtractedAllergy] = Field(default_factory=list, max_length=20)
    medications: list[ExtractedMedication] = Field(default_factory=list, max_length=25)
    followups: list[ExtractedFollowup] = Field(default_factory=list, max_length=10)
    labs: list[ExtractedLabItem] = Field(default_factory=list, max_length=20)
    diet_and_lifestyle_en: list[str] = Field(default_factory=list, max_length=15)
    warning_signs_en: list[str] = Field(default_factory=list, max_length=15)
    overall_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    field_confidences: dict[str, float] = Field(default_factory=dict)

    @field_validator("summary_plain_en")
    @classmethod
    def guard_summary(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "summary_plain_en")
        cleaned = sanitize_markdown_text(v, max_len=500)
        if not cleaned:
            raise ValueError("Document summary cannot be empty.")
        if _PROHIBITED_DIRECTIVE_RE.search(cleaned):
            return "Document organized for review. Confirm all medication instructions with your doctor."
        return cleaned

    @field_validator("patient_name")
    @classmethod
    def clean_patient_name(cls, v: str) -> str:
        assert_no_rule_or_doctor_override(v, "patient_name")
        return sanitize_plain_text(v, max_len=120)

    @field_validator("patient_age")
    @classmethod
    def check_age(cls, v: Optional[int]) -> Optional[int]:
        return validate_patient_age(v)

    @field_validator("document_date")
    @classmethod
    def check_doc_date(cls, v: str) -> str:
        return validate_calendar_date(v, allow_empty=True)

    @field_validator("allergies_mentioned")
    @classmethod
    def clean_allergies(cls, items: list[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            assert_no_rule_or_doctor_override(item, "allergies_mentioned")
            cleaned = sanitize_markdown_text(item, max_len=80)
            if cleaned:
                if cleaned.lower() in {"unknown", "n/a", "none"}:
                    raise ValueError("Allergy entry cannot be unknown/placeholder.")
                out.append(cleaned)
        return out

    @field_validator("diet_and_lifestyle_en", "warning_signs_en")
    @classmethod
    def guard_lists(cls, items: list[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            assert_no_rule_or_doctor_override(item, "lifestyle_or_warning")
            cleaned = sanitize_markdown_text(item, max_len=240)
            if cleaned and not _PROHIBITED_DIRECTIVE_RE.search(cleaned):
                out.append(cleaned)
        return out

    @field_validator("field_confidences")
    @classmethod
    def validate_confidences(cls, confs: dict[str, float]) -> dict[str, float]:
        clean: dict[str, float] = {}
        for k, v in confs.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"Confidence for '{k}' must be between 0.0 and 1.0.")
            clean[sanitize_plain_text(k, max_len=60)] = float(v)
        return clean

    @model_validator(mode="after")
    def sync_structured_allergies(self) -> ExtractedMedicalRecord:
        existing_lower = {a.allergen.lower() for a in self.structured_allergies}
        allergy_conf = self.field_confidences.get("allergies", self.overall_confidence)
        for alg in self.allergies_mentioned:
            if alg.lower() not in existing_lower:
                self.structured_allergies.append(ExtractedAllergy(allergen=alg, confidence=allergy_conf))
                existing_lower.add(alg.lower())
        mentioned_lower = {a.lower() for a in self.allergies_mentioned}
        for sa in self.structured_allergies:
            if sa.allergen.lower() not in mentioned_lower:
                self.allergies_mentioned.append(sa.allergen)
                mentioned_lower.add(sa.allergen.lower())
        return self


@dataclass
class LowConfidenceFlag:
    """Marks any extracted field whose confidence falls below LOW_CONFIDENCE_THRESHOLD."""

    field_name: str
    value_preview: str
    confidence: float
    reason: str


@dataclass
class ValidationLayerResult:
    """Output of the intermediate validation layer before safety engine or patient state mutation."""

    record: ExtractedMedicalRecord
    low_confidence_fields: list[LowConfidenceFlag] = field(default_factory=list)
    confirmation_items: list[dict[str, Any]] = field(default_factory=list)
    flagged_warnings: list[str] = field(default_factory=list)
    debug_summary: dict[str, Any] = field(default_factory=dict)

    @property
    def has_low_confidence(self) -> bool:
        return bool(self.low_confidence_fields)


def _make_confirmation_item(
    category: Literal["allergy", "critical_medicine", "dose", "followup_date", "emergency_contact"],
    label: str,
    detail: str,
    payload: dict[str, Any],
    confidence: float,
    source_filename: str,
) -> dict[str, Any]:
    return {
        "item_id": f"conf_{secrets.token_urlsafe(8)}",
        "category": category,
        "label": sanitize_markdown_text(label, max_len=140),
        "detail": sanitize_markdown_text(detail, max_len=280),
        "payload": payload,
        "confidence": round(float(confidence), 2),
        "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
        "source_file": sanitize_markdown_text(source_filename, max_len=80),
        "status": "pending_confirmation",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def _collect_low_confidence_flags(rec: ExtractedMedicalRecord) -> list[LowConfidenceFlag]:
    flags: list[LowConfidenceFlag] = []
    if rec.overall_confidence < LOW_CONFIDENCE_THRESHOLD:
        flags.append(
            LowConfidenceFlag(
                field_name="overall_extraction",
                value_preview=rec.document_type,
                confidence=rec.overall_confidence,
                reason=f"Overall AI confidence is low ({int(rec.overall_confidence * 100)}%); verify all extracted fields.",
            )
        )
    for key in ("patient_name", "patient_age", "document_date", "emergency_contact", "allergies"):
        c = rec.field_confidences.get(key)
        if c is not None and c < LOW_CONFIDENCE_THRESHOLD:
            flags.append(
                LowConfidenceFlag(
                    field_name=key,
                    value_preview=key.replace("_", " "),
                    confidence=c,
                    reason=f"Low confidence on {key.replace('_', ' ')} ({int(c * 100)}%).",
                )
            )
    for sa in rec.structured_allergies:
        if sa.confidence < LOW_CONFIDENCE_THRESHOLD:
            flags.append(
                LowConfidenceFlag(
                    field_name=f"allergy:{sa.allergen}",
                    value_preview=sa.allergen,
                    confidence=sa.confidence,
                    reason=f"Low confidence on allergy '{sa.allergen}' ({int(sa.confidence * 100)}%).",
                )
            )
    for med in rec.medications:
        if med.confidence < LOW_CONFIDENCE_THRESHOLD:
            flags.append(
                LowConfidenceFlag(
                    field_name=f"medicine:{med.clinical_name}",
                    value_preview=f"{med.clinical_name} ({med.clinical_regimen})",
                    confidence=med.confidence,
                    reason=f"Low confidence on medicine/dose '{med.clinical_name}' ({int(med.confidence * 100)}%).",
                )
            )
    for fu in rec.followups:
        if fu.confidence < LOW_CONFIDENCE_THRESHOLD:
            flags.append(
                LowConfidenceFlag(
                    field_name=f"followup:{fu.specialty}",
                    value_preview=f"{fu.specialty} on {fu.due_date}",
                    confidence=fu.confidence,
                    reason=f"Low confidence on follow-up date '{fu.due_date}' ({int(fu.confidence * 100)}%).",
                )
            )
    for lab in rec.labs:
        if lab.confidence < LOW_CONFIDENCE_THRESHOLD:
            flags.append(
                LowConfidenceFlag(
                    field_name=f"lab:{lab.test_name}",
                    value_preview=lab.test_name,
                    confidence=lab.confidence,
                    reason=f"Low confidence on lab '{lab.test_name}' ({int(lab.confidence * 100)}%).",
                )
            )
    if rec.emergency_contact and rec.emergency_contact.confidence < LOW_CONFIDENCE_THRESHOLD:
        flags.append(
            LowConfidenceFlag(
                field_name="emergency_contact",
                value_preview=rec.emergency_contact.name,
                confidence=rec.emergency_contact.confidence,
                reason=f"Low confidence on emergency contact '{rec.emergency_contact.name}' ({int(rec.emergency_contact.confidence * 100)}%).",
            )
        )
    return flags


def validate_extracted_payload(
    raw_or_record: str | dict[str, Any] | ExtractedMedicalRecord,
    *,
    engine_used: str = "offline-demo-parser",
    source_filename: str = "document.txt",
) -> ValidationLayerResult:
    """
    Separate validation gate between Gemini/parser output and CareLoop's safety engine.

    - Strictly parses JSON strings without eval().
    - Enforces schema & clinical/date/age/dose/medicine/lab validity.
    - Flags low-confidence fields (< 0.75) so they are never automatically trusted.
    - Builds confirmation items for allergies, critical medicines, doses, follow-ups, and emergency contacts.
    """
    if isinstance(raw_or_record, str):
        stripped = raw_or_record.strip()
        if not stripped:
            raise ExtractionValidationError("Gemini output was empty.")
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ExtractionValidationError(f"Malformed JSON in extraction output ({type(exc).__name__}).") from exc
        if not isinstance(parsed, dict):
            raise ExtractionValidationError("Extraction output JSON root must be an object.")
        raw_or_record = parsed

    if isinstance(raw_or_record, dict):
        try:
            rec = ExtractedMedicalRecord.model_validate(raw_or_record)
        except ValidationError as exc:
            raise ExtractionValidationError(
                f"Extraction output failed strict schema/clinical validation ({exc.error_count()} issue(s))."
            ) from exc
    elif isinstance(raw_or_record, ExtractedMedicalRecord):
        rec = raw_or_record
    else:
        raise ExtractionValidationError("Unsupported extraction payload type.")

    low_flags = _collect_low_confidence_flags(rec)
    flagged_warnings: list[str] = [f.reason for f in low_flags]

    today = date.today()
    for fu in rec.followups:
        fu_dt = date.fromisoformat(fu.due_date)
        if fu_dt < date(today.year - 1, today.month, min(today.day, 28)):
            flagged_warnings.append(f"Follow-up date '{fu.due_date}' appears far in the past; please confirm.")

    require_all_confirmations = engine_used.startswith("gemini")
    confirmation_items: list[dict[str, Any]] = []

    for sa in rec.structured_allergies:
        eff_conf = min(sa.confidence, rec.overall_confidence)
        if require_all_confirmations or eff_conf < LOW_CONFIDENCE_THRESHOLD:
            confirmation_items.append(
                _make_confirmation_item(
                    "allergy",
                    f"Allergy: {sa.allergen}",
                    f"Severity: {sa.severity} — {sa.reaction}",
                    {"allergen": sa.allergen, "reaction": sa.reaction, "severity": sa.severity, "source": source_filename},
                    eff_conf,
                    source_filename,
                )
            )

    for med in rec.medications:
        eff_conf = min(med.confidence, rec.overall_confidence)
        needs_confirm = require_all_confirmations or eff_conf < LOW_CONFIDENCE_THRESHOLD
        if needs_confirm:
            cat: Literal["critical_medicine", "dose"] = "critical_medicine" if med.critical else "dose"
            dose_desc = f"{med.dose} ({med.frequency})".strip() if med.dose else med.clinical_regimen
            confirmation_items.append(
                _make_confirmation_item(
                    cat,
                    f"{'Critical Medicine' if med.critical else 'Medicine & Dose'}: {med.clinical_name}",
                    f"Dose/Regimen: {dose_desc} | Times: {', '.join(med.times)}",
                    {"medication": med.model_dump()},
                    eff_conf,
                    source_filename,
                )
            )

    for fu in rec.followups:
        eff_conf = min(fu.confidence, rec.overall_confidence)
        if require_all_confirmations or eff_conf < LOW_CONFIDENCE_THRESHOLD:
            confirmation_items.append(
                _make_confirmation_item(
                    "followup_date",
                    f"Follow-up: {fu.specialty} on {fu.due_date}",
                    f"Clinician: {fu.clinician} | Booked: {'Yes' if fu.booked else 'Not yet'}",
                    {"followup": fu.model_dump()},
                    eff_conf,
                    source_filename,
                )
            )

    if rec.emergency_contact is not None:
        eff_conf = min(rec.emergency_contact.confidence, rec.overall_confidence)
        confirmation_items.append(
            _make_confirmation_item(
                "emergency_contact",
                f"Emergency Contact: {rec.emergency_contact.name}",
                f"{rec.emergency_contact.relationship} ({rec.emergency_contact.contact_channel or 'In-app circle'})",
                {"emergency_contact": rec.emergency_contact.model_dump()},
                eff_conf,
                source_filename,
            )
        )

    debug_summary = json.loads(
        scrub_secrets(
            json.dumps(
                {
                    "engine_used": engine_used,
                    "document_type": rec.document_type,
                    "overall_confidence": rec.overall_confidence,
                    "low_confidence_count": len(low_flags),
                    "pending_confirmations": len(confirmation_items),
                    "record": rec.model_dump(),
                }
            )
        )
    )

    return ValidationLayerResult(
        record=rec,
        low_confidence_fields=low_flags,
        confirmation_items=confirmation_items,
        flagged_warnings=flagged_warnings,
        debug_summary=debug_summary,
    )
