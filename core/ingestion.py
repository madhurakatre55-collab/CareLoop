"""Document ingestion, demo data loading, and sample document utilities."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SUPPORTED_IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

SUPPORTED_DOC_MIMES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


@dataclass
class IngestedDocument:
    """Normalized representation of an uploaded or pasted medical document."""

    filename: str
    mime_type: str
    raw_text: str = ""
    raw_bytes: bytes = b""
    modality: str = "text"  # "text" | "image" | "pdf"

    def to_base64(self) -> str:
        """Encode binary payload as UTF-8 base64 string for Gemini multimodal input."""
        return base64.b64encode(self.raw_bytes).decode("utf-8")


def load_demo_patients() -> list[dict[str, Any]]:
    """Load seeded demo patients from data/demo_patients.json."""
    path = DATA_DIR / "demo_patients.json"
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("patients", [])


def load_safety_rules() -> dict[str, Any]:
    """Load transparent clinical-safety rules from data/safety_rules.json."""
    path = DATA_DIR / "safety_rules.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_sample_documents() -> dict[str, dict[str, str]]:
    """Return curated sample medical texts matching data/sample_documents.md."""
    return {
        "walkin_conflict": {
            "label": "Sample 1: Walk-in clinic prescription (Augmentin / Penicillin conflict)",
            "filename": "walkin_clinic_prescription.txt",
            "text": (
                "CITY CARE WALK-IN CLINIC — OUTPATIENT PRESCRIPTION\n"
                "Patient: Ramesh Kulkarni (Age 64, M)\n"
                "Date: 2026-12-08\n"
                "Chief Complaint: Mild throat irritation and cough x 2 days\n\n"
                "Rx:\n"
                "1. Tab Augmentin 625 mg (Amoxicillin-Clavulanate) — 1 tab BD x 5 days after meals\n"
                "2. Tab Paracetamol 500 mg — 1 tab SOS for fever/body ache (max 3/day)\n"
                "3. Warm saline gargles TID\n"
            ),
        },
        "lab_report_upload": {
            "label": "Sample 2: Lab report (HbA1c & Renal panel — resolves missing lab gap)",
            "filename": "sahyadri_lab_report.txt",
            "text": (
                "SAHYADRI DIAGNOSTICS — BIOCHEMISTRY & HEMATOLOGY REPORT\n"
                "Patient: Ramesh Kulkarni | Age/Sex: 64Y / Male | Ref: Dr. A. Gokhale\n"
                "Sample Collected: 2026-12-08 08:15 IST\n\n"
                "Test Results:\n"
                "- HbA1c (HPLC): 7.9 % (Target <7.0%)\n"
                "- Fasting Blood Glucose: 148 mg/dL (Ref: 70-100)\n"
                "- Serum Creatinine: 1.12 mg/dL (Ref: 0.70-1.30)\n"
                "- Serum Potassium (K+): 4.4 mEq/L (Ref: 3.5-5.1)\n"
                "- Hemoglobin: 12.8 g/dL\n\n"
                "Lab Comment: Mildly elevated HbA1c; renal function and potassium normal.\n"
            ),
        },
        "nsaid_bleed_risk": {
            "label": "Sample 3: Over-the-counter painkiller note (Ibuprofen / NSAID interaction)",
            "filename": "pharmacy_pain_note.txt",
            "text": (
                "NEIGHBORHOOD CLINIC NOTE\n"
                "Date: 2026-12-08\n"
                "Complaint: Knee ache / mild back pain\n"
                "Advised: Tab Ibuprofen 400 mg BD after food x 3 days for pain relief.\n"
            ),
        },
    }


def ingest_uploaded_file(filename: str, content: bytes) -> IngestedDocument:
    """Convert uploaded file bytes into a normalized IngestedDocument."""
    suffix = Path(filename).suffix.lower()
    if suffix in SUPPORTED_IMAGE_MIMES:
        return IngestedDocument(
            filename=filename,
            mime_type=SUPPORTED_IMAGE_MIMES[suffix],
            raw_bytes=content,
            modality="image",
        )
    if suffix == ".pdf":
        return IngestedDocument(
            filename=filename,
            mime_type="application/pdf",
            raw_bytes=content,
            modality="pdf",
        )
    decoded = content.decode("utf-8", errors="replace")
    return IngestedDocument(
        filename=filename,
        mime_type=SUPPORTED_DOC_MIMES.get(suffix, "text/plain"),
        raw_text=decoded,
        raw_bytes=content,
        modality="text",
    )


def ingest_text_note(text: str, title: str = "pasted_medical_note.txt") -> IngestedDocument:
    """Wrap pasted raw text as an IngestedDocument."""
    cleaned = text.strip()
    return IngestedDocument(
        filename=title,
        mime_type="text/plain",
        raw_text=cleaned,
        raw_bytes=cleaned.encode("utf-8"),
        modality="text",
    )
