"""Document ingestion, upload validation, EXIF stripping, and sample document utilities."""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_TEXT_CHARS = 25_000
Image.MAX_IMAGE_PIXELS = 25_000_000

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

_PDF_FORBIDDEN_TOKENS = (
    b"/JavaScript",
    b"/JS",
    b"/OpenAction",
    b"/AA",
    b"/Launch",
    b"/RichMedia",
    b"/EmbeddedFile",
)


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


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal, control chars, and Markdown/HTML symbols from filenames."""
    raw = (filename or "uploaded_record.txt").strip()
    base = [part for part in re.split(r"[\\/]+", raw) if part][-1] if raw else "uploaded_record.txt"
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return (cleaned or "uploaded_record.txt")[:80]


def validate_upload_size(content: bytes) -> None:
    """Reject empty or oversized uploads exceeding 5 MB."""
    if not content:
        raise ValueError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds the 5 MB security limit.")


def _matches_image_magic(content: bytes, suffix: str) -> bool:
    if suffix == ".png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix in {".jpg", ".jpeg"}:
        return content.startswith(b"\xff\xd8\xff")
    if suffix == ".webp":
        return len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP"
    return False


def sanitize_image_bytes(content: bytes, suffix: str) -> tuple[bytes, str]:
    """Validate image magic bytes, guard pixel bounds, and strip EXIF/GPS metadata via re-encoding."""
    if not _matches_image_magic(content, suffix):
        raise ValueError("Uploaded image file content does not match its declared image extension.")
    try:
        with Image.open(io.BytesIO(content)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(content)) as img:
            clean = ImageOps.exif_transpose(img).convert("RGB")
            buf = io.BytesIO()
            if suffix == ".png":
                clean.save(buf, format="PNG")
                return buf.getvalue(), "image/png"
            clean.save(buf, format="JPEG", quality=90)
            return buf.getvalue(), "image/jpeg"
    except Image.DecompressionBombError as exc:
        raise ValueError("Image dimensions exceed maximum safe processing limits.") from exc
    except Exception as exc:
        raise ValueError("Invalid or corrupted medical image upload.") from exc


def validate_pdf_bytes(content: bytes) -> None:
    """Verify PDF header and reject active JavaScript/launch objects."""
    if not content.startswith(b"%PDF-"):
        raise ValueError("Uploaded PDF file does not have a valid %PDF- header.")
    scan_slice = content[:524_288]
    if any(token in scan_slice for token in _PDF_FORBIDDEN_TOKENS):
        raise ValueError("Uploaded PDF contains disallowed active or scripted objects.")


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
    """Validate and normalize uploaded medical document bytes into an IngestedDocument."""
    validate_upload_size(content)
    safe_name = sanitize_filename(filename)
    suffix = Path(safe_name).suffix.lower()

    if suffix in SUPPORTED_IMAGE_MIMES:
        clean_bytes, mime = sanitize_image_bytes(content, suffix)
        return IngestedDocument(
            filename=safe_name,
            mime_type=mime,
            raw_bytes=clean_bytes,
            modality="image",
        )
    if suffix == ".pdf":
        validate_pdf_bytes(content)
        return IngestedDocument(
            filename=safe_name,
            mime_type="application/pdf",
            raw_bytes=content,
            modality="pdf",
        )
    if suffix not in {".txt", ".md"}:
        raise ValueError("Unsupported file type. Allowed types: PDF, PNG, JPG, JPEG, WEBP, TXT, MD.")
    if b"\x00" in content:
        raise ValueError("Text upload contains invalid binary null bytes.")

    decoded = content.decode("utf-8", errors="replace")[:MAX_TEXT_CHARS]
    return IngestedDocument(
        filename=safe_name,
        mime_type=SUPPORTED_DOC_MIMES.get(suffix, "text/plain"),
        raw_text=decoded,
        raw_bytes=decoded.encode("utf-8"),
        modality="text",
    )


def ingest_text_note(text: str, title: str = "pasted_medical_note.txt") -> IngestedDocument:
    """Wrap pasted raw text as a bounded, filename-sanitized IngestedDocument."""
    cleaned = (text or "").strip()[:MAX_TEXT_CHARS]
    safe_title = sanitize_filename(title)
    return IngestedDocument(
        filename=safe_title,
        mime_type="text/plain",
        raw_text=cleaned,
        raw_bytes=cleaned.encode("utf-8"),
        modality="text",
    )
