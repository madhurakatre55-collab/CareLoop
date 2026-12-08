"""Hardened medical document ingestion following OWASP upload security controls."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
import logging
import os
from pathlib import Path
import re
import secrets
import tempfile
from typing import Any, Iterator

from PIL import Image, ImageOps

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
logger = logging.getLogger("careloop.uploads")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per file
MAX_SESSION_UPLOAD_BYTES = 30 * 1024 * 1024  # 30 MB per session
MAX_TEXT_CHARS = 25_000
Image.MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_UPLOAD_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".pdf", ".txt"})

ALLOWED_UPLOAD_MIMES: dict[str, frozenset[str]] = {
    ".jpg": frozenset({"image/jpeg", "image/jpg", "image/pjpeg"}),
    ".jpeg": frozenset({"image/jpeg", "image/jpg", "image/pjpeg"}),
    ".png": frozenset({"image/png"}),
    ".pdf": frozenset({"application/pdf"}),
    ".txt": frozenset({"text/plain"}),
}

SUPPORTED_IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

SUPPORTED_DOC_MIMES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
}

_FORBIDDEN_INTERMEDIATE_SUFFIXES = frozenset(
    {
        ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".msi", ".com", ".scr",
        ".js", ".mjs", ".vbs", ".html", ".htm", ".svg", ".xml", ".php", ".py", ".rb",
        ".docm", ".xlsm", ".pptm", ".dotm", ".xltm", ".zip", ".rar", ".7z", ".tar", ".gz",
        ".jar", ".war", ".apk",
    }
)

_FORBIDDEN_MIMES = frozenset(
    {
        "image/svg+xml",
        "text/html",
        "application/xhtml+xml",
        "application/javascript",
        "text/javascript",
        "application/x-msdownload",
        "application/x-executable",
        "application/zip",
        "application/x-zip-compressed",
        "application/x-rar-compressed",
        "application/x-7z-compressed",
        "application/vnd.ms-excel.sheet.macroenabled.12",
        "application/vnd.ms-word.document.macroenabled.12",
    }
)

_BINARY_DISALLOWED_SIGNATURES: tuple[bytes, ...] = (
    b"MZ",
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xca\xfe\xba\xbe",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"Rar!\x1a\x07",
    b"7z\xbc\xaf\x27\x1c",
    b"\x1f\x8b\x08",
    b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
)

_PDF_HEADER_RE = re.compile(rb"^%PDF-[12]\.\d")
_PDF_FORBIDDEN_TOKENS = (
    b"/JavaScript",
    b"/JS",
    b"/OpenAction",
    b"/AA",
    b"/Launch",
    b"/RichMedia",
    b"/EmbeddedFile",
    b"/XFA",
    b"/SubmitForm",
    b"/GoToE",
)
_TEXT_DISALLOWED_MARKUP_RE = re.compile(
    r"<svg\b|<script\b|<!doctype\s+html|<html\b|<iframe\b|javascript:|<\?php|<%|\bvbaProject\b",
    re.IGNORECASE,
)


class UploadValidationError(ValueError):
    """Clear, non-technical upload rejection error with no paths or secret leaks."""


@dataclass
class IngestedDocument:
    """Normalized ephemeral representation of a validated uploaded or pasted medical document."""

    filename: str
    mime_type: str
    raw_text: str = ""
    raw_bytes: bytes = b""
    modality: str = "text"  # "text" | "image" | "pdf"
    internal_file_id: str = ""
    file_size_bytes: int = 0

    def to_base64(self) -> str:
        """Encode binary payload as UTF-8 base64 string for consented Gemini multimodal input."""
        return base64.b64encode(self.raw_bytes).decode("utf-8")


def _generate_internal_file_id() -> str:
    return f"doc_{secrets.token_urlsafe(16)}"


def _audit_upload(file_type: str, size_bytes: int, outcome: str, internal_id: str = "rejected") -> None:
    """Log strictly minimal metadata (type, size, outcome)—never file contents or user filenames."""
    logger.info(
        "upload_event internal_id=%s file_type=%s size_bytes=%d outcome=%s",
        internal_id,
        file_type,
        size_bytes,
        outcome,
    )


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal, control chars, and Markdown/HTML symbols from non-upload labels."""
    raw = (filename or "uploaded_record.txt").replace("\x00", "").strip()
    base = [part for part in re.split(r"[\\/]+", raw) if part][-1] if raw else "uploaded_record.txt"
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return (cleaned or "uploaded_record.txt")[:80]


def _validate_untrusted_upload_filename(raw_filename: str, size_bytes: int) -> str:
    """Validate raw extension via strict allow-list and block traversal, null bytes, and double extensions."""
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        _audit_upload("unknown", size_bytes, "rejected_empty_name")
        raise UploadValidationError("Please select a valid JPG, PNG, PDF, or TXT file before uploading.")
    if "\x00" in raw_filename:
        _audit_upload("unknown", size_bytes, "rejected_null_byte_name")
        raise UploadValidationError("The file name contains invalid characters and was blocked for security.")

    trimmed = raw_filename.strip()
    if (
        "/" in trimmed
        or "\\" in trimmed
        or ":" in trimmed
        or ".." in trimmed
        or trimmed.startswith(".")
    ):
        _audit_upload("unknown", size_bytes, "rejected_path_traversal_name")
        raise UploadValidationError(
            "The file name contains folder paths or unsafe characters and was blocked. Rename the file and try again."
        )

    suffixes = [s.lower() for s in Path(trimmed).suffixes]
    if any(s in _FORBIDDEN_INTERMEDIATE_SUFFIXES for s in suffixes):
        ext_tag = suffixes[-1] if suffixes else "unknown"
        _audit_upload(ext_tag, size_bytes, "rejected_forbidden_extension")
        raise UploadValidationError(
            "Scripts, HTML/SVG files, executables, archives, and Office macro files are blocked for security. "
            "Please upload a JPG, PNG, PDF, or TXT document."
        )

    suffix = Path(trimmed).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        _audit_upload(suffix or "none", size_bytes, "rejected_invalid_extension")
        raise UploadValidationError(
            "This file type isn't supported. Please upload a JPG, PNG, PDF, or TXT medical document."
        )
    return suffix


def validate_upload_size(
    content: bytes,
    *,
    session_uploaded_bytes: int = 0,
    max_file_bytes: int = MAX_UPLOAD_BYTES,
    max_session_bytes: int = MAX_SESSION_UPLOAD_BYTES,
    file_type: str = "unknown",
) -> None:
    """Reject empty, zero-byte, oversized (> 10 MB), or over-session-quota (> 30 MB) uploads."""
    if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
        _audit_upload(file_type, 0, "rejected_empty_file")
        raise UploadValidationError(
            "This file is empty (0 bytes). Please check your document and upload a valid file."
        )
    size = len(content)
    if size > max_file_bytes:
        _audit_upload(file_type, size, "rejected_file_too_large")
        raise UploadValidationError(
            "This file is too large. Please upload a single file that is 10 MB or smaller."
        )
    used = max(0, int(session_uploaded_bytes))
    if used + size > max_session_bytes:
        _audit_upload(file_type, size, "rejected_session_quota_exceeded")
        raise UploadValidationError(
            "You reached the 30 MB total upload limit for this session. Erase session data in the sidebar to upload more."
        )


def _validate_declared_mime(declared_mime: str | None, suffix: str, size_bytes: int) -> None:
    """Reject explicitly unsafe or mismatched declared MIME types (never trusted alone without magic checks)."""
    if not declared_mime:
        return
    clean_mime = declared_mime.split(";")[0].strip().lower()
    if not clean_mime:
        return
    if clean_mime in _FORBIDDEN_MIMES or clean_mime.startswith("application/x-"):
        _audit_upload(suffix, size_bytes, "rejected_forbidden_mime")
        raise UploadValidationError(
            "This file's declared format is blocked for security. Please upload a valid JPG, PNG, PDF, or TXT file."
        )
    if clean_mime == "application/octet-stream":
        return
    if clean_mime not in ALLOWED_UPLOAD_MIMES.get(suffix, frozenset()):
        _audit_upload(suffix, size_bytes, "rejected_mime_mismatch")
        raise UploadValidationError(
            "This file's format information doesn't match a valid JPG, PNG, PDF, or TXT document."
        )


def _reject_disallowed_binary_or_script_prefixes(content: bytes, suffix: str) -> None:
    """Block executable, archive, Office macro, shebang, and SVG/HTML headers regardless of extension."""
    size = len(content)
    if any(content.startswith(sig) for sig in _BINARY_DISALLOWED_SIGNATURES) or content.lstrip().startswith(b"#!"):
        _audit_upload(suffix, size, "rejected_disallowed_binary_signature")
        raise UploadValidationError(
            "Executable files, archives, scripts, and Office documents with macros aren't allowed. "
            "Please upload an original JPG, PNG, PDF, or TXT file."
        )
    head_lower = content.lstrip()[:512].lower()
    if any(tok in head_lower for tok in (b"<svg", b"<?xml", b"<!doctype html", b"<html", b"<script")):
        _audit_upload(suffix, size, "rejected_svg_or_html_header")
        raise UploadValidationError(
            "SVG, XML, HTML, or scripted files aren't allowed. Please upload a safe JPG, PNG, PDF, or TXT document."
        )


def _matches_image_magic(content: bytes, suffix: str) -> bool:
    if suffix == ".png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix in {".jpg", ".jpeg"}:
        return content.startswith(b"\xff\xd8\xff")
    return False


def sanitize_image_bytes(content: bytes, suffix: str) -> tuple[bytes, str]:
    """Verify image magic bytes (JPG FF D8 FF / PNG 89 50 4E 47) and strip EXIF/metadata via re-encoding."""
    size = len(content)
    if not _matches_image_magic(content, suffix):
        _audit_upload(suffix, size, "rejected_image_magic_mismatch")
        raise UploadValidationError(
            "The uploaded image doesn't match a real JPG or PNG file. Please upload the original image file."
        )
    try:
        expected_fmt = "PNG" if suffix == ".png" else "JPEG"
        with Image.open(io.BytesIO(content)) as probe:
            if probe.format != expected_fmt:
                raise UploadValidationError("Uploaded image content does not match declared format.")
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
        _audit_upload(suffix, size, "rejected_image_bomb")
        raise UploadValidationError(
            "This image is too detailed or large to process safely. Please upload a smaller photo."
        ) from exc
    except UploadValidationError:
        _audit_upload(suffix, size, "rejected_image_format")
        raise
    except Exception as exc:
        _audit_upload(suffix, size, "rejected_corrupted_image")
        raise UploadValidationError(
            "This image appears damaged or unreadable. Please try taking or exporting a clearer photo."
        ) from exc


def validate_pdf_bytes(content: bytes) -> None:
    """Verify %PDF- magic header, structural integrity (obj/endobj/%%EOF), and reject active objects."""
    size = len(content)
    if not _PDF_HEADER_RE.match(content[:16]):
        _audit_upload(".pdf", size, "rejected_pdf_magic_mismatch")
        raise UploadValidationError(
            "This file isn't a valid PDF document (invalid or mismatched file signature)."
        )

    scan_slice = content[:2_097_152]
    if any(token in scan_slice for token in _PDF_FORBIDDEN_TOKENS):
        _audit_upload(".pdf", size, "rejected_pdf_active_objects")
        raise UploadValidationError(
            "This PDF contains scripts, embedded files, or automatic actions that are blocked for your safety."
        )

    tail = content[-4096:]
    if b"%%EOF" not in tail or b"obj" not in content or b"endobj" not in content:
        _audit_upload(".pdf", size, "rejected_corrupted_pdf")
        raise UploadValidationError(
            "This PDF appears damaged or incomplete and couldn't be opened safely. Try re-saving it or paste the text below."
        )


def _validate_text_bytes(content: bytes) -> str:
    """Decode UTF-8 strictly and reject binary nulls, control chars, SVG/HTML, and empty text."""
    size = len(content)
    if b"\x00" in content:
        _audit_upload(".txt", size, "rejected_text_null_bytes")
        raise UploadValidationError(
            "This text file contains unreadable binary data and couldn't be loaded."
        )
    try:
        decoded = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        _audit_upload(".txt", size, "rejected_text_invalid_utf8")
        raise UploadValidationError(
            "This file contains non-text binary bytes. Please upload plain UTF-8 text or a JPG, PNG, or PDF."
        ) from exc

    if not decoded.strip():
        _audit_upload(".txt", size, "rejected_whitespace_text")
        raise UploadValidationError(
            "This text file is empty. Please upload a document containing your medical instructions."
        )
    if any(ord(ch) < 32 and ch not in "\r\n\t" for ch in decoded):
        _audit_upload(".txt", size, "rejected_text_control_chars")
        raise UploadValidationError(
            "This text file contains unsupported control characters and was blocked."
        )
    if _TEXT_DISALLOWED_MARKUP_RE.search(decoded):
        _audit_upload(".txt", size, "rejected_text_disallowed_markup")
        raise UploadValidationError(
            "HTML, SVG, or script code inside a text file isn't allowed. Please upload plain recovery notes only."
        )
    return decoded[:MAX_TEXT_CHARS]


@contextmanager
def ephemeral_secure_temp_file(content: bytes, internal_file_id: str, suffix: str) -> Iterator[Path]:
    """Write bytes to a restricted temp dir using internal_file_id only and wipe immediately on exit."""
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", internal_file_id) or _generate_internal_file_id()
    safe_ext = suffix if suffix in ALLOWED_UPLOAD_EXTENSIONS else ".bin"
    with tempfile.TemporaryDirectory(prefix="careloop_up_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        if tmp_root.is_symlink():
            raise UploadValidationError("Unsafe temporary directory symlink detected.")
        try:
            os.chmod(tmp_root, 0o700)
        except OSError:
            pass
        target = tmp_root / f"{safe_id}{safe_ext}"
        if target.is_symlink() or not target.resolve().is_relative_to(tmp_root.resolve()):
            raise UploadValidationError("Unsafe temporary file path detected.")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            yield target
        finally:
            try:
                if target.exists() and not target.is_symlink():
                    target.unlink()
            except OSError:
                pass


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


def ingest_uploaded_file(
    filename: str,
    content: bytes,
    *,
    declared_mime: str | None = None,
    session_uploaded_bytes: int = 0,
    max_file_bytes: int = MAX_UPLOAD_BYTES,
    max_session_bytes: int = MAX_SESSION_UPLOAD_BYTES,
) -> IngestedDocument:
    """Validate extension, MIME, magic bytes, size/session bounds, and process strictly in memory."""
    size_bytes = len(content) if isinstance(content, (bytes, bytearray)) else 0
    suffix = _validate_untrusted_upload_filename(filename, size_bytes)
    validate_upload_size(
        content,
        session_uploaded_bytes=session_uploaded_bytes,
        max_file_bytes=max_file_bytes,
        max_session_bytes=max_session_bytes,
        file_type=suffix,
    )
    _validate_declared_mime(declared_mime, suffix, size_bytes)
    _reject_disallowed_binary_or_script_prefixes(content, suffix)

    internal_id = _generate_internal_file_id()
    internal_filename = f"{internal_id}{suffix}"

    if suffix in SUPPORTED_IMAGE_MIMES:
        clean_bytes, mime = sanitize_image_bytes(content, suffix)
        _audit_upload(mime, len(clean_bytes), "accepted", internal_id=internal_id)
        return IngestedDocument(
            filename=internal_filename,
            mime_type=mime,
            raw_bytes=clean_bytes,
            modality="image",
            internal_file_id=internal_id,
            file_size_bytes=len(clean_bytes),
        )

    if suffix == ".pdf":
        validate_pdf_bytes(content)
        _audit_upload("application/pdf", size_bytes, "accepted", internal_id=internal_id)
        return IngestedDocument(
            filename=internal_filename,
            mime_type="application/pdf",
            raw_bytes=bytes(content),
            modality="pdf",
            internal_file_id=internal_id,
            file_size_bytes=size_bytes,
        )

    decoded = _validate_text_bytes(content)
    _audit_upload("text/plain", size_bytes, "accepted", internal_id=internal_id)
    return IngestedDocument(
        filename=internal_filename,
        mime_type="text/plain",
        raw_text=decoded,
        raw_bytes=decoded.encode("utf-8"),
        modality="text",
        internal_file_id=internal_id,
        file_size_bytes=size_bytes,
    )


def ingest_text_note(text: str, title: str = "pasted_medical_note.txt") -> IngestedDocument:
    """Wrap pasted raw text as a bounded, filename-sanitized IngestedDocument."""
    cleaned = (text or "").strip()[:MAX_TEXT_CHARS]
    safe_title = sanitize_filename(title)
    encoded = cleaned.encode("utf-8")
    return IngestedDocument(
        filename=safe_title,
        mime_type="text/plain",
        raw_text=cleaned,
        raw_bytes=encoded,
        modality="text",
        internal_file_id=_generate_internal_file_id(),
        file_size_bytes=len(encoded),
    )
