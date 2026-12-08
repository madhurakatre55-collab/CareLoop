"""Hardened local JSON and encrypted session storage with allow-listed paths, permissions, schema validation, and atomic writes."""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable, TypeVar

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger("careloop.storage")

T = TypeVar("T")

PROJECT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ALLOWED_READONLY_JSON_FILES = frozenset({"demo_patients.json", "safety_rules.json"})
ALLOWED_WRITABLE_JSON_FILES = frozenset({"local_demo_state.json"})
_SESSION_ENC_FILENAME_RE = re.compile(r"^session_[A-Za-z0-9_-]{8,64}\.enc$")
_PATIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,64}$")
MAX_LOCAL_JSON_BYTES = 2 * 1024 * 1024  # 2 MB cap per local JSON file

_DISALLOWED_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"GOCSPX-[0-9A-Za-z_-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*KEY-----"),
    re.compile(r"(?i)\b(GEMINI_API_KEY|GOOGLE_API_KEY|CARELOOP_STATE_KEY)\s*[:=]"),
)
_REAL_PHONE_RE = re.compile(r"\b(?:\+?91[-\s]?)?[6-9]\d{9}\b")
_REAL_GOV_ID_RE = re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")
_REAL_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_EPHEMERAL_SERVER_KEYS: dict[str, bytes] = {}

_BUILTIN_FALLBACK_DEMO_PATIENTS: list[dict[str, Any]] = [
    {
        "patient_id": "pat_demo_fallback",
        "name": "Demo Patient (Synthetic)",
        "age": 60,
        "sex": "Unspecified",
        "preferred_language": "en",
        "discharge_date": "2026-12-01",
        "hospital_name": "Synthetic Teaching Hospital",
        "primary_condition_clinical": "Post-discharge general home recovery (Synthetic demo fallback)",
        "primary_condition_plain": {
            "en": "Recovering at home using safe built-in synthetic demo profile.",
            "hi": "सुरक्षित सिंथेटिक डेमो प्रोफ़ाइल के साथ घर पर स्वास्थ्य लाभ।",
            "mr": "सुरक्षित सिंथेटिक डेमो प्रोफाइलसह घरी विश्रांती.",
        },
        "synthetic_demo_data": True,
        "care_circle": {
            "patient_id": "pat_demo_fallback",
            "patient_actor_id": "usr_pat_fallback",
            "caregiver_id": "usr_cg_fallback",
            "caregiver_name": "Demo Caregiver (Synthetic)",
            "clinician_id": "usr_doc_fallback",
            "clinician_name": "Demo Clinician (Synthetic)",
        },
        "sharing_permissions": {
            "share_with_caregiver": True,
            "share_handoff_with_doctor": True,
            "share_raw_docs_with_doctor": False,
        },
        "allergies": [],
        "medications": [],
        "dose_schedule": [],
        "adherence_history": [],
        "symptom_logs": [],
        "vitals_logs": [],
        "lab_orders": [],
        "followups": [],
        "pending_extraction_confirmations": [],
        "diet_and_lifestyle": {"en": ["Follow your hospital discharge sheet."]},
        "warning_signs": {"en": ["Call emergency care (108 / 112) for chest pain or trouble breathing."]},
        "doctor_questions": [],
        "clinician_drafts": [],
        "timeline_events": [],
    }
]

_BUILTIN_FALLBACK_SAFETY_RULES: dict[str, Any] = {
    "version": "1.0.0-fallback",
    "non_medical_device_notice": (
        "CareLoop is an educational hackathon prototype, not a medical device."
    ),
    "allergy_rules": [
        {
            "rule_id": "ALLERGY_PENICILLIN",
            "allergen": "penicillin",
            "aliases": ["penicillin", "penicillins"],
            "conflicting_drugs": ["amoxicillin", "augmentin", "ampicillin", "penicillin"],
            "severity": "high",
            "title": "Potential penicillin allergy conflict",
            "recommended_action": "Contact your discharging doctor or pharmacist immediately.",
        }
    ],
    "drug_classes": {},
    "interaction_rules": [],
    "symptom_red_flags": ["chest_pain", "shortness_of_breath", "fainting", "severe_bleeding"],
    "symptom_yellow_flags": ["dizziness", "fever"],
    "thresholds": {"repeated_yellow_symptom_count": 2, "missed_dose_alert_count": 1, "adherence_caution_percent": 80},
    "prohibited_claims": ["diagnose", "change prescribed dose", "stop medicine"],
}


class StorageSecurityError(ValueError):
    """Raised when path traversal, unallowlisted filenames, symlinks, or unsafe writes are detected."""


class StorageValidationError(ValueError):
    """Raised when JSON files are missing, corrupted, unreadable, or fail structural validation."""


def resolve_state_dir() -> Path:
    """Resolve an out-of-repo directory for encrypted runtime state."""
    override = os.getenv("CARELOOP_STATE_DIR", "").strip()
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / "careloop_runtime_state"


def ensure_secure_dir(base_dir: Path) -> Path:
    """Create target directory safely with restrictive owner-only permissions and symlink checks."""
    if base_dir.is_symlink():
        raise StorageSecurityError("Disallowed symlink directory for local storage.")
    base_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(base_dir, 0o700)
    except OSError:
        pass
    if base_dir.is_symlink():
        raise StorageSecurityError("Disallowed symlink directory for local storage.")
    return base_dir


def _apply_restrictive_permissions(target: Path) -> None:
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass


def resolve_allowlisted_path(
    base_dir: Path,
    filename: str,
    *,
    allowed_names: frozenset[str] | None = None,
    allowed_pattern: re.Pattern[str] | None = None,
) -> Path:
    """Resolve `filename` strictly inside `base_dir` using an explicit allow-list and anti-traversal checks."""
    if not isinstance(filename, str) or not filename:
        raise StorageSecurityError("Access blocked: empty storage filename.")
    if "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename or ":" in filename:
        raise StorageSecurityError("Access blocked: path traversal sequences are prohibited.")

    matches_name = allowed_names is not None and filename in allowed_names
    matches_pat = allowed_pattern is not None and bool(allowed_pattern.match(filename))
    if not (matches_name or matches_pat):
        raise StorageSecurityError("Access blocked: filename is not in the CareLoop allow-list.")

    if base_dir.is_symlink():
        raise StorageSecurityError("Access blocked: storage base path cannot be a symlink.")

    resolved_base = base_dir.resolve()
    candidate = base_dir / filename
    if candidate.is_symlink():
        raise StorageSecurityError("Access blocked: symlinks are prohibited for local JSON files.")

    resolved_target = candidate.resolve(strict=False)
    if resolved_target.parent != resolved_base or not resolved_target.is_relative_to(resolved_base):
        raise StorageSecurityError("Access blocked: resolved path escapes allowed storage directory.")
    return candidate


def _assert_no_secrets_in_json_text(raw_text: str, label: str) -> None:
    for pat in _DISALLOWED_SECRET_PATTERNS:
        if pat.search(raw_text):
            raise StorageValidationError(f"Security check rejected secret-like token inside '{label}'.")


def _atomic_write_bytes(target: Path, payload: bytes) -> Path:
    """Atomically write `payload` into `target` with restrictive permissions and temp cleanup."""
    ensure_secure_dir(target.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".part", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        _apply_restrictive_permissions(tmp_path)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
        _apply_restrictive_permissions(target)
        return target
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_json_file(
    filename: str,
    data: Any,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Atomically write validated UTF-8 JSON ONLY to allow-listed writable runtime filenames outside repo."""
    target_dir = base_dir or resolve_state_dir()
    target = resolve_allowlisted_path(target_dir, filename, allowed_names=ALLOWED_WRITABLE_JSON_FILES)
    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    _assert_no_secrets_in_json_text(serialized, filename)
    encoded = serialized.encode("utf-8")
    if len(encoded) > MAX_LOCAL_JSON_BYTES:
        raise StorageValidationError(f"JSON payload exceeds maximum {MAX_LOCAL_JSON_BYTES} byte limit.")
    try:
        return _atomic_write_bytes(target, encoded)
    except PermissionError as exc:
        raise StorageValidationError(f"Permission denied writing '{filename}'.") from exc
    except OSError as exc:
        raise StorageValidationError(f"Failed to safely write '{filename}'.") from exc


def load_validated_json_file(
    base_dir: Path,
    filename: str,
    *,
    validator: Callable[[Any], T],
    allowed_names: frozenset[str] = ALLOWED_READONLY_JSON_FILES,
    max_bytes: int = MAX_LOCAL_JSON_BYTES,
) -> T:
    """Safely load, decode, and structurally validate an allow-listed JSON file without exposing host paths."""
    target = resolve_allowlisted_path(base_dir, filename, allowed_names=allowed_names)
    try:
        if not target.is_file():
            raise StorageValidationError(f"Local JSON file '{filename}' was not found.")
        size = target.stat().st_size
        if size <= 0 or size > max_bytes:
            raise StorageValidationError(f"Local JSON file '{filename}' size is invalid or exceeds limits.")
        raw_text = target.read_text(encoding="utf-8")
    except PermissionError as exc:
        raise StorageValidationError(f"Permission denied reading '{filename}'.") from exc
    except UnicodeDecodeError as exc:
        raise StorageValidationError(f"Invalid UTF-8 encoding in '{filename}'.") from exc
    except OSError as exc:
        raise StorageValidationError(f"Unable to read local JSON file '{filename}'.") from exc

    _assert_no_secrets_in_json_text(raw_text, filename)
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise StorageValidationError(f"Malformed JSON syntax in '{filename}'.") from exc

    return validator(parsed)


def validate_demo_patients_payload(payload: Any) -> list[dict[str, Any]]:
    """Enforce synthetic-only marking, required structure, and zero real PII in demo patient JSON."""
    if not isinstance(payload, dict):
        raise StorageValidationError("Demo patient JSON root must be a JSON object.")
    if payload.get("synthetic_demo_only") is not True:
        raise StorageValidationError("Local demo JSON must explicitly set 'synthetic_demo_only': true.")

    patients = payload.get("patients")
    if not isinstance(patients, list) or not patients:
        raise StorageValidationError("Demo patient JSON must include a non-empty 'patients' list.")

    serialized = json.dumps(payload, ensure_ascii=False)
    _assert_no_secrets_in_json_text(serialized, "demo_patients.json")
    if _REAL_PHONE_RE.search(serialized) or _REAL_GOV_ID_RE.search(serialized) or _REAL_EMAIL_RE.search(serialized):
        raise StorageValidationError("Synthetic demo JSON cannot contain real phone numbers, emails, or ID numbers.")

    validated: list[dict[str, Any]] = []
    for item in patients:
        if not isinstance(item, dict):
            raise StorageValidationError("Each patient entry must be a JSON object.")
        pid = str(item.get("patient_id", "")).strip()
        name = str(item.get("name", "")).strip()
        if not _PATIENT_ID_RE.match(pid) or not name:
            raise StorageValidationError("Patient entry missing valid 'patient_id' or 'name'.")
        for req_list in ("allergies", "medications", "dose_schedule"):
            if not isinstance(item.get(req_list), list):
                raise StorageValidationError(f"Patient '{pid}' missing required list field '{req_list}'.")
        if not isinstance(item.get("care_circle"), dict) or not isinstance(item.get("sharing_permissions"), dict):
            raise StorageValidationError(f"Patient '{pid}' missing required care_circle or sharing_permissions object.")
        rec = copy.deepcopy(item)
        rec["synthetic_demo_data"] = True
        validated.append(rec)
    return validated


def validate_safety_rules_payload(payload: Any) -> dict[str, Any]:
    """Validate structure and required sections of safety_rules.json."""
    if not isinstance(payload, dict):
        raise StorageValidationError("Safety rules JSON root must be an object.")
    required_lists = ("allergy_rules", "interaction_rules", "symptom_red_flags", "symptom_yellow_flags")
    for key in required_lists:
        if not isinstance(payload.get(key), list):
            raise StorageValidationError(f"Safety rules JSON missing required list '{key}'.")
    if not isinstance(payload.get("drug_classes"), dict) or not isinstance(payload.get("thresholds"), dict):
        raise StorageValidationError("Safety rules JSON missing required 'drug_classes' or 'thresholds' object.")
    return copy.deepcopy(payload)


def load_demo_patients_secure(base_dir: Path | None = None, *, strict: bool = False) -> list[dict[str, Any]]:
    """Load and validate synthetic demo patients cleanly, falling back safely on IO/format errors."""
    target_dir = base_dir or PROJECT_DATA_DIR
    try:
        return load_validated_json_file(
            target_dir,
            "demo_patients.json",
            validator=validate_demo_patients_payload,
            allowed_names=ALLOWED_READONLY_JSON_FILES,
        )
    except (StorageValidationError, StorageSecurityError) as exc:
        logger.warning("storage_demo_load_fallback reason=%s", type(exc).__name__)
        if strict:
            raise
        return copy.deepcopy(_BUILTIN_FALLBACK_DEMO_PATIENTS)


def load_safety_rules_secure(base_dir: Path | None = None, *, strict: bool = False) -> dict[str, Any]:
    """Load and validate clinical safety rules cleanly, falling back safely on IO/format errors."""
    target_dir = base_dir or PROJECT_DATA_DIR
    try:
        return load_validated_json_file(
            target_dir,
            "safety_rules.json",
            validator=validate_safety_rules_payload,
            allowed_names=ALLOWED_READONLY_JSON_FILES,
        )
    except (StorageValidationError, StorageSecurityError) as exc:
        logger.warning("storage_rules_load_fallback reason=%s", type(exc).__name__)
        if strict:
            raise
        return copy.deepcopy(_BUILTIN_FALLBACK_SAFETY_RULES)


def get_or_create_session_fernet_key(session_id: str) -> bytes:
    """Resolve an out-of-session Fernet key stored strictly on server memory, never in st.session_state."""
    sid = "".join(c for c in session_id if c.isalnum() or c in {"-", "_"})[:64] or "default"
    raw = os.getenv("CARELOOP_STATE_KEY", "").strip()
    if raw:
        key_bytes = raw.encode("utf-8")
        Fernet(key_bytes)
        return key_bytes
    if sid not in _EPHEMERAL_SERVER_KEYS:
        _EPHEMERAL_SERVER_KEYS[sid] = Fernet.generate_key()
    return _EPHEMERAL_SERVER_KEYS[sid]


def revoke_session_fernet_key(session_id: str) -> None:
    """Erase server-side ephemeral encryption key when session expires or clears."""
    sid = "".join(c for c in session_id if c.isalnum() or c in {"-", "_"})[:64] or "default"
    _EPHEMERAL_SERVER_KEYS.pop(sid, None)


def resolve_fernet_key() -> bytes:
    """Backwards-compatible helper returning an environment-configured or ephemeral Fernet key."""
    raw = os.getenv("CARELOOP_STATE_KEY", "").strip()
    if raw:
        key_bytes = raw.encode("utf-8")
        Fernet(key_bytes)
        return key_bytes
    return Fernet.generate_key()


def _state_file_path(session_id: str, state_dir: Path | None = None) -> Path:
    safe_sid = "".join(c for c in session_id if c.isalnum() or c in {"-", "_"})
    if len(safe_sid) < 8:
        safe_sid = f"{safe_sid}_session_00"
    safe_sid = safe_sid[:64]
    base = state_dir or resolve_state_dir()
    return resolve_allowlisted_path(
        base,
        f"session_{safe_sid}.enc",
        allowed_pattern=_SESSION_ENC_FILENAME_RE,
    )


def save_encrypted_session_state(
    session_id: str,
    patients: list[dict[str, Any]],
    fernet_key: bytes,
    state_dir: Path | None = None,
) -> Path:
    """Encrypt and atomically write session patient state outside the source tree with 0o600 permissions."""
    target = _state_file_path(session_id, state_dir)
    envelope = {
        "saved_at": time.time(),
        "patients": patients,
    }
    plaintext = json.dumps(envelope, ensure_ascii=False).encode("utf-8")
    ciphertext = Fernet(fernet_key).encrypt(plaintext)
    return _atomic_write_bytes(target, ciphertext)


def load_encrypted_session_state(
    session_id: str,
    fernet_key: bytes,
    state_dir: Path | None = None,
    ttl_seconds: int = 3600,
) -> list[dict[str, Any]] | None:
    """Decrypt session state if present and within TTL; remove expired or corrupted files safely."""
    try:
        target = _state_file_path(session_id, state_dir)
        if not target.is_file():
            return None
        ciphertext = target.read_bytes()
        plaintext = Fernet(fernet_key).decrypt(ciphertext, ttl=ttl_seconds)
        envelope = json.loads(plaintext.decode("utf-8"))
        saved_at = float(envelope.get("saved_at", 0))
        if time.time() - saved_at > ttl_seconds:
            delete_encrypted_session_state(session_id, state_dir)
            return None
        patients = envelope.get("patients")
        return patients if isinstance(patients, list) else None
    except (InvalidToken, ValueError, OSError, StorageSecurityError):
        return None


def delete_encrypted_session_state(session_id: str, state_dir: Path | None = None) -> None:
    """Securely remove session state file and server key without raising path details."""
    revoke_session_fernet_key(session_id)
    try:
        target = _state_file_path(session_id, state_dir)
        if target.is_file() and not target.is_symlink():
            target.unlink()
    except (OSError, StorageSecurityError):
        pass


def clear_local_demo_data(state_dir: Path | None = None) -> int:
    """Remove all allow-listed runtime demo state files, encrypted session envelopes, and temp files."""
    _EPHEMERAL_SERVER_KEYS.clear()
    target_dir = state_dir or resolve_state_dir()
    if not target_dir.exists() or target_dir.is_symlink() or not target_dir.is_dir():
        return 0

    removed = 0
    resolved_base = target_dir.resolve()
    for entry in list(target_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            continue
        name = entry.name
        is_allowed = (
            name in ALLOWED_WRITABLE_JSON_FILES
            or bool(_SESSION_ENC_FILENAME_RE.match(name))
            or (name.startswith(".tmp_") and name.endswith(".part"))
        )
        if not is_allowed:
            continue
        try:
            if entry.resolve().is_relative_to(resolved_base):
                entry.unlink()
                removed += 1
        except OSError:
            pass
    return removed
