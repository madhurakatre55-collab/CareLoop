"""Centralized, schema-validated, namespaced Streamlit session-state management for CareLoop."""

from __future__ import annotations

import copy
import math
import os
import re
import secrets
import time
from typing import Any, MutableMapping

from core.handoff import revoke_session_handoff_tokens
from core.storage import delete_encrypted_session_state
from core.validation import sanitize_plain_text

DEFAULT_SESSION_IDLE_TTL_SECONDS = 1800
DEFAULT_SESSION_MAX_AGE_SECONDS = 14400
RECOVERY_NOTE_TTL_SECONDS = 300
MAX_TIMELINE_EVENTS = 250
MAX_AI_ACTIVITY_ENTRIES = 12
MAX_RECOVERY_TEXT_CHARS = 1200

_DISALLOWED_KEY_FRAGMENTS = ("api_key", "apikey", "fernet", "private_key", "client_secret", "oauth", "password")
_SECRET_VALUE_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"GOCSPX-[0-9A-Za-z_-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*KEY-----"),
    re.compile(r"(?i)\b(GEMINI_API_KEY|GOOGLE_API_KEY|CARELOOP_STATE_KEY)\s*[:=]"),
)
_UNSAFE_DESER_MARKERS = ("__reduce__", "__setstate__", "!!python/object", "pickle.loads", "yaml.unsafe_load")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")

# Authoritative key inventory categorizing every CareLoop st.session_state key.
SESSION_KEY_INVENTORY: dict[str, dict[str, Any]] = {
    # Authentication-related
    "careloop_session_id": {
        "classification": "Authentication-related",
        "expected_type": "str",
        "purpose": "Random per-session identifier binding QR handoff tokens and storage isolation.",
        "clear_on_patient_switch": False,
    },
    "careloop_session_created_at": {
        "classification": "Authentication-related",
        "expected_type": "float",
        "purpose": "Session creation epoch timestamp enforcing maximum absolute session lifetime.",
        "clear_on_patient_switch": False,
    },
    "careloop_last_activity_at": {
        "classification": "Authentication-related",
        "expected_type": "float",
        "purpose": "Last interaction epoch timestamp enforcing idle session timeout.",
        "clear_on_patient_switch": False,
    },
    "careloop_pinned_actor": {
        "classification": "Authentication-related",
        "expected_type": "dict|None",
        "purpose": "Serialized plain-dict ActorContext snapshot when identity lock or strict mode is active.",
        "clear_on_patient_switch": False,
    },
    "active_role": {
        "classification": "Authentication-related",
        "expected_type": "str",
        "purpose": "Currently selected sidebar RBAC demo role label.",
        "clear_on_patient_switch": False,
    },
    "active_patient_id": {
        "classification": "Authentication-related",
        "expected_type": "str",
        "purpose": "Currently scoped demo patient ID or 'cleared_session'.",
        "clear_on_patient_switch": False,
    },
    "lock_actor_identity": {
        "classification": "Authentication-related",
        "expected_type": "bool",
        "purpose": "Identity lock toggle preventing horizontal/vertical role/patient switching.",
        "clear_on_patient_switch": False,
    },
    # Sensitive (active patient only — cleared cleanly on switch or session end)
    "careloop_patient_profile": {
        "classification": "Sensitive",
        "expected_type": "dict",
        "purpose": "Active patient demographics, care-circle links, sharing consent, labs, followups, symptoms & vitals.",
        "clear_on_patient_switch": True,
    },
    "careloop_medications": {
        "classification": "Sensitive",
        "expected_type": "dict",
        "purpose": "Active patient medication list and staged confirmation items.",
        "clear_on_patient_switch": True,
    },
    "careloop_adherence": {
        "classification": "Sensitive",
        "expected_type": "dict",
        "purpose": "Active patient today dose schedule, adherence percentage, and adherence history.",
        "clear_on_patient_switch": True,
    },
    "careloop_timeline": {
        "classification": "Sensitive",
        "expected_type": "list",
        "purpose": "Active patient longitudinal care timeline events.",
        "clear_on_patient_switch": True,
    },
    "careloop_handoff": {
        "classification": "Sensitive",
        "expected_type": "dict",
        "purpose": "Active patient clinician review drafts and minimum non-raw handoff metadata.",
        "clear_on_patient_switch": True,
    },
    # AI-generated (ephemeral model/agent outputs)
    "careloop_notifications": {
        "classification": "AI-generated",
        "expected_type": "dict",
        "purpose": "Prioritized notification summaries and acknowledged alert IDs for active patient.",
        "clear_on_patient_switch": True,
    },
    "careloop_ai_activity": {
        "classification": "AI-generated",
        "expected_type": "list",
        "purpose": "Serialized plain-dict AgentActivityEntry feed items for recent extractions.",
        "clear_on_patient_switch": True,
    },
    "careloop_extraction_debug": {
        "classification": "AI-generated",
        "expected_type": "dict|None",
        "purpose": "Optional redacted validation debug JSON only stored when debug view env flag is enabled.",
        "clear_on_patient_switch": True,
    },
    # Temporary (short-lived transient UX state, never holding raw file binaries)
    "careloop_uploaded_bytes": {
        "classification": "Temporary",
        "expected_type": "int",
        "purpose": "Cumulative uploaded byte counter enforcing 30 MB per-session quota.",
        "clear_on_patient_switch": True,
    },
    "careloop_recovery_note": {
        "classification": "Temporary",
        "expected_type": "dict|None",
        "purpose": "TTL-bounded plain text preview after failed extraction (never holds raw binary uploads).",
        "clear_on_patient_switch": True,
    },
    "careloop_ingest_notice": {
        "classification": "Temporary",
        "expected_type": "dict|None",
        "purpose": "One-shot summary banner shown right after document ingestion.",
        "clear_on_patient_switch": True,
    },
    "careloop_toast": {
        "classification": "Temporary",
        "expected_type": "str|None",
        "purpose": "One-shot UI toast notification string consumed after rerun.",
        "clear_on_patient_switch": False,
    },
    # Public (non-sensitive UI preferences & consent flags)
    "lang": {
        "classification": "Public",
        "expected_type": "str",
        "purpose": "Selected UI display language code ('en', 'hi', 'mr').",
        "clear_on_patient_switch": False,
    },
    "large_text": {
        "classification": "Public",
        "expected_type": "bool",
        "purpose": "Accessibility large-text CSS preference toggle.",
        "clear_on_patient_switch": False,
    },
    "high_contrast": {
        "classification": "Public",
        "expected_type": "bool",
        "purpose": "Accessibility high-contrast CSS preference toggle.",
        "clear_on_patient_switch": False,
    },
    "voice_enabled": {
        "classification": "Public",
        "expected_type": "bool",
        "purpose": "Audio readout panel visibility preference.",
        "clear_on_patient_switch": False,
    },
    "show_landing_overview": {
        "classification": "Public",
        "expected_type": "bool",
        "purpose": "Landing workflow overview card visibility toggle.",
        "clear_on_patient_switch": False,
    },
    "cloud_ai_consent": {
        "classification": "Public",
        "expected_type": "bool",
        "purpose": "Explicit opt-in consent before any cloud Gemini document extraction.",
        "clear_on_patient_switch": True,
    },
    "redact_cloud_pii": {
        "classification": "Public",
        "expected_type": "bool",
        "purpose": "Whether detected PHI identifiers are masked before cloud Gemini calls.",
        "clear_on_patient_switch": False,
    },
    "careloop_cleared_flag": {
        "classification": "Public",
        "expected_type": "bool",
        "purpose": "Indicates whether the session currently holds an explicitly deleted empty profile.",
        "clear_on_patient_switch": True,
    },
}

_TRANSIENT_WIDGET_PREFIXES = (
    "careloop_",
    "pat_",
    "cg_",
    "doc_",
    "hero_",
    "notif_",
    "ack_",
    "book_",
    "sidebar_",
    "guardian_",
    "activity_",
    "gap_",
    "adherence_",
)


def get_session_idle_ttl_seconds() -> int:
    try:
        return max(1, int(os.getenv("CARELOOP_SESSION_TTL_SECONDS", str(DEFAULT_SESSION_IDLE_TTL_SECONDS))))
    except ValueError:
        return DEFAULT_SESSION_IDLE_TTL_SECONDS


def get_session_max_age_seconds() -> int:
    try:
        return max(1, int(os.getenv("CARELOOP_SESSION_MAX_AGE_SECONDS", str(DEFAULT_SESSION_MAX_AGE_SECONDS))))
    except ValueError:
        return DEFAULT_SESSION_MAX_AGE_SECONDS


def generate_session_id() -> str:
    return f"s_{secrets.token_hex(12)}"


def _contains_secret_or_unsafe_payload(value: str) -> bool:
    for pat in _SECRET_VALUE_PATTERNS:
        if pat.search(value):
            return True
    low = value.lower()
    return any(marker in low for marker in _UNSAFE_DESER_MARKERS)


def assert_safe_session_value(key: str, value: Any, *, _depth: int = 0) -> None:
    """Reject API keys, crypto secrets, raw bytes, callables, pickles, and non-builtin objects."""
    if _depth > 8:
        raise ValueError(f"Session key '{key}' exceeded maximum nesting depth.")

    low_key = str(key).lower()
    if any(frag in low_key for frag in _DISALLOWED_KEY_FRAGMENTS):
        raise ValueError(f"Disallowed sensitive key '{key}' cannot be stored in session state.")

    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Session key '{key}' contains non-finite float.")
        return
    if isinstance(value, str):
        if _contains_secret_or_unsafe_payload(value):
            raise ValueError(f"Session key '{key}' contains disallowed secret or serialization marker.")
        return
    if isinstance(value, (bytes, bytearray, memoryview)) or callable(value):
        raise ValueError(f"Binary or executable objects are prohibited in session key '{key}'.")
    if type(value).__module__ != "builtins":
        raise ValueError(f"Non-primitive object '{type(value).__name__}' is prohibited in session key '{key}'.")

    if isinstance(value, (list, tuple)):
        for item in value:
            assert_safe_session_value(key, item, _depth=_depth + 1)
        return
    if isinstance(value, dict):
        for dk, dv in value.items():
            dk_str = str(dk)
            if dk_str in {"raw_bytes", "raw_text", "api_key", "state_fernet_key", "fernet_key"}:
                raise ValueError(f"Disallowed nested field '{dk_str}' inside session key '{key}'.")
            assert_safe_session_value(f"{key}.{dk_str}", dk_str, _depth=_depth + 1)
            assert_safe_session_value(f"{key}.{dk_str}", dv, _depth=_depth + 1)
        return

    raise ValueError(f"Unsupported type '{type(value).__name__}' for session key '{key}'.")


def _default_patient_profile() -> dict[str, Any]:
    return {
        "patient_id": "cleared_session",
        "name": "Cleared Session",
        "age": None,
        "sex": "—",
        "preferred_language": "en",
        "discharge_date": "—",
        "hospital_name": "No active record",
        "primary_condition_plain": "All health records, uploaded files, timelines, adherence logs, symptoms, and doctor handoffs were deleted.",
        "primary_condition_clinical": "No clinical data stored — session cleared or deleted.",
        "allergies": [],
        "followups": [],
        "lab_orders": [],
        "diet_and_lifestyle": {},
        "warning_signs": {},
        "doctor_questions": [],
        "symptom_logs": [],
        "vitals_logs": [],
        "uploaded_documents": [],
        "care_circle": {},
        "sharing_permissions": {
            "share_with_caregiver": False,
            "share_handoff_with_doctor": False,
            "share_raw_docs_with_doctor": False,
        },
    }


def validate_session_id(val: Any) -> str:
    if isinstance(val, str) and _SESSION_ID_RE.match(val):
        return val
    return generate_session_id()


def validate_timestamp(val: Any, default: float | None = None) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0:
        return float(val)
    return float(default if default is not None else time.time())


def validate_pinned_actor(val: Any) -> dict[str, Any] | None:
    if val is None or not isinstance(val, dict):
        return None
    try:
        assert_safe_session_value("careloop_pinned_actor", val)
    except ValueError:
        return None
    actor_id = str(val.get("actor_id", "")).strip()
    role_key = str(val.get("role_key", "")).strip()
    role_label = str(val.get("role_label", "")).strip()
    allowed = val.get("allowed_patient_ids")
    if (
        not actor_id
        or role_key not in {"patient", "caregiver", "doctor"}
        or role_label not in {"Patient view", "Caregiver view", "Doctor view"}
        or not isinstance(allowed, list)
        or not all(isinstance(pid, str) and pid for pid in allowed)
    ):
        return None
    return {
        "actor_id": actor_id[:80],
        "role_label": role_label,
        "role_key": role_key,
        "allowed_patient_ids": list(allowed),
        "caregiver_id": sanitize_plain_text(str(val.get("caregiver_id", "")), max_len=80),
        "clinician_id": sanitize_plain_text(str(val.get("clinician_id", "")), max_len=80),
    }


def _sanitize_doc_audit_refs(raw_docs: Any) -> list[dict[str, str]]:
    if not isinstance(raw_docs, list):
        return []
    safe_docs: list[dict[str, str]] = []
    for item in raw_docs[-25:]:
        if not isinstance(item, dict):
            continue
        safe_docs.append(
            {
                "internal_file": sanitize_plain_text(str(item.get("internal_file", "uploaded_doc")), max_len=100),
                "document_type": sanitize_plain_text(str(item.get("document_type", "record")), max_len=60),
                "summary": sanitize_plain_text(str(item.get("summary", "")), max_len=240),
                "timestamp": sanitize_plain_text(str(item.get("timestamp", "")), max_len=40),
            }
        )
    return safe_docs


def _sanitize_care_circle(raw_circle: Any) -> dict[str, Any]:
    if not isinstance(raw_circle, dict):
        return {}
    clean: dict[str, Any] = {}
    for k, v in raw_circle.items():
        if str(k) == "rbac_policy" and isinstance(v, dict):
            clean["rbac_policy"] = {
                str(rk): [str(c) for c in rv] for rk, rv in v.items() if isinstance(rv, list)
            }
        elif isinstance(v, str):
            clean[str(k)] = sanitize_plain_text(v, max_len=160)
    return clean


def _sanitize_sharing_permissions(raw_perms: Any) -> dict[str, bool]:
    if not isinstance(raw_perms, dict):
        return {
            "share_with_caregiver": True,
            "share_handoff_with_doctor": True,
            "share_raw_docs_with_doctor": False,
        }
    return {
        "share_with_caregiver": bool(raw_perms.get("share_with_caregiver", True)),
        "share_handoff_with_doctor": bool(raw_perms.get("share_handoff_with_doctor", True)),
        "share_raw_docs_with_doctor": bool(raw_perms.get("share_raw_docs_with_doctor", False)),
    }


def validate_patient_profile(val: Any) -> dict[str, Any]:
    if not isinstance(val, dict):
        return _default_patient_profile()
    try:
        assert_safe_session_value("careloop_patient_profile", val)
    except ValueError:
        return _default_patient_profile()

    pid = str(val.get("patient_id", "")).strip()
    if not pid or not re.match(r"^[A-Za-z0-9_-]{2,64}$", pid):
        return _default_patient_profile()

    raw_age = val.get("age")
    age = int(raw_age) if isinstance(raw_age, (int, float)) and not isinstance(raw_age, bool) and 0 <= int(raw_age) <= 130 else None

    pcp = val.get("primary_condition_plain", "")
    if isinstance(pcp, dict):
        pcp = {str(k): str(v) for k, v in pcp.items() if isinstance(k, str) and isinstance(v, str)}
    elif not isinstance(pcp, str):
        pcp = ""

    return {
        "patient_id": pid,
        "name": sanitize_plain_text(str(val.get("name", "Patient")), max_len=120),
        "age": age,
        "sex": sanitize_plain_text(str(val.get("sex", "—")), max_len=30),
        "preferred_language": str(val.get("preferred_language", "en")) if val.get("preferred_language") in {"en", "hi", "mr"} else "en",
        "discharge_date": sanitize_plain_text(str(val.get("discharge_date", "—")), max_len=30),
        "hospital_name": sanitize_plain_text(str(val.get("hospital_name", "")), max_len=160),
        "primary_condition_plain": pcp,
        "primary_condition_clinical": sanitize_plain_text(str(val.get("primary_condition_clinical", "")), max_len=320),
        "allergies": [dict(a) for a in val.get("allergies", []) if isinstance(a, dict)],
        "followups": [dict(f) for f in val.get("followups", []) if isinstance(f, dict)],
        "lab_orders": [dict(l) for l in val.get("lab_orders", []) if isinstance(l, dict)],
        "diet_and_lifestyle": copy.deepcopy(val.get("diet_and_lifestyle")) if isinstance(val.get("diet_and_lifestyle"), (dict, list)) else {},
        "warning_signs": copy.deepcopy(val.get("warning_signs")) if isinstance(val.get("warning_signs"), (dict, list)) else {},
        "doctor_questions": [sanitize_plain_text(str(q), max_len=300) for q in val.get("doctor_questions", []) if isinstance(q, str)],
        "symptom_logs": [dict(s) for s in val.get("symptom_logs", []) if isinstance(s, dict)],
        "vitals_logs": [dict(v) for v in val.get("vitals_logs", []) if isinstance(v, dict)],
        "uploaded_documents": _sanitize_doc_audit_refs(val.get("uploaded_documents", [])),
        "care_circle": _sanitize_care_circle(val.get("care_circle")),
        "sharing_permissions": _sanitize_sharing_permissions(val.get("sharing_permissions")),
    }


def validate_medications_state(val: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(val, dict):
        return {"items": [], "pending_confirmations": []}
    try:
        assert_safe_session_value("careloop_medications", val)
    except ValueError:
        return {"items": [], "pending_confirmations": []}
    items = [dict(m) for m in val.get("items", []) if isinstance(m, dict)]
    pending = [dict(p) for p in val.get("pending_confirmations", []) if isinstance(p, dict)]
    return {"items": items, "pending_confirmations": pending}


def validate_adherence_state(val: Any) -> dict[str, Any]:
    if not isinstance(val, dict):
        return {"dose_schedule": [], "history": [], "today_pct": 100.0}
    try:
        assert_safe_session_value("careloop_adherence", val)
    except ValueError:
        return {"dose_schedule": [], "history": [], "today_pct": 100.0}
    schedule = [dict(d) for d in val.get("dose_schedule", []) if isinstance(d, dict)]
    history = [dict(h) for h in val.get("history", []) if isinstance(h, dict)]
    raw_pct = val.get("today_pct", 100.0)
    pct = float(raw_pct) if isinstance(raw_pct, (int, float)) and not isinstance(raw_pct, bool) and 0.0 <= float(raw_pct) <= 100.0 else 100.0
    return {"dose_schedule": schedule, "history": history, "today_pct": pct}


def validate_timeline_state(val: Any) -> list[dict[str, Any]]:
    if not isinstance(val, list):
        return []
    try:
        assert_safe_session_value("careloop_timeline", val)
    except ValueError:
        return []
    return [dict(ev) for ev in val[-MAX_TIMELINE_EVENTS:] if isinstance(ev, dict)]


def validate_notifications_state(val: Any) -> dict[str, Any]:
    if not isinstance(val, dict):
        return {"items": [], "acked_ids": []}
    try:
        assert_safe_session_value("careloop_notifications", val)
    except ValueError:
        return {"items": [], "acked_ids": []}
    items = [dict(n) for n in val.get("items", []) if isinstance(n, dict)][:40]
    acked = [str(nid) for nid in val.get("acked_ids", []) if isinstance(nid, str) and len(nid) <= 120][:100]
    return {"items": items, "acked_ids": acked}


def validate_handoff_state(val: Any) -> dict[str, Any]:
    if not isinstance(val, dict):
        return {"clinician_drafts": [], "brief_summary": {}}
    try:
        assert_safe_session_value("careloop_handoff", val)
    except ValueError:
        return {"clinician_drafts": [], "brief_summary": {}}
    drafts = [dict(d) for d in val.get("clinician_drafts", []) if isinstance(d, dict)]
    summary = dict(val.get("brief_summary", {})) if isinstance(val.get("brief_summary"), dict) else {}
    return {"clinician_drafts": drafts, "brief_summary": summary}


def validate_ai_activity_state(val: Any) -> list[dict[str, Any]]:
    if not isinstance(val, list):
        return []
    try:
        assert_safe_session_value("careloop_ai_activity", val)
    except ValueError:
        return []
    clean: list[dict[str, Any]] = []
    for item in val[:MAX_AI_ACTIVITY_ENTRIES]:
        if not isinstance(item, dict):
            continue
        clean.append(
            {
                "entry_id": sanitize_plain_text(str(item.get("entry_id", "")), max_len=100),
                "timestamp": sanitize_plain_text(str(item.get("timestamp", "")), max_len=40),
                "agent_name": sanitize_plain_text(str(item.get("agent_name", "CareLoop Agent")), max_len=80),
                "action_title": sanitize_plain_text(str(item.get("action_title", "")), max_len=200),
                "reasoning": sanitize_plain_text(str(item.get("reasoning", "")), max_len=400),
                "severity": str(item.get("severity", "info")) if item.get("severity") in {"info", "success", "warning", "urgent"} else "info",
                "evidence": [sanitize_plain_text(str(e), max_len=200) for e in item.get("evidence", []) if isinstance(e, str)][:8],
            }
        )
    return clean


def validate_recovery_note(val: Any, *, now_ts: float | None = None) -> dict[str, Any] | None:
    if val is None or not isinstance(val, dict):
        return None
    try:
        assert_safe_session_value("careloop_recovery_note", val)
    except ValueError:
        return None
    now = now_ts if now_ts is not None else time.time()
    exp = val.get("expires_at")
    if isinstance(exp, (int, float)) and not isinstance(exp, bool) and now >= float(exp):
        return None
    title = sanitize_plain_text(str(val.get("title", "recovered_note.txt")), max_len=100)
    modality = str(val.get("modality", "text"))
    if modality not in {"text", "pdf", "image"}:
        modality = "text"
    text_preview = sanitize_plain_text(str(val.get("text_preview", "")), max_len=MAX_RECOVERY_TEXT_CHARS)
    err_summary = sanitize_plain_text(str(val.get("error_summary", "")), max_len=280)
    return {
        "title": title,
        "modality": modality,
        "text_preview": text_preview,
        "error_summary": err_summary,
        "expires_at": float(exp) if isinstance(exp, (int, float)) and not isinstance(exp, bool) else now + RECOVERY_NOTE_TTL_SECONDS,
    }


def set_validated_session_value(state: MutableMapping[str, Any], key: str, value: Any) -> Any:
    """Validate type, structure, and security invariants before storing into `st.session_state`."""
    assert_safe_session_value(key, value)
    validators = {
        "careloop_session_id": validate_session_id,
        "careloop_session_created_at": validate_timestamp,
        "careloop_last_activity_at": validate_timestamp,
        "careloop_pinned_actor": validate_pinned_actor,
        "careloop_patient_profile": validate_patient_profile,
        "careloop_medications": validate_medications_state,
        "careloop_adherence": validate_adherence_state,
        "careloop_timeline": validate_timeline_state,
        "careloop_notifications": validate_notifications_state,
        "careloop_handoff": validate_handoff_state,
        "careloop_ai_activity": validate_ai_activity_state,
        "careloop_recovery_note": validate_recovery_note,
    }
    clean_val = validators[key](value) if key in validators else value
    state[key] = clean_val
    return clean_val


def load_active_patient_into_session(state: MutableMapping[str, Any], patient: dict[str, Any]) -> None:
    """Decompose a single active patient record into minimal validated namespaced session keys."""
    profile = validate_patient_profile(patient)
    meds = validate_medications_state(
        {
            "items": patient.get("medications", []),
            "pending_confirmations": patient.get("pending_extraction_confirmations", []),
        }
    )
    adherence = validate_adherence_state(
        {
            "dose_schedule": patient.get("dose_schedule", []),
            "history": patient.get("adherence_history", []),
            "today_pct": 100.0,
        }
    )
    timeline = validate_timeline_state(patient.get("timeline_events", []))
    handoff = validate_handoff_state(
        {
            "clinician_drafts": patient.get("clinician_drafts", []),
            "brief_summary": {},
        }
    )
    set_validated_session_value(state, "careloop_patient_profile", profile)
    set_validated_session_value(state, "careloop_medications", meds)
    set_validated_session_value(state, "careloop_adherence", adherence)
    set_validated_session_value(state, "careloop_timeline", timeline)
    set_validated_session_value(state, "careloop_handoff", handoff)
    if "careloop_notifications" not in state:
        set_validated_session_value(state, "careloop_notifications", {"items": [], "acked_ids": []})
    state.setdefault("careloop_uploaded_bytes", 0)
    state.setdefault("careloop_ai_activity", [])
    state.setdefault("careloop_recovery_note", None)
    state.setdefault("careloop_extraction_debug", None)
    state["careloop_cleared_flag"] = profile["patient_id"] == "cleared_session"


def build_active_patient_from_session(state: MutableMapping[str, Any]) -> dict[str, Any]:
    """Reassemble and type-validate the single active patient view from namespaced session keys."""
    profile = validate_patient_profile(state.get("careloop_patient_profile"))
    meds = validate_medications_state(state.get("careloop_medications"))
    adherence = validate_adherence_state(state.get("careloop_adherence"))
    timeline = validate_timeline_state(state.get("careloop_timeline"))
    handoff = validate_handoff_state(state.get("careloop_handoff"))

    return {
        **profile,
        "medications": meds["items"],
        "pending_extraction_confirmations": meds["pending_confirmations"],
        "dose_schedule": adherence["dose_schedule"],
        "adherence_history": adherence["history"],
        "timeline_events": timeline,
        "clinician_drafts": handoff["clinician_drafts"],
    }


def commit_active_patient_to_session(state: MutableMapping[str, Any], patient: dict[str, Any]) -> None:
    """Validate and persist updated active-patient sections back into namespaced session keys."""
    set_validated_session_value(state, "careloop_patient_profile", patient)
    set_validated_session_value(
        state,
        "careloop_medications",
        {
            "items": patient.get("medications", []),
            "pending_confirmations": patient.get("pending_extraction_confirmations", []),
        },
    )
    existing_adh = validate_adherence_state(state.get("careloop_adherence"))
    set_validated_session_value(
        state,
        "careloop_adherence",
        {
            "dose_schedule": patient.get("dose_schedule", []),
            "history": patient.get("adherence_history", []),
            "today_pct": existing_adh["today_pct"],
        },
    )
    set_validated_session_value(state, "careloop_timeline", patient.get("timeline_events", []))
    existing_hoff = validate_handoff_state(state.get("careloop_handoff"))
    set_validated_session_value(
        state,
        "careloop_handoff",
        {
            "clinician_drafts": patient.get("clinician_drafts", []),
            "brief_summary": existing_hoff["brief_summary"],
        },
    )


def sync_cycle_outputs_to_session(state: MutableMapping[str, Any], cycle: Any) -> None:
    """Persist compact, non-sensitive AI cycle summaries (notifications, adherence %, brief meta) cleanly."""
    existing_notifs = validate_notifications_state(state.get("careloop_notifications"))
    notif_items = [
        {
            "notif_id": sanitize_plain_text(str(n.notif_id), max_len=100),
            "priority": sanitize_plain_text(str(n.priority), max_len=20),
            "recipient_role": sanitize_plain_text(str(n.recipient_role), max_len=30),
            "title": sanitize_plain_text(str(n.title), max_len=160),
            "acknowledged": bool(n.acknowledged),
            "created_at": sanitize_plain_text(str(n.created_at), max_len=40),
        }
        for n in getattr(cycle, "notifications", [])[:30]
    ]
    set_validated_session_value(
        state,
        "careloop_notifications",
        {"items": notif_items, "acked_ids": existing_notifs["acked_ids"]},
    )

    existing_adh = validate_adherence_state(state.get("careloop_adherence"))
    existing_adh["today_pct"] = float(cycle.sentinel.adherence.adherence_pct)
    set_validated_session_value(state, "careloop_adherence", existing_adh)

    existing_hoff = validate_handoff_state(state.get("careloop_handoff"))
    brief = getattr(cycle, "handoff_brief", {}) or {}
    existing_hoff["brief_summary"] = {
        "restricted": bool(brief.get("restricted", False)),
        "risk_level": sanitize_plain_text(str(brief.get("risk_level", "")), max_len=20),
        "generated_at": sanitize_plain_text(str(brief.get("generated_at", "")), max_len=40),
        "alert_count": len(brief.get("safety_alerts", [])),
        "gap_count": len(brief.get("care_gaps", [])),
    }
    set_validated_session_value(state, "careloop_handoff", existing_hoff)


def validate_and_repair_session_state(state: MutableMapping[str, Any], *, now_ts: float | None = None) -> None:
    """Scrub banned keys/objects and validate types/structures for every existing session key."""
    now = now_ts if now_ts is not None else time.time()

    # Actively purge banned legacy/secret keys if injected externally
    for bad_key in list(state.keys()):
        low = str(bad_key).lower()
        if bad_key in {"state_fernet_key", "patients_by_id", "safety_rules"} or any(
            frag in low for frag in _DISALLOWED_KEY_FRAGMENTS
        ):
            state.pop(bad_key, None)

    for key in (
        "careloop_session_id",
        "careloop_session_created_at",
        "careloop_last_activity_at",
        "careloop_pinned_actor",
        "careloop_patient_profile",
        "careloop_medications",
        "careloop_adherence",
        "careloop_timeline",
        "careloop_notifications",
        "careloop_handoff",
        "careloop_ai_activity",
    ):
        if key in state:
            try:
                set_validated_session_value(state, key, state[key])
            except ValueError:
                state.pop(key, None)

    if "careloop_recovery_note" in state:
        state["careloop_recovery_note"] = validate_recovery_note(state.get("careloop_recovery_note"), now_ts=now)

    raw_bytes_cnt = state.get("careloop_uploaded_bytes", 0)
    if (
        not isinstance(raw_bytes_cnt, int)
        or isinstance(raw_bytes_cnt, bool)
        or raw_bytes_cnt < 0
        or raw_bytes_cnt > 100_000_000
    ):
        state["careloop_uploaded_bytes"] = 0

    for bool_key, default_val in (
        ("large_text", False),
        ("high_contrast", False),
        ("voice_enabled", True),
        ("show_landing_overview", True),
        ("cloud_ai_consent", False),
        ("redact_cloud_pii", True),
        ("lock_actor_identity", False),
        ("careloop_cleared_flag", False),
    ):
        if bool_key in state and not isinstance(state[bool_key], bool):
            state[bool_key] = default_val

    if "lang" in state and state["lang"] not in {"en", "hi", "mr"}:
        state["lang"] = "en"
    if "active_role" in state and state["active_role"] not in {"Patient view", "Caregiver view", "Doctor view"}:
        state["active_role"] = "Patient view"


def clear_patient_scoped_session_state(state: MutableMapping[str, Any]) -> int:
    """Erase active patient's sensitive, temporary, and AI keys before switching demo users."""
    removed = 0
    for key, meta in SESSION_KEY_INVENTORY.items():
        if meta.get("clear_on_patient_switch") and key in state:
            state.pop(key, None)
            removed += 1

    # Clear user-specific sub-widgets (forms, vitals, symptom inputs, pasted notes, nav state)
    for k in list(state.keys()):
        ks = str(k)
        if ks.startswith(("pat_", "cg_", "doc_", "notif_", "ack_", "book_")) or ":pat_" in ks or ":cg_" in ks:
            state.pop(k, None)
            removed += 1

    return removed


def clear_careloop_session_state(state: MutableMapping[str, Any]) -> int:
    """Remove ALL CareLoop-related session keys, revoke QR tokens, and delete temporary local files."""
    sid = str(state.get("careloop_session_id", "") or state.get("session_id", ""))
    if sid:
        revoke_session_handoff_tokens(sid)
        delete_encrypted_session_state(sid)

    removed = 0
    for k in list(state.keys()):
        ks = str(k)
        if ks in SESSION_KEY_INVENTORY or ks in {"session_id", "state_fernet_key", "patients_by_id", "safety_rules"} or ks.startswith(
            _TRANSIENT_WIDGET_PREFIXES
        ) or ":pat_" in ks or ":cg_" in ks or ":doc_" in ks:
            state.pop(k, None)
            removed += 1
    return removed


def expire_stale_session_if_needed(
    state: MutableMapping[str, Any],
    *,
    now_ts: float | None = None,
    idle_ttl_seconds: int | None = None,
    max_age_seconds: int | None = None,
) -> bool:
    """Purge expired CareLoop session state automatically when idle TTL or max lifetime elapses."""
    now = now_ts if now_ts is not None else time.time()
    idle_ttl = idle_ttl_seconds if idle_ttl_seconds is not None else get_session_idle_ttl_seconds()
    max_age = max_age_seconds if max_age_seconds is not None else get_session_max_age_seconds()

    created_raw = state.get("careloop_session_created_at")
    last_raw = state.get("careloop_last_activity_at")
    if created_raw is None or last_raw is None:
        return False

    created = validate_timestamp(created_raw, default=now)
    last_active = validate_timestamp(last_raw, default=now)
    if (now - last_active) >= idle_ttl or (now - created) >= max_age:
        clear_careloop_session_state(state)
        return True

    state["careloop_last_activity_at"] = float(now)
    return False
