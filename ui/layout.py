"""App-wide session state, encrypted persistence, RBAC sidebar, and safe landing hero."""

from __future__ import annotations

import copy
import html
import os
import time
from pathlib import Path
from typing import Any

import streamlit as st

from core.authz import ActorContext, build_demo_actor, is_strict_auth_mode
from core.gemini_client import validate_startup_api_key
from core.ingestion import load_demo_patients
from core.language import SUPPORTED_LANGUAGES, t
from core.session_state import (
    build_active_patient_from_session,
    clear_careloop_session_state,
    clear_patient_scoped_session_state,
    expire_stale_session_if_needed,
    generate_session_id,
    load_active_patient_into_session,
    set_validated_session_value,
    validate_and_repair_session_state,
    validate_pinned_actor,
)
from core.storage import (
    get_or_create_session_fernet_key,
    load_encrypted_session_state,
    save_encrypted_session_state,
)

UI_DIR = Path(__file__).resolve().parent
STYLES_PATH = UI_DIR / "styles.css"
LOGO_PATH = UI_DIR / "logo.svg"


PRIVACY_POLICY_TEXT = """
**CareLoop Privacy Policy & Data Handling Notice**

1. **What Data Is Processed:** Hospital discharge notes, prescriptions, lab summaries, home vitals, symptom logs, medication adherence taps, and clinician questions entered or loaded for demonstration.
2. **Why It Is Processed:** Solely to organize recovery schedules in plain language, surface safety/allergy warnings, detect care gaps, and generate a doctor-ready summary. CareLoop is not a medical device and does not diagnose or prescribe.
3. **Retention & Ephemeral Storage:** Uploaded files and patient state are held in **volatile session memory only** and are **never permanently saved to disk or Git by default** (unless `CARELOOP_ENABLE_LOCAL_PERSISTENCE=true` is explicitly configured with Fernet encryption outside the codebase). Temporary upload buffers are deleted automatically when discarded or when the session ends.
4. **Cloud AI & Minimization:** Cloud Gemini extraction (`store=False`, zero server retention) runs **only when you explicitly grant consent**, with phone numbers, emails, and government IDs masked beforehand (`redact_cloud_pii=true`). Logs record only non-identifying upload metadata (`internal_id`, file type, size, outcome).
5. **QR Handoff Expiry:** QR clinic handoff tokens contain only minimal non-PHI summary indicators (patient initials, age/sex, risk level, adherence %, and counts), never raw documents or full identifiers, and expire automatically after 30 minutes or immediately upon session deletion.
6. **How to Delete Your Data:** Click **Delete My Data** in the sidebar to wipe all uploaded documents, extracted JSON, timelines, recovery plans, adherence logs, symptoms, notifications, doctor handoffs, QR tokens, and session state. Click **Clear Session** to reset transient session buffers and revoke active session tokens.
""".strip()


def _build_cleared_patient_profile() -> dict[str, Any]:
    """Return an empty, non-identifying placeholder patient record after full user data deletion."""
    return {
        "patient_id": "cleared_session",
        "name": "Cleared Session",
        "age": None,
        "sex": "—",
        "discharge_date": "—",
        "hospital_name": "No active record",
        "primary_condition_plain": "All health records, uploaded files, timelines, adherence logs, symptoms, and doctor handoffs were deleted.",
        "primary_condition_clinical": "No clinical data stored — user triggered Delete My Data.",
        "allergies": [],
        "medications": [],
        "dose_schedule": [],
        "adherence_history": [],
        "symptom_logs": [],
        "vitals_logs": [],
        "lab_orders": [],
        "followups": [],
        "pending_extraction_confirmations": [],
        "diet_and_lifestyle": {},
        "warning_signs": {},
        "doctor_questions": [],
        "clinician_drafts": [],
        "timeline_events": [],
        "uploaded_documents": [],
        "care_circle": {},
        "sharing_permissions": {
            "share_with_caregiver": False,
            "share_handoff_with_doctor": False,
            "share_raw_docs_with_doctor": False,
        },
    }


def _get_demo_patient_catalog() -> dict[str, dict[str, Any]]:
    """Return lightweight selector metadata only (no clinical histories stored in session state)."""
    if st.session_state.get("careloop_cleared_flag", False):
        return {
            "cleared_session": {
                "patient_id": "cleared_session",
                "name": "Cleared Session",
                "age": None,
                "care_circle": {},
                "sharing_permissions": {
                    "share_with_caregiver": False,
                    "share_handoff_with_doctor": False,
                    "share_raw_docs_with_doctor": False,
                },
            }
        }
    return {
        p["patient_id"]: {
            "patient_id": p["patient_id"],
            "name": p["name"],
            "age": p.get("age"),
            "care_circle": copy.deepcopy(p.get("care_circle", {})),
            "sharing_permissions": copy.deepcopy(
                p.get(
                    "sharing_permissions",
                    {
                        "share_with_caregiver": True,
                        "share_handoff_with_doctor": True,
                        "share_raw_docs_with_doctor": False,
                    },
                )
            ),
        }
        for p in load_demo_patients()
    }


def _load_single_demo_patient(patient_id: str) -> dict[str, Any]:
    """Load a deep copy of ONLY the requested demo patient, or cleared placeholder."""
    if patient_id == "cleared_session" or st.session_state.get("careloop_cleared_flag", False):
        return _build_cleared_patient_profile()
    patients = load_demo_patients()
    for p in patients:
        if p.get("patient_id") == patient_id:
            return copy.deepcopy(p)
    return copy.deepcopy(patients[0]) if patients else _build_cleared_patient_profile()


def get_pinned_actor_context() -> ActorContext | None:
    """Rehydrate validated plain-dict `careloop_pinned_actor` into ActorContext when present."""
    raw = validate_pinned_actor(st.session_state.get("careloop_pinned_actor"))
    if not raw:
        return None
    return ActorContext(
        actor_id=raw["actor_id"],
        role_label=raw["role_label"],
        role_key=raw["role_key"],
        allowed_patient_ids=frozenset(raw["allowed_patient_ids"]),
        caregiver_id=raw["caregiver_id"],
        clinician_id=raw["clinician_id"],
    )


def _load_styles_css() -> str:
    if STYLES_PATH.is_file():
        return STYLES_PATH.read_text(encoding="utf-8")
    return ""


def init_session_state() -> None:
    """Initialize hardened, validated, namespaced CareLoop session state."""
    validate_and_repair_session_state(st.session_state)
    expired = expire_stale_session_if_needed(st.session_state)
    now = time.time()

    if "careloop_session_id" not in st.session_state:
        set_validated_session_value(st.session_state, "careloop_session_id", generate_session_id())
    if "careloop_session_created_at" not in st.session_state:
        set_validated_session_value(st.session_state, "careloop_session_created_at", now)
    if "careloop_last_activity_at" not in st.session_state:
        set_validated_session_value(st.session_state, "careloop_last_activity_at", now)

    st.session_state.setdefault("active_patient_id", "pat_ramesh_01")
    st.session_state.setdefault("active_role", "Patient view")
    st.session_state.setdefault("lang", "en")
    st.session_state.setdefault("large_text", False)
    st.session_state.setdefault("high_contrast", False)
    st.session_state.setdefault("voice_enabled", True)
    st.session_state.setdefault("show_landing_overview", True)
    st.session_state.setdefault("cloud_ai_consent", False)
    st.session_state.setdefault("redact_cloud_pii", True)
    st.session_state.setdefault("lock_actor_identity", False)
    st.session_state.setdefault("careloop_cleared_flag", False)
    st.session_state.setdefault("careloop_uploaded_bytes", 0)
    st.session_state.setdefault("careloop_recovery_note", None)
    st.session_state.setdefault("careloop_extraction_debug", None)
    st.session_state.setdefault("careloop_ai_activity", [])
    st.session_state.setdefault("careloop_pinned_actor", None)
    st.session_state.setdefault("careloop_notifications", {"items": [], "acked_ids": []})
    if expired and "careloop_toast" not in st.session_state:
        st.session_state["careloop_toast"] = "Previous session expired for security and was cleared."

    if "careloop_patient_profile" not in st.session_state:
        target_pid = str(st.session_state.get("active_patient_id", "pat_ramesh_01"))
        loaded = None
        if os.getenv("CARELOOP_ENABLE_LOCAL_PERSISTENCE", "false").lower() == "true":
            sid = str(st.session_state["careloop_session_id"])
            loaded = load_encrypted_session_state(sid, get_or_create_session_fernet_key(sid))

        active_record = None
        if isinstance(loaded, list) and loaded:
            active_record = next((p for p in loaded if p.get("patient_id") == target_pid), loaded[0])
        if not isinstance(active_record, dict):
            active_record = _load_single_demo_patient(target_pid)
        load_active_patient_into_session(st.session_state, active_record)


def _sync_pinned_actor_callback() -> None:
    """Store plain-dict ActorContext snapshot in `careloop_pinned_actor` when IDOR lock toggles."""
    if st.session_state.get("lock_actor_identity", False):
        active_patient = build_active_patient_from_session(st.session_state)
        role_label = str(st.session_state.get("active_role", "Patient view"))
        actor = build_demo_actor(role_label, active_patient)
        actor_dict = {
            "actor_id": actor.actor_id,
            "role_label": actor.role_label,
            "role_key": actor.role_key,
            "allowed_patient_ids": sorted(actor.allowed_patient_ids),
            "caregiver_id": actor.caregiver_id,
            "clinician_id": actor.clinician_id,
        }
        set_validated_session_value(st.session_state, "careloop_pinned_actor", actor_dict)
    else:
        set_validated_session_value(st.session_state, "careloop_pinned_actor", None)


def persist_optional_local_state() -> None:
    """Persist encrypted active patient state outside repo ONLY when explicitly enabled."""
    if os.getenv("CARELOOP_ENABLE_LOCAL_PERSISTENCE", "false").lower() != "true":
        return
    try:
        sid = str(st.session_state.get("careloop_session_id", ""))
        if not sid:
            return
        active_patient = build_active_patient_from_session(st.session_state)
        save_encrypted_session_state(sid, [active_patient], get_or_create_session_fernet_key(sid))
    except Exception:
        pass


def reset_demo_state() -> None:
    """Reset session state cleanly back to the default demo profile."""
    clear_careloop_session_state(st.session_state)
    init_session_state()
    st.session_state["careloop_toast"] = "Demo profile restored cleanly."


def clear_session_data() -> None:
    """Remove ALL CareLoop session keys, revoke QR tokens/keys, and rotate session cleanly."""
    clear_careloop_session_state(st.session_state)
    st.toast("Session cleared and rotated.")


def delete_my_data() -> None:
    """Wipe uploaded docs, extracted JSON, timelines, plans, adherence, symptoms, alerts, handoffs & session."""
    clear_careloop_session_state(st.session_state)
    now = time.time()
    set_validated_session_value(st.session_state, "careloop_session_id", generate_session_id())
    set_validated_session_value(st.session_state, "careloop_session_created_at", now)
    set_validated_session_value(st.session_state, "careloop_last_activity_at", now)
    st.session_state["careloop_cleared_flag"] = True
    st.session_state["active_patient_id"] = "cleared_session"
    load_active_patient_into_session(st.session_state, _build_cleared_patient_profile())
    st.session_state["careloop_toast"] = "All personal data, uploads, logs, handoffs, and session state deleted."


def erase_all_session_data() -> None:
    """Backwards-compatible alias calling clear_session_data()."""
    clear_session_data()


def apply_accessibility_theme() -> None:
    """Inject CareLoop accessibility CSS and conditional large-text / high-contrast rules."""
    if LOGO_PATH.is_file():
        st.logo(str(LOGO_PATH))

    css = _load_styles_css()
    if css:
        st.html(f"<style>{css}</style>")

    if st.session_state.get("large_text", False):
        st.html(
            """
            <style>
            p, li, label, span, div[data-testid="stMarkdownContainer"] {
              font-size: 1.15rem !important;
              line-height: 1.6 !important;
            }
            h1 { font-size: 2.3rem !important; }
            h2 { font-size: 1.75rem !important; }
            h3 { font-size: 1.4rem !important; }
            </style>
            """
        )

    if st.session_state.get("high_contrast", False):
        st.html(
            """
            <style>
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {
              background-color: #FFFFFF !important;
              color: #000000 !important;
            }
            [data-testid="stSidebar"] {
              background-color: #F4F6F8 !important;
              border-right: 2px solid #000000 !important;
            }
            .st-key-careloop_hero,
            .st-key-careloop_status_strip {
              background: #FFFFFF !important;
              border: 2px solid #000000 !important;
              border-left: 8px solid #000000 !important;
            }
            .careloop-loop-pill {
              background: #FFFFFF !important;
              color: #000000 !important;
              border: 2px solid #000000 !important;
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
              border: 2px solid #000000 !important;
            }
            button:focus-visible,
            input:focus-visible,
            select:focus-visible,
            textarea:focus-visible {
              outline: 4px solid #000000 !important;
              outline-offset: 2px !important;
            }
            </style>
            """
        )


def _switch_role_callback(role_value: str) -> None:
    if not is_strict_auth_mode():
        st.session_state["active_role"] = role_value


def render_sidebar() -> tuple[str, dict[str, Any], str]:
    """Render sidebar navigation, role selector, patient profile switcher, language, and a11y toggles."""
    lang = st.session_state.get("lang") or "en"
    catalog = _get_demo_patient_catalog()
    strict_mode = is_strict_auth_mode()

    with st.sidebar:
        st.markdown(f"### :material/health_and_safety: {t('app_title', lang)}")

        role_options = ["Patient view", "Caregiver view", "Doctor view"]
        role_labels = {
            "Patient view": f":material/person: {t('role_patient', lang)}",
            "Caregiver view": f":material/family_restroom: {t('role_caregiver', lang)}",
            "Doctor view": f":material/medical_information: {t('role_doctor', lang)}",
        }
        selected_role = st.radio(
            t("sidebar_role_label", lang),
            options=role_options,
            format_func=lambda r: role_labels[r],
            key="active_role",
            disabled=strict_mode,
        )

        patient_ids = list(catalog.keys())
        if st.session_state.get("active_patient_id") not in catalog and patient_ids:
            st.session_state["active_patient_id"] = patient_ids[0]
        selected_pid = st.selectbox(
            t("sidebar_patient_select", lang),
            options=patient_ids,
            format_func=lambda pid: (
                f"{catalog[pid]['name']} ({catalog[pid]['age']}Y)"
                if catalog[pid].get("age") is not None
                else str(catalog[pid].get("name", pid))
            ),
            key="active_patient_id",
            disabled=strict_mode,
        )

        selected_lang = st.segmented_control(
            t("sidebar_language", lang),
            options=list(SUPPORTED_LANGUAGES.keys()),
            format_func=lambda code: {"en": "EN", "hi": "हिन्दी", "mr": "मराठी"}[code],
            key="lang",
        )
        lang = selected_lang or "en"

        st.markdown(f"#### :material/accessibility_new: {t('sidebar_a11y_heading', lang)}")
        st.toggle(t("large_text_label", lang), key="large_text")
        st.toggle(t("high_contrast_label", lang), key="high_contrast")
        st.toggle(t("voice_mode_label", lang), key="voice_enabled")
        st.toggle("Show landing overview", key="show_landing_overview")
        st.toggle(
            "Lock identity (RBAC/IDOR guard)",
            key="lock_actor_identity",
            on_change=_sync_pinned_actor_callback,
            help="Locks your signed-in actor ID so switching to another patient or role enforces backend Access denied.",
        )

        pending_toast = st.session_state.pop("careloop_toast", None)
        if isinstance(pending_toast, str) and pending_toast:
            st.toast(pending_toast)

        with st.container(horizontal=True):
            st.button(
                t("reset_demo_btn", lang),
                key="sidebar_reset_demo_btn",
                icon=":material/restart_alt:",
                width="stretch",
                on_click=reset_demo_state,
            )

            st.button(
                "Clear Session",
                key="sidebar_clear_session_btn",
                icon=":material/cleaning_services:",
                width="stretch",
                on_click=clear_session_data,
            )

        st.button(
            "Delete My Data",
            key="sidebar_delete_data_btn",
            icon=":material/delete_forever:",
            type="primary",
            width="stretch",
            on_click=delete_my_data,
        )

        st.caption(
            "RBAC enforced per care-circle actor (`core/authz.py`). Session keys isolated & TTL-bounded (`core/session_state.py`)."
        )
        st.caption(t("disclaimer_banner", lang))

    # Determine active patient cleanly without leaking data across demo users or IDOR attempts.
    session_profile = st.session_state.get("careloop_patient_profile", {})
    loaded_pid = str(session_profile.get("patient_id", ""))
    identity_locked = strict_mode or bool(st.session_state.get("lock_actor_identity", False))

    if selected_pid != loaded_pid:
        if identity_locked:
            # Return minimal authorization metadata only; never hydrate target patient into session_state!
            return selected_role, catalog[selected_pid], lang
        clear_patient_scoped_session_state(st.session_state)
        st.session_state["cloud_ai_consent"] = False
        load_active_patient_into_session(st.session_state, _load_single_demo_patient(selected_pid))

    active_patient = build_active_patient_from_session(st.session_state)
    return selected_role, active_patient, lang


def render_hero_and_disclaimer(lang: str = "en") -> None:
    """Display title, non-medical-device disclaimer, startup API key status, privacy notice, and hero."""
    key_ready, startup_msg = validate_startup_api_key()
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(t("app_title", lang), anchor=False)
        if key_ready:
            st.badge("AI Extraction Ready", icon=":material/auto_awesome:", color="green")
        else:
            st.badge("Offline Safe Parser", icon=":material/verified_user:", color="blue")

    st.caption(startup_msg)

    st.warning(
        t("disclaimer_banner", lang),
        title="Important safety & prototype notice",
        icon=":material/health_and_safety:",
    )
    st.info(
        t("privacy_notice_short", lang),
        title="Privacy & Data Protection Notice",
        icon=":material/privacy_tip:",
    )
    privacy_exp = st.expander("Privacy Policy & Data Controls", icon=":material/policy:", on_change="rerun")
    if privacy_exp.open:
        with privacy_exp:
            st.markdown(PRIVACY_POLICY_TEXT)

    if st.session_state.get("show_landing_overview", True):
        with st.container(border=True, key="careloop_hero"):
            st.markdown(f"**{t('problem_statement', lang)}**")
            st.markdown(f"#### {t('app_tagline', lang)}")
            st.caption(f"**{t('closed_loop_title', lang)}**")
            loop_html = (
                '<div class="careloop-loop-strip" role="list" aria-label="Closed-loop recovery workflow">'
                f'<span class="careloop-loop-pill" role="listitem">{html.escape(t("loop_step_1", lang))}</span>'
                '<span class="careloop-loop-arrow" aria-hidden="true">-&gt;</span>'
                f'<span class="careloop-loop-pill" role="listitem">{html.escape(t("loop_step_2", lang))}</span>'
                '<span class="careloop-loop-arrow" aria-hidden="true">-&gt;</span>'
                f'<span class="careloop-loop-pill" role="listitem">{html.escape(t("loop_step_3", lang))}</span>'
                '<span class="careloop-loop-arrow" aria-hidden="true">-&gt;</span>'
                f'<span class="careloop-loop-pill" role="listitem">{html.escape(t("loop_step_4", lang))}</span>'
                '<span class="careloop-loop-arrow" aria-hidden="true">-&gt;</span>'
                f'<span class="careloop-loop-pill" role="listitem">{html.escape(t("loop_step_5", lang))}</span>'
                '<span class="careloop-loop-arrow" aria-hidden="true">-&gt;</span>'
                f'<span class="careloop-loop-pill" role="listitem">{html.escape(t("loop_step_6", lang))}</span>'
                "</div>"
            )
            st.html(loop_html)

            role_cols = st.columns(3)
            role_cards = [
                ("Patient view", t("role_patient", lang), t("role_card_patient_desc", lang), ":material/person:"),
                ("Caregiver view", t("role_caregiver", lang), t("role_card_caregiver_desc", lang), ":material/family_restroom:"),
                ("Doctor view", t("role_doctor", lang), t("role_card_doctor_desc", lang), ":material/medical_information:"),
            ]
            active_role = st.session_state.get("active_role", "Patient view")
            strict_mode = is_strict_auth_mode()
            for col, (role_val, role_title, role_desc, icon_name) in zip(role_cols, role_cards):
                with col:
                    with st.container(border=True, height="stretch"):
                        st.markdown(f"**{icon_name} {role_title}**")
                        st.caption(role_desc)
                        st.space("stretch")
                        st.button(
                            role_title,
                            key=f"hero_switch_{role_val.replace(' ', '_')}",
                            type="primary" if active_role == role_val else "secondary",
                            icon=icon_name,
                            width="stretch",
                            disabled=strict_mode,
                            on_click=_switch_role_callback,
                            args=(role_val,),
                        )
