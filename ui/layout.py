"""App-wide session state, encrypted persistence, RBAC sidebar, and safe landing hero."""

from __future__ import annotations

import copy
import html
import os
import secrets
from pathlib import Path
from typing import Any

import streamlit as st

from core.authz import is_strict_auth_mode
from core.extraction import is_byok_allowed, validate_startup_api_key
from core.ingestion import load_demo_patients, load_safety_rules
from core.language import SUPPORTED_LANGUAGES, t
from core.storage import (
    delete_encrypted_session_state,
    load_encrypted_session_state,
    resolve_fernet_key,
    save_encrypted_session_state,
)

UI_DIR = Path(__file__).resolve().parent
STYLES_PATH = UI_DIR / "styles.css"
LOGO_PATH = UI_DIR / "logo.svg"


def _load_styles_css() -> str:
    if STYLES_PATH.is_file():
        return STYLES_PATH.read_text(encoding="utf-8")
    return ""


def init_session_state() -> None:
    """Initialize isolated per-session CareLoop state cleanly in one place."""
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = secrets.token_urlsafe(16)
    if "state_fernet_key" not in st.session_state:
        st.session_state["state_fernet_key"] = resolve_fernet_key()

    if "patients_by_id" not in st.session_state:
        loaded = None
        if os.getenv("CARELOOP_ENABLE_LOCAL_PERSISTENCE", "false").lower() == "true":
            loaded = load_encrypted_session_state(
                st.session_state["session_id"],
                st.session_state["state_fernet_key"],
            )

        patients = loaded if isinstance(loaded, list) and loaded else load_demo_patients()
        st.session_state["patients_by_id"] = {p["patient_id"]: copy.deepcopy(p) for p in patients}

    if "safety_rules" not in st.session_state:
        st.session_state["safety_rules"] = load_safety_rules()

    st.session_state.setdefault("active_patient_id", "pat_ramesh_01")
    st.session_state.setdefault("active_role", "Patient view")
    st.session_state.setdefault("lang", "en")
    st.session_state.setdefault("large_text", False)
    st.session_state.setdefault("high_contrast", False)
    st.session_state.setdefault("voice_enabled", True)
    st.session_state.setdefault("show_landing_overview", True)
    st.session_state.setdefault("gemini_api_key_input", "")
    st.session_state.setdefault("cloud_ai_consent", False)
    st.session_state.setdefault("redact_cloud_pii", True)
    st.session_state.setdefault("acked_notifs", set())
    st.session_state.setdefault("extra_activity_entries", [])


def persist_optional_local_state() -> None:
    """Persist encrypted session state outside repo only when CARELOOP_ENABLE_LOCAL_PERSISTENCE=true."""
    if os.getenv("CARELOOP_ENABLE_LOCAL_PERSISTENCE", "false").lower() != "true":
        return
    try:
        patients = list(st.session_state["patients_by_id"].values())
        save_encrypted_session_state(
            st.session_state["session_id"],
            patients,
            st.session_state["state_fernet_key"],
        )
    except Exception:
        pass


def reset_demo_state() -> None:
    """Reset patient records, notifications, and activity entries back to clean demo data."""
    patients = load_demo_patients()
    st.session_state["patients_by_id"] = {p["patient_id"]: copy.deepcopy(p) for p in patients}
    st.session_state["acked_notifs"] = set()
    st.session_state["extra_activity_entries"] = []
    if "session_id" in st.session_state:
        delete_encrypted_session_state(st.session_state["session_id"])


def erase_all_session_data() -> None:
    """Clear uploaded session data, API keys, consents, notifications, and encrypted files."""
    if "session_id" in st.session_state:
        delete_encrypted_session_state(st.session_state["session_id"])
    st.session_state["gemini_api_key_input"] = ""
    st.session_state["cloud_ai_consent"] = False
    st.session_state["acked_notifs"] = set()
    st.session_state["extra_activity_entries"] = []
    patients = load_demo_patients()
    st.session_state["patients_by_id"] = {p["patient_id"]: copy.deepcopy(p) for p in patients}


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
    patients_map: dict[str, dict[str, Any]] = st.session_state["patients_by_id"]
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

        patient_ids = list(patients_map.keys())
        selected_pid = st.selectbox(
            t("sidebar_patient_select", lang),
            options=patient_ids,
            format_func=lambda pid: f"{patients_map[pid]['name']} ({patients_map[pid]['age']}Y)",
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

        if is_byok_allowed():
            gemini_exp = st.expander(
                "Local-dev Gemini API key fallback",
                icon=":material/auto_awesome:",
                on_change="rerun",
            )
            if gemini_exp.open:
                with gemini_exp:
                    st.text_input(
                        "Local-development fallback key",
                        type="password",
                        key="gemini_api_key_input",
                        placeholder="Leave blank for offline demo mode",
                        max_chars=120,
                        help="Password-masked local-development fallback used only when GEMINI_API_KEY env/secrets are absent. Never displayed, logged, or saved.",
                    )
                    st.caption(
                        "Local-development fallback only (password-masked; never logged or saved). "
                        "Uses official google-genai Interactions API with remote retention disabled (`store=False`)."
                    )

        with st.container(horizontal=True):
            if st.button(t("reset_demo_btn", lang), icon=":material/restart_alt:", width="stretch"):
                reset_demo_state()
                st.toast("Demo data reset.")
                st.rerun()

        if st.button("Erase session & uploads", icon=":material/delete_sweep:", width="stretch"):
            erase_all_session_data()
            st.toast("Session uploads and keys erased.")
            st.rerun()

        st.caption(
            "RBAC enforced per care-circle actor (`core/authz.py`). Set `CARELOOP_AUTH_MODE=strict` for production locking."
        )
        st.caption(t("disclaimer_banner", lang))

    return selected_role, patients_map[selected_pid], lang


def render_hero_and_disclaimer(lang: str = "en") -> None:
    """Display title, non-medical-device disclaimer, startup API key status, and landing hero."""
    key_ready, startup_msg = validate_startup_api_key(st.session_state.get("gemini_api_key_input", ""))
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
