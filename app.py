"""CareLoop: Agentic Recovery Guardian — Hardened Streamlit Application Entrypoint."""

from __future__ import annotations

from dotenv import load_dotenv
import streamlit as st

from agents import AgentActivityEntry
from agents.care_coordinator_agent import CareCoordinatorAgent
from core.authz import authorize_action, resolve_session_actor
from core.ingestion import load_safety_rules
from core.language import t
from core.session_state import (
    sync_cycle_outputs_to_session,
    validate_ai_activity_state,
    validate_notifications_state,
)
from ui.caregiver_view import render_caregiver_view
from ui.components import render_activity_feed, render_notification_center
from ui.doctor_view import render_doctor_view
from ui.layout import (
    apply_accessibility_theme,
    get_pinned_actor_context,
    init_session_state,
    persist_optional_local_state,
    render_hero_and_disclaimer,
    render_sidebar,
)
from ui.patient_view import render_patient_view

# Load local-only environment overrides; .env is excluded from version control.
load_dotenv()

st.set_page_config(
    page_title="CareLoop: Agentic Recovery Guardian",
    page_icon=":material/health_and_safety:",
    layout="wide",
)

# Initialize isolated session state before any role or patient data is rendered.
init_session_state()
apply_accessibility_theme()

# Shared top navigation owns role, patient, language, and utility controls.
selected_role, active_patient, lang = render_sidebar()
actor = resolve_session_actor(
    selected_role,
    active_patient,
    pinned_actor=get_pinned_actor_context(),
    lock_identity=bool(st.session_state.get("lock_actor_identity", False)),
)

render_hero_and_disclaimer(lang=lang)

view_cap_map = {
    "Patient view": "view_plain_recovery_plan",
    "Caregiver view": "view_care_tasks",
    "Doctor view": "view_clinical_handoff",
}
try:
    authorize_action(actor, active_patient, view_cap_map.get(selected_role, "view_plain_recovery_plan"))
except PermissionError as auth_err:
    st.error(str(auth_err), title="Access denied", icon=":material/lock:")
    st.caption("Authorized care-circle credentials and explicit patient sharing consent are required to access this view.")
    persist_optional_local_state()
    st.stop()

coordinator = CareCoordinatorAgent()
rules = load_safety_rules()

notifs_state = validate_notifications_state(st.session_state.get("careloop_notifications"))
extra_entries = [AgentActivityEntry(**d) for d in validate_ai_activity_state(st.session_state.get("careloop_ai_activity"))]

cycle = coordinator.run_guardian_cycle(
    patient=active_patient,
    rules=rules,
    lang=lang,
    acked_notifs=set(notifs_state["acked_ids"]),
    extra_entries=extra_entries,
    actor=actor,
)
sync_cycle_outputs_to_session(st.session_state, cycle)

adherence = cycle.sentinel.adherence
triage = cycle.sentinel.triage
risk_badge_cfg = {
    "red": ("red", ":material/emergency:", t("risk_red", lang)),
    "yellow": ("orange", ":material/warning:", t("risk_yellow", lang)),
    "green": ("green", ":material/check_circle:", t("risk_green", lang)),
}.get(triage.risk_level, ("gray", ":material/info:", triage.risk_level))

with st.container(border=True, key="careloop_status_strip"):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(risk_badge_cfg[2], icon=risk_badge_cfg[1], color=risk_badge_cfg[0])
        st.badge(f"Adherence: {adherence.adherence_pct:.0f}%", icon=":material/medication:", color="blue")
        st.badge(
            f"Care gaps: {len(cycle.sentinel.care_gaps)}",
            icon=":material/fact_check:",
            color="orange" if cycle.sentinel.care_gaps else "green",
        )
        if st.button(t("run_agent_btn", lang), type="primary", icon=":material/shield:"):
            st.toast("CareLoop Guardian re-checked medications, symptoms, and care gaps.")
            st.rerun()
    st.caption(
        f"Active patient: **{active_patient['name']}** | Discharged: {active_patient.get('discharge_date')} | "
        f"Allergies: {', '.join(a['allergen'] for a in active_patient.get('allergies', [])) or 'None recorded'} | "
        "Dataset: **Synthetic Demo Data (Non-Real)**"
    )

# Render one focused role workspace instead of mixing role content on the same page.
try:
    if selected_role == "Patient view":
        authorize_action(actor, active_patient, "view_plain_recovery_plan")
        render_patient_view(active_patient, cycle, coordinator, rules, lang, actor=actor)
    elif selected_role == "Caregiver view":
        authorize_action(actor, active_patient, "view_care_tasks")
        render_caregiver_view(active_patient, cycle, coordinator, rules, lang, actor=actor)
    else:
        authorize_action(actor, active_patient, "view_clinical_handoff")
        render_doctor_view(active_patient, cycle, lang, actor=actor)
except PermissionError as auth_err:
    st.error(str(auth_err), title="Access denied", icon=":material/lock:")

with st.expander("Recovery agent activity", icon=":material/smart_toy:", expanded=False):
    agent_tabs = st.segmented_control(
        "Guardian panel",
        options=["nav_activity", "nav_notifications"],
        default="nav_activity",
        format_func=lambda k: t(k, lang),
        label_visibility="collapsed",
        key="guardian_panel_tab",
    )
    if (agent_tabs or "nav_activity") == "nav_activity":
        render_activity_feed(cycle.activity_feed, lang=lang)
    else:
        role_default = {
            "Patient view": "Patient",
            "Caregiver view": "Caregiver",
            "Doctor view": "Doctor",
        }.get(selected_role, "All")
        render_notification_center(cycle.notifications, role_filter_default=role_default, lang=lang)

persist_optional_local_state()
