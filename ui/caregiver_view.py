"""Family Caregiver View: daily care tasks, validated vitals/symptoms, care gaps, and doctor updates."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from agents.care_coordinator_agent import CareCoordinatorAgent, GuardianCycleResult
from core.adherence import update_dose_status
from core.authz import ActorContext, authorize_action
from core.language import SYMPTOM_LABELS, symptom_label, t
from core.session_state import commit_active_patient_to_session
from core.timeline import build_longitudinal_timeline
from core.validation import (
    mask_emergency_contact_display,
    mask_sensitive_identifiers,
    sanitize_markdown_text,
    sanitize_plain_text,
    validate_bp,
    validate_spo2,
    validate_sugar,
    validate_temp,
)
from ui.components import (
    render_adherence_chart,
    render_care_gaps_list,
    render_risk_banner,
    render_timeline_section,
)
from ui.patient_view import render_document_ingestion_panel


def render_caregiver_view(
    patient: dict[str, Any],
    cycle: GuardianCycleResult,
    coordinator: CareCoordinatorAgent,
    rules: dict[str, Any],
    lang: str,
    actor: ActorContext | None = None,
) -> None:
    """Render the Family Caregiver dashboard for coordinating care at home."""
    if actor is not None:
        authorize_action(actor, patient, "view_care_tasks")
        authorize_action(actor, patient, "view_adherence_and_alerts")

    cg_name = patient.get("care_circle", {}).get("caregiver_name", "Family Caregiver")
    cg_chan = patient.get("care_circle", {}).get("caregiver_phone_label", "")
    ec_name = patient.get("care_circle", {}).get("emergency_contact_name", "")
    st.header(f":material/family_restroom: {t('role_caregiver', lang)} — {cg_name}", anchor=False)
    ec_note = (
        f" · Emergency contact: {mask_emergency_contact_display(ec_name, patient.get('care_circle', {}).get('emergency_contact_relationship', ''), patient.get('care_circle', {}).get('emergency_contact_channel', ''))}"
        if ec_name
        else ""
    )
    chan_note = f" · {mask_sensitive_identifiers(sanitize_plain_text(cg_chan, 60))}" if cg_chan else ""
    st.caption(f"Supporting recovery for **{patient['name']}** · {patient.get('hospital_name', '')}{chan_note}{ec_note}")

    render_risk_banner(cycle.sentinel.triage, lang=lang)

    adherence = cycle.sentinel.adherence
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Today's adherence", f"{adherence.adherence_pct:.0f}%", border=True, height="stretch")
    m2.metric("Doses taken", f"{adherence.taken_count} / {adherence.total_doses}", border=True, height="stretch")
    m3.metric("Open care gaps", str(len(cycle.sentinel.care_gaps)), border=True, height="stretch")
    m4.metric("Safety alerts", str(len(cycle.sentinel.safety_alerts)), border=True, height="stretch")

    tabs = ["caregiver_tasks_heading", "caregiver_vitals_heading", "care_gaps_heading", "nav_documents", "nav_timeline"]
    active_tab = st.segmented_control(
        "Caregiver sections",
        options=tabs,
        default="caregiver_tasks_heading",
        format_func=lambda k: t(k, lang),
        label_visibility="collapsed",
        key=f"cg_subnav_{patient['patient_id']}",
    ) or "caregiver_tasks_heading"

    if active_tab == "caregiver_tasks_heading":
        _render_care_tasks(patient, lang, actor=actor)
    elif active_tab == "caregiver_vitals_heading":
        _render_vitals_and_symptoms(patient, lang, actor=actor)
    elif active_tab == "care_gaps_heading":
        if actor is not None:
            authorize_action(actor, patient, "view_care_gaps")
        render_care_gaps_list(cycle.sentinel.care_gaps, patient, allow_booking_action=True, lang=lang)
    elif active_tab == "nav_documents":
        render_document_ingestion_panel(patient, coordinator, rules, lang, key_prefix="cg", actor=actor)
    else:
        render_timeline_section(build_longitudinal_timeline(patient, actor=actor), lang=lang)


def _render_care_tasks(patient: dict[str, Any], lang: str, actor: ActorContext | None = None) -> None:
    st.subheader("Medication administration checklist", icon=":material/checklist:")
    meds_by_id = {m["med_id"]: m for m in patient.get("medications", [])}

    for dose in patient.get("dose_schedule", []):
        med = meds_by_id.get(dose.get("med_id", ""), {})
        if not med:
            continue
        status = dose.get("status", "pending")
        color_map = {
            "taken": ("green", ":material/check_circle:", "Given / Taken"),
            "pending": ("blue", ":material/schedule:", "Due today"),
            "missed": ("red", ":material/error:", "Missed"),
            "needs_help": ("orange", ":material/help:", "Needs help"),
        }
        b_color, b_icon, b_label = color_map.get(status, ("gray", ":material/info:", status))

        with st.container(border=True, key=f"cg_dose_{dose['dose_id']}"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{dose.get('slot_label', '')} · {b_label}", icon=b_icon, color=b_color)
                if med.get("critical"):
                    st.badge("Critical medicine", icon=":material/star:", color="violet")
            st.markdown(
                f"**{sanitize_markdown_text(str(med.get('clinical_name', '')), 120)}** — "
                f"{sanitize_markdown_text(str(med.get('clinical_regimen', '')), 160)}"
            )
            if dose.get("note"):
                st.caption(f"Last note: {mask_sensitive_identifiers(sanitize_plain_text(dose['note'], 200))}")

            with st.container(horizontal=True):
                if st.button(
                    t("btn_given", lang),
                    key=f"cg_give_{dose['dose_id']}",
                    type="primary" if status != "taken" else "secondary",
                    icon=":material/check:",
                ):
                    update_dose_status(
                        patient,
                        dose["dose_id"],
                        "taken",
                        actor_role="caregiver",
                        note="Confirmed given by family caregiver",
                        actor=actor,
                    )
                    commit_active_patient_to_session(st.session_state, patient)
                    st.rerun()

                if st.button(
                    t("btn_missed", lang),
                    key=f"cg_miss_{dose['dose_id']}",
                    icon=":material/close:",
                ):
                    update_dose_status(
                        patient,
                        dose["dose_id"],
                        "missed",
                        actor_role="caregiver",
                        note="Marked missed by caregiver — escalation check queued",
                        actor=actor,
                    )
                    commit_active_patient_to_session(st.session_state, patient)
                    st.rerun()

                if st.button(
                    t("btn_needs_help", lang),
                    key=f"cg_help_{dose['dose_id']}",
                    icon=":material/support_agent:",
                ):
                    update_dose_status(
                        patient,
                        dose["dose_id"],
                        "needs_help",
                        actor_role="caregiver",
                        note="Caregiver flagged difficulty or side-effect concern",
                        actor=actor,
                    )
                    commit_active_patient_to_session(st.session_state, patient)
                    st.rerun()

    st.subheader("Recovery progress trend", icon=":material/bar_chart:")
    render_adherence_chart(patient, key_suffix="caregiver")

    with st.container(border=True, key="cg_doctor_update_card"):
        st.subheader("Prepare update or question for the doctor", icon=":material/edit_note:")
        with st.form("cg_update_doctor_form", border=False):
            note_text = st.text_area(
                "Caregiver observation or question for next visit",
                placeholder="e.g., Father felt dizzy twice today after sitting up; please advise if BP check frequency should change.",
                max_chars=300,
                key="cg_doc_note_input",
            )
            if st.form_submit_button("Add to Doctor Handoff Brief", type="primary", icon=":material/add_to_queue:"):
                safe_note = sanitize_plain_text(note_text, max_len=300)
                if safe_note:
                    if actor is not None:
                        authorize_action(actor, patient, "prepare_doctor_update")
                    patient.setdefault("doctor_questions", []).append(f"[Caregiver] {safe_note}")
                    patient.setdefault("timeline_events", []).append(
                        {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "category": "caregiver_update",
                            "title": "Caregiver added observation for doctor handoff",
                            "detail": safe_note,
                        }
                    )
                    commit_active_patient_to_session(st.session_state, patient)
                    st.toast("Added to Doctor Handoff Brief.")
                    st.rerun()


def _render_vitals_and_symptoms(
    patient: dict[str, Any],
    lang: str,
    actor: ActorContext | None = None,
) -> None:
    st.subheader(t("caregiver_vitals_heading", lang), icon=":material/monitor_heart:")

    with st.form("cg_vitals_form", border=True):
        c1, c2 = st.columns(2)
        with c1:
            bp = st.text_input("Blood pressure (mmHg)", placeholder="e.g. 124/78", max_chars=15, key="cg_bp")
            temp = st.text_input("Temperature (°F)", placeholder="e.g. 98.4", max_chars=10, key="cg_temp")
        with c2:
            sugar = st.text_input("Blood sugar (mg/dL)", placeholder="e.g. 136", max_chars=10, key="cg_sugar")
            spo2 = st.text_input("SpO2 (%)", placeholder="e.g. 98%", max_chars=10, key="cg_spo2")
        save_vitals = st.form_submit_button("Save home vitals", type="primary", icon=":material/save:")

    if save_vitals and any([bp.strip(), sugar.strip(), temp.strip(), spo2.strip()]):
        if actor is not None:
            authorize_action(actor, patient, "log_symptoms_for_patient")
        try:
            rec = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "bp": validate_bp(bp),
                "sugar": validate_sugar(sugar),
                "temp": validate_temp(temp),
                "spo2": validate_spo2(spo2),
            }
            patient.setdefault("vitals_logs", []).append(rec)
            patient.setdefault("timeline_events", []).append(
                {
                    "timestamp": rec["timestamp"],
                    "category": "vitals",
                    "title": "Home vitals logged by caregiver",
                    "detail": f"BP: {rec['bp'] or '—'} | Sugar: {rec['sugar'] or '—'} | Temp: {rec['temp'] or '—'} | SpO2: {rec['spo2'] or '—'}",
                }
            )
            commit_active_patient_to_session(st.session_state, patient)
            st.toast("Home vitals added to timeline & doctor handoff.")
            st.rerun()
        except ValueError as err:
            st.error(str(err), title="Invalid vital sign format", icon=":material/error:")

    with st.form("cg_symptom_form", border=True):
        st.markdown("**Log symptom observed for patient**")
        sym_code = st.selectbox(
            t("symptom_select_label", lang),
            options=list(SYMPTOM_LABELS.keys()),
            format_func=lambda k: symptom_label(k, lang),
            key="cg_sym_code",
        )
        sym_sev = st.segmented_control(
            t("symptom_severity_label", lang),
            options=["mild", "moderate", "severe"],
            default="moderate",
            format_func=lambda s: t(f"severity_{s}", lang),
            key="cg_sym_severity",
        )
        sym_note = st.text_input("Caregiver observation details", max_chars=300, key="cg_sym_note")
        if st.form_submit_button("Log symptom & re-evaluate risk", icon=":material/warning:"):
            if actor is not None:
                authorize_action(actor, patient, "log_symptoms_for_patient")
            ts = datetime.now().strftime("%Y-%m-%d %H:%M")
            lbl = symptom_label(sym_code, "en")
            safe_note = sanitize_plain_text(sym_note, max_len=300) or "Logged by family caregiver."
            patient.setdefault("symptom_logs", []).append(
                {
                    "symptom_id": f"sym_cg_{len(patient.get('symptom_logs', [])) + 1}",
                    "code": sym_code,
                    "label": lbl,
                    "severity": sym_sev or "moderate",
                    "timestamp": ts,
                    "reported_by": "caregiver",
                    "notes": safe_note,
                }
            )
            patient.setdefault("timeline_events", []).append(
                {
                    "timestamp": ts,
                    "category": "symptom",
                    "title": f"Caregiver logged symptom: {lbl} ({sym_sev or 'moderate'})",
                    "detail": safe_note,
                }
            )
            commit_active_patient_to_session(st.session_state, patient)
            st.toast("Symptom logged.")
            st.rerun()
