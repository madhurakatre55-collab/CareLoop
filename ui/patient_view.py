"""Patient View: simple multilingual recovery plan, dose confirmation, consent-gated uploads, and symptoms."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from agents.care_coordinator_agent import CareCoordinatorAgent, GuardianCycleResult
from core.adherence import update_dose_status
from core.authz import ActorContext, authorize_action
from core.ingestion import (
    MAX_TEXT_CHARS,
    get_sample_documents,
    ingest_text_note,
    ingest_uploaded_file,
)
from core.language import SYMPTOM_LABELS, pick_localized, symptom_label, t
from core.timeline import build_longitudinal_timeline
from core.validation import sanitize_markdown_text, sanitize_plain_text
from ui.components import render_risk_banner, render_timeline_section, render_voice_reader


def render_document_ingestion_panel(
    patient: dict[str, Any],
    coordinator: CareCoordinatorAgent,
    rules: dict[str, Any],
    lang: str,
    key_prefix: str = "pat",
    actor: ActorContext | None = None,
) -> None:
    """Shared accessible upload/paste/sample-document panel with size, type, and consent controls."""
    st.subheader(t("nav_documents", lang), icon=":material/upload_file:")
    st.caption(
        "Upload a discharge summary, outpatient prescription, or lab report "
        "(max 10 MB per file / 30 MB per session: JPG, PNG, PDF, TXT), "
        "paste text, or try a realistic sample document below."
    )
    st.warning(
        t("ai_extraction_disclaimer", lang),
        title="Verify AI-extracted records",
        icon=":material/fact_check:",
    )

    with st.container(border=True, key=f"{key_prefix}_privacy_consent_box"):
        st.checkbox(
            "I consent to optional cloud Gemini AI parsing when configured (zero remote retention: store=False)",
            key="cloud_ai_consent",
        )
        st.toggle(
            "Mask phone numbers, emails, and IDs before cloud AI processing",
            key="redact_cloud_pii",
        )

    samples = get_sample_documents()
    with st.container(border=True, key=f"{key_prefix}_sample_box"):
        st.markdown("**Quick demo documents (1-click test):**")
        sample_cols = st.columns(3)
        for col, (sample_id, sample_info) in zip(sample_cols, samples.items()):
            with col:
                if st.button(
                    sample_info["label"],
                    key=f"{key_prefix}_sample_{sample_id}",
                    width="stretch",
                    icon=":material/description:",
                ):
                    if actor is not None:
                        authorize_action(actor, patient, "upload_records")
                    doc = ingest_text_note(sample_info["text"], title=sample_info["filename"])
                    stats, cycle, warn = coordinator.ingest_and_reconcile(
                        patient=patient,
                        doc=doc,
                        rules=rules,
                        lang=lang,
                        acked_notifs=st.session_state.get("acked_notifs"),
                        cloud_consent_granted=bool(st.session_state.get("cloud_ai_consent", False)),
                        redact_cloud_pii=bool(st.session_state.get("redact_cloud_pii", True)),
                    )
                    st.session_state["extra_activity_entries"] = (
                        cycle.activity_feed[:2] + st.session_state.get("extra_activity_entries", [])
                    )[:12]
                    st.session_state["last_ingest_summary"] = (stats, warn)
                    st.rerun()

    last_ingest = st.session_state.pop("last_ingest_summary", None)
    if last_ingest:
        stats, warn = last_ingest
        safe_summary = sanitize_markdown_text(str(stats.get("summary", "")), max_len=400)
        safe_engine = sanitize_plain_text(str(stats.get("engine_used", "")), max_len=60)
        safe_warn = sanitize_markdown_text(str(warn or ""), max_len=360)
        if stats.get("rejected") or stats.get("engine_used") == "security-rejected":
            st.error(
                safe_warn or safe_summary or "Request rejected by security guardrail.",
                title="Document blocked by security guardrail",
                icon=":material/gpp_maybe:",
            )
        else:
            st.success(
                f"{safe_summary} (Engine: {safe_engine} | "
                f"+{stats['added_meds']} meds, {stats['resolved_labs']} lab gap(s) resolved)",
                title="Document processed",
                icon=":material/check_circle:",
            )
            if safe_warn:
                if stats.get("engine_used") == "offline-demo-fallback":
                    st.warning(safe_warn, title="AI response notice — using safe fallback", icon=":material/warning:")
                else:
                    st.info(safe_warn, icon=":material/info:")

    with st.form(f"{key_prefix}_doc_upload_form", border=True):
        uploaded = st.file_uploader(
            "Upload discharge PDF, JPG/PNG scan, or TXT file (max 10 MB)",
            type=["jpg", "jpeg", "png", "pdf", "txt"],
            key=f"{key_prefix}_file_upload",
        )
        pasted_text = st.text_area(
            "Or paste medical note / prescription text",
            height=130,
            max_chars=MAX_TEXT_CHARS,
            key=f"{key_prefix}_pasted_note",
            placeholder="Paste discharge instructions, prescription medicines, or lab report values...",
        )
        submitted = st.form_submit_button(
            "Analyze & update recovery plan",
            type="primary",
            icon=":material/auto_awesome:",
        )

    if submitted:
        if actor is not None:
            authorize_action(actor, patient, "upload_records")
        try:
            doc = None
            raw_size = 0
            if uploaded is not None:
                raw_payload = uploaded.getvalue()
                raw_size = len(raw_payload)
                used_bytes = int(st.session_state.get("session_uploaded_bytes", 0))
                doc = ingest_uploaded_file(
                    uploaded.name,
                    raw_payload,
                    declared_mime=getattr(uploaded, "type", None),
                    session_uploaded_bytes=used_bytes,
                )
            elif pasted_text.strip():
                doc = ingest_text_note(pasted_text.strip(), title="pasted_patient_record.txt")

            if doc is None:
                st.warning("Please upload a file or paste medical text first.", icon=":material/warning:")
            else:
                if uploaded is not None:
                    st.session_state["session_uploaded_bytes"] = (
                        int(st.session_state.get("session_uploaded_bytes", 0)) + raw_size
                    )
                stats, cycle, warn = coordinator.ingest_and_reconcile(
                    patient=patient,
                    doc=doc,
                    rules=rules,
                    lang=lang,
                    acked_notifs=st.session_state.get("acked_notifs"),
                    cloud_consent_granted=bool(st.session_state.get("cloud_ai_consent", False)),
                    redact_cloud_pii=bool(st.session_state.get("redact_cloud_pii", True)),
                )
                st.session_state["extra_activity_entries"] = (
                    cycle.activity_feed[:2] + st.session_state.get("extra_activity_entries", [])
                )[:12]
                st.session_state["last_ingest_summary"] = (stats, warn)
                st.rerun()
        except ValueError as val_err:
            st.error(
                sanitize_plain_text(str(val_err), max_len=300),
                title="File could not be uploaded",
                icon=":material/gpp_maybe:",
            )


def render_patient_view(
    patient: dict[str, Any],
    cycle: GuardianCycleResult,
    coordinator: CareCoordinatorAgent,
    rules: dict[str, Any],
    lang: str,
    actor: ActorContext | None = None,
) -> None:
    """Render the warm, plain-language Patient recovery experience."""
    if actor is not None:
        authorize_action(actor, patient, "view_plain_recovery_plan")

    st.header(f":material/person: {t('role_patient', lang)} — {patient['name']}", anchor=False)
    st.write(pick_localized(patient.get("primary_condition_plain", ""), lang))

    render_risk_banner(cycle.sentinel.triage, lang=lang)

    if st.session_state.get("voice_enabled", True):
        with st.container(border=True, key="patient_voice_panel"):
            st.markdown(f"**{t('voice_mode_label', lang)}**")
            render_voice_reader(
                spoken_text=cycle.spoken_summary,
                play_label=t("listen_plan_btn", lang),
                stop_label=t("stop_audio_btn", lang),
                lang=lang,
                key=f"voice_{patient['patient_id']}_{lang}",
            )

    sub_options = ["nav_overview", "nav_symptoms", "nav_documents", "nav_timeline"]
    selected_tab = st.segmented_control(
        "Patient sections",
        options=sub_options,
        default="nav_overview",
        format_func=lambda k: t(k, lang),
        label_visibility="collapsed",
        key=f"pat_subnav_{patient['patient_id']}",
    )
    active_tab = selected_tab or "nav_overview"

    if active_tab == "nav_overview":
        _render_todays_plan(patient, lang, actor=actor)
    elif active_tab == "nav_symptoms":
        _render_symptom_checkin(patient, lang, actor=actor)
    elif active_tab == "nav_documents":
        render_document_ingestion_panel(patient, coordinator, rules, lang, key_prefix="pat", actor=actor)
    else:
        render_timeline_section(build_longitudinal_timeline(patient), lang=lang)


def _render_todays_plan(patient: dict[str, Any], lang: str, actor: ActorContext | None = None) -> None:
    st.subheader(t("meds_heading", lang), icon=":material/medication:")
    meds_by_id = {m["med_id"]: m for m in patient.get("medications", [])}

    for med in patient.get("medications", []):
        if med.get("flagged_hold"):
            st.error(
                f"{sanitize_markdown_text(str(pick_localized(med.get('plain_schedule', ''), lang)), 320)}\n\n"
                f"**{t('why_label', lang)}:** {sanitize_markdown_text(str(pick_localized(med.get('why', ''), lang)), 240)}\n\n"
                f"**{t('warning_label', lang)}:** {sanitize_markdown_text(str(pick_localized(med.get('warning', ''), lang)), 240)}",
                title=f"HOLD FOR DOCTOR REVIEW — {sanitize_plain_text(str(med.get('clinical_name', '')), 120)}",
                icon=":material/gpp_maybe:",
            )

    for dose in patient.get("dose_schedule", []):
        med = meds_by_id.get(dose.get("med_id", ""), {})
        if not med:
            continue
        status = dose.get("status", "pending")
        badge_map = {
            "taken": ("green", ":material/check_circle:", t("status_taken", lang)),
            "pending": ("blue", ":material/schedule:", t("status_pending", lang)),
            "missed": ("red", ":material/error:", t("status_missed", lang)),
            "needs_help": ("orange", ":material/help:", t("status_needs_help", lang)),
        }
        b_color, b_icon, b_text = badge_map.get(status, ("gray", ":material/info:", status))

        with st.container(border=True, key=f"pat_dose_card_{dose['dose_id']}"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{dose.get('slot_label', '')} · {b_text}", icon=b_icon, color=b_color)
                if dose.get("confirmed_at"):
                    st.caption(f"{dose['confirmed_at']}")

            st.markdown(f"**{sanitize_markdown_text(str(pick_localized(med.get('plain_schedule', ''), lang)), 320)}**")
            st.markdown(f"**{t('why_label', lang)}:** {sanitize_markdown_text(str(pick_localized(med.get('why', ''), lang)), 240)}")
            st.caption(f"**{t('warning_label', lang)}:** {sanitize_markdown_text(str(pick_localized(med.get('warning', ''), lang)), 240)}")

            with st.container(horizontal=True):
                if st.button(
                    t("btn_taken", lang),
                    key=f"pat_take_{dose['dose_id']}",
                    type="primary" if status != "taken" else "secondary",
                    icon=":material/check:",
                    disabled=(status == "taken"),
                ):
                    update_dose_status(patient, dose["dose_id"], "taken", actor_role="patient", actor=actor)
                    st.toast("Marked as taken!")
                    st.rerun()

                if st.button(
                    t("btn_needs_help", lang),
                    key=f"pat_help_{dose['dose_id']}",
                    icon=":material/support_agent:",
                    disabled=(status == "needs_help"),
                ):
                    update_dose_status(
                        patient,
                        dose["dose_id"],
                        "needs_help",
                        actor_role="patient",
                        note="Patient requested caregiver/doctor help with this medicine",
                        actor=actor,
                    )
                    st.toast("Caregiver alerted that help is needed.")
                    st.rerun()

    if patient.get("followups"):
        st.subheader(t("followups_heading", lang), icon=":material/calendar_month:")
        for idx, fu in enumerate(patient["followups"]):
            booked = bool(fu.get("booked", False))
            with st.container(border=True, key=f"pat_fu_{fu['followup_id']}_{idx}"):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.badge(
                        t("followup_booked", lang) if booked else t("followup_unbooked", lang),
                        icon=":material/event_available:" if booked else ":material/event_busy:",
                        color="green" if booked else "orange",
                    )
                    st.caption(f"{fu.get('due_date', '')} ({fu.get('days_remaining', '')}d)")
                st.markdown(
                    f"**{sanitize_markdown_text(str(fu.get('specialty', '')), 120)}** — "
                    f"{sanitize_markdown_text(str(fu.get('clinician', '')), 120)}"
                )
                for item in fu.get("prep_checklist", []):
                    st.markdown(f"- {sanitize_markdown_text(str(item), 180)}")

    col_diet, col_warn = st.columns(2)
    with col_diet:
        with st.container(border=True, height="stretch", key="pat_diet_card"):
            st.subheader(t("diet_heading", lang), icon=":material/restaurant:")
            for tip in pick_localized(patient.get("diet_and_lifestyle", []), lang) or []:
                st.markdown(f"- {sanitize_markdown_text(str(tip), 240)}")
    with col_warn:
        with st.container(border=True, height="stretch", key="pat_warning_card"):
            st.subheader(t("warning_heading", lang), icon=":material/emergency:")
            for warn in pick_localized(patient.get("warning_signs", []), lang) or []:
                st.markdown(f"- {sanitize_markdown_text(str(warn), 240)}")

    with st.container(border=True, key="pat_questions_card"):
        st.subheader(t("questions_heading", lang), icon=":material/help_center:")
        for q in patient.get("doctor_questions", []):
            st.markdown(f"- {sanitize_plain_text(q, 300)}")
        with st.form("pat_add_question_form", border=False):
            new_q = st.text_input(
                t("questions_heading", lang),
                placeholder="e.g., Can I go for a short walk after breakfast?",
                max_chars=300,
                key="pat_new_question_input",
            )
            if st.form_submit_button(t("save_question_btn", lang), icon=":material/add_comment:"):
                safe_q = sanitize_plain_text(new_q, max_len=300)
                if safe_q:
                    if actor is not None:
                        authorize_action(actor, patient, "add_doctor_questions")
                    patient.setdefault("doctor_questions", []).append(safe_q)
                    patient.setdefault("timeline_events", []).append(
                        {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "category": "question",
                            "title": "Patient added question for doctor",
                            "detail": safe_q,
                        }
                    )
                    st.rerun()


def _render_symptom_checkin(patient: dict[str, Any], lang: str, actor: ActorContext | None = None) -> None:
    st.subheader(t("nav_symptoms", lang), icon=":material/monitor_heart:")
    st.caption(
        "Tell CareLoop how you are feeling. If you have chest pain, trouble breathing, or fainting, call 108 / 112 immediately."
    )

    symptom_codes = list(SYMPTOM_LABELS.keys())
    with st.form("patient_symptom_form", border=True):
        code = st.selectbox(
            t("symptom_select_label", lang),
            options=symptom_codes,
            format_func=lambda k: symptom_label(k, lang),
            key="pat_sym_code",
        )
        severity = st.segmented_control(
            t("symptom_severity_label", lang),
            options=["mild", "moderate", "severe"],
            default="moderate",
            format_func=lambda s: t(f"severity_{s}", lang),
            key="pat_sym_severity",
        )
        notes = st.text_input(
            t("symptom_notes_label", lang),
            placeholder="e.g., Felt dizzy after standing up in the evening",
            max_chars=300,
            key="pat_sym_notes",
        )
        audio_note = st.audio_input(
            "Optional voice symptom recording",
            key="pat_sym_audio",
        )
        submitted = st.form_submit_button(t("symptom_submit_btn", lang), type="primary", icon=":material/send:")

    if submitted:
        if actor is not None:
            authorize_action(actor, patient, "report_symptoms")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        voice_suffix = " (voice note attached)" if audio_note is not None else ""
        label_en = symptom_label(code, "en")
        safe_notes = sanitize_plain_text(notes, max_len=300) or "Logged via patient check-in."
        entry = {
            "symptom_id": f"sym_{len(patient.get('symptom_logs', [])) + 1}",
            "code": code,
            "label": label_en,
            "severity": severity or "moderate",
            "timestamp": ts,
            "reported_by": "patient",
            "notes": safe_notes + voice_suffix,
        }
        patient.setdefault("symptom_logs", []).append(entry)
        patient.setdefault("timeline_events", []).append(
            {
                "timestamp": ts,
                "category": "symptom",
                "title": f"Symptom logged: {label_en} ({entry['severity']})",
                "detail": entry["notes"],
            }
        )
        st.toast("Symptom logged and checked by Safety Sentinel.")
        st.rerun()

    if patient.get("symptom_logs"):
        st.markdown("**Recent symptom log:**")
        for sym in reversed(patient["symptom_logs"][-5:]):
            st.caption(
                f"• {sym['timestamp']} — **{sym['label']}** ({sym['severity']}) — {sanitize_plain_text(sym.get('notes', ''), 200)}"
            )
