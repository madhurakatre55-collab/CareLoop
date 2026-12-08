"""Patient View: simple multilingual recovery plan, dose confirmation, consent-gated uploads, and symptoms."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import time
from typing import Any

import streamlit as st

from agents.care_coordinator_agent import CareCoordinatorAgent, GuardianCycleResult
from core.adherence import update_dose_status
from core.authz import (
    ActorContext,
    authorize_action,
    authorized_update_sharing_permissions,
)
from core.extraction_validator import ExtractionValidationError, is_debug_view_allowed
from core.handoff import (
    build_compact_handoff_payload,
    build_export_handoff_json,
    format_handoff_markdown,
    generate_handoff_qr_bytes,
)
from core.ingestion import (
    MAX_TEXT_CHARS,
    IngestedDocument,
    get_sample_documents,
    ingest_text_note,
    ingest_uploaded_file,
    load_safety_rules,
)
from core.language import SYMPTOM_LABELS, pick_localized, symptom_label, t
from core.recovery_plan import confirm_staged_extraction_item
from core.session_state import (
    RECOVERY_NOTE_TTL_SECONDS,
    commit_active_patient_to_session,
    set_validated_session_value,
    validate_ai_activity_state,
    validate_notifications_state,
    validate_recovery_note,
)
from core.timeline import build_longitudinal_timeline
from core.validation import (
    mask_emergency_contact_display,
    mask_person_initials,
    mask_sensitive_identifiers,
    sanitize_markdown_text,
    sanitize_plain_text,
)
from ui.components import render_risk_banner, render_timeline_section, render_voice_reader
from core.red_flags import escalate_red_flags
from core.roadmap import build_ics_calendar, build_refill_review, build_readmission_snapshot, build_audit_text
from core.teach_back import evaluate_teach_back_answers, get_teach_back_questions


def _render_pending_confirmations(
    patient: dict[str, Any],
    rules: dict[str, Any],
    key_prefix: str,
    actor: ActorContext | None = None,
) -> None:
    """Require explicit user confirmation for allergies, critical meds, doses, follow-ups, and emergency contacts."""
    pending = patient.get("pending_extraction_confirmations", [])
    if not pending:
        return

    with st.container(border=True, key=f"{key_prefix}_pending_confirm_box"):
        st.subheader("Confirm extracted health details before applying", icon=":material/fact_check:")
        st.caption(
            "CareLoop holds AI-extracted allergies, critical medicines, doses, follow-up dates, emergency contacts, "
            "and any low-confidence fields until you confirm them."
        )
        for idx, item in enumerate(list(pending)):
            item_id = str(item.get("item_id", f"idx_{idx}"))
            low_conf = bool(item.get("low_confidence", False))
            conf_pct = int(float(item.get("confidence", 0.0)) * 100)
            cat_label = sanitize_plain_text(str(item.get("category", "")).replace("_", " ").title(), 40)
            label = mask_sensitive_identifiers(sanitize_markdown_text(str(item.get("label", "")), 140))
            if item.get("category") == "emergency_contact":
                ec = item.get("payload", {}).get("emergency_contact", {})
                detail = mask_emergency_contact_display(
                    str(ec.get("name", "")),
                    str(ec.get("relationship", "")),
                    str(ec.get("contact_channel", "")),
                )
            else:
                detail = mask_sensitive_identifiers(sanitize_markdown_text(str(item.get("detail", "")), 280))

            with st.container(border=True, key=f"{key_prefix}_conf_card_{item_id}"):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.badge(cat_label, icon=":material/verified:", color="blue")
                    if low_conf:
                        st.badge(f"LOW CONFIDENCE ({conf_pct}%) — VERIFY", icon=":material/warning:", color="red")
                    else:
                        st.badge(f"Confidence: {conf_pct}%", icon=":material/check:", color="green")
                st.markdown(f"**{label}**")
                st.caption(detail)
                with st.container(horizontal=True):
                    if st.button(
                        "Confirm & add",
                        key=f"{key_prefix}_confirm_{item_id}",
                        type="primary",
                        icon=":material/check:",
                    ):
                        if actor is not None:
                            authorize_action(actor, patient, "upload_records")
                        msg = confirm_staged_extraction_item(patient, item_id, approve=True, rules=rules, actor=actor)
                        commit_active_patient_to_session(st.session_state, patient)
                        st.toast(msg)
                        st.rerun()
                    if st.button(
                        "Discard",
                        key=f"{key_prefix}_discard_{item_id}",
                        icon=":material/delete_outline:",
                    ):
                        if actor is not None:
                            authorize_action(actor, patient, "upload_records")
                        msg = confirm_staged_extraction_item(patient, item_id, approve=False, rules=rules, actor=actor)
                        commit_active_patient_to_session(st.session_state, patient)
                        st.toast(msg)
                        st.rerun()


def _run_document_ingestion(
    patient: dict[str, Any],
    doc: IngestedDocument,
    coordinator: CareCoordinatorAgent,
    rules: dict[str, Any],
    lang: str,
    actor: ActorContext | None = None,
) -> None:
    notifs_state = validate_notifications_state(st.session_state.get("careloop_notifications"))
    stats, cycle, warn = coordinator.ingest_and_reconcile(
        patient=patient,
        doc=doc,
        rules=rules,
        lang=lang,
        acked_notifs=set(notifs_state["acked_ids"]),
        cloud_consent_granted=bool(st.session_state.get("cloud_ai_consent", False)),
        redact_cloud_pii=bool(st.session_state.get("redact_cloud_pii", True)),
        actor=actor,
    )
    commit_active_patient_to_session(st.session_state, patient)

    existing_activity = validate_ai_activity_state(st.session_state.get("careloop_ai_activity"))
    new_entries = [asdict(e) for e in cycle.activity_feed[:2]]
    set_validated_session_value(st.session_state, "careloop_ai_activity", (new_entries + existing_activity)[:12])

    compact_stats = {k: v for k, v in stats.items() if k != "validation_debug"}
    set_validated_session_value(
        st.session_state,
        "careloop_ingest_notice",
        {"stats": compact_stats, "warn": sanitize_plain_text(str(warn or ""), max_len=360)},
    )
    st.session_state["careloop_extraction_debug"] = stats.get("validation_debug") if is_debug_view_allowed() else None

    if stats.get("engine_used") == "offline-demo-fallback":
        # Never store raw uploaded file bytes or full unmasked documents in session_state.
        preview_txt = (
            mask_sensitive_identifiers(doc.raw_text[:1200])
            if doc.modality == "text" and doc.raw_text
            else ""
        )
        set_validated_session_value(
            st.session_state,
            "careloop_recovery_note",
            {
                "title": doc.filename,
                "modality": doc.modality,
                "text_preview": preview_txt,
                "error_summary": sanitize_plain_text(str(warn or "AI extraction returned an invalid response."), 280),
                "expires_at": time.time() + RECOVERY_NOTE_TTL_SECONDS,
            },
        )
    elif stats.get("engine_used") != "security-rejected":
        st.session_state["careloop_recovery_note"] = None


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
                    _run_document_ingestion(patient, doc, coordinator, rules, lang, actor=actor)
                    st.rerun()

    last_ingest = st.session_state.pop("careloop_ingest_notice", None)
    if isinstance(last_ingest, dict):
        stats = last_ingest.get("stats") or {}
        warn = last_ingest.get("warn") or ""
        safe_summary = sanitize_markdown_text(str(stats.get("summary", "")), max_len=400)
        safe_engine = sanitize_plain_text(str(stats.get("engine_used", "")), max_len=60)
        safe_warn = sanitize_markdown_text(str(warn or ""), max_len=360)
        low_fields = stats.get("low_confidence_fields") or []
        staged_cnt = int(stats.get("staged_confirmations", 0))
        if stats.get("rejected") or stats.get("engine_used") == "security-rejected":
            st.error(
                safe_warn or safe_summary or "Request rejected by security guardrail.",
                title="Document blocked by security guardrail",
                icon=":material/gpp_maybe:",
            )
        else:
            st.success(
                f"{safe_summary} (Engine: {safe_engine} | "
                f"+{stats['added_meds']} meds, {stats['resolved_labs']} lab gap(s) resolved"
                + (f", {staged_cnt} awaiting confirmation" if staged_cnt else "")
                + ")",
                title="Document processed",
                icon=":material/check_circle:",
            )
            if low_fields:
                reasons = " | ".join(sanitize_plain_text(str(f.get("reason", "")), 140) for f in low_fields)
                st.warning(
                    f"Low-confidence fields detected and NOT automatically applied: {reasons}",
                    title="Low-confidence extraction flagged",
                    icon=":material/warning:",
                )
            if safe_warn:
                if stats.get("engine_used") == "offline-demo-fallback":
                    st.warning(safe_warn, title="AI response notice — using safe fallback", icon=":material/warning:")
                else:
                    st.info(safe_warn, icon=":material/info:")

    recovery = validate_recovery_note(st.session_state.get("careloop_recovery_note"))
    if recovery is not None:
        with st.container(border=True, key=f"{key_prefix}_recovery_box"):
            st.warning(
                f"Previous AI extraction did not validate cleanly ({recovery.get('error_summary', '')}). "
                + (
                    "Your masked text note is held temporarily in memory (expires in 5 min) so you can retry or edit it."
                    if recovery.get("text_preview")
                    else "Binary files are not retained in session memory; please re-select your file to retry."
                ),
                title="Recovery option — temporary upload preserved",
                icon=":material/restore:",
            )
            with st.container(horizontal=True):
                if recovery.get("text_preview") and st.button(
                    "Retry extraction", key=f"{key_prefix}_retry_rec", type="primary", icon=":material/refresh:"
                ):
                    if actor is not None:
                        authorize_action(actor, patient, "upload_records")
                    rec_doc = ingest_text_note(recovery["text_preview"], title=recovery["title"])
                    _run_document_ingestion(patient, rec_doc, coordinator, rules, lang, actor=actor)
                    st.rerun()
                if recovery.get("text_preview") and st.button(
                    "Edit text manually",
                    key=f"{key_prefix}_edit_rec",
                    icon=":material/edit_note:",
                ):
                    st.session_state[f"{key_prefix}_pasted_note"] = recovery["text_preview"]
                    st.toast("Preserved text copied into manual input box below.")
                    st.rerun()
                if st.button("Discard temporary upload", key=f"{key_prefix}_drop_rec", icon=":material/delete:"):
                    st.session_state["careloop_recovery_note"] = None
                    st.toast("Temporary upload discarded from memory.")
                    st.rerun()

    _render_pending_confirmations(patient, rules, key_prefix=f"{key_prefix}_docs", actor=actor)

    with st.form(f"{key_prefix}_doc_upload_form", border=True, clear_on_submit=True):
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
                used_bytes = int(st.session_state.get("careloop_uploaded_bytes", 0))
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
                    prev_bytes = int(st.session_state.get("careloop_uploaded_bytes", 0))
                    set_validated_session_value(st.session_state, "careloop_uploaded_bytes", prev_bytes + raw_size)
                _run_document_ingestion(patient, doc, coordinator, rules, lang, actor=actor)
                st.rerun()
        except (ExtractionValidationError, ValueError) as val_err:
            if pasted_text.strip():
                set_validated_session_value(
                    st.session_state,
                    "careloop_recovery_note",
                    {
                        "title": "recovered_note.txt",
                        "modality": "text",
                        "text_preview": mask_sensitive_identifiers(pasted_text.strip()[:1200]),
                        "error_summary": sanitize_plain_text(str(val_err), max_len=240),
                        "expires_at": time.time() + RECOVERY_NOTE_TTL_SECONDS,
                    },
                )
            st.error(
                sanitize_plain_text(str(val_err), max_len=300),
                title="File could not be uploaded",
                icon=":material/gpp_maybe:",
            )

    last_debug = st.session_state.get("careloop_extraction_debug")
    if is_debug_view_allowed() and last_debug:
        if st.checkbox("Developer / debug view (show redacted extraction JSON)", value=False, key=f"{key_prefix}_dev_json"):
            st.json(last_debug)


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

    # Category tabs behave as separate views: no long in-page panel stacking.
    sub_options = ["nav_overview", "nav_symptoms", "nav_documents", "nav_timeline", "nav_calendar", "nav_refills", "nav_snapshot", "nav_audit", "nav_voice"]
    selected_tab = st.segmented_control(
        "Patient sections",
        options=sub_options,
        default="nav_overview",
        format_func=lambda k: {
            "nav_calendar": "Calendar",
            "nav_refills": "Refills",
            "nav_snapshot": "Snapshot",
            "nav_audit": "Audit",
            "nav_voice": "Voice",
        }.get(k, t(k, lang)),
        label_visibility="collapsed",
        key=f"pat_subnav_{patient['patient_id']}",
    )
    active_tab = selected_tab or "nav_overview"

    if active_tab == "nav_overview":
        _render_todays_plan(patient, lang, actor=actor)
        _render_patient_sharing_and_handoff(patient, cycle.handoff_brief, lang, actor=actor)
    elif active_tab == "nav_symptoms":
        escalation = escalate_red_flags(patient, rules)
        st.subheader("Rule-based red flags", icon=":material/emergency:")
        with st.container(border=True):
            st.badge(escalation["tier"], icon=":material/emergency:", color="red" if escalation["tier"] == "Emergency now" else "orange")
            st.markdown(sanitize_markdown_text(str(escalation["reason"]), 240))
            st.caption("Emergency help: " + escalation["emergency_numbers"])
        _render_symptom_checkin(patient, lang, actor=actor)

        st.subheader("Check your understanding", icon=":material/quiz:")
        with st.form("teach_back_form", border=True):
            answers: dict[str, str] = {}
            for index, question in enumerate(get_teach_back_questions()):
                answers[str(index)] = st.text_input(question, key=f"teach_back_answer_{index}")
            submitted = st.form_submit_button("Check answers", type="primary")
        if submitted:
            missed = evaluate_teach_back_answers(patient, answers)
            st.session_state["careloop_teach_back_missing"] = missed
            if missed:
                st.warning("Review these points: " + " | ".join(missed), title="Answers to review")
            else:
                st.success("All three check questions were answered with matching information.")
    elif active_tab == "nav_documents":
        render_document_ingestion_panel(patient, coordinator, rules, lang, key_prefix="pat", actor=actor)
    elif active_tab == "nav_calendar":
        st.subheader("Appointments", icon=":material/calendar_month:")
        for followup in patient.get("followups", []):
            status = "Booked" if followup.get("booked") else "Needs booking"
            st.markdown(f"**{sanitize_markdown_text(str(followup.get('specialty', 'Follow-up')), 120)}**")
            st.caption(f"{followup.get('due_date', 'Date not set')} · {status}")
        st.download_button("Download appointment calendar", build_ics_calendar(patient), file_name="careloop-recovery.ics", mime="text/calendar", icon=":material/download:")
    elif active_tab == "nav_refills":
        st.subheader("Refill review", icon=":material/medication:")
        st.caption("This review list does not place orders or change doses. Confirm every refill with the pharmacist or prescriber.")
        for item in build_refill_review(patient):
            checked = st.checkbox(item["name"] + " — " + item["regimen"], key=f"refill_{item['med_id']}")
            if checked:
                st.caption("Added to this session’s pharmacy review list.")
    elif active_tab == "nav_snapshot":
        snapshot = build_readmission_snapshot(patient, cycle)
        st.subheader("Recovery snapshot", icon=":material/monitoring:")
        st.caption(snapshot["disclaimer"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Risk tier", snapshot["risk_level"].title())
        c2.metric("Adherence", f"{snapshot['adherence_pct']:.0f}%")
        c3.metric("Open care gaps", snapshot["open_care_gaps"])
        c4.metric("Unbooked follow-ups", snapshot["unbooked_followups"])
    elif active_tab == "nav_audit":
        st.subheader("Session audit trail", icon=":material/history:")
        audit_text = build_audit_text(patient)
        st.text(audit_text)
        st.download_button("Download audit text", audit_text, file_name="careloop-audit.txt", mime="text/plain", icon=":material/download:")
    # Voice playback is isolated from the recovery overview as its own category page.
    elif active_tab == "nav_voice":
        st.subheader(t("voice_mode_label", lang), icon=":material/record_voice_over:")
        if not st.session_state.get("voice_enabled", True):
            st.info("Enable Voice read-aloud in Tools to use this page.")
        else:
            render_voice_reader(
                spoken_text=cycle.spoken_summary,
                play_label=t("listen_plan_btn", lang),
                stop_label=t("stop_audio_btn", lang),
                lang=lang,
                key=f"voice_{patient['patient_id']}_{lang}",
            )
    else:
        render_timeline_section(build_longitudinal_timeline(patient, actor=actor), lang=lang)


def _render_patient_sharing_and_handoff(
    patient: dict[str, Any],
    brief: dict[str, Any],
    lang: str,
    actor: ActorContext | None = None,
) -> None:
    """Let only the owning patient configure sharing permissions and export their own handoff."""
    pid = str(patient.get("patient_id", ""))
    perms = patient.get("sharing_permissions") or {}

    with st.expander("Privacy & care-circle sharing controls", icon=":material/admin_panel_settings:", on_change="rerun") as share_exp:
        if share_exp.open:
            with st.form(f"pat_sharing_form_{pid}", border=False):
                cg_share = st.checkbox(
                    "Allow linked caregiver to view my tasks, adherence & alerts",
                    value=bool(perms.get("share_with_caregiver", True)),
                    key=f"pat_share_cg_{pid}",
                )
                doc_share = st.checkbox(
                    "Share doctor handoff brief with my linked clinician",
                    value=bool(perms.get("share_handoff_with_doctor", True)),
                    key=f"pat_share_doc_{pid}",
                )
                raw_share = st.checkbox(
                    "Allow linked clinician to view my raw uploaded document summaries",
                    value=bool(perms.get("share_raw_docs_with_doctor", False)),
                    key=f"pat_share_raw_{pid}",
                )
                if st.form_submit_button("Save sharing preferences", icon=":material/save:"):
                    authorized_update_sharing_permissions(
                        {pid: patient},
                        pid,
                        actor,
                        share_with_caregiver=cg_share,
                        share_handoff_with_doctor=doc_share,
                        share_raw_docs_with_doctor=raw_share,
                    )
                    commit_active_patient_to_session(st.session_state, patient)
                    st.toast("Sharing preferences updated.")
                    st.rerun()

    with st.expander("Generate my clinic handoff & QR", icon=":material/qr_code_2:", on_change="rerun") as qr_exp:
        if qr_exp.open:
            if actor is not None:
                authorize_action(actor, patient, "generate_own_handoff")
            compact_json, share_link = build_compact_handoff_payload(
                brief,
                session_id=str(st.session_state.get("careloop_session_id", "")),
                actor=actor,
                patient=patient,
            )
            qr_bytes = generate_handoff_qr_bytes(compact_json)
            md_text = format_handoff_markdown(brief, actor=actor, patient=patient)
            json_text = build_export_handoff_json(brief, actor=actor, patient=patient)
            qcol, ecol = st.columns([1, 1.5])
            with qcol:
                st.image(
                    qr_bytes,
                    caption="Minimal QR summary (initials + risk + adherence; expires after 30 min)",
                    alt=f"QR intake summary for {mask_person_initials(str(brief.get('patient_name', 'Patient')))}",
                    width=190,
                )
            with ecol:
                st.code(share_link, language="text")
                with st.container(horizontal=True):
                    st.download_button(
                        "Download my brief (.md)",
                        data=md_text,
                        file_name="careloop_my_handoff.md",
                        mime="text/markdown",
                        key=f"pat_dl_md_{pid}",
                    )
                    st.download_button(
                        "Download my JSON",
                        data=json_text,
                        file_name="careloop_my_handoff.json",
                        mime="application/json",
                        key=f"pat_dl_json_{pid}",
                    )


def _render_todays_plan(patient: dict[str, Any], lang: str, actor: ActorContext | None = None) -> None:
    _render_pending_confirmations(patient, load_safety_rules(), key_prefix="pat_ov", actor=actor)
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
                    commit_active_patient_to_session(st.session_state, patient)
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
                    commit_active_patient_to_session(st.session_state, patient)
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
            st.markdown(f"- {mask_sensitive_identifiers(sanitize_plain_text(q, 300))}")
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
                    commit_active_patient_to_session(st.session_state, patient)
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
        commit_active_patient_to_session(st.session_state, patient)
        st.toast("Symptom logged and checked by Safety Sentinel.")
        st.rerun()

    if patient.get("symptom_logs"):
        st.markdown("**Recent symptom log:**")
        for sym in reversed(patient["symptom_logs"][-5:]):
            st.caption(
                f"• {sym['timestamp']} — **{sym['label']}** ({sym['severity']}) — "
                f"{mask_sensitive_identifiers(sanitize_plain_text(sym.get('notes', ''), 200))}"
            )
