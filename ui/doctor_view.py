"""Doctor / Clinician Reviewer View: RBAC-protected handoff brief, draft approval, and QR summary."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from agents.care_coordinator_agent import GuardianCycleResult
from core.authz import (
    ActorContext,
    authorize_action,
    authorized_read_raw_documents,
    authorized_review_draft,
)
from core.handoff import (
    build_compact_handoff_payload,
    build_export_handoff_json,
    format_handoff_markdown,
    generate_handoff_qr_bytes,
)
from core.language import t
from core.session_state import commit_active_patient_to_session
from core.timeline import build_longitudinal_timeline
from core.validation import (
    mask_person_initials,
    mask_sensitive_identifiers,
    sanitize_markdown_text,
    sanitize_plain_text,
)
from ui.components import render_adherence_chart, render_risk_banner, render_timeline_section
from core.pre_visit import generate_pre_visit_questions
from core.roadmap import build_readmission_snapshot


def render_doctor_view(
    patient: dict[str, Any],
    cycle: GuardianCycleResult,
    lang: str,
    actor: ActorContext | None = None,
) -> None:
    """Render the clinical handoff brief and human-in-the-loop review queue."""
    if actor is not None:
        authorize_action(actor, patient, "view_clinical_handoff")

    doc_name = patient.get("care_circle", {}).get("clinician_name", "Clinician Reviewer")
    st.header(f":material/medical_information: {t('role_doctor', lang)} — {doc_name}", anchor=False)
    st.info(
        "Clinician Decision-Maker Guardrail: CareLoop organizes home recovery logs and flags potential conflicts, "
        "but never diagnoses, changes doses, or issues orders. Every AI draft requires clinician review.",
        title="Human-in-the-loop clinical review",
        icon=":material/verified_user:",
    )

    render_risk_banner(cycle.sentinel.triage, lang=lang)

    brief = cycle.handoff_brief
    pending_drafts = [d for d in patient.get("clinician_drafts", []) if d.get("status") == "pending_review"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk tier", brief["risk_level"], border=True, height="stretch")
    c2.metric("Today's adherence", f"{brief['adherence']['today_pct']:.0f}%", border=True, height="stretch")
    c3.metric("Safety alerts", str(len(brief["safety_alerts"])), border=True, height="stretch")
    c4.metric("Pending AI drafts", str(len(pending_drafts)), border=True, height="stretch")

    tab_labels = {
        "handoff": t("doctor_handoff_heading", lang),
        "drafts": "AI review drafts",
        "snapshot": "Readmission snapshot",
        "timeline": "Adherence & timeline",
    }
    active_tab = st.segmented_control(
        "Clinician sections",
        options=list(tab_labels.keys()),
        default="handoff",
        format_func=lambda k: tab_labels[k],
        label_visibility="collapsed",
        key=f"doc_subnav_{patient['patient_id']}",
    ) or "handoff"

    if active_tab == "handoff":
        questions = generate_pre_visit_questions(patient, brief.get("safety_alerts", []), cycle.sentinel.care_gaps)
        if questions:
            st.subheader("Questions for the next visit", icon=":material/help:")
            for question in questions:
                st.markdown(f"- {sanitize_markdown_text(question, 240)}")
        _render_handoff_brief(patient, brief, actor=actor)
    elif active_tab == "drafts":
        _render_review_drafts(patient, actor=actor)
    elif active_tab == "snapshot":
        snapshot = build_readmission_snapshot(patient, cycle)
        st.subheader("Transparent recovery snapshot", icon=":material/monitoring:")
        st.info(snapshot["disclaimer"], icon=":material/info:")
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk tier", snapshot["risk_level"].title())
        c2.metric("Adherence", f"{snapshot['adherence_pct']:.0f}%")
        c3.metric("Safety alerts / care gaps", f"{snapshot['safety_alerts']} / {snapshot['open_care_gaps']}")
    else:
        st.subheader("Adherence trajectory", icon=":material/analytics:")
        render_adherence_chart(patient, key_suffix="doctor")
        render_timeline_section(build_longitudinal_timeline(patient, actor=actor), lang=lang)


def _render_handoff_brief(
    patient: dict[str, Any],
    brief: dict[str, Any],
    actor: ActorContext | None = None,
) -> None:
    st.info(
        t("ai_extraction_disclaimer", "en"),
        title="Verify AI-extracted records",
        icon=":material/fact_check:",
    )
    st.subheader("Clinical snapshot", icon=":material/clinical_notes:")
    snapshot_map = {
        "Patient": f"{sanitize_plain_text(str(brief['patient_name']), 120)} ({sanitize_plain_text(str(brief['age_sex']), 40)})",
        "Hospital & discharge": f"{sanitize_plain_text(str(brief['discharge_date']), 30)} · {sanitize_plain_text(str(brief['hospital']), 120)}",
        "Clinical context": sanitize_markdown_text(str(brief["clinical_summary"]), 400),
        "Recorded allergies": ", ".join(sanitize_plain_text(str(a), 80) for a in brief["allergies"]) or "None documented",
        "Overdue critical doses": ", ".join(sanitize_plain_text(str(d), 100) for d in brief["adherence"]["overdue_critical"]) or "None",
    }
    st.table(
        snapshot_map,
        border="horizontal",
        alt=f"Clinical snapshot for {brief['patient_name']} including allergies and discharge context",
    )

    if brief["safety_alerts"]:
        st.subheader("Active medication & allergy safety flags", icon=":material/warning:")
        for alert in brief["safety_alerts"]:
            if alert["severity"] == "HIGH":
                with st.container(border=True):
                    st.badge("HIGH · HOLD FOR REVIEW", icon=":material/gpp_maybe:", color="orange")
                    st.markdown(f"**{sanitize_markdown_text(str(alert['title']), 180)}**")
                    st.write(sanitize_markdown_text(str(alert["explanation"]), 320))
                    st.caption("Suggested clinician/pharmacist action: " + sanitize_markdown_text(str(alert["recommended_action"]), 220))
            else:
                st.warning(
                    f"{alert['explanation']}\n\nSuggested check: {alert['recommended_action']}",
                    title=f"[{alert['severity']}] {alert['title']}",
                    icon=":material/warning:",
                )

    st.subheader("Reconciled medication list", icon=":material/medication:")
    meds_df = pd.DataFrame(brief["medications"])
    if not meds_df.empty:
        meds_df["status"] = meds_df["flagged_hold"].map(lambda x: "HOLD FOR REVIEW" if x else "Active")
        st.dataframe(
            meds_df[["clinical_name", "clinical_regimen", "source_doc", "status"]],
            alt="Reconciled clinical medication list with regimen, source document, and review status",
            hide_index=True,
            column_config={
                "clinical_name": st.column_config.TextColumn("Medication"),
                "clinical_regimen": st.column_config.TextColumn("Regimen"),
                "source_doc": st.column_config.TextColumn("Source"),
                "status": st.column_config.TextColumn("Status"),
            },
        )

    col_sym, col_gaps = st.columns(2)
    with col_sym:
        with st.container(border=True, height="stretch", key="doc_sym_box"):
            st.subheader("Recent home symptoms", icon=":material/monitor_heart:")
            for s in brief["recent_symptoms"] or ["No symptoms logged."]:
                st.markdown(f"- {sanitize_markdown_text(str(s), 280)}")
            if brief.get("recent_vitals"):
                st.markdown("**Home vitals:**")
                for v in brief["recent_vitals"]:
                    st.caption(
                        f"• {sanitize_plain_text(str(v.get('timestamp', '')), 40)}: "
                        f"BP {sanitize_plain_text(str(v.get('bp') or '—'), 20)} | "
                        f"Sugar {sanitize_plain_text(str(v.get('sugar') or '—'), 20)} | "
                        f"Temp {sanitize_plain_text(str(v.get('temp') or '—'), 20)} | "
                        f"SpO2 {sanitize_plain_text(str(v.get('spo2') or '—'), 20)}"
                    )
    with col_gaps:
        with st.container(border=True, height="stretch", key="doc_gap_box"):
            st.subheader("Open care gaps", icon=":material/fact_check:")
            for g in brief["care_gaps"] or ["No open care gaps."]:
                st.markdown(f"- {sanitize_markdown_text(str(g), 280)}")

    with st.container(border=True, key="doc_questions_box"):
        st.subheader("Patient & caregiver questions for visit", icon=":material/forum:")
        for q in brief["patient_caregiver_questions"] or ["No questions submitted."]:
            st.markdown(f"- {sanitize_markdown_text(str(q), 300)}")

    st.subheader("Raw uploaded documents", icon=":material/folder_shared:")
    perms = patient.get("sharing_permissions") or {}
    if perms.get("share_raw_docs_with_doctor"):
        try:
            docs = authorized_read_raw_documents(
                {patient["patient_id"]: patient},
                patient["patient_id"],
                actor,
            )
            if not docs:
                st.caption("No uploaded documents on file in this session.")
            else:
                for doc_item in docs:
                    st.caption(
                        f"• {sanitize_plain_text(str(doc_item.get('timestamp', '')), 30)} — "
                        f"**{sanitize_plain_text(str(doc_item.get('document_type', 'record')), 40)}**: "
                        f"{mask_sensitive_identifiers(sanitize_plain_text(str(doc_item.get('summary', '')), 200))}"
                    )
        except PermissionError as err:
            st.warning(str(err), icon=":material/lock:")
    else:
        st.info(
            "Raw uploaded documents are withheld by patient privacy settings unless explicitly shared.",
            icon=":material/lock:",
        )

    st.subheader("Next-clinic QR handoff & export", icon=":material/qr_code_2:")
    compact_json, share_link = build_compact_handoff_payload(
        brief,
        session_id=str(st.session_state.get("careloop_session_id", "")),
        actor=actor,
        patient=patient,
    )
    qr_bytes = generate_handoff_qr_bytes(compact_json)
    md_text = format_handoff_markdown(brief, actor=actor, patient=patient)
    json_text = build_export_handoff_json(brief, actor=actor, patient=patient)

    qr_col, export_col = st.columns([1, 1.6])
    with qr_col:
        st.image(
            qr_bytes,
            caption="Session-bound QR (initials + risk + adherence only; expires in 30 min or session end)",
            alt=f"QR code encoding minimum-necessary CareLoop intake summary for {mask_person_initials(str(brief['patient_name']))}",
            width=220,
        )
    with export_col:
        st.markdown("**Opaque non-PHI handoff reference link (expires with session):**")
        st.code(share_link, language="text")
        with st.expander("Inspect compact QR payload JSON", on_change="rerun") as exp:
            if exp.open:
                st.code(compact_json, language="json")
        with st.container(horizontal=True):
            st.download_button(
                "Download brief (.md)",
                data=md_text,
                file_name="careloop_handoff_brief.md",
                mime="text/markdown",
                icon=":material/download:",
                type="primary",
            )
            st.download_button(
                "Download structured JSON",
                data=json_text,
                file_name="careloop_handoff_brief.json",
                mime="application/json",
                icon=":material/data_object:",
            )


def _render_review_drafts(patient: dict[str, Any], actor: ActorContext | None = None) -> None:
    if actor is not None:
        authorize_action(actor, patient, "review_ai_drafts")

    st.subheader("Clinician approval queue (human-in-the-loop)", icon=":material/approval:")
    drafts = patient.get("clinician_drafts", [])
    if not drafts:
        st.success("No AI-generated drafts pending review.", icon=":material/task_alt:")
        return

    for idx, draft in enumerate(drafts):
        status = draft.get("status", "pending_review")
        badge_map = {
            "pending_review": ("orange", ":material/pending_actions:", "Pending clinician review"),
            "approved": ("green", ":material/check_circle:", "Reviewed & approved by clinician"),
            "held": ("gray", ":material/pause_circle:", "Held / dismissed by clinician"),
        }
        b_color, b_icon, b_label = badge_map.get(status, ("blue", ":material/info:", status))

        with st.container(border=True, key=f"doc_draft_{draft['draft_id']}_{idx}"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(b_label, icon=b_icon, color=b_color)
                st.caption(f"Created: {draft.get('created_at', '')}")
            st.markdown(f"**{draft.get('title', '')}**")
            st.write(draft.get("draft_text", ""))

            note_val = st.text_input(
                "Clinician review note",
                value=draft.get("clinician_note", ""),
                max_chars=300,
                key=f"doc_note_{draft['draft_id']}_{idx}",
                placeholder="Document clinical decision or follow-up instruction...",
            )
            with st.container(horizontal=True):
                if st.button(
                    "Approve for visit note",
                    key=f"doc_approve_{draft['draft_id']}_{idx}",
                    type="primary",
                    icon=":material/check:",
                ):
                    authorized_review_draft(
                        {patient["patient_id"]: patient},
                        patient["patient_id"],
                        str(draft["draft_id"]),
                        "approved",
                        note_val,
                        actor,
                    )
                    commit_active_patient_to_session(st.session_state, patient)
                    st.toast("Draft approved by clinician.")
                    st.rerun()

                if st.button(
                    "Hold / dismiss",
                    key=f"doc_hold_{draft['draft_id']}_{idx}",
                    icon=":material/pause:",
                ):
                    authorized_review_draft(
                        {patient["patient_id"]: patient},
                        patient["patient_id"],
                        str(draft["draft_id"]),
                        "held",
                        note_val,
                        actor,
                    )
                    commit_active_patient_to_session(st.session_state, patient)
                    st.toast("Draft held.")
                    st.rerun()
