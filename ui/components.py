"""Reusable accessible UI components, CCv2 voice read-aloud helper, and activity feeds."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from agents import AgentActivityEntry
from core.care_gaps import CareGap
from core.language import t
from core.notifications import NotificationItem
from core.session_state import (
    commit_active_patient_to_session,
    set_validated_session_value,
    validate_notifications_state,
)
from core.triage import TriageResult
from core.validation import (
    mask_sensitive_identifiers,
    sanitize_markdown_text,
    sanitize_plain_text,
)

# Streamlit CCv2 Voice Read-Aloud Component (replaces legacy HTML iframe embeds)
_VOICE_HTML = """
<div class="voice-box" role="region" aria-label="Voice read-aloud controls">
  <div class="voice-row">
    <button id="playBtn" type="button" class="voice-btn primary" aria-label="Listen to recovery plan">
      <span aria-hidden="true">🔊</span>
      <span id="playText">Listen</span>
    </button>
    <button id="stopBtn" type="button" class="voice-btn secondary" aria-label="Stop voice playback">
      <span aria-hidden="true">⏹</span>
      <span id="stopText">Stop</span>
    </button>
    <span id="voiceStatus" class="voice-status" role="status" aria-live="polite"></span>
  </div>
</div>
"""

_VOICE_CSS = """
.voice-box {
  font-family: var(--st-font, system-ui, sans-serif);
  padding: 0.25rem 0;
}
.voice-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  align-items: center;
}
.voice-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.5rem 0.95rem;
  border-radius: 0.5rem;
  font-size: 0.95rem;
  font-weight: 600;
  cursor: pointer;
  border: 1px solid var(--st-border-color, #CBD5E1);
}
.voice-btn.primary {
  background: var(--st-primary-color, #0F6B75);
  color: #FFFFFF;
  border-color: var(--st-primary-color, #0F6B75);
}
.voice-btn.secondary {
  background: var(--st-secondary-background-color, #EDF4F6);
  color: var(--st-text-color, #102A43);
}
.voice-btn:focus-visible {
  outline: 3px solid #0F6B75;
  outline-offset: 2px;
}
.voice-status {
  font-size: 0.85rem;
  color: var(--st-text-color, #334E68);
}
"""

_VOICE_JS = """
export default function (component) {
  const { data, parentElement } = component;
  const playBtn = parentElement.querySelector("#playBtn");
  const stopBtn = parentElement.querySelector("#stopBtn");
  const playText = parentElement.querySelector("#playText");
  const stopText = parentElement.querySelector("#stopText");
  const statusEl = parentElement.querySelector("#voiceStatus");
  if (!playBtn || !stopBtn) return;

  playText.textContent = (data && data.playLabel) || "Listen";
  stopText.textContent = (data && data.stopLabel) || "Stop";
  playBtn.setAttribute("aria-label", playText.textContent);
  stopBtn.setAttribute("aria-label", stopText.textContent);

  const speechText = (data && data.text) || "";
  const langMap = { en: "en-IN", hi: "hi-IN", mr: "mr-IN" };
  const langTag = langMap[(data && data.lang) || "en"] || "en-IN";

  playBtn.onclick = () => {
    if (!("speechSynthesis" in window)) {
      statusEl.textContent = "Browser voice synthesis is unavailable here; text plan is displayed below.";
      return;
    }
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(speechText);
    utter.lang = langTag;
    utter.rate = 0.95;
    const voices = window.speechSynthesis.getVoices();
    const match = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(langTag.slice(0, 2)));
    if (match) utter.voice = match;
    utter.onstart = () => { statusEl.textContent = "Speaking recovery plan..."; };
    utter.onend = () => { statusEl.textContent = "Finished reading."; };
    utter.onerror = () => { statusEl.textContent = "Voice playback unavailable on this device."; };
    window.speechSynthesis.speak(utter);
  };

  stopBtn.onclick = () => {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    statusEl.textContent = "Stopped.";
  };
}
"""

_VOICE_COMPONENT = st.components.v2.component(
    "careloop_voice_reader",
    html=_VOICE_HTML,
    css=_VOICE_CSS,
    js=_VOICE_JS,
)


def render_voice_reader(
    spoken_text: str,
    play_label: str,
    stop_label: str,
    lang: str = "en",
    key: str = "voice_reader",
) -> None:
    """Render an accessible browser speech synthesis control using Streamlit CCv2."""
    safe_spoken = mask_sensitive_identifiers(sanitize_plain_text(spoken_text, max_len=1000))
    _VOICE_COMPONENT(
        data={
            "text": safe_spoken,
            "playLabel": sanitize_plain_text(play_label, max_len=80),
            "stopLabel": sanitize_plain_text(stop_label, max_len=80),
            "lang": lang,
        },
        key=key,
    )


def render_risk_banner(triage: TriageResult, lang: str = "en") -> None:
    """Render risk level banner pairing icon + color + clear text (never color alone)."""
    reason_text = " ".join(triage.reasons)
    if triage.risk_level == "red":
        st.error(
            f"{reason_text}\n\n{triage.recommended_human_action}",
            title=t("risk_red", lang),
            icon=":material/emergency:",
        )
    elif triage.risk_level == "yellow":
        st.warning(
            f"{reason_text}\n\n{triage.recommended_human_action}",
            title=t("risk_yellow", lang),
            icon=":material/warning:",
        )
    else:
        st.success(
            f"{reason_text} {triage.recommended_human_action}",
            title=t("risk_green", lang),
            icon=":material/check_circle:",
        )


def render_activity_feed(feed: list[AgentActivityEntry], lang: str = "en") -> None:
    """Render the transparent Recovery Agent Activity Feed explaining every agent action."""
    st.subheader(t("nav_activity", lang), icon=":material/smart_toy:")
    st.caption(
        "Every automated check shows which agent acted, what data triggered it, and why human review is requested."
    )
    if not feed:
        st.caption("No agent activity recorded yet.")
        return

    badge_map = {
        "urgent": ("red", ":material/error:", "Urgent"),
        "warning": ("orange", ":material/warning:", "Caution"),
        "success": ("green", ":material/check_circle:", "Updated"),
        "info": ("blue", ":material/info:", "Info"),
    }
    for idx, entry in enumerate(feed):
        color, icon, label = badge_map.get(entry.severity, ("gray", ":material/info:", "Info"))
        with st.container(border=True, key=f"activity_card_{idx}_{entry.entry_id[:20]}"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{label} · {sanitize_plain_text(entry.agent_name, 60)}", icon=icon, color=color)
                st.caption(sanitize_plain_text(entry.timestamp, 40))
            st.markdown(f"**{mask_sensitive_identifiers(sanitize_markdown_text(entry.action_title, 220))}**")
            st.write(mask_sensitive_identifiers(sanitize_markdown_text(entry.reasoning, 400)))
            if entry.evidence:
                safe_ev = [mask_sensitive_identifiers(sanitize_markdown_text(str(item), 180)) for item in entry.evidence]
                st.caption("Evidence: " + " | ".join(safe_ev))


def render_notification_center(
    notifications: list[NotificationItem],
    role_filter_default: str = "All",
    lang: str = "en",
) -> None:
    """Render the simulated in-app notification center with acknowledgement controls."""
    st.subheader(t("nav_notifications", lang), icon=":material/notifications_active:")
    st.info(
        "Simulated in-app alert center for prototype testing. No real SMS, WhatsApp, or email messages are sent.",
        title="Simulated notification center",
        icon=":material/notifications_none:",
    )

    filter_choice = st.segmented_control(
        "Filter alerts by recipient",
        options=["All", "Patient", "Caregiver", "Doctor"],
        default=role_filter_default if role_filter_default in {"All", "Patient", "Caregiver", "Doctor"} else "All",
        key="notif_role_filter",
    )
    active_filter = (filter_choice or "All").lower()
    visible = [
        n for n in notifications if active_filter == "all" or n.recipient_role.lower() == active_filter
    ]

    if not visible:
        st.caption("No notifications for this filter.")
        return

    notifs_state = validate_notifications_state(st.session_state.get("careloop_notifications"))
    acked_list: list[str] = list(notifs_state["acked_ids"])
    for idx, notif in enumerate(visible):
        prio_color = {"urgent": "red", "high": "orange", "medium": "yellow", "info": "gray"}.get(
            notif.priority, "gray"
        )
        prio_icon = {
            "urgent": ":material/emergency:",
            "high": ":material/warning:",
            "medium": ":material/schedule:",
            "info": ":material/info:",
        }.get(notif.priority, ":material/info:")

        with st.container(border=True, key=f"notif_card_{idx}_{notif.notif_id[:24]}"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{notif.priority.upper()} -> {notif.recipient_role.title()}", icon=prio_icon, color=prio_color)
                if notif.acknowledged:
                    st.badge("Acknowledged", icon=":material/done:", color="green")
                st.caption(notif.created_at)
            st.markdown(f"**{mask_sensitive_identifiers(sanitize_markdown_text(notif.title, 180))}**")
            st.write(mask_sensitive_identifiers(sanitize_markdown_text(notif.message, 320)))
            st.caption(
                f"Trigger reason: {mask_sensitive_identifiers(sanitize_plain_text(notif.reason, 220))} · {notif.channel_note}"
            )
            if not notif.acknowledged:
                if st.button(
                    "Acknowledge alert",
                    key=f"ack_{notif.notif_id}_{idx}",
                    icon=":material/check:",
                ):
                    if notif.notif_id not in acked_list:
                        acked_list.append(notif.notif_id)
                    set_validated_session_value(
                        st.session_state,
                        "careloop_notifications",
                        {"items": notifs_state["items"], "acked_ids": acked_list},
                    )
                    st.rerun()


def render_timeline_section(timeline_events: list[dict[str, Any]], lang: str = "en") -> None:
    """Render the longitudinal recovery timeline table and structured entries."""
    st.subheader(t("nav_timeline", lang), icon=":material/timeline:")
    if not timeline_events:
        st.caption("No recovery timeline events logged yet.")
        return

    masked_rows = [
        {
            "timestamp": ev.get("timestamp", ""),
            "category": ev.get("category", ""),
            "title": mask_sensitive_identifiers(sanitize_plain_text(str(ev.get("title", "")), 160)),
            "detail": mask_sensitive_identifiers(sanitize_plain_text(str(ev.get("detail", "")), 300)),
        }
        for ev in timeline_events
    ]
    df = pd.DataFrame(masked_rows)
    st.dataframe(
        df,
        alt="Chronological longitudinal recovery timeline of discharge, documents, doses, and symptoms",
        hide_index=True,
        column_config={
            "timestamp": st.column_config.TextColumn("Time", width="medium"),
            "category": st.column_config.TextColumn("Event type", width="small"),
            "title": st.column_config.TextColumn("Summary", width="medium"),
            "detail": st.column_config.TextColumn("Details", width="large"),
        },
    )


def render_care_gaps_list(
    care_gaps: list[CareGap],
    patient: dict[str, Any],
    allow_booking_action: bool = True,
    lang: str = "en",
) -> None:
    """Render detected care gaps with clear ownership and action checklists."""
    st.subheader(t("care_gaps_heading", lang), icon=":material/fact_check:")
    if not care_gaps:
        st.success("No open care gaps detected right now.", icon=":material/task_alt:")
        return

    for idx, gap in enumerate(care_gaps):
        color = "red" if gap.priority == "high" else "orange"
        icon = ":material/priority_high:" if gap.priority == "high" else ":material/schedule:"
        with st.container(border=True, key=f"gap_card_{idx}_{gap.gap_id[:20]}"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{gap.priority.upper()} · Owner: {gap.owner.title()}", icon=icon, color=color)
            st.markdown(f"**{gap.title}**")
            st.write(gap.detail)
            for item in gap.action_checklist:
                st.markdown(f"- {item}")

            if allow_booking_action and gap.gap_type == "unbooked_followup":
                fu_id = gap.gap_id.replace("gap_fu_", "")
                if st.button(
                    "Mark follow-up appointment booked",
                    key=f"book_fu_{fu_id}_{idx}",
                    icon=":material/event_available:",
                    type="primary",
                ):
                    for fu in patient.get("followups", []):
                        if fu.get("followup_id") == fu_id:
                            fu["booked"] = True
                            patient.setdefault("timeline_events", []).append(
                                {
                                    "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                                    "category": "followup",
                                    "title": f"Follow-up booked: {fu.get('specialty')}",
                                    "detail": f"Appointment confirmed for {fu.get('due_date')}.",
                                }
                            )
                            commit_active_patient_to_session(st.session_state, patient)
                            st.toast("Follow-up marked as booked!")
                            st.rerun()


def render_adherence_chart(patient: dict[str, Any], key_suffix: str = "main") -> None:
    """Render daily adherence trend chart using ECharts with accessible alt description."""
    history = patient.get("adherence_history", [])
    if not history:
        st.caption("Adherence trend will appear once doses are scheduled.")
        return

    df = pd.DataFrame(history)
    latest_pct = df["adherence_pct"].iloc[-1]
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
            "series": [
                {
                    "type": "bar",
                    "name": "Confirmed doses (%)",
                    "encode": {"x": "day", "y": "adherence_pct"},
                    "itemStyle": {"color": "#0F6B75"},
                }
            ],
        },
        key=f"adherence_chart_{key_suffix}_{patient.get('patient_id')}",
        height=240,
        alt=f"Daily medication adherence percentages across recovery days, currently {latest_pct}%",
    )
