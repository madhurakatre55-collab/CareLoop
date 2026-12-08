"""Recovery Planner Agent: translates clinical discharge items into simple daily home actions."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from agents import AgentActivityEntry
from core.language import pick_localized, t


class RecoveryPlannerAgent:
    """Formats medicine schedules, plain-language guides, and spoken recovery summaries."""

    agent_name = "Recovery Planner Agent"

    def build_spoken_summary(self, patient: dict[str, Any], lang: str = "en") -> str:
        """Create a warm, clear spoken readout of today's plan for Web Speech voice playback."""
        name = patient.get("name", "Patient")
        condition = pick_localized(patient.get("primary_condition_plain", ""), lang)
        meds = patient.get("medications", [])
        schedule = patient.get("dose_schedule", [])
        pending_count = sum(1 for d in schedule if d.get("status") in {"pending", "missed"})

        if lang == "hi":
            lines = [
                f"नमस्ते {name}। यह आपका आज का केयरलूप रिकवरी प्लान है।",
                f"स्थिति: {condition}",
                f"आज आपकी कुल {len(meds)} दवाइयाँ सूचीबद्ध हैं, जिनमें से {pending_count} खुराक अभी बाकी या छूटी हुई है।",
            ]
        elif lang == "mr":
            lines = [
                f"नमस्कार {name}. हा तुमचा आजचा केअर लूप रिकव्हरी प्लॅन आहे.",
                f"स्थिती: {condition}",
                f"आज एकूण {len(meds)} औषधे नोंदवलेली आहेत, त्यापैकी {pending_count} डोस अद्याप बाकी किंवा चुकलेले आहेत.",
            ]
        else:
            lines = [
                f"Hello {name}. Here is your CareLoop recovery plan for today.",
                f"Focus: {condition}",
                f"You have {len(meds)} medicines on your chart, with {pending_count} dose or doses still due or overdue today.",
            ]

        for med in meds:
            if med.get("flagged_hold"):
                if lang == "hi":
                    lines.append(f"सावधान: {med['clinical_name']} डॉक्टर की जांच तक रोकी गई है।")
                elif lang == "mr":
                    lines.append(f"सावधान: {med['clinical_name']} डॉक्टरांच्या तपासणीपर्यंत थांबवले आहे.")
                else:
                    lines.append(f"Hold for review: {med['clinical_name']}. Check with your doctor before taking.")
            else:
                lines.append(pick_localized(med.get("plain_schedule", ""), lang))

        if lang == "hi":
            lines.append("सूचना: यह एक सहायक उपकरण है, डॉक्टर या आपातकालीन सेवा का विकल्प नहीं।")
        elif lang == "mr":
            lines.append("सूचना: हे केवळ सहाय्यक साधन आहे, डॉक्टर किंवा आपत्कालीन सेवेचा पर्याय नाही.")
        else:
            lines.append("Reminder: CareLoop is a recovery guide, not a doctor. Call 108 or 112 in an emergency.")

        return " ".join(lines)

    def summarize_plan_status(self, patient: dict[str, Any], lang: str = "en") -> AgentActivityEntry:
        """Produce a transparent planner log entry summarizing active instructions."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        med_count = len(patient.get("medications", []))
        fu_count = len(patient.get("followups", []))
        warn_count = len(pick_localized(patient.get("warning_signs", []), lang) or [])
        return AgentActivityEntry(
            entry_id=f"act_plan_{patient.get('patient_id')}_{now_str}",
            timestamp=now_str,
            agent_name=self.agent_name,
            action_title=f"Daily recovery plan organized ({med_count} medicines, {fu_count} follow-ups)",
            reasoning=(
                f"Converted clinical instructions into plain-language guidance in {t('sidebar_language', lang)} "
                f"with {warn_count} warning signs and meal/activity reminders."
            ),
            severity="info",
            evidence=[f"Patient: {patient.get('name')}", f"Hospital: {patient.get('hospital_name')}"],
        )
