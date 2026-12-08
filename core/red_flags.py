"""Rule-based symptom escalation tiers for the patient view."""

from __future__ import annotations

from typing import Any


EMERGENCY_NUMBERS = "108 / 112 / 911"


def escalate_red_flags(patient: dict[str, Any], rules: dict[str, Any]) -> dict[str, str]:
    """Return a transparent three-tier escalation from configured red/yellow symptom rules."""
    red_flags = set(rules.get("symptom_red_flags", []))
    yellow_flags = set(rules.get("symptom_yellow_flags", []))
    threshold = int(rules.get("thresholds", {}).get("repeated_yellow_symptom_count", 2))

    symptom_logs = patient.get("symptom_logs", [])
    red_hits = [str(s.get("code", "")) for s in symptom_logs if str(s.get("code", "")) in red_flags]
    yellow_hits = [str(s.get("code", "")) for s in symptom_logs if str(s.get("code", "")) in yellow_flags]

    missed = [d for d in patient.get("dose_schedule", []) if d.get("status") in {"missed", "needs_help"}]

    if red_hits:
        tier = "Emergency now"
        reason = "A rule-based red-flag symptom was recorded."
    elif len(set(yellow_hits)) >= threshold:
        tier = "Call doctor today"
        reason = "Repeated rule-based yellow-flag symptoms were recorded."
    elif yellow_hits or missed:
        tier = "Call doctor within 24h"
        reason = "A yellow-flag symptom or missed dose needs human review."
    else:
        tier = "Call doctor within 24h"
        reason = "No emergency pattern was detected; contact your doctor if symptoms persist."

    return {
        "tier": tier,
        "reason": reason,
        "emergency_numbers": EMERGENCY_NUMBERS,
    }
