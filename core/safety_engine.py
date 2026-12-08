"""Transparent rule-based medication and allergy safety checking engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SafetyAlert:
    """Structured safety finding requiring human clinical or pharmacist review."""

    alert_id: str
    rule_id: str
    severity: str  # "high" | "medium"
    category: str  # "allergy_conflict" | "duplicate_therapy" | "drug_interaction"
    title: str
    explanation: str
    conflicting_items: list[str] = field(default_factory=list)
    recommended_action: str = ""
    requires_human_review: bool = True


def _normalize(text: str) -> str:
    return (text or "").strip().lower()


def _resolve_drug_class(med: dict[str, Any], drug_classes: dict[str, list[str]]) -> str:
    explicit = _normalize(med.get("drug_class", ""))
    if explicit and explicit != "other":
        return explicit
    name = _normalize(med.get("clinical_name", ""))
    for class_name, members in drug_classes.items():
        if any(m in name for m in members):
            return class_name
    return "other"


def evaluate_medication_safety(patient: dict[str, Any], rules: dict[str, Any]) -> list[SafetyAlert]:
    """Compare patient allergies and active medications against transparent safety rules."""
    alerts: list[SafetyAlert] = []
    allergies = patient.get("allergies", [])
    medications = patient.get("medications", [])

    # 1. Allergy cross-reactivity checks
    allergy_texts = [_normalize(a.get("allergen", "")) for a in allergies]
    for allergy_rule in rules.get("allergy_rules", []):
        aliases = [_normalize(x) for x in allergy_rule.get("aliases", [])]
        matched_allergen = next(
            (a_text for a_text in allergy_texts if any(alias in a_text for alias in aliases)),
            None,
        )
        if not matched_allergen:
            continue

        for med in medications:
            med_name = med.get("clinical_name", "")
            med_lower = _normalize(med_name)
            med_class = _normalize(med.get("drug_class", ""))
            conflicting_terms = [_normalize(d) for d in allergy_rule.get("conflicting_drugs", [])]
            if any(term in med_lower for term in conflicting_terms) or (
                allergy_rule.get("allergen") == "penicillin" and "penicillin" in med_class
            ):
                alerts.append(
                    SafetyAlert(
                        alert_id=f"alrt_{allergy_rule['rule_id']}_{med.get('med_id', med_lower)}",
                        rule_id=allergy_rule["rule_id"],
                        severity=allergy_rule.get("severity", "high"),
                        category="allergy_conflict",
                        title=allergy_rule["title"],
                        explanation=(
                            f"Recorded allergy '{matched_allergen}' conflicts with '{med_name}' "
                            f"(from {med.get('source_doc', 'prescription')})."
                        ),
                        conflicting_items=[matched_allergen, med_name],
                        recommended_action=allergy_rule.get(
                            "recommended_action",
                            "Hold for immediate doctor or pharmacist review before taking.",
                        ),
                    )
                )

    # 2. Duplicate therapy / drug-class overlap checks
    drug_classes = rules.get("drug_classes", {})
    by_class: dict[str, list[dict[str, Any]]] = {}
    for med in medications:
        dclass = _resolve_drug_class(med, drug_classes)
        if dclass == "other":
            continue
        by_class.setdefault(dclass, []).append(med)

    for dclass, group in by_class.items():
        # Post-stent dual antiplatelet therapy (Aspirin + Clopidogrel) is an intentional clinical pair
        # unless >2 antiplatelets or exact duplicate molecule is listed.
        if dclass == "antiplatelet":
            unique_names = {_normalize(m.get("clinical_name", "")).split()[0] for m in group}
            if len(group) == len(unique_names) and len(group) <= 2:
                continue

        if len(group) > 1:
            names = [m.get("clinical_name", "Unknown") for m in group]
            alerts.append(
                SafetyAlert(
                    alert_id=f"dup_{dclass}",
                    rule_id=f"DUPLICATE_{dclass.upper()}",
                    severity="medium",
                    category="duplicate_therapy",
                    title=f"Potential duplicate {dclass.replace('_', ' ')} therapy",
                    explanation=(
                        f"Multiple medicines in the same class ({dclass.replace('_', ' ')}) were found: "
                        + ", ".join(names)
                        + "."
                    ),
                    conflicting_items=names,
                    recommended_action=(
                        "Do not double-dose or stop medicines yourself. Confirm with your prescribing doctor or pharmacist."
                    ),
                )
            )

    # 3. Cross-class drug interaction checks (e.g., NSAID + anticoagulant/antiplatelet)
    for ix in rules.get("interaction_rules", []):
        ca = ix.get("class_a", "")
        cb = ix.get("class_b", "")
        if ca in by_class and cb in by_class:
            names_a = [m.get("clinical_name", "") for m in by_class[ca]]
            names_b = [m.get("clinical_name", "") for m in by_class[cb]]
            alerts.append(
                SafetyAlert(
                    alert_id=f"ix_{ix['rule_id']}",
                    rule_id=ix["rule_id"],
                    severity=ix.get("severity", "medium"),
                    category="drug_interaction",
                    title=ix["title"],
                    explanation=f"{ix['description']} Active items: {', '.join(names_a + names_b)}.",
                    conflicting_items=names_a + names_b,
                    recommended_action=ix.get("recommended_action", "Confirm with your doctor."),
                )
            )

    return alerts
