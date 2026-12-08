# CareLoop: Agentic Recovery Guardian

> **Important Prototype & Safety Notice:** CareLoop is a hackathon prototype built for recovery coordination and demonstration only. **It is NOT a medical device** and **does NOT replace doctors, pharmacists, nurses, or emergency care.** CareLoop never diagnoses conditions, prescribes or alters doses, stops or starts medicines, or makes autonomous clinical decisions. In any medical emergency, call local emergency services (`108` / `112` / `911`) or visit the nearest hospital.

---

## Core Problem Statement

**After hospital discharge, patients and caregivers must understand fragmented medical records, complex prescriptions, and medical instructions without a reliable way to ensure that care is safely followed at home. Missed medicines, misunderstood instructions, delayed follow-ups, and unrecognized warning signs can lead to preventable complications and readmissions.**

**CareLoop turns discharge chaos into a guided, safe, and accountable recovery journey.**

---

## Closed-Loop Architecture

```text
Hospital discharge plan
  → Simple multilingual home actions (EN / HI / MR + voice read-aloud)
  → Medication adherence & symptom tracking
  → Transparent safety & care-gap detection
  → Prioritized in-app notification & clinician escalation drafts
  → Next-clinic Doctor Handoff Brief + QR summary
```

### Multi-Agent System (`agents/`)
- **Record Intelligence Agent (`agents/record_intelligence_agent.py`):** Extracts structured medications, allergies, follow-ups, and labs from PDFs, images, or text using the official `google-genai` SDK (`client.interactions.create`, `gemini-4-hydrogen`) with strict JSON schema output — plus an offline deterministic demo parser when no API key is configured.
- **Recovery Planner Agent (`agents/recovery_planner_agent.py`):** Translates clinical regimens into warm, jargon-free daily actions in English, Hindi, and Marathi, and builds spoken summaries for browser Web Speech playback.
- **Safety Sentinel Agent (`agents/safety_sentinel_agent.py`):** Cross-checks allergies, duplicate drug classes, drug-drug cautions, repeated symptoms, overdue critical doses, unbooked follow-ups, and missing lab reports using transparent rules in `data/safety_rules.json`.
- **Care Coordinator Agent (`agents/care_coordinator_agent.py`):** Routes prioritized notifications in the simulated in-app alert center, logs every decision in the **Recovery Agent Activity Feed**, prepares clinician review drafts, and updates the Doctor Handoff Brief.

### Three Role Experiences (`ui/`)
1. **Patient View:** Jargon-free recovery guide, one-tap dose confirmation, symptom check-in (with optional voice recording), record upload, EN/HI/MR language toggle, large-text mode, high-contrast mode, and voice read-aloud.
2. **Caregiver View:** Care-circle KPIs, medicine administration actions (`Given` / `Missed` / `Needs help`), adherence trend chart, care-gap resolution (mark follow-ups booked, upload missing labs), and doctor update notes.
3. **Doctor / Clinician Reviewer View:** Clinical terminology handoff brief, reconciled medication table, safety flags, human-in-the-loop AI draft approval queue, downloadable Markdown/JSON brief, and a scannable **QR code** handoff summary.

---

## Project Structure

```text
CareLoop/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── .streamlit/
│   └── config.toml
├── core/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── extraction.py
│   ├── timeline.py
│   ├── recovery_plan.py
│   ├── safety_engine.py
│   ├── adherence.py
│   ├── triage.py
│   ├── care_gaps.py
│   ├── notifications.py
│   ├── handoff.py
│   └── language.py
├── agents/
│   ├── __init__.py
│   ├── record_intelligence_agent.py
│   ├── recovery_planner_agent.py
│   ├── safety_sentinel_agent.py
│   └── care_coordinator_agent.py
├── data/
│   ├── demo_patients.json
│   ├── safety_rules.json
│   └── sample_documents.md
├── ui/
│   ├── __init__.py
│   ├── layout.py
│   ├── components.py
│   ├── patient_view.py
│   ├── caregiver_view.py
│   ├── doctor_view.py
│   └── styles.css
└── tests/
    ├── test_safety_engine.py
    ├── test_triage.py
    ├── test_care_gaps.py
    └── test_app_ui.py
```

---

## Quick Start

1. **Install dependencies** (Python 3.10+):
   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Optional — Enable live Gemini multimodal & JSON extraction:**
   Copy `.env.example` to `.env` and add your Gemini API key:
   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY=...
   ```
   *(CareLoop works out-of-the-box without an API key using built-in demo patients and offline structured extraction.)*

3. **Run the Streamlit app:**
   ```bash
   python -m streamlit run app.py
   ```

4. **Run the test suite:**
   ```bash
   python -m pytest -v
   ```
