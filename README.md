# CareLoop: Agentic Recovery Guardian

> **Important Prototype & Safety Notice:** CareLoop is a hackathon prototype built for recovery coordination and demonstration only. **It is NOT a medical device** and **does NOT replace doctors, pharmacists, nurses, or emergency care.** CareLoop never diagnoses conditions, prescribes or alters doses, stops or starts medicines, or makes autonomous clinical decisions. In any medical emergency, call local emergency services (`108` / `112` / `911`) or visit the nearest hospital.

---

## Core Problem Statement

**After hospital discharge, fragmented records, complex medicines, and unclear instructions can make safe recovery difficult. Missed doses and unrecognized warning signs may lead to preventable complications.**

### Who is affected
- An elderly patient managing recovery alone
- A remote caregiver coordinating care from a distance
- A rural clinician without complete patient records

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
   python -m pip install -r requirements-dev.txt
   python -m pytest -v
   ```

---

## Security, Privacy & Production HTTPS Deployment

- **Server-Side Secrets & Zero Remote Retention:** Keep `GEMINI_API_KEY` on the server via `.env` or `.streamlit/secrets.toml` (`CARELOOP_ALLOW_BYOK=false` by default). Gemini Interactions API requests explicitly pass `store=False`, and users must consent before external cloud AI processing.
- **Upload & Prompt-Injection Hardening:** Uploads are bounded to `5 MB` / `25,000` text characters, checked by magic bytes, scrubbed of image EXIF/GPS metadata, scanned for active PDF objects (`/JavaScript`, `/Launch`, `/OpenAction`), isolated in untrusted boundary tags, and checked for prohibited clinical directives.
- **Role-Based Access Control (`core/authz.py`):** Demo switcher defaults to `CARELOOP_AUTH_MODE=demo_rbac` (scoping actions to the selected role's care-circle actor). Set `CARELOOP_AUTH_MODE=strict` in production with external OIDC (`st.login`) so role/patient switching is locked.
- **Encrypted Local State (`core/storage.py`):** Optional local persistence (`CARELOOP_ENABLE_LOCAL_PERSISTENCE=true`) stores AES-authenticated (`Fernet`) encrypted files outside the source tree with atomic writes and TTL expiry.
- **HTTPS & Security Headers:** Never expose Streamlit port `8501` directly to the internet. Terminate TLS 1.2/1.3 at a reverse proxy using [deploy/nginx.conf](deploy/nginx.conf) enforcing `Strict-Transport-Security`, `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Permissions-Policy`.

