# Frontend Audit

- No `unsafe_allow_html` usage was found in `ui/`.
- `st.html` is used only for static CSS and the CareLoop top/navigation shell.
- User and document text is sanitized or masked before markdown rendering.
- Remaining hardcoded English bypasses translation in some existing symptom, patient, and clinician labels.
- Added rule-based panels use existing role and session flows; no dynamic HTML is rendered.
- Red-flag, pre-visit, and teach-back text is not sent to a cloud LLM.
- Emergency guidance is required to retain `108 / 112 / 911`.
- Upload consent and `store=False` behavior are unchanged.
