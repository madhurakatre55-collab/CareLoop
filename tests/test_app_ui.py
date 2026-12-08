"""Streamlit AppTest end-to-end UI tests for CareLoop roles and multilingual switching."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_with_problem_statement_and_disclaimer() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    markdown_text = "\n".join(m.value for m in at.markdown)
    warning_text = "\n".join(w.value for w in at.warning)
    assert "CareLoop turns discharge chaos" in markdown_text
    assert "not a medical device" in warning_text.lower()


def test_role_switching_and_multilingual_ui() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    # Switch language to Hindi and Marathi
    at.segmented_control(key="lang").set_value("hi").run()
    assert not at.exception
    at.segmented_control(key="lang").set_value("mr").run()
    assert not at.exception
    at.segmented_control(key="lang").set_value("en").run()
    assert not at.exception

    # Switch across Patient -> Caregiver -> Doctor views
    at.sidebar.radio(key="active_role").set_value("Caregiver view").run()
    assert not at.exception

    at.sidebar.radio(key="active_role").set_value("Doctor view").run()
    assert not at.exception
    assert len(at.get("image")) >= 1  # QR code rendered


def test_patient_dose_confirmation_and_doctor_draft_review() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    # Confirm pending bedtime atorvastatin dose as patient
    at.button(key="pat_take_dose_ato_2200").click().run()
    assert not at.exception

    # Switch to Doctor view and approve first AI draft
    at.sidebar.radio(key="active_role").set_value("Doctor view").run()
    assert not at.exception
    at.segmented_control(key="doc_subnav_pat_ramesh_01").set_value("drafts").run()
    assert not at.exception
    at.button(key="doc_approve_drf_allergy_01_0").click().run()
    assert not at.exception
