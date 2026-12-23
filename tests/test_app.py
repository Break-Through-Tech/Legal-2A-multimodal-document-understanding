"""The web app's screen, driven without a browser, with a stand-in classifier and model."""

import io
import subprocess

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from legal2a import config, pipeline
from legal2a import extract as llm
from legal2a.review import CUT_OFF, NO_STRUCTURE

APP = str(config.ROOT / "app" / "streamlit_app.py")
GOOD = '{"title": "A better hinge", "number": "123"}'


@pytest.fixture
def screen(monkeypatch, page, fake_llm, clock):  # fake clock: a broken wait limit fails fast instead of sleeping
    """Upload one page that is classified as `document_type`; the model gives `reply`."""
    upload = io.BytesIO()
    page.save(upload, format="PNG")
    monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: upload)

    def show(document_type, reply=GOOD):
        result = dict(type=document_type, confidence=0.99, angle=90, needs_review=document_type == "Unknown")
        monkeypatch.setattr(pipeline, "predict", lambda image: result)
        monkeypatch.setattr(llm, "make_client", lambda **options: fake_llm(reply))
        return run_page("Review a page")

    return show


def run_page(name):
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["page"] = name
    app.run()
    assert not app.exception
    return app


def text(app):
    return " ".join(element.value for element in [*app.markdown, *app.caption])


def test_auto_shows_one_status_box(screen):
    app = screen("PATENT")
    assert [box.value for box in app.success] == ["AUTO"] and not app.error
    assert "rotation 90°" in text(app)


def test_unknown_has_no_rotation_and_no_extraction(screen):
    app = screen("Unknown")
    assert "rotation n/a" in text(app) and not app.json
    assert len(app.error) == 1 and "predicted Unknown" in app.error[0].value and not app.success


def test_free_form_is_labelled_unreliable(screen):
    app = screen("CHART")
    assert app.subheader[0].value == "CHART" and "Unreliable extraction" in text(app)
    assert len(app.error) == 1 and NO_STRUCTURE in app.error[0].value


def test_cut_off_needs_review(screen):
    app = screen("PAY_IN_SHEET", (GOOD, "length"))
    assert len(app.error) == 1 and CUT_OFF in app.error[0].value and not app.success


def test_rate_limit_is_one_sentence(screen):
    app = screen("PATENT", RuntimeError("Error code: 429 - Please try again in 12m1.5s."))
    assert [box.value for box in app.error] == ["NEEDS REVIEW\n\n- Rate limit reached, try again in about 13 minutes."]


def test_missing_classifier_says_what_to_run(monkeypatch, page):
    upload = io.BytesIO()
    page.save(upload, format="PNG")
    monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: upload)
    app = run_page("Review a page")
    assert "python -m legal2a classify" in app.error[0].value


def test_app_command_binds_to_localhost_and_turns_off_the_file_watcher(monkeypatch):
    from legal2a.__main__ import main as cli

    started = []
    monkeypatch.setattr(subprocess, "call", lambda command: started.append(command) or 0)
    assert cli(["app", "--server.port", "9000"]) == 0
    options = ["--server.address=127.0.0.1", "--server.fileWatcherType=none", "--server.port", "9000"]
    assert started[0][3:] == ["run", APP, *options]


def test_home_and_about_render_without_a_classifier():
    assert run_page("Home").button[0].label == "Review a page"
    assert run_page("About").warning
