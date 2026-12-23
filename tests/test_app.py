"""The web app's pages, driven without a browser, with a stand-in classifier and model."""

import io
import subprocess
from pathlib import Path

import limits
import pytest
import streamlit
from streamlit.testing.v1 import AppTest
from ui import field_tables, fields_html, flatten, pretty, steps_html

from legal2a import config, embed, pipeline
from legal2a import extract as llm
from legal2a.review import CUT_OFF, NO_STRUCTURE

APP = str(config.ROOT / "app" / "streamlit_app.py")
VIEWS = config.ROOT / "app" / "views"
GOOD = '{"title": "A better hinge", "number": "123"}'


class Upload(io.BytesIO):
    name = "scan.png"

    @property
    def size(self):
        return len(self.getbuffer())


def view(name, state=None):
    app = AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=30)
    for key, value in (state or {}).items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    return app


@pytest.fixture
def screen(monkeypatch, page, fake_llm, clock):  # fake clock: a broken wait limit fails fast instead of sleeping
    """Upload one page that is classified as `document_type`; the model gives `reply`."""
    streamlit.cache_resource.clear()
    upload = Upload()
    page.save(upload, format="PNG")
    monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: upload)
    monkeypatch.setattr(embed, "_load", lambda: None)  # no SigLIP download in tests
    monkeypatch.setattr(pipeline, "_classifier", lambda: None)

    def show(document_type, reply=GOOD, state=None):
        result = dict(type=document_type, confidence=0.99, angle=90, needs_review=document_type == "Unknown")
        monkeypatch.setattr(pipeline, "predict", lambda image: result)
        monkeypatch.setattr(llm, "make_client", lambda **options: fake_llm(reply))
        return view("review", state)

    return show


def text(app):
    return " ".join(element.value for element in [*app.markdown, *app.caption])


def test_auto_shows_one_status_box(screen):
    app = screen("PATENT")
    assert [box.value for box in app.success] == ["AUTO"] and not app.error
    assert "rotation 90°" in text(app)
    assert app.json and "Extracted fields" in [header.value for header in app.subheader]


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


def test_session_cap_stops_the_model_call_and_says_why(screen, monkeypatch):
    monkeypatch.setattr(limits, "SESSION_CAP", 0)
    app = screen("PATENT")
    assert len(app.error) == 1 and "Session limit reached" in app.error[0].value and not app.success


def test_daily_cap_stops_the_model_call_and_says_why(screen, monkeypatch):
    monkeypatch.setattr(limits, "DAILY_CAP", 0)
    app = screen("PATENT")
    assert len(app.error) == 1 and "daily extraction limit" in app.error[0].value


def test_a_rerun_does_not_call_the_model_again(screen, monkeypatch):
    calls = []
    real = llm.extract
    monkeypatch.setattr(llm, "extract", lambda *args, **kwargs: calls.append(1) or real(*args, **kwargs))
    app = screen("PATENT")
    app.run()
    assert len(calls) == 1 and app.session_state["extractions"] == 1
    assert len(app.session_state["history"]) == 1


def test_history_lists_the_review(screen):
    app = screen("PATENT")
    history = view("history", {"history": app.session_state["history"]})
    assert (
        history.dataframe[0].value.iloc[0]["Type"] == "PATENT"
        and history.dataframe[0].value.iloc[0]["Status"] == "AUTO"
    )


def test_empty_history_says_so():
    assert "Nothing reviewed yet" in view("history").info[0].value


def test_oversized_upload_is_refused(screen, monkeypatch):
    monkeypatch.setattr(limits, "MAX_UPLOAD_MB", 0)
    app = screen("PATENT")
    assert "larger than 0 MB" in app.error[0].value and not app.success


def test_unreadable_file_is_refused(monkeypatch):
    garbage = Upload(b"not an image")
    monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: garbage)
    assert "could not be read" in view("review").error[0].value


def test_review_page_warns_about_third_party_upload():
    assert "third-party" in view("review").warning[0].value


def test_missing_classifier_says_what_to_run(monkeypatch, page):
    streamlit.cache_resource.clear()
    upload = Upload()
    page.save(upload, format="PNG")
    monkeypatch.setattr(streamlit, "file_uploader", lambda *args, **kwargs: upload)
    monkeypatch.setattr(config, "CLASSIFIER", Path("/nonexistent/classifier.joblib"))
    assert "python -m legal2a classify" in view("review").error[0].value


def test_evaluation_shows_the_measured_numbers_and_the_partial_run_caveat():
    app = view("evaluation")
    page = " ".join(element.value for element in [*app.markdown, *app.warning])
    assert "0.893" in " ".join(card.value for card in app.get("html")) and "49 of 150" in page


def test_other_pages_render():
    assert view("about").title[0].value == "About"


def test_entrypoint_opens_on_home_with_the_navigation():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and any("Legal Document Intake" in card.value for card in app.get("html"))


def test_flatten_and_field_tables_handle_nesting():
    data = {
        "name": "A",
        "address": {"city": "X"},
        "tags": ["a", "b"],
        "items": [{"sku": "1", "price": None}, {"sku": "2"}],
    }
    assert ("address.city", "X") in flatten(data) and ("items[1].sku", "2") in flatten(data)
    singles, tables = field_tables(data)
    assert singles.Value.tolist() == ["A", "X", "a, b"] and list(tables) == ["items"] and len(tables["items"]) == 2


def test_pretty_names_are_readable_and_the_keys_stay_in_the_tooltip():
    assert (
        pretty("latestPatent.date") == "Latest patent · Date" and pretty("items[0].unit_price") == "Items · Unit price"
    )
    singles, tables = field_tables({"latestPatent": {"date": "9/1968"}})
    table = fields_html(singles, tables)
    assert "Latest patent · Date" in table and 'title="latestPatent.date"' in table


def test_model_output_cannot_inject_html():
    singles, tables = field_tables({"note": "<script>alert(1)</script>", "rows": [{"a": "<b>x</b>"}]})
    table = fields_html(singles, tables)
    assert "<script>" not in table and "<b>x</b>" not in table and "&lt;script&gt;" in table


def test_stepper_marks_done_active_and_skipped_steps():
    steps = steps_html(3, (2,))
    assert steps.count("step done") == 2 and steps.count("step active") == 1 and steps.count("step skipped") == 1


def test_app_command_binds_to_localhost_and_turns_off_the_file_watcher(monkeypatch):
    from legal2a.__main__ import main as cli

    started = []
    monkeypatch.setattr(subprocess, "call", lambda command: started.append(command) or 0)
    assert cli(["app", "--server.port", "9000"]) == 0
    options = ["--server.address=127.0.0.1", "--server.fileWatcherType=none", "--server.port", "9000"]
    assert started[0][3:] == ["run", APP, *options]
