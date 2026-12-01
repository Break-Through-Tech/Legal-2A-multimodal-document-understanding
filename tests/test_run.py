"""The batch run and the extraction test, with a made-up dataset and a stand-in model."""

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from legal2a import batch, config, evaluate
from legal2a import extract as llm
from legal2a.review import CUT_OFF, NO_STRUCTURE

TYPES = ["PATENT", "CHART", "Unknown", "PATENT", "PATENT"]
GOOD = '{"title": "A better hinge", "number": "123"}'


@pytest.fixture
def dataset(monkeypatch):
    """Five test pages; the stand-in classifier reads each page's type from the image."""
    pd.DataFrame(dict(id=range(5), split="test", label=TYPES)).to_csv(config.EMBEDDINGS_DIR / "split.csv", index=False)
    pages = []
    for document_type in TYPES:
        image = Image.new("RGB", (40, 40), "white")
        image.info["type"] = document_type
        pages.append(dict(image=image, true_json_output='{"title": "A better hinge", "number": "999"}'))

    def predict(image):
        document_type = image.info["type"]
        return dict(type=document_type, confidence=0.99, angle=0, needs_review=document_type == "Unknown")

    monkeypatch.setattr(batch, "load_benchmark", lambda *columns: pages)
    monkeypatch.setattr(evaluate, "load_benchmark", lambda *columns: pages)
    monkeypatch.setattr(batch, "predict", predict)


@pytest.fixture
def model(monkeypatch, fake_llm):
    """Choose what the stand-in model replies; returns the client so calls can be counted."""

    def use(*replies):
        client = fake_llm(*replies)
        monkeypatch.setattr(llm, "make_client", lambda **options: client)
        return client

    return use


def run(*args):
    batch.main(list(args))
    return pd.read_csv(config.RESULTS)


def test_one_row_per_page_with_review_reasons(dataset, model, capsys):
    client = model(GOOD)
    table = run()
    assert table.id.tolist() == [0, 1, 2, 3, 4]
    assert table.review_reason.fillna("").tolist() == ["", NO_STRUCTURE, "predicted Unknown", "", ""]
    assert table.needs_review.tolist() == [False, True, True, False, False]
    assert len(client.requests) == 4  # Unknown is never sent to the model
    assert table.field_accuracy[0] == 0.5
    assert "sent to review          : 40.0% (2/5)" in capsys.readouterr().out


def test_resume_skips_finished_pages(dataset, model):
    client = model(GOOD)
    assert len(run("--limit", "2")) == 2
    table = run("--limit", "2")  # the limit counts new pages only
    assert table.id.tolist() == [0, 1, 2, 3] and len(client.requests) == 3
    assert len(run()) == 5 and len(run()) == 5


def test_cut_off_page_needs_review(dataset, model):
    model((GOOD, "length"))
    table = run("--limit", "1")
    assert table.review_reason[0] == CUT_OFF and bool(table.needs_review[0])


def test_empty_extraction_needs_review(dataset, model):
    model('{"title": null, "number": null}')
    assert run("--limit", "1").review_reason[0] == "extraction empty"


def test_failed_call_does_not_stop_the_run(dataset, model):
    model(ValueError("boom"))
    table = run("--limit", "2")
    assert len(table) == 2 and table.review_reason[0] == "extraction empty" and not table.json_valid[0]


def test_rate_limited_page_is_left_for_the_next_run(dataset, model, clock, capsys):
    model(RuntimeError("Error code: 429"))
    batch.main(["--limit", "1"])
    assert not Path(config.RESULTS).exists() and "not saved" in capsys.readouterr().out
    model(GOOD, *[RuntimeError("Error code: 429")] * 6, GOOD)  # the second page stays limited for all 6 tries
    assert run("--limit", "4").id.tolist() == [0, 2, 3]
    model(GOOD)
    assert sorted(run().id) == [0, 1, 2, 3, 4]


def test_no_extract_needs_no_api_key(dataset, capsys):
    table = run("--no-extract")
    assert table.json_valid.isna().all() and "no extraction run" in capsys.readouterr().out


def test_extraction_test_leaves_free_form_out_of_the_overall_score(dataset, model, capsys):
    model(GOOD)
    split = pd.read_csv(config.EMBEDDINGS_DIR / "split.csv").assign(split="val")
    split.to_csv(config.EMBEDDINGS_DIR / "split.csv", index=False)
    evaluate.main(["--per-class", "1"])
    out = capsys.readouterr().out
    assert pd.read_csv(config.EXTRACTION_TEST).cls.tolist() == ["CHART", "PATENT"]  # Unknown is skipped
    assert "not scored): ['CHART', 'NUTRITION']" in out and "accuracy on schema fields 0.50" in out
