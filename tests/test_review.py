"""The rule that sends a page to a person."""

import pytest

from legal2a import config
from legal2a.review import CUT_OFF, NO_STRUCTURE, UNREADABLE, review_reasons

FULL = dict(filled=1.0, truncated=False, unreadable=False)


def prediction(document_type="PATENT", needs_review=False):
    return dict(type=document_type, needs_review=needs_review)


def test_confident_full_page_is_auto():
    assert review_reasons(prediction(), FULL) == []


def test_unknown_goes_to_review_once():
    assert review_reasons(prediction("Unknown", needs_review=True)) == ["predicted Unknown"]


def test_low_confidence():
    assert review_reasons(prediction(needs_review=True), FULL) == ["low confidence"]


@pytest.mark.parametrize(("filled", "reasons"), [(0.0, ["extraction empty"]), (0.29, ["extraction empty"]), (0.30, [])])
def test_mostly_empty_extraction(filled, reasons):
    assert review_reasons(prediction(), dict(FULL, filled=filled)) == reasons


@pytest.mark.parametrize("document_type", ["CHART", "NUTRITION"])
def test_free_form_class_always_goes_to_review(document_type):
    assert review_reasons(prediction(document_type), FULL) == [NO_STRUCTURE]


def test_every_reason_is_listed():
    extraction = dict(filled=0.0, truncated=True, unreadable=True)
    reasons = review_reasons(prediction("CHART", needs_review=True), extraction)
    assert reasons == ["low confidence", NO_STRUCTURE, CUT_OFF, UNREADABLE, "extraction empty"]


def test_missing_free_form_list_says_what_to_run():
    (config.SCHEMAS_DIR / "_freeform.json").unlink()
    with pytest.raises(config.SetupError, match="build-schemas"):
        review_reasons(prediction())
