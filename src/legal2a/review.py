"""The rule that decides whether a page is handled automatically or sent to a person."""

import json

from legal2a import config

CUT_OFF = "output cut off - table may be incomplete"
UNREADABLE = "model answer could not be read"
INVALID = "answer does not fit the schema"
NO_STRUCTURE = "no fixed structure for this document type"


def freeform_classes() -> set[str]:
    """Classes whose pages share too few fields for a fixed schema (listed by the schema builder)."""
    path = config.require(config.SCHEMAS_DIR / "_freeform.json", "Run: python -m legal2a build-schemas")
    return set(json.loads(path.read_text()))


def review_reasons(prediction: dict, extraction: dict | None = None) -> list[str]:
    """Why a person must look at a page (empty list = AUTO).

    prediction comes from pipeline.predict, extraction from extract.extract (None if nothing was extracted).
    """
    if prediction["type"] == "Unknown":
        reasons = ["predicted Unknown"]
    else:
        reasons = ["low confidence"] if prediction["needs_review"] else []
    if prediction["type"] in freeform_classes():
        reasons.append(NO_STRUCTURE)
    if extraction:
        if extraction.get("truncated"):
            reasons.append(CUT_OFF)
        if extraction.get("unreadable"):
            reasons.append(UNREADABLE)
        elif extraction.get("valid") is False:  # readable, but still wrong after the retry
            reasons.append(INVALID)
        if extraction["filled"] < config.EMPTY_BELOW:
            reasons.append("extraction empty")
    return reasons
