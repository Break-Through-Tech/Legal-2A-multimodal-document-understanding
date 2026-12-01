"""Schema building: keep the most common fields, fall back to a minimum, and spot free-form classes."""

import json

import pytest

from legal2a import config, schemas


def doc(*fields):
    return {"type": "object", "properties": {name: {"type": "string"} for name in fields}}


def test_keeps_fields_found_in_enough_pages():
    pages = [doc("title", "date", "rare"), doc("title", "date"), doc("title"), doc("title")]
    schema, share = schemas.build(pages, min_freq=0.5)
    assert set(schema["properties"]) == {"title", "date"}
    assert share == {"title": 1.0, "date": 0.5, "rare": 0.25}


def test_minimum_field_count_when_nothing_is_common():
    pages = [doc("a", "b"), doc("a", "c"), doc("d", "e"), doc("f", "g"), doc("h", "i")]
    schema, _ = schemas.build(pages, min_freq=0.5, min_fields=3)
    assert len(schema["properties"]) == 3 and "a" in schema["properties"]  # the most common one is first


def test_maximum_field_count_keeps_the_most_common():
    pages = [doc("a", "b", "c"), doc("a", "b"), doc("a")]
    schema, _ = schemas.build(pages, max_fields=2)
    assert set(schema["properties"]) == {"a", "b"}


def test_parent_field_comes_before_its_children():
    nested = {"type": "object", "properties": {"rows": {"type": "array", "items": doc("amount")}}}
    schema, share = schemas.build([nested], max_fields=1)
    assert list(schema["properties"]) == ["rows"] and set(share) == {"rows", "rows[].amount"}
    assert schema["properties"]["rows"]["items"]["properties"] == {}


def test_fields_are_optional_and_closed():
    schema, _ = schemas.build([doc("title")])
    assert schema["additionalProperties"] is False and schema["required"] == []
    assert schema["properties"]["title"]["type"] == ["null", "string"]


@pytest.mark.parametrize(("common", "free"), [(0, True), (4, True), (5, False)])
def test_free_form_detection(monkeypatch, common, free):
    """A class with fewer than 5 common fields is free-form. Learns from train pages only; Unknown has no schema."""
    import pandas as pd

    shared = [f"field{i}" for i in range(common)]
    pages = [doc(*shared, f"own{i}") for i in range(4)] + [doc("only_in_val"), doc("x")]
    split = pd.DataFrame(dict(id=range(6), split=["train"] * 4 + ["val", "train"], label=["FORM"] * 5 + ["Unknown"]))
    monkeypatch.setattr(schemas, "load_split", lambda folder=None: split)
    monkeypatch.setattr(schemas, "load_benchmark", lambda *columns: [{"json_schema": json.dumps(p)} for p in pages])
    schemas.main([])
    assert json.loads((config.SCHEMAS_DIR / "_freeform.json").read_text()) == (["FORM"] if free else [])
    built = json.loads((config.SCHEMAS_DIR / "FORM.json").read_text())["properties"]
    assert set(shared) <= set(built) and "only_in_val" not in built
    assert len(built) == common + 4  # fewer than 20 fields exist, so the minimum keeps them all
    assert not (config.SCHEMAS_DIR / "Unknown.json").exists()
    assert "FORM" in (config.SCHEMAS_DIR / "_report.csv").read_text()
