"""Offline checks of the JSON Schema validator and the field scorer.

Covers the five required cases plus the edge cases found while probing malformed inputs.
"""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
from jsonschema import Draft7Validator
from jsonschema.exceptions import SchemaError
from PIL import Image

from legal2a.extract import extract, parse_json
from legal2a.scoring import field_accuracy, filled_ratio, flatten, norm, value_recall
from score_predictions import (
    compare,
    filled_of,
    load_predictions,
    load_schemas,
    score_from_results_csv,
    score_record,
    summarise,
)

SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": ["null", "object"],
    "properties": {
        "vendor": {"type": ["null", "string"]},
        "total": {"type": ["null", "number"]},
        "items": {
            "type": ["null", "array"],
            "items": {
                "type": ["null", "object"],
                "properties": {"name": {"type": ["null", "string"]}},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    "required": [],
    "additionalProperties": False,
}

SCHEMAS = {"INVOICE": SCHEMA}
TRUTH = {"vendor": "Acme", "total": 120.5, "items": [{"name": "Widget"}]}
TRUTH_LEAVES = 3


def record(data=None, error=None, document_id=1, cls="INVOICE", drop_data=False):
    item = {"id": document_id, "class": cls}
    if drop_data:
        return item
    if error is not None:
        item["error"] = error
    else:
        item["data"] = data
    return item


def score(data=None, error=None, truth=True, cls="INVOICE"):
    return score_record(record(data, error, cls=cls), SCHEMAS, {1: TRUTH} if truth else None)


class Validator(unittest.TestCase):
    """Cases 1 and 4: a correct extraction validates; an extra field does not."""

    def test_correct_extraction_validates(self):
        self.assertTrue(score(TRUTH)["valid"])

    def test_extra_field_is_rejected(self):
        row = score({**TRUTH, "bogus": 1})
        self.assertFalse(row["valid"])
        self.assertTrue(any("bogus" in e or "Additional" in e for e in row["errors"]), row["errors"])

    def test_extra_field_does_not_lower_field_accuracy(self):
        self.assertAlmostEqual(score({**TRUTH, "bogus": 1})["field_accuracy"], 1.0, places=9)

    def test_wrong_type_is_rejected(self):
        self.assertFalse(score({**TRUTH, "total": "not a number"})["valid"])


class Scorer(unittest.TestCase):
    """Cases 1, 2 and 3: correct, missing and incorrect values."""

    def test_correct_extraction_scores_one(self):
        self.assertAlmostEqual(score(TRUTH)["field_accuracy"], 1.0, places=9)

    def test_null_for_a_field_the_truth_fills_counts_as_wrong(self):
        row = score({"vendor": None, "total": 120.5, "items": None})
        self.assertAlmostEqual(row["field_accuracy"], 1 / TRUTH_LEAVES, places=9)

    def test_absent_field_counts_as_wrong(self):
        self.assertAlmostEqual(score({"vendor": "Acme"})["field_accuracy"], 1 / TRUTH_LEAVES, places=9)

    def test_one_incorrect_value(self):
        row = score({"vendor": "Other", "total": 120.5, "items": [{"name": "Widget"}]})
        self.assertAlmostEqual(row["field_accuracy"], 2 / TRUTH_LEAVES, places=9)

    def test_null_in_the_truth_is_not_counted(self):
        reference = {"vendor": "Acme", "total": None, "items": None}
        row = score_record(record({"vendor": "Acme"}), SCHEMAS, {1: reference})
        self.assertAlmostEqual(row["field_accuracy"], 1.0, places=9)

    def test_truth_without_values_returns_none(self):
        reference = {"vendor": None, "total": None, "items": []}
        row = score_record(record({"vendor": "Acme"}), SCHEMAS, {1: reference})
        self.assertIsNone(row["field_accuracy"])

    def test_no_truth_means_no_accuracy(self):
        row = score(TRUTH, truth=False)
        self.assertIsNone(row["field_accuracy"])
        self.assertFalse(row["has_truth"])

    def test_list_position_matters_for_field_accuracy(self):
        reference = {"items": [{"name": "A"}, {"name": "B"}]}
        row = score_record(record({"items": [{"name": "B"}, {"name": "A"}]}), SCHEMAS, {1: reference})
        self.assertEqual(row["field_accuracy"], 0.0)
        self.assertAlmostEqual(row["value_recall"], 1.0, places=9)

    def test_self_comparison_on_a_real_shaped_truth_scores_one(self):
        # Shape taken from the dataset: nested objects, a list of objects, mixed types.
        reference = {
            "id": 4,
            "date": "2024-01-01",
            "amount": 12.5,
            "paid": True,
            "lines": [{"desc": "A", "qty": 2}, {"desc": "B", "qty": 1}],
        }
        row = score_record(record(reference), SCHEMAS, {1: reference})
        self.assertAlmostEqual(row["field_accuracy"], 1.0, places=9)
        self.assertAlmostEqual(row["value_recall"], 1.0, places=9)


class NonObjectAnswers(unittest.TestCase):
    """Probe finding: filled_ratio reports 1.0 for a bare string or number."""

    def test_filled_of_rejects_non_objects(self):
        self.assertEqual(filled_of("text"), 0.0)
        self.assertEqual(filled_of(123), 0.0)
        self.assertEqual(filled_of([]), 0.0)
        self.assertEqual(filled_of(None), 0.0)
        self.assertGreater(filled_of(TRUTH), 0.0)

    def test_raw_filled_ratio_would_have_reported_one(self):
        # Documents why filled_of exists rather than calling filled_ratio directly.
        self.assertEqual(filled_ratio("text"), 1.0)
        self.assertEqual(filled_ratio(123), 1.0)

    def test_string_answer_is_invalid_and_fills_nothing(self):
        row = score("text")
        self.assertFalse(row["valid"])
        self.assertEqual(row["filled"], 0.0)
        self.assertFalse(row["object_answer"])

    def test_number_answer_is_invalid_and_fills_nothing(self):
        row = score(123)
        self.assertFalse(row["valid"])
        self.assertEqual(row["filled"], 0.0)


class MalformedRecords(unittest.TestCase):
    """Probe finding: an unusable record must be named, not scored as an empty answer."""

    def test_record_without_data_or_error_is_malformed(self):
        row = score_record(record(drop_data=True), SCHEMAS, {1: TRUTH})
        self.assertEqual(row["state"], "malformed")
        self.assertIn("neither", row["malformed_reason"])

    def test_missing_class_is_malformed(self):
        row = score_record({"id": 1, "data": {}}, SCHEMAS, None)
        self.assertEqual(row["state"], "malformed")
        self.assertIn("no schema", row["malformed_reason"])

    def test_unknown_class_is_malformed(self):
        row = score(TRUTH, cls="NO_SUCH_CLASS")
        self.assertEqual(row["state"], "malformed")


class FailedCall(unittest.TestCase):
    """Case 5: a failed model call is a failure, not an empty extraction."""

    def test_failure_is_flagged_and_has_no_accuracy(self):
        row = score(error="provider returned 500")
        self.assertEqual(row["state"], "failure")
        self.assertFalse(row["valid"])
        self.assertEqual(row["filled"], 0.0)
        self.assertIsNone(row["field_accuracy"])

    def test_failure_does_not_enter_the_pass_rate(self):
        summary = summarise([score(TRUTH), score(error="timeout")])
        self.assertEqual(summary["records"], 2)
        self.assertEqual(summary["answered"], 1)
        self.assertEqual(summary["failures"], 1)
        self.assertAlmostEqual(summary["schema_pass_rate"], 1.0, places=9)
        self.assertEqual(summary["schema_pass_denominator"], 1)
        self.assertAlmostEqual(summary["mean_field_accuracy"], 1.0, places=9)
        self.assertEqual(summary["field_accuracy_denominator"], 1)

    def test_three_states_are_counted_separately(self):
        rows = [score(TRUTH), score(error="timeout"), score_record(record(drop_data=True), SCHEMAS, None)]
        summary = summarise(rows)
        self.assertEqual((summary["answered"], summary["failures"], summary["malformed"]), (1, 1, 1))


class Leniency(unittest.TestCase):
    """Finding 1: every generated schema makes all fields optional, so {} validates."""

    def test_empty_object_passes_validation(self):
        row = score({})
        self.assertTrue(row["valid"])
        self.assertEqual(row["filled"], 0.0)
        self.assertEqual(row["field_accuracy"], 0.0)

    def test_all_null_object_passes_validation(self):
        row = score({"vendor": None, "total": None, "items": None})
        self.assertTrue(row["valid"])
        self.assertEqual(row["filled"], 0.0)


class BrokenSchema(unittest.TestCase):
    """Finding 2: a schema can itself be invalid, which is not the model's fault."""

    def test_enum_is_not_a_valid_draft7_type(self):
        broken = {
            "type": ["null", "object"],
            "properties": {"x": {"type": ["enum", "null"], "enum": ["A", None]}},
            "required": [],
            "additionalProperties": False,
        }
        with self.assertRaises(SchemaError):
            Draft7Validator.check_schema(broken)

    def test_broken_schema_is_surfaced_not_scored_as_a_model_error(self):
        broken = {
            "type": ["null", "object"],
            "properties": {"bank": {"type": ["enum", "null"], "enum": ["A", None]}},
            "required": [],
            "additionalProperties": False,
        }
        # The class name must match the schema key, or the record is malformed instead.
        row = score_record(record({"bank": "A"}, cls="BROKEN"), {"BROKEN": broken}, {1: {"bank": "A"}})
        self.assertTrue(row["errors"], row)
        self.assertTrue(row["errors"][0].startswith("SCHEMA PROBLEM"), row["errors"])
        self.assertFalse(row["valid"])


class Loading(unittest.TestCase):
    """Probe finding: duplicate and unusable ids must fail loudly."""

    def write(self, text):
        path = os.path.join(tempfile.mkdtemp(), "preds.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        return path

    def test_duplicate_ids_are_rejected(self):
        path = self.write('{"id": 1, "class": "INVOICE", "data": {}}\n' '{"id": 1, "class": "INVOICE", "data": {}}\n')
        with self.assertRaises(SystemExit) as raised:
            load_predictions(path)
        self.assertIn("one record per document", str(raised.exception))

    def test_null_id_is_rejected(self):
        with self.assertRaises(SystemExit) as raised:
            load_predictions(self.write('{"id": null, "class": "INVOICE", "data": {}}\n'))
        self.assertIn("unusable id", str(raised.exception))

    def test_string_id_is_accepted(self):
        records = load_predictions(self.write('{"id": "7", "class": "INVOICE", "data": {}}\n'))
        self.assertEqual(records[0]["id"], 7)

    def test_blank_lines_are_skipped(self):
        records = load_predictions(self.write('\n{"id": 1, "class": "INVOICE", "data": {}}\n\n'))
        self.assertEqual(len(records), 1)

    def test_non_object_line_is_rejected(self):
        with self.assertRaises(SystemExit):
            load_predictions(self.write("[1, 2, 3]\n"))

    def test_missing_file_is_named(self):
        with self.assertRaises(SystemExit) as raised:
            load_predictions(os.path.join(tempfile.mkdtemp(), "absent.jsonl"))
        self.assertIn("not found", str(raised.exception))

    def test_empty_file_is_rejected(self):
        with self.assertRaises(SystemExit) as raised:
            load_predictions(self.write("\n\n"))
        self.assertIn("contains no records", str(raised.exception))

    def test_missing_schema_directory_is_named(self):
        with self.assertRaises(SystemExit) as raised:
            load_schemas(Path(tempfile.mkdtemp()) / "absent")
        self.assertIn("Schema directory not found", str(raised.exception))

    def test_missing_results_csv_is_named(self):
        with self.assertRaises(SystemExit) as raised:
            score_from_results_csv(Path(tempfile.mkdtemp()) / "absent.csv")
        self.assertIn("Results file not found", str(raised.exception))


class ExtractContract(unittest.TestCase):
    """The structure extract() returns. Its `filled` reports 1.0 for a bare string or
    number, while `filled_of` reports 0.0 — the two disagree on the same input.
    """

    def fake_client(self, raw):
        def create(**kwargs):
            return NS(choices=[NS(message=NS(content=raw))])

        return NS(chat=NS(completions=NS(create=create)))

    def image(self):
        return Image.new("RGB", (32, 32), "white")

    def schema(self):
        return {
            "type": ["null", "object"],
            "properties": {"vendor": {"type": ["null", "string"]}},
            "required": [],
            "additionalProperties": False,
        }

    def test_returns_the_five_expected_keys(self):
        result = extract(self.image(), self.schema(), self.fake_client('{"vendor": "A"}'), model="fake", retries=0)
        # extract() later gained "truncated" and "unreadable"; the original five must stay.
        self.assertLessEqual({"data", "valid", "errors", "raw", "filled"}, set(result))

    def test_correct_dict_validates_with_filled_one(self):
        result = extract(self.image(), self.schema(), self.fake_client('{"vendor": "A"}'), model="fake", retries=0)
        self.assertTrue(result["valid"])
        self.assertEqual(result["filled"], 1.0)

    def test_empty_object_validates_with_filled_zero(self):
        result = extract(self.image(), self.schema(), self.fake_client("{}"), model="fake", retries=0)
        self.assertTrue(result["valid"])
        self.assertEqual(result["filled"], 0.0)

    def test_bare_string_is_invalid_but_extract_reports_filled_one(self):
        result = extract(self.image(), self.schema(), self.fake_client('"Acme"'), model="fake", retries=0)
        self.assertFalse(result["valid"])
        self.assertEqual(result["filled"], 1.0)  # extract() reports 1.0 ...
        self.assertEqual(filled_of(result["data"]), 0.0)  # ... scorer reports 0.0

    def test_extra_field_is_invalid_and_agrees_on_fill(self):
        result = extract(
            self.image(), self.schema(), self.fake_client('{"vendor": "A", "bogus": 1}'), model="fake", retries=0
        )
        self.assertFalse(result["valid"])
        self.assertEqual(result["filled"], 1.0)


class Helpers(unittest.TestCase):
    def test_norm_coerces_currency_and_commas(self):
        self.assertEqual(norm("$1,234.00"), 1234.0)
        self.assertEqual(norm("1234"), 1234.0)
        self.assertEqual(norm(1234), 1234.0)
        self.assertEqual(norm("  Yes "), "yes")
        self.assertIsNone(norm(None))

    def test_bool_is_not_coerced_to_text(self):
        self.assertIs(norm(True), True)
        self.assertNotEqual(norm(True), "yes")

    def test_flatten_uses_dot_and_bracket_paths(self):
        self.assertEqual(flatten({"a": {"b": [1, 2]}}), {"a.b[0]": 1, "a.b[1]": 2})

    def test_parse_json_handles_fenced_and_padded_output(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json('here you go: {"a": 1} thanks'), {"a": 1})

    def test_value_recall_is_order_free(self):
        self.assertAlmostEqual(value_recall({"x": "A", "y": "B"}, {"y": "B", "x": "A"}), 1.0)

    def test_numeric_looking_identifiers_are_merged(self):
        # norm() tries float() on every string, so a zero-padded code equals a number.
        self.assertEqual(norm("0001"), norm(1))
        self.assertAlmostEqual(field_accuracy({"code": 1}, {"code": "0001"}), 1.0, places=9)


class ResultsCsv(unittest.TestCase):
    """The recorded aggregate path. results.csv does not keep the extracted JSON."""

    def test_aggregates_recorded_columns(self):
        frame = pd.DataFrame(
            [
                {"id": 1, "json_valid": True, "filled": 0.8, "field_accuracy": 0.9},
                {"id": 2, "json_valid": False, "filled": 0.0, "field_accuracy": None},
                {"id": 3, "json_valid": None, "filled": None, "field_accuracy": None},
            ]
        )
        path = os.path.join(tempfile.mkdtemp(), "results.csv")
        frame.to_csv(path, index=False)
        summary = score_from_results_csv(path)
        self.assertEqual(summary["records"], 3)
        self.assertEqual(summary["answered"], 2)
        self.assertAlmostEqual(summary["schema_pass_rate"], 0.5, places=9)
        self.assertAlmostEqual(summary["mean_field_accuracy"], 0.9, places=9)
        self.assertIn("re-validation is impossible", summary["note"])

    def test_missing_columns_are_rejected(self):
        frame = pd.DataFrame([{"id": 1}])
        path = os.path.join(tempfile.mkdtemp(), "results.csv")
        frame.to_csv(path, index=False)
        with self.assertRaises(SystemExit) as raised:
            score_from_results_csv(path)
        self.assertIn("missing required columns", str(raised.exception))


class Comparability(unittest.TestCase):
    """Probe finding: two means are only comparable when their denominators match."""

    def test_matching_denominators_are_reported_as_comparable(self):
        left = summarise([score(TRUTH)])
        right = summarise([score({"vendor": "Other", "total": 120.5, "items": [{"name": "Widget"}]})])
        text = "\n".join(compare(left, right, "a", "b"))
        self.assertIn("Denominators match", text)
        self.assertIn("delta", text)

    def test_mismatched_denominators_raise_a_warning(self):
        left = summarise([score_record(record(TRUTH, document_id=1), SCHEMAS, {1: TRUTH})])
        right = summarise(
            [
                score_record(record(TRUTH, document_id=1), SCHEMAS, {1: TRUTH}),
                score_record(record(TRUTH, document_id=2), SCHEMAS, {2: TRUTH}),
            ]
        )
        text = "\n".join(compare(left, right, "a", "b"))
        self.assertIn("WARNING", text)
        self.assertIn("not directly comparable", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
