"""Comparing extracted JSON with the answer key."""

from legal2a.scoring import field_accuracy, filled_ratio, flatten, norm, score_in_schema, value_recall

TRUTH = {"title": "Invoice", "rows": [{"amount": 10}, {"amount": 20}], "note": ""}


def test_flatten_and_filled_ratio():
    assert flatten({"a": {"b": [1, None]}}) == {"a.b[0]": 1, "a.b[1]": None}
    assert filled_ratio({"a": 1, "b": None}) == 0.5 and filled_ratio({}) == 0.0


def test_values_are_normalised():
    assert norm("$1,200") == norm(1200) and norm("  Two   Words ") == "two words" and norm(True) is True


def test_strict_score_needs_the_right_place_and_recall_does_not():
    swapped = {"title": "invoice", "rows": [{"amount": 20}, {"amount": 10}]}
    assert field_accuracy(swapped, TRUTH) == 1 / 3
    assert value_recall(swapped, TRUTH) == 1.0


def test_one_predicted_value_counts_once():
    assert value_recall({"x": 5}, {"a": 5, "b": 5}) == 0.5


def test_scores_inside_the_schema():
    schema = {"properties": {"rows": {"items": {"properties": {"amount": {}}}}}}  # no title field
    scores = score_in_schema({"rows": [{"amount": 10}, {"amount": 99}]}, TRUTH, schema)
    assert scores == dict(coverage=2 / 3, acc_in=0.5, recall_in=0.5)


def test_nothing_to_score():
    assert field_accuracy({}, {"a": None}) is None and value_recall(None, {}) is None
    assert field_accuracy(None, {"a": 1}) == 0.0
