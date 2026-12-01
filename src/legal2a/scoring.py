"""Compare extracted JSON with the dataset's answer key, field by field."""

import re
from typing import Any

EMPTY = (None, "", [], {})


def flatten(obj: Any, prefix: str = "") -> dict:
    """Nested JSON -> {'items[0].amount': 5, ...}."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def filled_ratio(obj: Any) -> float:
    """Share of the fields that hold a value."""
    leaves = list(flatten(obj).values())
    return (sum(v not in EMPTY for v in leaves) / len(leaves)) if leaves else 0.0


def norm(value: Any) -> Any:
    """Make values comparable: ignore case and extra spaces, read '$1,200' as the number 1200."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    text = re.sub(r"\s+", " ", str(value)).strip().lower()
    try:
        return float(text.replace(",", "").replace("$", ""))
    except ValueError:
        return text


def schema_paths(schema: dict) -> set[str]:
    """Every field path a schema allows, e.g. 'items[].amount' (all layouts if the schema has anyOf)."""
    out = set()

    def walk(node: dict, prefix: str = "") -> None:
        for alternative in node.get("anyOf", []):
            walk(alternative, prefix)
        for k, v in node.get("properties", {}).items():
            path = f"{prefix}.{k}" if prefix else k
            out.add(path)
            walk(v, path)
        if isinstance(node.get("items"), dict):
            walk(node["items"], prefix + "[]")

    walk(schema)
    return out


def in_schema(path: str, allowed: set[str]) -> bool:
    path = re.sub(r"\[\d+\]", "[]", path)
    while True:
        if path in allowed:
            return True
        if not path.endswith("[]"):
            return False
        path = path[:-2]


def key_values(obj: Any, allowed: set[str] | None = None) -> dict:
    """The non-empty values of a JSON object, optionally only at paths the schema has."""
    values = {k: v for k, v in flatten(obj).items() if v not in EMPTY}
    return {k: v for k, v in values.items() if allowed is None or in_schema(k, allowed)}


def field_accuracy(predicted: Any, truth: Any, allowed: set[str] | None = None) -> float | None:
    """Strict score: share of the answer key's values reproduced at the same path (after norm)."""
    expected = {k: norm(v) for k, v in key_values(truth, allowed).items()}
    if not expected:
        return None
    got = {k: norm(v) for k, v in flatten(predicted or {}).items()}
    return sum(got.get(k) == v for k, v in expected.items()) / len(expected)


def value_recall(predicted: Any, truth: Any, allowed: set[str] | None = None) -> float | None:
    """Order-free score: share of the answer key's values that appear anywhere in the prediction.

    Much higher than field_accuracy means the values were found but put in the wrong field or row.
    """
    expected = [norm(v) for v in key_values(truth, allowed).values()]
    if not expected:
        return None
    unused = [norm(v) for v in key_values(predicted or {}).values()]
    hits = 0
    for value in expected:
        if value in unused:
            unused.remove(value)
            hits += 1
    return hits / len(expected)


def score_in_schema(predicted: Any, truth: Any, schema: dict) -> dict:
    """Scores limited to the fields the schema has.

    coverage = share of the answer key's values the schema can hold; acc_in / recall_in = scores on those.
    """
    allowed = schema_paths(schema)
    total = len(key_values(truth))
    return dict(
        coverage=(len(key_values(truth, allowed)) / total) if total else None,
        acc_in=field_accuracy(predicted, truth, allowed),
        recall_in=value_recall(predicted, truth, allowed),
    )
