"""Score extraction predictions: schema pass rate, field accuracy, failure counts.

Reads a JSONL of {"id", "class", "data"} or {"id", "class", "error"} records. A record
is answered, a failure, or malformed; the three are never mixed into one rate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from jsonschema import Draft7Validator

from extract_grok import field_accuracy, filled_ratio, value_recall

REQUIRED_RESULT_COLUMNS = ("json_valid", "filled", "field_accuracy")


def _read_text(path: Path, what: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise SystemExit(f"{what} not found: {path}") from error
    except OSError as error:
        raise SystemExit(f"{what} could not be read: {path} ({error.strerror})") from error


def _as_existing(path: Path, what: str) -> Path:
    if not Path(path).is_file():
        raise SystemExit(f"{what} not found: {path}")
    return Path(path)


def load_schemas(directory: Path) -> dict[str, dict]:
    """Load every <CLASS>.json in the directory."""
    if not Path(directory).is_dir():
        raise SystemExit(f"Schema directory not found: {directory}")
    schemas = {}
    for path in sorted(Path(directory).glob("*.json")):
        try:
            schemas[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path} is not valid JSON: {error}") from error
    if not schemas:
        raise SystemExit(f"No schemas found in {directory}")
    return schemas


def load_predictions(path: Path) -> list[dict]:
    """Read a JSONL prediction file. Rejects unusable records rather than scoring them."""
    records, seen = [], {}
    for number, line in enumerate(_read_text(path, "Prediction file").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path}:{number} is not valid JSON: {error}") from error
        if not isinstance(record, dict):
            raise SystemExit(f"{path}:{number} is not a JSON object")
        if "id" not in record:
            raise SystemExit(f"{path}:{number} has no 'id'")
        try:
            document_id = int(record["id"])
        except (TypeError, ValueError) as error:
            raise SystemExit(f"{path}:{number} has an unusable id {record['id']!r}") from error
        if document_id in seen:
            raise SystemExit(
                f"{path}: document id {document_id} appears on lines {seen[document_id]} and {number}; "
                "a prediction file must contain one record per document"
            )
        seen[document_id] = number
        records.append({**record, "id": document_id})
    if not records:
        raise SystemExit(f"{path} contains no records")
    return records


def load_truth(path: Path) -> dict[int, object]:
    """Read a JSONL truth file of {"id": ..., "truth": {...}} records."""
    truth = {}
    for number, line in enumerate(_read_text(path, "Truth file").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        try:
            truth[int(record["id"])] = record.get("truth")
        except (KeyError, TypeError, ValueError) as error:
            raise SystemExit(f"{path}:{number} is not a usable truth record") from error
    return truth


def filled_of(data) -> float:
    """Fill ratio of an answer; non-object answers fill nothing.

    `filled_ratio` reports 1.0 for a bare string or number, so it is not used here.
    """
    if data is None or not isinstance(data, dict):
        return 0.0
    return round(filled_ratio(data), 4)


def schema_errors(data, schema: dict) -> tuple[bool, list[str]]:
    """Validate one prediction against its class schema."""
    try:
        validator = Draft7Validator(schema)
        errors = [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
                  for e in validator.iter_errors(data)]
        return not errors, errors
    except Exception as error:                     # the schema is broken, not the answer
        return False, [f"SCHEMA PROBLEM: {str(error)[:200]}"]


def score_record(record: dict, schemas: dict[str, dict],
                 truth: dict[int, object] | None = None) -> dict:
    """Score one prediction. Failure, malformed and answered are distinct states."""
    document_id = int(record["id"])
    row = {"id": document_id, "class": record.get("class"), "state": "answered",
           "failure_reason": "", "malformed_reason": "",
           "valid": False, "errors": [], "filled": 0.0, "object_answer": False,
           "field_accuracy": None, "value_recall": None, "has_truth": False}

    if record.get("error") is not None:
        row.update(state="failure", failure_reason=str(record["error"])[:120])
        return row

    if "data" not in record:
        row.update(state="malformed",
                   malformed_reason="record has neither 'data' nor 'error'")
        return row

    data = record["data"]
    schema = schemas.get(row["class"])
    if schema is None:
        row.update(state="malformed", malformed_reason=f"no schema for class {row['class']!r}")
        return row

    valid, errors = schema_errors(data, schema)
    row.update(valid=valid, errors=errors, filled=filled_of(data),
               object_answer=isinstance(data, dict))

    reference = (truth or {}).get(document_id)
    row["has_truth"] = reference is not None
    row["field_accuracy"] = field_accuracy(data, reference) if reference is not None else None
    row["value_recall"] = value_recall(data, reference) if reference is not None else None
    return row


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarise(rows: list[dict]) -> dict:
    """Aggregate. Failed calls never enter the pass rate; `run_all.summary()` does the
    opposite, and the difference is recorded in the report.
    """
    answered = [r for r in rows if r["state"] == "answered"]
    failures = [r for r in rows if r["state"] == "failure"]
    malformed = [r for r in rows if r["state"] == "malformed"]
    scored = [r for r in answered if r["has_truth"] and r["field_accuracy"] is not None]

    reasons: dict[str, int] = {}
    for r in failures:
        key = r["failure_reason"] or "unspecified"
        reasons[key] = reasons.get(key, 0) + 1
    malformed_reasons: dict[str, int] = {}
    for r in malformed:
        key = r["malformed_reason"] or "unspecified"
        malformed_reasons[key] = malformed_reasons.get(key, 0) + 1

    return {
        "records": len(rows),
        "answered": len(answered),
        "failures": len(failures),
        "failure_reasons": reasons,
        "malformed": len(malformed),
        "malformed_reasons": malformed_reasons,
        "schema_pass_rate": (sum(1 for r in answered if r["valid"]) / len(answered)) if answered else None,
        "schema_pass_denominator": len(answered),
        "schema_failures": sum(1 for r in answered if not r["valid"]),
        "schema_problem": sum(1 for r in answered
                              if any(str(e).startswith("SCHEMA PROBLEM") for e in r["errors"])),
        "non_object_answers": sum(1 for r in answered if not r["object_answer"]),
        "mean_field_accuracy": _mean([r["field_accuracy"] for r in scored]),
        "mean_value_recall": _mean([r["value_recall"] for r in scored]),
        "field_accuracy_denominator": len(scored),
        "mean_filled": _mean([r["filled"] for r in answered]),
        "without_truth": sum(1 for r in answered if not r["has_truth"]),
    }


def score_from_results_csv(path: Path) -> dict:
    """Aggregate an existing results.csv. The extracted JSON is not stored there, so this
    can only re-aggregate the recorded columns, not re-validate or re-score."""
    frame = pd.read_csv(_as_existing(path, "Results file"))
    missing = [c for c in REQUIRED_RESULT_COLUMNS if c not in frame.columns]
    if missing:
        raise SystemExit(f"{path} is missing required columns: {missing}")
    answered = frame.dropna(subset=["json_valid"])
    passed = answered["json_valid"].astype(bool)
    return {
        "records": len(frame),
        "answered": len(answered),
        "failures": int((~passed).sum()),
        "failure_reasons": {"recorded json_valid=False": int((~passed).sum())},
        "malformed": 0,
        "malformed_reasons": {},
        "schema_pass_rate": float(passed.mean()) if len(answered) else None,
        "schema_pass_denominator": len(answered),
        "schema_failures": int((~passed).sum()),
        "schema_problem": None,
        "non_object_answers": None,
        "mean_field_accuracy": float(answered["field_accuracy"].mean()) if len(answered) else None,
        "mean_value_recall": None,
        "field_accuracy_denominator": int(answered["field_accuracy"].notna().sum()),
        "mean_filled": float(answered["filled"].mean()) if len(answered) else None,
        "without_truth": None,
        "note": "results.csv does not store the extracted JSON; re-validation is impossible from it",
    }


def _pct(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _num(value):
    return "n/a" if value is None else f"{value:.3f}"


def format_report(summary: dict, per_class: dict | None = None) -> str:
    lines = [
        f"records                : {summary['records']}",
        f"answered               : {summary['answered']}",
        f"model call failures    : {summary['failures']}",
    ]
    for reason, count in sorted(summary["failure_reasons"].items(), key=lambda kv: -kv[1]):
        lines.append(f"    - {reason:<46} {count}")
    if summary["malformed"]:
        lines.append(f"malformed records      : {summary['malformed']}")
        for reason, count in sorted(summary["malformed_reasons"].items(), key=lambda kv: -kv[1]):
            lines.append(f"    - {reason:<46} {count}")
    lines += [
        "",
        f"schema pass rate       : {_pct(summary['schema_pass_rate'])}"
        f"  (over {summary['schema_pass_denominator']} answered)",
        f"schema failures        : {summary['schema_failures']}",
    ]
    if summary.get("schema_problem"):
        lines.append(f"    of which broken schema : {summary['schema_problem']}")
    if summary.get("non_object_answers"):
        lines.append(f"non-object answers     : {summary['non_object_answers']}"
                     "  (a string or number, not a JSON object)")
    lines += [
        f"mean field accuracy    : {_num(summary['mean_field_accuracy'])}"
        f"  (over {summary['field_accuracy_denominator']} with truth)",
        f"mean value recall      : {_num(summary['mean_value_recall'])}",
        f"mean filled ratio      : {_num(summary['mean_filled'])}",
    ]
    if summary.get("without_truth") is not None:
        lines.append(f"answered without truth : {summary['without_truth']}")
    if summary.get("note"):
        lines.append(f"note                   : {summary['note']}")

    if per_class:
        lines += ["", f"{'class':<30}{'n':>5}{'pass':>8}{'field acc':>11}{'filled':>9}{'fail':>6}{'bad':>5}"]
        lines.append("-" * 74)
        for name, block in sorted(per_class.items()):
            lines.append(
                f"{name:<30}{block['records']:>5}{_pct(block['schema_pass_rate']):>8}"
                f"{_num(block['mean_field_accuracy']):>11}{_num(block['mean_filled']):>9}"
                f"{block['failures']:>6}{block['malformed']:>5}")
    return "\n".join(lines)


def compare(left: dict, right: dict, left_name: str, right_name: str) -> list[str]:
    """Side-by-side, with the denominators that make a difference readable or misleading."""
    keys = ("records", "answered", "failures", "malformed", "schema_pass_rate",
            "schema_pass_denominator", "mean_field_accuracy", "field_accuracy_denominator",
            "mean_filled")
    lines = [f"{'metric':<32}{left_name:>16}{right_name:>16}", "-" * 64]
    for key in keys:
        a, b = left.get(key), right.get(key)
        fmt = _pct if key.endswith("rate") else (_num if key.startswith("mean") else str)
        lines.append(f"{key:<32}{fmt(a):>16}{fmt(b):>16}")
    lines.append("")
    warnings = []
    if left["schema_pass_denominator"] != right["schema_pass_denominator"]:
        warnings.append(
            f"schema pass rate uses different denominators "
            f"({left['schema_pass_denominator']} vs {right['schema_pass_denominator']}); "
            "the two rates are not directly comparable")
    if left["field_accuracy_denominator"] != right["field_accuracy_denominator"]:
        warnings.append(
            f"field accuracy uses different denominators "
            f"({left['field_accuracy_denominator']} vs {right['field_accuracy_denominator']}); "
            "the two means are not directly comparable")
    if left["mean_field_accuracy"] is not None and right["mean_field_accuracy"] is not None:
        delta = right["mean_field_accuracy"] - left["mean_field_accuracy"]
        lines.append(f"field accuracy delta (right - left): {delta:+.4f}")
    if warnings:
        lines.append("")
        for warning in warnings:
            lines.append(f"WARNING: {warning}")
    else:
        lines.append("")
        lines.append("Denominators match; the two means are comparable.")
    return lines


def _score_file(args, path: Path) -> tuple[dict, dict | None, list[dict]]:
    schemas = load_schemas(args.schemas)
    records = load_predictions(path)
    truth = load_truth(args.truth) if args.truth else None
    rows = [score_record(record, schemas, truth) for record in records]
    summary = summarise(rows)
    per_class = None
    if args.per_class:
        per_class = {}
        for name in sorted({r["class"] or "<unknown>" for r in rows}):
            subset = [r for r in rows if (r["class"] or "<unknown>") == name]
            block = summarise(subset)
            per_class[name] = {"records": block["records"],
                               "schema_pass_rate": block["schema_pass_rate"],
                               "mean_field_accuracy": block["mean_field_accuracy"],
                               "mean_filled": block["mean_filled"],
                               "failures": block["failures"],
                               "malformed": block["malformed"]}
    return summary, per_class, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="JSONL prediction file, or results.csv with --from-csv")
    parser.add_argument("--schemas", type=Path, default=Path("schemas"))
    parser.add_argument("--truth", type=Path, help="JSONL of {\"id\":..,\"truth\":{..}}")
    parser.add_argument("--compare", type=Path, help="Second JSONL prediction file to compare")
    parser.add_argument("--from-csv", action="store_true",
                        help="Treat --predictions as run_all.py results.csv (aggregate only)")
    parser.add_argument("--per-class", action="store_true")
    parser.add_argument("--out", type=Path, help="Write the full report as JSON")
    args = parser.parse_args(argv)

    if args.from_csv:
        summary = score_from_results_csv(args.predictions)
        print(format_report(summary))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        return 0

    summary, per_class, rows = _score_file(args, args.predictions)
    print(format_report(summary, per_class))

    payload = {"summary": summary, "per_class": per_class, "rows": rows}
    if args.compare:
        other, other_per_class, other_rows = _score_file(args, args.compare)
        print()
        print("\n".join(compare(summary, other, args.predictions.name, args.compare.name)))
        payload["compare"] = {"summary": other, "per_class": other_per_class, "rows": other_rows}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
