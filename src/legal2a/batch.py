"""Run classification and extraction over a split and write one row per page.

The CSV is saved after every page, and a re-run skips pages that are already in it.
A page that stays rate limited is not saved, so the next run tries it again.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from legal2a import config
from legal2a import extract as llm
from legal2a.data import as_dict, load_benchmark, load_schema, load_split
from legal2a.pipeline import predict
from legal2a.review import CUT_OFF, INVALID, NO_STRUCTURE, UNREADABLE, review_reasons
from legal2a.scoring import field_accuracy

REASONS = ("low confidence", "predicted Unknown", NO_STRUCTURE, CUT_OFF, UNREADABLE, INVALID, "extraction empty")


def process(page: dict, document_id: int, split: str, label: str, client) -> dict | None:
    """One page -> one result row, or None if the rate limit stopped it. client=None skips extraction."""
    prediction = predict(page["image"])
    row = dict(
        id=document_id,
        split=split,
        true=label,
        predicted=prediction["type"],
        confidence=round(prediction["confidence"], 3),
        review_reason="",
        json_valid=None,
        filled=None,
        field_accuracy=None,
    )
    extraction = None
    if client and prediction["type"] != "Unknown":  # Unknown has no schema: straight to human review
        schema = load_schema(prediction["type"])
        try:
            extraction = llm.extract(page["image"], schema, client)
            truth = as_dict(page["true_json_output"])
            row.update(
                json_valid=extraction["valid"],
                filled=round(extraction["filled"], 2),
                field_accuracy=field_accuracy(extraction["data"], truth),
            )
        except Exception as error:  # keep going; counts as an empty extraction
            if llm.is_rate_limit(error):
                return None
            extraction = dict(filled=0.0)
            row.update(json_valid=False, filled=0.0)
            print("  extraction failed:", type(error).__name__)
    row["review_reason"] = "; ".join(review_reasons(prediction, extraction))
    row["needs_review"] = bool(row["review_reason"])
    return row


def summary(table: pd.DataFrame) -> None:
    n = len(table)
    extracted = table.dropna(subset=["json_valid"])
    print(f"\n=== {n} documents ===")
    print(f"classification macro-F1 : {f1_score(table.true, table.predicted, average='macro'):.3f}")
    reasons = table.review_reason.fillna("")
    print(f"sent to review          : {(reasons != '').mean():.1%} ({(reasons != '').sum()}/{n})")
    for reason in REASONS:  # one page can have several reasons
        hit = reasons.str.contains(reason, regex=False)
        print(f"   - {reason:41s}: {hit.sum()} ({hit.mean():.1%})")
    if len(extracted):
        print(f"JSON validity rate      : {extracted.json_valid.astype(bool).mean():.1%} ({len(extracted)} extracted)")
        print(f"mean field accuracy     : {extracted.field_accuracy.mean():.3f}")
    else:
        print("JSON validity / field accuracy: n/a (no extraction run)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m legal2a run", description=__doc__.split("\n")[0])
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, help="at most this many new pages")
    parser.add_argument("--out", default=config.RESULTS)
    parser.add_argument("--no-extract", action="store_true", help="classify only, no language model calls")
    args = parser.parse_args(argv)

    out = Path(args.out)
    table = pd.read_csv(out) if out.exists() else pd.DataFrame()
    done = set(table["id"]) if len(table) else set()
    pages = load_split()
    pages = pages[(pages.split == args.split) & ~pages.id.isin(done)]
    if args.limit:
        pages = pages.head(args.limit)
    if not len(pages):
        print("nothing new to run")
    else:
        client = None if args.no_extract else llm.make_client()
        ds = load_benchmark()
        rows = table.to_dict("records")
        for n, (_, page) in enumerate(pages.iterrows(), 1):
            row = process(ds[int(page["id"])], page["id"], args.split, page["label"], client)
            if row is None:
                print(f"{n}/{len(pages)} id {page['id']}: rate limited, not saved (run again later)")
                continue
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)  # save after every page
            shown = ("id", "true", "predicted", "confidence", "review_reason", "json_valid", "field_accuracy")
            print(f"{n}/{len(pages)}", {k: row[k] for k in shown})
        table = pd.DataFrame(rows)
    if len(table):
        summary(table)
    else:
        print("no pages saved")


if __name__ == "__main__":
    main()
