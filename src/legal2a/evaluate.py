"""Score extraction on a few pages of every class (real language model calls).

Writes outputs/extraction_test.csv. Free-form classes are listed but left out of the overall scores.
"""

import argparse
from pathlib import Path

import pandas as pd

from legal2a import config
from legal2a import extract as llm
from legal2a.data import as_dict, load_benchmark, load_schema, load_split
from legal2a.review import freeform_classes
from legal2a.scoring import field_accuracy, score_in_schema, value_recall

SCORES = ("valid", "filled", "coverage", "acc_in", "recall_in", "field_acc")


def score_page(page: dict, document_id: int, document_type: str, schema: dict, client) -> dict:
    """Extract one page and score it; a failed call becomes a row, not a crash."""
    try:
        result = llm.extract(page["image"], schema, client)
        truth = as_dict(page["true_json_output"])
        return dict(
            id=document_id,
            cls=document_type,
            valid=result["valid"],
            filled=round(result["filled"], 2),
            **score_in_schema(result["data"], truth, schema),
            field_acc=field_accuracy(result["data"], truth),
            value_recall=value_recall(result["data"], truth),
            first_error=(result["errors"] or [""])[0][:120],
        )
    except Exception as error:
        empty = dict.fromkeys(("coverage", "acc_in", "recall_in", "field_acc", "value_recall"))
        message = ("CALL FAILED: " + str(error))[:120]
        return dict(id=document_id, cls=document_type, valid=False, filled=0.0, **empty, first_error=message)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m legal2a test-extraction", description=__doc__.split("\n")[0])
    parser.add_argument("cache", nargs="?", type=Path, help="embeddings folder (default: data/embeddings)")
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--split", default="val")
    args = parser.parse_args(argv)

    split = load_split(args.cache)
    client = llm.make_client()
    free = freeform_classes()
    ds = load_benchmark()
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for document_type, group in split[(split.split == args.split) & (split.label != "Unknown")].groupby("label"):
        schema = load_schema(document_type)
        for document_id in group["id"].head(args.per_class):
            rows.append(score_page(ds[int(document_id)], document_id, document_type, schema, client))
            print(rows[-1])
            pd.DataFrame(rows).to_csv(config.EXTRACTION_TEST, index=False)

    table = pd.DataFrame(rows)
    print("\nPER CLASS")
    per_class = table.groupby("cls").agg(n=("id", "size"), **{name: (name, "mean") for name in SCORES})
    print(per_class.round(2).to_string())
    scored = table[~table.cls.isin(free)]
    print("\nFREE-FORM classes (no shared structure -> always human review, not scored):", sorted(free) or "none")
    print(
        "OVERALL on scored classes: valid %.0f%% | coverage %.2f | accuracy on schema fields %.2f | "
        "recall on schema fields %.2f | accuracy on ALL key values %.2f"
        % (
            100 * scored.valid.mean(),
            scored.coverage.mean(),
            scored.acc_in.mean(),
            scored.recall_in.mean(),
            scored.field_acc.mean(),
        )
    )
    print(
        "coverage = share of the answer key's values that the schema has a field for; "
        "'on schema fields' scores only those."
    )


if __name__ == "__main__":
    main()
