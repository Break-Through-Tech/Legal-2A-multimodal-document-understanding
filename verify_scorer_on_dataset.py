"""Check the scorer against the dataset's own true_json_output for every record.

Reads only the id and true_json_output columns; no images are decoded.
"""

import json
import sys

from datasets import load_dataset

from legal2a.config import DATASET
from legal2a.scoring import field_accuracy, flatten, value_recall


def main():
    stream = load_dataset(DATASET, split="test", streaming=True).select_columns(["id", "true_json_output"])

    roots, self_failures, recall_failures, empty_truth, leaves = {}, [], [], 0, []
    seen = 0
    for row in stream:
        raw = row["true_json_output"]
        truth = json.loads(raw) if isinstance(raw, str) else raw
        seen += 1

        kind = type(truth).__name__
        roots[kind] = roots.get(kind, 0) + 1
        if kind != "dict":
            print(f"  root is {kind} for id={row['id']}", flush=True)

        filled = {k: v for k, v in flatten(truth).items() if v not in (None, "", [], {})}
        if not filled:
            empty_truth += 1
            print(f"  truth has no values for id={row['id']}", flush=True)
        else:
            leaves.append(len(filled))
            if field_accuracy(truth, truth) != 1.0:
                self_failures.append(row["id"])
                print(f"  field_accuracy(truth, truth) != 1.0 for id={row['id']}", flush=True)
            if value_recall(truth, truth) != 1.0:
                recall_failures.append(row["id"])
                print(f"  value_recall(truth, truth) != 1.0 for id={row['id']}", flush=True)

        if seen % 200 == 0:
            print(f"  ...{seen} rows", flush=True)

    print()
    print(f"rows checked          : {seen}")
    print(f"root types            : {roots}")
    print(f"truth with no values  : {empty_truth}")
    print(f"field_accuracy != 1.0 : {len(self_failures)} {self_failures[:10]}")
    print(f"value_recall != 1.0   : {len(recall_failures)} {recall_failures[:10]}")
    if leaves:
        leaves.sort()
        print(f"leaves per truth      : min={leaves[0]} median={leaves[len(leaves) // 2]} " f"max={leaves[-1]}")

    failures = (
        len(self_failures)
        + len(recall_failures)
        + empty_truth
        + sum(count for kind, count in roots.items() if kind != "dict")
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
