"""Look at one page: the answer key next to what the model returned, to see why a score is low.

Makes one real language model call.
"""

import argparse
from pathlib import Path

from legal2a import extract as llm
from legal2a.data import as_dict, load_benchmark, load_schema, load_split
from legal2a.scoring import key_values, norm


def show(truth: dict, predicted: dict | None, limit: int = 30) -> None:
    """Print the answer key and the model's value side by side."""
    expected = key_values(truth)
    got = key_values(predicted or {})
    found_values = [norm(v) for v in got.values()]
    print(f"answer key has {len(expected)} values | model returned {len(got)} non-empty values")
    print(f"{'key path':38s} | {'answer key':26s} | {'model, same path':26s} | found elsewhere?")
    for path, value in list(expected.items())[:limit]:
        same = got.get(path)
        shown = str(same)[:26] if same is not None else "-"
        found = "YES" if norm(value) in found_values else "no"
        print(f"{path[:38]:38s} | {str(value)[:26]:26s} | {shown:26s} | {found}")
    extra = [path for path in got if path not in expected]
    print(f"\nmodel values at paths the key does NOT have: {len(extra)} (first few: {extra[:6]})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m legal2a inspect", description=__doc__.split("\n")[0])
    parser.add_argument("cache", type=Path, help="embeddings folder, e.g. data/embeddings")
    parser.add_argument("doc", type=int, help="page id")
    args = parser.parse_args(argv)

    split = load_split(args.cache)
    document_type = split.loc[split.id == args.doc, "label"].iloc[0]
    schema = load_schema(document_type)
    client = llm.make_client()
    page = load_benchmark()[args.doc]
    own = as_dict(page["json_schema"])
    print(f"doc {args.doc} class {document_type}")
    print("this document's OWN top-level fields:", sorted(own.get("properties", {}))[:15])
    print("class schema top-level fields:       ", sorted(schema.get("properties", {}))[:15], "\n")
    result = llm.extract(page["image"], schema, client)
    print("valid:", result["valid"], "| filled:", round(result["filled"], 2), "| errors:", result["errors"][:2], "\n")
    show(as_dict(page["true_json_output"]), result["data"])


if __name__ == "__main__":
    main()
