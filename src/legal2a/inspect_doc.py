"""Look at ONE document: answer key vs what the model returned, to see WHY a score is low.
Usage: python inspect_doc.py data/embeddings 185        (makes one real LLM call)
"""
import sys, json
from pathlib import Path
import pandas as pd
from legal2a.extract import extract, flatten, norm, make_client

def show(truth, pred, limit=30):
    t = {k: v for k, v in flatten(truth).items() if v not in (None, "", [], {})}
    p = {k: v for k, v in flatten(pred or {}).items() if v not in (None, "", [], {})}
    bag = [norm(v) for v in p.values()]
    print(f"answer key has {len(t)} values | model returned {len(p)} non-empty values")
    print(f"{'key path':38s} | {'answer key':26s} | {'model, same path':26s} | found elsewhere?")
    for k, v in list(t.items())[:limit]:
        same = p.get(k); found = "YES" if norm(v) in bag else "no"
        print(f"{k[:38]:38s} | {str(v)[:26]:26s} | {str(same)[:26] if same is not None else '-':26s} | {found}")
    extra = [k for k in p if k not in t]
    print(f"\nmodel values at paths the key does NOT have: {len(extra)} (first few: {extra[:6]})")
    return len(t), len(p), len(extra)

if __name__ == "__main__":
    from datasets import load_dataset
    cache, doc = sys.argv[1], int(sys.argv[2])
    sp = pd.read_csv(Path(cache) / "split.csv"); cls = sp.loc[sp.id == doc, "label"].iloc[0]
    schema = json.loads((Path("schemas") / f"{cls}.json").read_text())
    d = load_dataset("getomni-ai/ocr-benchmark", split="test")[doc]
    truth = json.loads(d["true_json_output"]) if isinstance(d["true_json_output"], str) else d["true_json_output"]
    own = d["json_schema"]; own = json.loads(own) if isinstance(own, str) else own
    print(f"doc {doc} class {cls}")
    print("this document's OWN top-level fields:", sorted(own.get("properties", {}))[:15])
    print("class schema top-level fields:       ", sorted(schema.get("properties", {}))[:15], "\n")
    r = extract(d["image"], schema, make_client())
    print("valid:", r["valid"], "| filled:", round(r["filled"], 2), "| errors:", r["errors"][:2], "\n")
    show(truth, r["data"])
