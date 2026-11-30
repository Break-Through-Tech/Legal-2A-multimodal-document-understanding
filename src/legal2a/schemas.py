"""Build ONE schema per in-scope class from the dataset's own per-document schemas.
For each class, the schema contains every field that appears in that class's TRAIN documents (union),
so the model may only return fields that class's files actually have.

Usage: python build_schemas.py data/embeddings [--min-freq 0.0]
Writes: schemas/<CLASS>.json and schemas/_report.csv  (class, field path, share of docs having it)
"""
import sys, json, argparse, collections
from pathlib import Path
import numpy as np, pandas as pd

def as_dict(s):
    return json.loads(s) if isinstance(s, str) else s

VALID = {"string", "number", "integer", "boolean", "object", "array", "null"}

def types_of(node):
    t = node.get("type")
    ts = set([t] if isinstance(t, str) else (t or []))
    out = set()
    for x in ts:                      # the dataset has odd types such as "enum": treat as string, drop anything else unknown
        if x in VALID: out.add(x)
        elif x == "enum": out.add("string")
    return out

def merge(a, b):
    """Union of two schema nodes (recursive)."""
    if a is None: return json.loads(json.dumps(b))
    if b is None: return json.loads(json.dumps(a))
    out = {}
    ts = types_of(a) | types_of(b)
    if ts: out["type"] = sorted(ts)
    desc = a.get("description") or b.get("description")
    if desc: out["description"] = desc
    if a.get("enum") and b.get("enum"):
        seen = {}
        for v in list(a["enum"]) + list(b["enum"]): seen[json.dumps(v)] = v
        out["enum"] = list(seen.values())
    if "object" in ts:
        props = {}
        for k in set(a.get("properties", {})) | set(b.get("properties", {})):
            props[k] = merge(a.get("properties", {}).get(k), b.get("properties", {}).get(k))
        out["properties"] = props
    if "array" in ts:
        ia, ib = a.get("items"), b.get("items")
        if ia or ib: out["items"] = merge(ia, ib)
    return out

def paths(node, prefix=""):
    """All property paths in one schema, e.g. 'items[].amount'."""
    res = []
    for k, v in node.get("properties", {}).items():
        p = f"{prefix}.{k}" if prefix else k
        res.append(p); res += paths(v, p)
    if "items" in node and isinstance(node["items"], dict):
        res += paths(node["items"], prefix + "[]")
    return res

def finalize(node, prune=lambda p: False, prefix=""):
    """Make every field optional + nullable, forbid unknown fields (so output stays inside the class schema)."""
    out = dict(node)
    ts = set(types_of(node)); ts.add("null"); out["type"] = sorted(ts)
    if "enum" in out and None not in out["enum"]: out["enum"] = list(out["enum"]) + [None]   # null must stay allowed
    if "object" in ts and "properties" in node:
        out["properties"] = {k: finalize(v, prune, f"{prefix}.{k}" if prefix else k)
                             for k, v in node["properties"].items() if not prune(f"{prefix}.{k}" if prefix else k)}
        out["required"] = []; out["additionalProperties"] = False
    if "array" in ts and isinstance(node.get("items"), dict):
        out["items"] = finalize(node["items"], prune, prefix + "[]")
    return out

def n_kept(schema):
    if "anyOf" in schema: return sum(n_kept(s) for s in schema["anyOf"])
    return len(paths(schema))

def build(df_schemas, min_freq=0.0, max_fields=None, min_fields=0):
    """df_schemas: schema dicts of ONE class -> (schema, {path: share of documents that have it}).
    Keeps the MOST COMMON fields: every field with share >= min_freq, but at least min_fields and at most max_fields."""
    docs = [as_dict(s) for s in df_schemas]
    merged, counts = None, collections.Counter()
    for s in docs:
        merged = merge(merged, s)
        counts.update(set(paths(s)))
    freq = {p: c / len(docs) for p, c in counts.items()}
    order = sorted(freq, key=lambda p: (-freq[p], p.count(".") + p.count("[]"), p))   # most common first; parents before children on ties
    n = sum(freq[p] >= min_freq for p in order)
    if min_fields: n = max(n, min(min_fields, len(order)))
    if max_fields: n = min(n, max_fields)
    keep = set(order[:n])
    schema = finalize(merged, prune=lambda p: p not in keep)
    schema["$schema"] = "http://json-schema.org/draft-07/schema#"
    return schema, freq

def split_variants(docs, dist=0.4, min_docs=3, max_variants=4):
    """Group a class's documents by how similar their field lists are (Jaccard distance, average linkage).
    Returns a list of index groups. Small groups are merged into the nearest big one."""
    import numpy as np
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    sets = [set(paths(as_dict(s))) for s in docs]; n = len(sets)
    if n < 2 or max_variants < 2: return [list(range(n))]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            u = len(sets[i] | sets[j]) or 1
            D[i, j] = 1 - len(sets[i] & sets[j]) / u
    labels = fcluster(linkage(squareform(D, checks=False), "average"), t=dist, criterion="distance")
    groups = {}
    for i, l in enumerate(labels): groups.setdefault(int(l), []).append(i)
    groups = sorted(groups.values(), key=len, reverse=True)
    keep = [g for g in groups if len(g) >= min_docs][:max_variants] or [groups[0]]
    for g in groups:
        if any(g is k for k in keep): continue
        k = min(keep, key=lambda k: np.mean([D[i, j] for i in g for j in k]))
        k.extend(g)
    return keep

def build_class(df_schemas, min_freq=0.0, max_fields=None, dist=0.4, min_docs=3, max_variants=4, min_fields=0):
    """One schema for a class. If the class mixes layouts, the schema is anyOf[variant, variant, ...]."""
    docs = [as_dict(s) for s in df_schemas]
    groups = split_variants(docs, dist, min_docs, max_variants)
    built = [build([docs[i] for i in g], min_freq, max_fields, min_fields) for g in groups]
    if len(built) == 1: return built[0][0], [built[0][1]], [len(groups[0])]
    alts = []
    for s, _ in built: s = dict(s); s.pop("$schema", None); alts.append(s)
    return {"$schema": "http://json-schema.org/draft-07/schema#", "anyOf": alts}, [f for _, f in built], [len(g) for g in groups]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cache"); ap.add_argument("--min-freq", type=float, default=0.5, help="keep fields that appear in at least this share of the class documents (default 0.5)")
    ap.add_argument("--free-below", type=int, default=5, help="a class with fewer than this many common fields is FREE-FORM: its documents have no shared structure, so it is always sent to human review")
    ap.add_argument("--min-fields", type=int, default=20, help="but always keep at least this many of the most common fields (for classes with no common fields)")
    ap.add_argument("--max-fields", type=int, default=100, help="cap fields per class (keeps the most common); lower it if requests are too large")
    ap.add_argument("--variant-dist", type=float, default=0.4, help="how different two documents' field lists must be to count as different layouts (0-1)")
    ap.add_argument("--max-variants", type=int, default=1, help="max layouts per class; 1 = a single schema of the most common fields (default)")
    ap.add_argument("--splits", default="train", help="which split rows to learn schemas from (default train only: no test leakage)")
    a = ap.parse_args()
    from datasets import load_dataset
    sp = pd.read_csv(Path(a.cache) / "split.csv")
    ds = load_dataset("getomni-ai/ocr-benchmark", split="test").select_columns(["id", "json_schema"])
    Path("schemas").mkdir(exist_ok=True); rows = []; freeform = []
    use = sp[sp.split.isin(a.splits.split(","))]
    for cls, g in use.groupby("label"):
        if cls == "Unknown": continue
        schema, freqs, sizes = build_class([ds[int(i)]["json_schema"] for i in g["id"]], a.min_freq, a.max_fields, a.variant_dist, 3, a.max_variants, a.min_fields)
        (Path("schemas") / f"{cls}.json").write_text(json.dumps(schema, indent=2))
        for v, f in enumerate(freqs, 1):
            rows += [dict(cls=cls, variant=v, variant_docs=sizes[v - 1], path=p, share=round(s, 3)) for p, s in sorted(f.items())]
        common = sum(s >= a.min_freq for s in freqs[0].values())
        if common < a.free_below: freeform.append(cls)
        print(f"{cls:28s} docs {len(g):3d} | fields in all docs {len(freqs[0]):4d} | common (>= {a.min_freq:.0%}) {common:4d} | kept {n_kept(schema):4d} | layouts {len(sizes)}")
    pd.DataFrame(rows).to_csv("schemas/_report.csv", index=False)
    Path("schemas/_freeform.json").write_text(json.dumps(sorted(freeform)))
    print("free-form classes (always human review):", sorted(freeform) or "none")
    print("wrote schemas/*.json and schemas/_report.csv (column variant = layout number)")