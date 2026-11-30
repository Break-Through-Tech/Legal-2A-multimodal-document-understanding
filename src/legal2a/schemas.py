"""Build ONE extraction schema per class from the dataset's per-page schemas (train split only).

Each schema keeps the MOST COMMON fields of its class: every field found in at least min_freq of the class's pages,
but at least min_fields and at most max_fields. A class with fewer than free_below common fields is FREE-FORM:
its pages share no structure, so they always go to a person.
Writes schemas/<CLASS>.json, schemas/_freeform.json and schemas/_report.csv (class, field path, share of pages).
"""

import argparse
import collections
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from legal2a import config
from legal2a.data import as_dict, load_benchmark, load_split

VALID = {"string", "number", "integer", "boolean", "object", "array", "null"}


def types_of(node: dict) -> set[str]:
    """The valid JSON types of a schema node."""
    t = node.get("type")
    ts = set([t] if isinstance(t, str) else (t or []))
    out = set()
    for x in ts:  # the dataset has odd types such as "enum": treat as string, drop anything else unknown
        if x in VALID:
            out.add(x)
        elif x == "enum":
            out.add("string")
    return out


def merge(a: dict | None, b: dict | None) -> dict:
    """Union of two schema nodes (recursive)."""
    if a is None:
        return json.loads(json.dumps(b))
    if b is None:
        return json.loads(json.dumps(a))
    out = {}
    ts = types_of(a) | types_of(b)
    if ts:
        out["type"] = sorted(ts)
    desc = a.get("description") or b.get("description")
    if desc:
        out["description"] = desc
    if a.get("enum") and b.get("enum"):
        seen = {}
        for v in list(a["enum"]) + list(b["enum"]):
            seen[json.dumps(v)] = v
        out["enum"] = list(seen.values())
    if "object" in ts:
        props = {}
        for k in set(a.get("properties", {})) | set(b.get("properties", {})):
            props[k] = merge(a.get("properties", {}).get(k), b.get("properties", {}).get(k))
        out["properties"] = props
    if "array" in ts:
        ia, ib = a.get("items"), b.get("items")
        if ia or ib:
            out["items"] = merge(ia, ib)
    return out


def paths(node: dict, prefix: str = "") -> list[str]:
    """All property paths in one schema, e.g. 'items[].amount'."""
    res = []
    for k, v in node.get("properties", {}).items():
        p = f"{prefix}.{k}" if prefix else k
        res.append(p)
        res += paths(v, p)
    if "items" in node and isinstance(node["items"], dict):
        res += paths(node["items"], prefix + "[]")
    return res


def finalize(node: dict, prune: Callable[[str], bool] = lambda p: False, prefix: str = "") -> dict:
    """Make every field optional + nullable, forbid unknown fields (so output stays inside the class schema)."""
    out = dict(node)
    ts = set(types_of(node))
    ts.add("null")
    out["type"] = sorted(ts)
    if "enum" in out and None not in out["enum"]:
        out["enum"] = list(out["enum"]) + [None]  # null must stay allowed
    if "object" in ts and "properties" in node:
        out["properties"] = {
            k: finalize(v, prune, f"{prefix}.{k}" if prefix else k)
            for k, v in node["properties"].items()
            if not prune(f"{prefix}.{k}" if prefix else k)
        }
        out["required"] = []
        out["additionalProperties"] = False
    if "array" in ts and isinstance(node.get("items"), dict):
        out["items"] = finalize(node["items"], prune, prefix + "[]")
    return out


def n_kept(schema: dict) -> int:
    """Number of fields in a finished schema (all layouts together)."""
    if "anyOf" in schema:
        return sum(n_kept(s) for s in schema["anyOf"])
    return len(paths(schema))


def build(
    df_schemas: list, min_freq: float = 0.0, max_fields: int | None = None, min_fields: int = 0
) -> tuple[dict, dict[str, float]]:
    """df_schemas: schema dicts of ONE class -> (schema, {path: share of documents that have it}).
    Keeps the MOST COMMON fields: every field with share >= min_freq, but at least min_fields and at most max_fields."""
    docs = [as_dict(s) for s in df_schemas]
    merged, counts = None, collections.Counter()
    for s in docs:
        merged = merge(merged, s)
        counts.update(set(paths(s)))
    freq = {p: c / len(docs) for p, c in counts.items()}
    order = sorted(
        freq, key=lambda p: (-freq[p], p.count(".") + p.count("[]"), p)
    )  # most common first; parents before children on ties
    n = sum(freq[p] >= min_freq for p in order)
    if min_fields:
        n = max(n, min(min_fields, len(order)))
    if max_fields:
        n = min(n, max_fields)
    keep = set(order[:n])
    schema = finalize(merged, prune=lambda p: p not in keep)
    schema["$schema"] = "http://json-schema.org/draft-07/schema#"
    return schema, freq


def split_variants(docs: list, dist: float = 0.4, min_docs: int = 3, max_variants: int = 4) -> list[list[int]]:
    """Group a class's documents by how similar their field lists are (Jaccard distance, average linkage).
    Returns a list of index groups. Small groups are merged into the nearest big one."""
    sets = [set(paths(as_dict(s))) for s in docs]
    n = len(sets)
    if n < 2 or max_variants < 2:
        return [list(range(n))]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            u = len(sets[i] | sets[j]) or 1
            D[i, j] = 1 - len(sets[i] & sets[j]) / u
    labels = fcluster(linkage(squareform(D, checks=False), "average"), t=dist, criterion="distance")
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(int(label), []).append(i)
    groups = sorted(groups.values(), key=len, reverse=True)
    keep = [g for g in groups if len(g) >= min_docs][:max_variants] or [groups[0]]
    for g in groups:
        if any(g is k for k in keep):
            continue
        k = min(keep, key=lambda k: np.mean([D[i, j] for i in g for j in k]))
        k.extend(g)
    return keep


def build_class(
    df_schemas: list,
    min_freq: float = 0.0,
    max_fields: int | None = None,
    dist: float = 0.4,
    min_docs: int = 3,
    max_variants: int = 4,
    min_fields: int = 0,
) -> tuple[dict, list[dict[str, float]], list[int]]:
    """One schema for a class. If the class mixes layouts, the schema is anyOf[variant, variant, ...]."""
    docs = [as_dict(s) for s in df_schemas]
    groups = split_variants(docs, dist, min_docs, max_variants)
    built = [build([docs[i] for i in g], min_freq, max_fields, min_fields) for g in groups]
    if len(built) == 1:
        return built[0][0], [built[0][1]], [len(groups[0])]
    alts = []
    for s, _ in built:
        s = dict(s)
        s.pop("$schema", None)
        alts.append(s)
    return (
        {"$schema": "http://json-schema.org/draft-07/schema#", "anyOf": alts},
        [f for _, f in built],
        [len(g) for g in groups],
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m legal2a build-schemas", description=__doc__.split("\n")[0])
    parser.add_argument("cache", nargs="?", type=Path, help="embeddings folder (default: data/embeddings)")
    parser.add_argument(
        "--min-freq", type=float, default=config.SCHEMA_MIN_FREQ, help="keep fields in at least this share of pages"
    )
    parser.add_argument(
        "--free-below",
        type=int,
        default=config.SCHEMA_FREE_BELOW,
        help="a class with fewer common fields than this is free-form (always human review)",
    )
    parser.add_argument(
        "--min-fields",
        type=int,
        default=config.SCHEMA_MIN_FIELDS,
        help="always keep at least this many of the most common fields",
    )
    parser.add_argument(
        "--max-fields",
        type=int,
        default=config.SCHEMA_MAX_FIELDS,
        help="cap fields per class; lower it if requests are too large",
    )
    parser.add_argument(
        "--variant-dist",
        type=float,
        default=0.4,
        help="how different two field lists must be to count as different layouts (0-1)",
    )
    parser.add_argument(
        "--max-variants", type=int, default=1, help="max layouts per class; 1 = a single schema (default)"
    )
    parser.add_argument("--splits", default="train", help="split rows to learn from (train only: no test leakage)")
    args = parser.parse_args(argv)

    split = load_split(args.cache)
    ds = load_benchmark("id", "json_schema")
    config.SCHEMAS_DIR.mkdir(parents=True, exist_ok=True)
    rows, freeform = [], []
    for cls, group in split[split.split.isin(args.splits.split(","))].groupby("label"):
        if cls == "Unknown":
            continue
        schema, freqs, sizes = build_class(
            [ds[int(i)]["json_schema"] for i in group["id"]],
            args.min_freq,
            args.max_fields,
            args.variant_dist,
            3,
            args.max_variants,
            args.min_fields,
        )
        (config.SCHEMAS_DIR / f"{cls}.json").write_text(json.dumps(schema, indent=2))
        for variant, freq in enumerate(freqs, 1):
            rows += [
                dict(cls=cls, variant=variant, variant_docs=sizes[variant - 1], path=path, share=round(share, 3))
                for path, share in sorted(freq.items())
            ]
        common = sum(share >= args.min_freq for share in freqs[0].values())
        if common < args.free_below:
            freeform.append(cls)
        print(
            f"{cls:28s} docs {len(group):3d} | fields in all docs {len(freqs[0]):4d} | "
            f"common (>= {args.min_freq:.0%}) {common:4d} | kept {n_kept(schema):4d} | layouts {len(sizes)}"
        )
    pd.DataFrame(rows).to_csv(config.SCHEMAS_DIR / "_report.csv", index=False)
    (config.SCHEMAS_DIR / "_freeform.json").write_text(json.dumps(sorted(freeform)))
    print("free-form classes (always human review):", sorted(freeform) or "none")
    print("wrote schemas/*.json and schemas/_report.csv (column variant = layout number)")


if __name__ == "__main__":
    main()
