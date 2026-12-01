"""Save a few validation pages of every class as PNG files, for trying the app by hand."""

import argparse
from pathlib import Path

from legal2a import config
from legal2a.data import load_benchmark, load_split


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m legal2a export-pages", description=__doc__)
    parser.add_argument("cache", nargs="?", type=Path, help="embeddings folder (default: data/embeddings)")
    parser.add_argument("per_class", nargs="?", type=int, default=1)
    args = parser.parse_args(argv)

    split = load_split(args.cache)
    ds = load_benchmark("id", "image")
    config.TEST_PAGES_DIR.mkdir(parents=True, exist_ok=True)
    for document_type, group in split[split.split == "val"].groupby("label"):
        for document_id in group["id"].head(args.per_class):
            name = f"{document_type}_{int(document_id)}.png"
            ds[int(document_id)]["image"].convert("RGB").save(config.TEST_PAGES_DIR / name)
            print("saved", name)


if __name__ == "__main__":
    main()
