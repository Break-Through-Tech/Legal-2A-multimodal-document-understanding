import sys
from pathlib import Path
import pandas as pd
from datasets import load_dataset

cache = Path(sys.argv[1] if len(sys.argv) > 1 else "data/embeddings")
per_class = int(sys.argv[2]) if len(sys.argv) > 2 else 1
sp = pd.read_csv(cache / "split.csv")
val = sp[sp.split == "val"]

ds = load_dataset("getomni-ai/ocr-benchmark", split="test").select_columns(["id", "image"])
out = Path("test_docs"); out.mkdir(exist_ok=True)

for cls, g in val.groupby("label"):
    for i in g["id"].head(per_class):
        ds[int(i)]["image"].convert("RGB").save(out / f"{cls}_{int(i)}.png")
        print("saved", f"{cls}_{int(i)}.png")