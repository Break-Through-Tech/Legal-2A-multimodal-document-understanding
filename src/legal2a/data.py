"""Shared loading helpers: the dataset, the train/val/test split, class schemas and cached vectors."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from legal2a import config

HOW_TO_GET_EMBEDDINGS = (
    "Put split.csv, ids.npy and the siglip*.npy files in data/embeddings/ "
    "(copy them from the benchmark download folders, or make them with notebooks/01_siglip_embeddings.ipynb)."
)


def load_benchmark(*columns: str):
    """The 1,000-page dataset (downloaded on first use). A page's id equals its row number."""
    from datasets import load_dataset  # slow import, only needed here

    ds = load_dataset(config.DATASET, split="test")
    return ds.select_columns(list(columns)) if columns else ds


def as_dict(value: Any) -> Any:
    """The dataset stores schemas and answer keys as JSON text; parse them if needed."""
    return json.loads(value) if isinstance(value, str) else value


def embeddings_file(name: str, folder: Path | None = None) -> Path:
    return config.require((folder or config.EMBEDDINGS_DIR) / name, HOW_TO_GET_EMBEDDINGS)


def load_split(folder: Path | None = None) -> pd.DataFrame:
    """split.csv: one row per page with its id, class label and split."""
    return pd.read_csv(embeddings_file("split.csv", folder))


def load_schema(document_type: str) -> dict:
    path = config.SCHEMAS_DIR / f"{document_type}.json"
    return json.loads(config.require(path, "Run: python -m legal2a build-schemas").read_text())


def unit(vectors: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1."""
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
