"""Checks that need the real embeddings, dataset, SigLIP model and (for one test) an API key.

Skipped by default. Run with: pytest -m live
Writes only to a temp folder, never to your outputs/.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from legal2a import classify, config, embed, pipeline
from legal2a import extract as llm
from legal2a.data import load_benchmark, load_schema, load_split, unit

pytestmark = pytest.mark.live


@pytest.fixture
def temp_outputs(monkeypatch, tmp_path):
    if not (config.EMBEDDINGS_DIR / "siglip_rot4.npy").exists():
        pytest.skip(f"no embeddings in {config.EMBEDDINGS_DIR}")
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(config, "CLASSIFIER", tmp_path / "classifier.joblib")
    monkeypatch.setattr(config, "PREDICTIONS", tmp_path / "predictions.csv")
    monkeypatch.setattr(pipeline, "_artifact", None)


def test_fixed_split_score(temp_outputs):
    classify.main([])
    table = pd.read_csv(config.PREDICTIONS)
    test = table[table.split == "test"]
    assert f1_score(test.true, test.predicted, average="macro") >= 0.98


def test_live_embeddings_match_the_cache(temp_outputs):
    cached = unit(np.load(config.EMBEDDINGS_DIR / "siglip_rot4.npy"))
    ds = load_benchmark("id", "image")
    for page in (0, 400):
        assert (embed.embed_image(ds[page]["image"]) * cached[:, page]).sum(1).min() > 0.999


def test_live_predictions_match_the_table(temp_outputs, capsys):
    classify.main([])
    pipeline.main([])
    assert "10 / 10 match" in capsys.readouterr().out


def test_one_real_extraction():
    if not config.LLM_API_KEY:
        pytest.skip("no LLM_API_KEY in .env")
    split = load_split()
    page = int(split[(split.split == "val") & (split.label == "PATENT")].id.iloc[0])
    try:
        result = llm.extract(load_benchmark()[page]["image"], load_schema("PATENT"), max_wait=config.APP_MAX_WAIT)
    except Exception as error:
        if llm.is_rate_limit(error):
            pytest.skip(llm.short_error(error))
        raise
    assert isinstance(result["data"], dict) and not result["unreadable"]
