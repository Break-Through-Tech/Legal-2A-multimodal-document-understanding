"""Classifier training and single-page prediction, on small made-up vectors."""

import joblib
import numpy as np
import pandas as pd
import pytest

from legal2a import classify, config, pipeline
from legal2a.__main__ import main as cli

CLASSES = ["PATENT", "CHART", "Unknown"]


def write_embeddings(folder, shuffle_ids=False):
    """30 pages in 3 well separated classes, each with 4 'rotations' (angle 0 is the clearest)."""
    random = np.random.default_rng(0)
    labels = [CLASSES[i % 3] for i in range(30)]
    split = ["train"] * 18 + ["val"] * 6 + ["test"] * 6
    pd.DataFrame(dict(id=range(30), split=split, label=labels)).to_csv(folder / "split.csv", index=False)
    np.save(folder / "ids.npy", np.arange(30)[::-1] if shuffle_ids else np.arange(30))
    vectors = random.normal(0, 0.05, (4, 30, 8))
    for page, label in enumerate(labels):
        vectors[0, page, CLASSES.index(label)] += 1
        vectors[1:, page, 7] += 1  # the other angles look alike for every class
    np.save(folder / "siglip_rot4.npy", vectors)
    return vectors


def test_classify_then_predict(monkeypatch, page, capsys):
    vectors = write_embeddings(config.EMBEDDINGS_DIR)
    classify.main([])
    table = pd.read_csv(config.PREDICTIONS)
    assert list(table.columns) == ["id", "split", "true", "predicted", "confidence", "angle", "needs_review"]
    assert (table.predicted == table.true).all() and (table.angle == 0).all()
    assert table[table.true == "Unknown"].needs_review.all()
    assert joblib.load(config.CLASSIFIER)["threshold"] == 0.80
    assert "TEST with test-time rotation" in capsys.readouterr().out

    upside_down = vectors[:, 0][[1, 2, 0, 3]]  # the clear view is now at 180 degrees
    monkeypatch.setattr(pipeline, "embed_image", lambda image: upside_down)
    result = pipeline.predict(page)
    assert result["type"] == "PATENT" and result["angle"] == 180
    assert result["needs_review"] == (result["confidence"] < 0.80)


class FixedModel:
    classes_ = np.array(["PATENT", "Unknown"])

    def __init__(self, patent):
        self.row = [patent, 1 - patent]

    def predict_proba(self, vectors):
        return np.tile(self.row, (len(vectors), 1))


@pytest.mark.parametrize(
    ("patent", "document_type", "needs_review"),
    [(0.95, "PATENT", False), (0.80, "PATENT", False), (0.79, "PATENT", True), (0.05, "Unknown", True)],
)
def test_review_flag(monkeypatch, page, patent, document_type, needs_review):
    monkeypatch.setattr(pipeline, "_artifact", dict(model=FixedModel(patent), threshold=0.80))
    monkeypatch.setattr(pipeline, "embed_image", lambda image: np.zeros((4, 8)))
    result = pipeline.predict(page)
    assert (result["type"], result["needs_review"]) == (document_type, needs_review)


def test_pick_angle_takes_the_most_confident_view():
    probabilities = np.array([[[0.6, 0.4]], [[0.1, 0.9]]])  # (2 angles, 1 page, 2 classes)
    kept, best = classify.pick_angle(probabilities)
    assert best.tolist() == [1] and kept.tolist() == [[0.1, 0.9]]


def test_order_mismatch_is_reported():
    write_embeddings(config.EMBEDDINGS_DIR, shuffle_ids=True)
    with pytest.raises(config.SetupError, match="different order"):
        classify.main([])


def test_missing_embeddings(capsys):
    assert cli(["classify"]) == 1
    assert "Put split.csv" in capsys.readouterr().err


def test_missing_classifier(page):
    with pytest.raises(config.SetupError, match="python -m legal2a classify"):
        pipeline.predict(page)


def test_unknown_command(capsys):
    assert cli(["nonsense"]) == 2 and "classify" in capsys.readouterr().out
    assert cli([]) == 0
