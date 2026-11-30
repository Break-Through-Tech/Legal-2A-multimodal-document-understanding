"""Classify one page image with the trained classifier: type, confidence, rotation and the review flag."""

import argparse

import joblib
import pandas as pd
from PIL import Image

from legal2a import config
from legal2a.classify import pick_angle
from legal2a.data import load_benchmark
from legal2a.embed import embed_image

_artifact = None


def _classifier() -> dict:
    """Load outputs/classifier.joblib once."""
    global _artifact
    if _artifact is None:
        _artifact = joblib.load(config.require(config.CLASSIFIER, "Run: python -m legal2a classify"))
    return _artifact


def predict(image: Image.Image) -> dict:
    """dict(type, confidence, angle, needs_review), the same logic as the classify step."""
    artifact = _classifier()
    model = artifact["model"]
    probabilities, best = pick_angle(model.predict_proba(embed_image(image))[:, None])  # one page, 4 angles
    document_type = str(model.classes_[probabilities[0].argmax()])
    confidence = float(probabilities[0].max())
    return dict(
        type=document_type,
        confidence=confidence,
        angle=config.ANGLES[int(best[0])],
        needs_review=document_type == "Unknown" or confidence < artifact["threshold"],
    )


def main(argv: list[str] | None = None) -> None:
    """Self-check: live predictions for 10 test pages must match outputs/predictions.csv."""
    argparse.ArgumentParser(prog="python -m legal2a predict-check", description=main.__doc__).parse_args(argv)
    saved = pd.read_csv(config.require(config.PREDICTIONS, "Run: python -m legal2a classify"))
    saved = saved[saved.split == "test"].head(10)
    ds = load_benchmark("id", "image")
    matches = 0
    for _, row in saved.iterrows():
        live = predict(ds[int(row["id"])]["image"])
        same = (
            live["type"] == row.predicted and live["angle"] == row.angle and live["needs_review"] == row.needs_review
        )
        matches += same
        print(
            f"{row['id']} true={row.true:28s} csv=({row.predicted}, {row.confidence}, {row.angle}) "
            f"live=({live['type']}, {live['confidence']:.3f}, {live['angle']}) {'OK' if same else 'DIFF'}"
        )
    print(matches, "/ 10 match")


if __name__ == "__main__":
    main()
