"""Train the page classifier (logistic regression on SigLIP vectors) and decide 'auto' or 'human review'.

Needs split.csv, ids.npy and siglip_rot4.npy in the embeddings folder: every page is tried in four rotations and
the most confident one wins. Without siglip_rot4.npy it uses siglip_siglip-base-patch16-224.npy and skips rotation.
Writes outputs/classifier.joblib and outputs/predictions.csv.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from legal2a import config
from legal2a.data import embeddings_file, load_split, unit


def pick_angle(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From (angles, pages, classes) keep, per page, the angle with the most confident answer."""
    best = probabilities.max(2).argmax(0)
    return probabilities[best, np.arange(probabilities.shape[1])], best


def report(name: str, labels: np.ndarray, predicted: np.ndarray, confidence: np.ndarray, mask: np.ndarray) -> None:
    """Print scores and the review rule's effect on one split."""
    review = (predicted[mask] == "Unknown") | (confidence[mask] < config.THRESHOLD)
    out_of_scope = labels[mask] == "Unknown"
    print(
        f"{name:34s} macroF1 {f1_score(labels[mask], predicted[mask], average='macro'):.3f} | "
        f"acc {accuracy_score(labels[mask], predicted[mask]):.3f} | "
        f"out-of-scope caught {review[out_of_scope].mean():.0%} ({review[out_of_scope].sum()}/{out_of_scope.sum()}) | "
        f"in-scope sent to human {review[~out_of_scope].mean():.1%} "
        f"({review[~out_of_scope].sum()}/{(~out_of_scope).sum()})"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m legal2a classify", description=__doc__.split("\n")[0])
    parser.add_argument("cache", nargs="?", type=Path, help="embeddings folder (default: data/embeddings)")
    cache = parser.parse_args(argv).cache or config.EMBEDDINGS_DIR

    split = load_split(cache)
    labels = split["label"].to_numpy()
    if not np.array_equal(split["id"].to_numpy(), np.load(embeddings_file("ids.npy", cache))):
        raise config.SetupError("split.csv and ids.npy list the pages in a different order.")
    if (cache / "siglip_rot4.npy").exists():
        vectors = unit(np.load(cache / "siglip_rot4.npy"))  # (angles, pages, 768)
        print("using 4 rotations")
    else:
        vectors = unit(np.load(embeddings_file("siglip_siglip-base-patch16-224.npy", cache)))[None]
        print("WARNING: no siglip_rot4.npy, rotation step skipped")
    train, val, test = [(split["split"] == name).to_numpy() for name in ("train", "val", "test")]

    model = LogisticRegression(C=config.C, max_iter=3000, class_weight="balanced", random_state=config.SEED)
    model.fit(vectors[0][train], labels[train])

    def predict(angles: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probabilities, best = pick_angle(np.stack([model.predict_proba(vectors[a]) for a in range(angles)]))
        return model.classes_[probabilities.argmax(1)], probabilities.max(1), best

    rotations = len(vectors) == 4
    for angles, tag in [(1, "no rotation")] + ([(4, "with test-time rotation")] if rotations else []):
        predicted, confidence, _ = predict(angles)
        report(f"VAL  {tag}", labels, predicted, confidence, val)
        report(f"TEST {tag}", labels, predicted, confidence, test)

    # the saved predictions use rotation whenever it is available
    predicted, confidence, best = predict(len(vectors))
    table = split[["id", "split", "label"]].rename(columns={"label": "true"})
    table = table.assign(predicted=predicted, confidence=confidence.round(3), angle=[config.ANGLES[b] for b in best])
    table["needs_review"] = (table["predicted"] == "Unknown") | (table["confidence"] < config.THRESHOLD)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.PREDICTIONS, index=False)
    joblib.dump(dict(model=model, threshold=config.THRESHOLD, use_rotation=rotations), config.CLASSIFIER)
    print("\nsaved outputs/predictions.csv and outputs/classifier.joblib")
    is_test = table.split == "test"
    print("test docs sent to human:", int(table[is_test].needs_review.sum()), "of", int(is_test.sum()))


if __name__ == "__main__":
    main()
