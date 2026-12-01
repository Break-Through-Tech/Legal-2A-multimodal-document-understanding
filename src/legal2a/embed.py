"""Turn a page into four SigLIP vectors, one per rotation, so the classifier can handle turned scans."""

import argparse

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

from legal2a import config
from legal2a.data import embeddings_file, load_benchmark, unit

_model = _processor = None


def _load():
    """Load SigLIP once and keep it in memory."""
    global _model, _processor
    if _model is None:
        _model = AutoModel.from_pretrained(config.SIGLIP_MODEL).eval()  # fp32 on CPU (cache was fp16 on GPU)
        _processor = AutoProcessor.from_pretrained(config.SIGLIP_MODEL)
    return _model, _processor


def _square_pad(image: Image.Image) -> Image.Image:
    """RGB on a white square, the same preparation as notebooks/01_siglip_embeddings.ipynb."""
    image = image.convert("RGB")
    side = max(image.size)
    return ImageOps.pad(image, (side, side), color="white")


def embed_image(image: Image.Image) -> np.ndarray:
    """(4, 768) length-1 vectors for the page rotated by 0, 90, 180 and 270 degrees."""
    model, processor = _load()
    pages = [_square_pad(image.rotate(angle, expand=True)) for angle in config.ANGLES]  # counter-clockwise
    with torch.inference_mode():
        features = model.get_image_features(pixel_values=processor(images=pages, return_tensors="pt")["pixel_values"])
        if not torch.is_tensor(features):
            features = features.pooler_output
        return torch.nn.functional.normalize(features.float(), dim=-1).numpy()


def main(argv: list[str] | None = None) -> None:
    """Self-check: live vectors of a few pages must match the cached ones."""
    argparse.ArgumentParser(prog="python -m legal2a embed", description=main.__doc__).parse_args(argv)
    cached = unit(np.load(embeddings_file("siglip_rot4.npy")))
    ds = load_benchmark("id", "image")
    for i in range(0, 1000, 200):
        cosine = (embed_image(ds[i]["image"]) * cached[:, i]).sum(1)
        print(i, "cosine per angle:", cosine.round(4))
        assert cosine[0] > 0.999, "angle 0 mismatch"


if __name__ == "__main__":
    main()
