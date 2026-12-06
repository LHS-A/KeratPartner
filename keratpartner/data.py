"""Patient manifests, image/mask preprocessing, and leakage checks."""

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image


REQUIRED = {"image_id", "patient_id", "image_path", "split", "device", "field_um"}


def load_manifest(path):
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing manifest columns: {REQUIRED - set(reader.fieldnames or [])}")
        records = list(reader)
    if len({r["image_id"] for r in records}) != len(records):
        raise ValueError("Duplicate image ID")
    partitions = defaultdict(set)
    for record in records:
        if not record["patient_id"] or float(record["field_um"]) <= 0:
            raise ValueError("Patient ID and physical calibration are required")
        partitions[record["patient_id"]].add(record["split"])
    if any(len(v) != 1 for v in partitions.values()):
        raise ValueError("Patient appears in multiple partitions")
    return records


def load_ccm(path, mask_path=None, size=384):
    image = Image.open(path).convert("L").resize((size, size), Image.Resampling.BILINEAR)
    intensities = np.asarray(image, dtype=np.float32) / 255
    rgb = np.broadcast_to(intensities[None], (3, size, size)).copy()
    mask = None
    if mask_path:
        label = Image.open(mask_path).convert("L").resize((size, size), Image.Resampling.NEAREST)
        mask = np.asarray(label, dtype=np.uint8) > 0
    return rgb, mask


def token_indices(mask, grid=24):
    """Map a boolean pixel region to spatial indices after its augmentation."""
    region = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255)
    pooled = region.resize((grid, grid), Image.Resampling.BOX)
    return np.flatnonzero(np.asarray(pooled) > 0)


def synchronized_transform(image, mask=None, box=None, rng=None):
    """Rotation/flip applied identically to an image and spatial annotation.

    Coordinates are transformed through a binary region canvas to avoid
    differing integer rounding between pixels and token grids. The valid
    field after rotation is cropped to its largest centered inscribed square.
    """
    rng = np.random.default_rng() if rng is None else rng
    side = image.size[0]
    if image.size != (side, side):
        raise ValueError("Expected square image")
    region = Image.new("L", image.size, 0)
    if box is not None:
        from PIL import ImageDraw
        ImageDraw.Draw(region).rectangle(tuple(box), fill=255)
    angle = float(rng.uniform(0, 90))
    # Crop every rotated field to the central valid square, then resize.
    import math
    theta = math.radians(angle % 90)
    crop_side = int(side / (math.sin(theta) + math.cos(theta)))
    def transform(obj, resample):
        obj = obj.rotate(angle, resample=resample, expand=False)
        a = (side - crop_side) // 2
        obj = obj.crop((a, a, a + crop_side, a + crop_side)).resize((side, side), resample)
        if rng_flip_h:
            obj = obj.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rng_flip_v:
            obj = obj.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return obj
    rng_flip_h, rng_flip_v = bool(rng.integers(2)), bool(rng.integers(2))
    rgb = transform(image, Image.Resampling.BILINEAR)
    region = transform(region, Image.Resampling.NEAREST)
    transformed_mask = transform(mask, Image.Resampling.NEAREST) if mask is not None else None
    new_box = region.getbbox() if box is not None else None
    return rgb, transformed_mask, new_box
