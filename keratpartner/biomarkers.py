"""Twelve image-level CCM biomarkers from calibrated nerve/cell masks.

Main-fiber assignment, dendritic-field boundary and soma localization are
not uniquely specified by the paper; see IMPLEMENTATION_DECISIONS.md.
"""

import numpy as np
from scipy.ndimage import convolve, label
from skimage.measure import regionprops, perimeter
from skimage.morphology import skeletonize


def _neighbors(skeleton):
    return convolve(skeleton.astype(np.int16), np.ones((3, 3), np.int16), mode="constant") - skeleton


def _length_mm(skeleton, pixel_um):
    # Count undirected horizontal/vertical/diagonal edges once each.
    sk = np.asarray(skeleton, bool)
    orthogonal = (sk[:, :-1] & sk[:, 1:]).sum() + (sk[:-1] & sk[1:]).sum()
    diagonal = (sk[:-1, :-1] & sk[1:, 1:]).sum() + (sk[1:, :-1] & sk[:-1, 1:]).sum()
    return float((orthogonal + np.sqrt(2) * diagonal) * pixel_um / 1000)


def _fractal(mask):
    sizes, counts = [], []
    for box in (2, 4, 8, 16, 32, 64):
        h, w = mask.shape
        if min(h, w) < 2 * box:
            break
        padded = np.pad(mask, ((0, (-h) % box), (0, (-w) % box)))
        occupied = padded.reshape(padded.shape[0] // box, box, padded.shape[1] // box, box).any(axis=(1, 3))
        count = int(occupied.sum())
        if count:
            sizes.append(box)
            counts.append(count)
    return float(-np.polyfit(np.log(sizes), np.log(counts), 1)[0]) if len(sizes) >= 2 else np.nan


def nerve_biomarkers(mask, field_um=400):
    binary = np.asarray(mask, bool)
    if binary.ndim != 2 or field_um <= 0:
        raise ValueError("Expected 2D mask with positive field width")
    px = field_um / binary.shape[1]
    area = (binary.shape[0] * px / 1000) * (binary.shape[1] * px / 1000)
    skeleton = skeletonize(binary)
    degree = _neighbors(skeleton)
    branches, n_branch = label(skeleton & (degree >= 3), np.ones((3, 3)))
    # A main fiber cannot be uniquely recovered from a merged binary network.
    # Count connected nerve components; record this explicit operational choice.
    _, n_fibers = label(skeleton, np.ones((3, 3)))
    # Open skeleton paths are separated by removing branch junctions.
    paths, n_paths = label(skeleton & (degree < 3), np.ones((3, 3)))
    curvature = []
    for i in range(1, n_paths + 1):
        path = paths == i
        endpoints = np.argwhere(path & (_neighbors(path) == 1))
        if len(endpoints) == 2:
            chord = np.linalg.norm((endpoints[0] - endpoints[1]) * px) / 1000
            if chord > 0:
                curvature.append(_length_mm(path, px) / chord)
    return {"CNFL": _length_mm(skeleton, px) / area,
            "CNFD": n_fibers / area, "CNBD": n_branch / area,
            "NCI": float(np.mean(curvature)) if curvature else np.nan,
            "CNDf": _fractal(skeleton) if skeleton.any() else np.nan,
            "ACNFA": float(binary.mean())}


def cell_biomarkers(instance_mask, field_um=400):
    """Nonzero integer instance IDs are required for instance-level descriptors."""
    mask = np.asarray(instance_mask)
    if mask.ndim != 2 or field_um <= 0:
        raise ValueError("Expected 2D instance mask with positive field width")
    px = field_um / mask.shape[1]
    area = (mask.shape[0] * px / 1000) * (mask.shape[1] * px / 1000)
    instances = [mask == i for i in np.unique(mask) if i != 0]
    if not instances:
        return dict(LCD=0.0, DFA=np.nan, DTC=np.nan, CP=np.nan, CAR=np.nan, CS=np.nan)
    metrics = []
    for binary in instances:
        props = regionprops(binary.astype(np.uint8))[0]
        sk = skeletonize(binary)
        tips = int((sk & (_neighbors(sk) == 1)).sum())
        metrics.append((props.area * px**2, tips,
                        perimeter(binary) * px,
                        props.axis_major_length / props.axis_minor_length if props.axis_minor_length > 0 else np.nan,
                        props.solidity))
    values = np.asarray(metrics, dtype=float)
    return dict(LCD=len(instances) / area, DFA=float(np.nanmean(values[:, 0])),
                DTC=float(np.nanmean(values[:, 1])), CP=float(np.nanmean(values[:, 2])),
                CAR=float(np.nanmean(values[:, 3])), CS=float(np.nanmean(values[:, 4])))
