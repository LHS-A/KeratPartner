"""Equations (2), (4), and (5) of the KeratPartner manuscript."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


def global_target(value: float, low: float, high: float, iqr: float) -> np.ndarray:
    """Eq. (2): reduced, within-reference, elevated weights."""
    if not (np.isfinite([value, low, high, iqr]).all() and low <= high and iqr > 0):
        raise ValueError("Valid measurement, ordered reference interval, and positive IQR required")
    minus = float(np.clip((low - value) / iqr, 0, 1))
    plus = float(np.clip((value - high) / iqr, 0, 1))
    return np.array([minus, 1 - minus - plus, plus], dtype=np.float64)


@dataclass(frozen=True)
class Annotation:
    patient_id: str
    cluster: int
    attribute: str
    value: int | None


def propagate(
    annotations: Iterable[Annotation], target_patient: str, cluster: int,
    attribute: str, similarity: float, min_patients: int = 3,
    agreement: float = .80, min_similarity: float = .85,
) -> np.ndarray | None:
    """Eq. (4): leave-target-patient-out, equal weight per source patient.

    Missing or uncertain direct annotations never contribute as negatives.
    """
    by_patient = defaultdict(list)
    for a in annotations:
        if a.patient_id != target_patient and a.cluster == cluster and a.attribute == attribute and a.value is not None:
            if a.value not in (0, 1):
                raise ValueError("Direct annotation must be 0, 1, or missing")
            by_patient[a.patient_id].append(a.value)
    if len(by_patient) < min_patients or similarity < min_similarity:
        return None
    positive = float(np.mean([np.mean(values) for values in by_patient.values()]))
    if max(positive, 1 - positive) < agreement:
        return None
    return np.array([1 - positive, positive], dtype=np.float64)


def semantic_prototype(description_embeddings: torch.Tensor) -> torch.Tensor:
    """Eq. (5): normalize each equivalent description, average, normalize."""
    if description_embeddings.ndim != 2 or description_embeddings.shape[0] == 0:
        raise ValueError("Expected nonempty [descriptions, dimension] tensor")
    return F.normalize(F.normalize(description_embeddings, dim=-1).mean(dim=0), dim=-1)


def patient_reference(records, lower=.05, upper=.95):
    """Patient-balanced empirical reference and IQR (one unit weight per patient).

    Records are (patient_id, measurement). Equalizes patients by their number
    of valid images before computing weighted empirical quantiles.
    """
    valid = [(p, float(x)) for p, x in records if x is not None and np.isfinite(x)]
    if not valid:
        raise ValueError("No finite measurements")
    counts = defaultdict(int)
    for patient, _ in valid:
        counts[patient] += 1
    ordered = sorted(valid, key=lambda item: item[1])
    values = np.array([x for _, x in ordered])
    weights = np.array([1 / counts[p] for p, _ in ordered], dtype=float)
    cdf = np.cumsum(weights) / weights.sum()
    q = lambda p: float(values[np.searchsorted(cdf, p, side="left")])
    return q(lower), q(upper), q(.75) - q(.25)
