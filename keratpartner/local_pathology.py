"""Equation (3), patient-balanced spherical clustering, and expert region records."""

from collections import defaultdict
import numpy as np
from scipy.ndimage import label
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


ATTRIBUTES = (
    "Marked nerve tortuosity", "Nerve loops", "Irregular nerve branching",
    "Nerve fiber thinning", "Segmental nerve thickening", "Focal nerve swelling",
    "Bulbous nerve termination", "Prominent nerve beading",
    "Non-dendritiform immune-like cells", "Sparsely dendritiform immune-like cells",
    "Highly dendritiform immune-like cells", "Local immune cell aggregation",
)


def normal_memory(patch_records, per_patient=128, seed=0):
    """Records (patient ID, [patches, dimension]) from training healthy bank."""
    rng = np.random.default_rng(seed)
    by_patient = defaultdict(list)
    for patient, features in patch_records:
        by_patient[patient].append(np.asarray(features))
    if not by_patient:
        raise ValueError("Empty normal bank")
    bank = []
    for patient in sorted(by_patient):
        candidates = np.concatenate(by_patient[patient])
        indices = rng.choice(len(candidates), min(per_patient, len(candidates)), replace=False)
        bank.append(candidates[indices])
    return normalize(np.concatenate(bank))


def anomaly_scores(patches, bank, chunk_size=4096):
    """Eq. (3): 1 - maximum cosine similarity to healthy spatial features."""
    query = normalize(np.asarray(patches))
    bank = normalize(np.asarray(bank))
    return np.concatenate([1 - (part @ bank.T).max(axis=1)
                           for part in np.array_split(query, max(1, int(np.ceil(len(query) / chunk_size))))])


def candidate_regions(score_map, threshold):
    """Eight-connected thresholded spatial token components."""
    grid = np.asarray(score_map) > threshold
    components, n = label(grid, structure=np.ones((3, 3), dtype=np.uint8))
    return [np.flatnonzero((components == i).ravel()) for i in range(1, n + 1)]


def region_feature(patches, indices):
    feature = np.asarray(patches)[indices].mean(axis=0)
    norm = np.linalg.norm(feature)
    if norm == 0:
        raise ValueError("Zero-norm region")
    return feature / norm


def spherical_clusters(region_records, clusters=12, per_patient=100, seed=0):
    """Patient-balanced spherical K-means; returned labels remain visual clusters.

    Region records contain patient ID and regional feature. Expert attributes
    are independent of (and must not be inferred directly from) cluster IDs.
    """
    rng = np.random.default_rng(seed)
    by_patient = defaultdict(list)
    for patient, feature in region_records:
        by_patient[patient].append(feature)
    selected = []
    for patient in sorted(by_patient):
        rows = by_patient[patient]
        selected.extend(np.asarray(rows)[rng.choice(len(rows), min(per_patient, len(rows)), replace=False)])
    if len(selected) < clusters:
        raise ValueError("Not enough regions for clustering")
    features = normalize(np.asarray(selected))
    centers = KMeans(n_clusters=clusters, random_state=seed, n_init=10).fit(features).cluster_centers_
    for _ in range(50):
        assignments = np.argmax(features @ normalize(centers).T, axis=1)
        updated = np.array([features[assignments == i].mean(axis=0) if np.any(assignments == i) else centers[i]
                            for i in range(clusters)])
        updated = normalize(updated)
        if np.allclose(updated, normalize(centers), atol=1e-6):
            break
        centers = updated
    return normalize(centers)


def assign_cluster(region, centers):
    normalized = normalize(np.asarray(region)[None])[0]
    similarities = normalize(centers) @ normalized
    index = int(np.argmax(similarities))
    return index, float(similarities[index])
