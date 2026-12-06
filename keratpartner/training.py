"""Task-specific frozen-backbone training, checkpoints, and few-shot evaluation."""

from pathlib import Path
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import numpy as np


def freeze_backbone(vision, text, projection=None):
    for module in (vision, text, projection):
        if module is not None:
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)


def downstream_optimizer(head):
    return torch.optim.AdamW(head.parameters(), lr=1e-3)


def save_checkpoint(path, model, optimizer, epoch, config):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    epoch=epoch, config=config), path)


def load_checkpoint(path, model, optimizer=None):
    record = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(record["model"])
    if optimizer is not None:
        optimizer.load_state_dict(record["optimizer"])
    return record


def patient_folds(patient_ids, labels, folds=5, seed=0):
    unique = sorted(set(patient_ids))
    patient_labels = []
    for patient in unique:
        values = {label for pid, label in zip(patient_ids, labels) if pid == patient}
        if len(values) != 1:
            raise ValueError("Patient has conflicting labels")
        patient_labels.append(next(iter(values)))
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(unique, patient_labels):
        train_ids, test_ids = {unique[k] for k in train}, {unique[k] for k in test}
        yield (np.flatnonzero([pid in train_ids for pid in patient_ids]),
               np.flatnonzero([pid in test_ids for pid in patient_ids]))


def fit_few_shot(features, patient_ids, labels, development_patients, query_patients,
                 shots, repeats=10, seed=0):
    rng = np.random.default_rng(seed)
    features = np.asarray(features)
    features = features / np.linalg.norm(features, axis=1, keepdims=True)
    patient_ids, labels = np.asarray(patient_ids), np.asarray(labels)
    categories = np.unique(labels)
    support = {c: np.unique(patient_ids[(labels == c) & np.isin(patient_ids, development_patients)]) for c in categories}
    if set(development_patients) & set(query_patients) or any(len(group) < shots for group in support.values()):
        raise ValueError("Disjoint query set and enough support patients are required")
    query = np.isin(patient_ids, query_patients)
    if not query.any():
        raise ValueError("No query images")
    results = []
    for _ in range(repeats):
        selected = np.concatenate([rng.choice(group, shots, replace=False) for group in support.values()])
        train = np.isin(patient_ids, selected)
        counts = {patient: int((patient_ids[train] == patient).sum()) for patient in selected}
        weights = np.array([1 / counts[patient] for patient in patient_ids[train]])
        classifier = LogisticRegression(C=1, max_iter=1000)
        classifier.fit(features[train], labels[train], sample_weight=weights)
        results.append((patient_ids[query], labels[query], classifier.predict_proba(features[query])))
    return results
