"""Patient-level aggregation, retrieval, uncertainty, and paired inference."""

from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from scipy.stats import norm, kruskal, mannwhitneyu, pearsonr


def aggregate_patients(patient_ids, predictions, labels):
    by_patient = defaultdict(list)
    truth = {}
    for patient, prediction, label in zip(patient_ids, predictions, labels):
        if patient in truth and not np.array_equal(truth[patient], label):
            raise ValueError("Conflicting clinical labels within patient")
        truth[patient] = label
        by_patient[patient].append(prediction)
    patients = sorted(by_patient)
    return patients, np.array([truth[p] for p in patients]), np.array([np.mean(by_patient[p], axis=0) for p in patients])


def macro_auc(y, probabilities):
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    if probabilities.ndim == 1 or probabilities.shape[1] == 2:
        score = probabilities if probabilities.ndim == 1 else probabilities[:, 1]
        return float(roc_auc_score(y, score))
    return float(np.mean([roc_auc_score(y == c, probabilities[:, c]) for c in range(probabilities.shape[1])]))


def rmse(y, prediction):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(prediction)) ** 2)))


def patient_bootstrap(y, predictions, metric, n=10000, stratify=False, seed=0):
    rng = np.random.default_rng(seed)
    y, predictions = np.asarray(y), np.asarray(predictions)
    strata = [np.flatnonzero(y == value) for value in np.unique(y)] if stratify else [np.arange(len(y))]
    samples = []
    for _ in range(n):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        samples.append(metric(y[indices], predictions[indices]))
    return tuple(np.percentile(samples, [2.5, 97.5]))


def paired_permutation(y, first, second, metric, n=10000, seed=0):
    """One swap per patient, common to all repeated model predictions."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(first), np.asarray(second)
    if len(y) != len(a) or a.shape != b.shape:
        raise ValueError("Patient axis must match in both models")
    repeated_metric = lambda values: float(np.mean([metric(y, values[:, k]) for k in range(values.shape[1])]))
    if a.ndim == 1:
        observed = abs(metric(y, a) - metric(y, b))
    else:
        observed = abs(repeated_metric(a) - repeated_metric(b))
    exceed = 0
    for _ in range(n):
        swap = rng.integers(0, 2, size=len(y)).astype(bool)
        swap = swap.reshape((-1,) + (1,) * (a.ndim - 1))
        left, right = np.where(swap, b, a), np.where(swap, a, b)
        difference = abs((metric(y, left) - metric(y, right)) if a.ndim == 1
                         else (repeated_metric(left) - repeated_metric(right)))
        exceed += difference >= observed - 1e-12
    return (exceed + 1) / (n + 1)


def bh_adjust(pvalues):
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.minimum.accumulate((values[order] * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    result = np.empty_like(values)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def bidirectional_retrieval(images, texts, concept_ids):
    """Concept-level R@1, mAP, AUROC for each retrieval direction."""
    image = np.asarray(images, dtype=float)
    text = np.asarray(texts, dtype=float)
    image /= np.linalg.norm(image, axis=1, keepdims=True)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    relevance = np.asarray(concept_ids)[:, None] == np.asarray(concept_ids)[None, :]
    def scores(similarity):
        hits, aps, aucs = [], [], []
        for values, relevant in zip(similarity, relevance):
            hits.append(bool(relevant[np.argmax(values)]))
            aps.append(average_precision_score(relevant.astype(int), values))
            aucs.append(roc_auc_score(relevant.astype(int), values))
        return dict(R1=float(np.mean(hits)), mAP=float(np.mean(aps)), AUROC=float(np.mean(aucs)))
    similarities = image @ text.T
    return scores(similarities), scores(similarities.T)


def partial_correlation(baseline, predicted, observed):
    baseline = np.asarray(baseline).reshape(-1, 1)
    predicted, observed = np.asarray(predicted), np.asarray(observed)
    p = predicted - LinearRegression().fit(baseline, predicted).predict(baseline)
    o = observed - LinearRegression().fit(baseline, observed).predict(baseline)
    coefficient, pvalue = pearsonr(p, o)
    if len(observed) <= 4:
        raise ValueError("At least five independent patients required")
    z = np.arctanh(np.clip(coefficient, -1 + 1e-12, 1 - 1e-12))
    interval = np.tanh(z + np.array([-1, 1]) * norm.ppf(.975) / np.sqrt(len(o) - 4))
    return float(coefficient), float(pvalue), tuple(interval)


def adjusted_r2(y, x):
    y, x = np.asarray(y), np.asarray(x)
    x = x.reshape(-1, 1) if x.ndim == 1 else x
    n, p = x.shape
    if n <= p + 1:
        raise ValueError("Not enough patients for adjusted R squared")
    score = LinearRegression().fit(x, y).score(x, y)
    return 1 - (1 - score) * (n - 1) / (n - p - 1)


def incremental_adjusted_r2(y, baseline, prediction):
    return adjusted_r2(y, np.column_stack((baseline, prediction))) - adjusted_r2(y, baseline)


def patient_crossfit(features, labels, folds):
    """Generate out-of-fold predicted metrics before second-stage fitting."""
    output = np.full((len(labels),), np.nan)
    for train, valid in folds:
        if np.intersect1d(train, valid).size:
            raise ValueError("Fold leakage")
        model = LinearRegression().fit(np.asarray(features)[train], np.asarray(labels)[train])
        output[valid] = model.predict(np.asarray(features)[valid])
    if not np.isfinite(output).all():
        raise ValueError("Cross-fitting did not cover every patient")
    return output


def clinical_groups(groups):
    return kruskal(*groups) if len(groups) > 2 else mannwhitneyu(*groups, alternative="two-sided")
