import numpy as np
import pytest
from keratpartner.evaluation import (aggregate_patients, macro_auc, rmse,
                                     patient_bootstrap, paired_permutation, bh_adjust,
                                     incremental_adjusted_r2)


def test_patient_aggregation_and_leakage():
    ids, y, p = aggregate_patients(["b", "a", "b"], [.2, .8, .4], [0, 1, 0])
    assert ids == ["a", "b"]
    np.testing.assert_allclose(p, [.8, .3])
    assert macro_auc(y, p) == 1
    with pytest.raises(ValueError):
        aggregate_patients(["a", "a"], [.2, .4], [0, 1])


def test_resampling_and_adjustment():
    y = np.array([0, 0, 1, 1])
    a, b = np.array([.1, .3, .7, .9]), np.array([.6, .7, .2, .3])
    low, high = patient_bootstrap(y, a, macro_auc, 100, stratify=True)
    assert 0 <= low <= high <= 1
    assert 0 < paired_permutation(y, a, b, macro_auc, 100) <= 1
    np.testing.assert_allclose(bh_adjust([.01, .03, .04]), [.03, .04, .04])
    assert rmse([0, 2], [0, 0]) == np.sqrt(2)


def test_incremental_adjusted_r2():
    x = np.arange(20, dtype=float)
    y = x + np.sin(x)
    assert np.isfinite(incremental_adjusted_r2(y, x, np.sin(x)))
