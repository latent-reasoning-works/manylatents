"""Tests of manylatents.evals.measures: the four measures, the chance levels, the primary table."""
import warnings

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score

from manylatents.evals.measures import (
    MEASURES,
    PRIMARY,
    Measure,
    balanced_accuracy,
    is_primary,
    macro_f1,
    measures_for,
    r2,
    spearman,
)
from manylatents.utils.exceptions import MeasurementUnavailable


def _codes(seed=0, n=200):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 4, size=n)
    y_pred = np.where(rng.random(n) < 0.6, y_true, rng.integers(0, 6, size=n))
    assert set(np.unique(y_pred)) - set(np.unique(y_true))
    return y_true, y_pred


def test_balanced_accuracy_matches_sklearn():
    y_true, y_pred = _codes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = balanced_accuracy_score(y_true, y_pred)
    value = balanced_accuracy(y_true, y_pred)
    assert type(value) is float
    assert value == pytest.approx(expected, abs=1e-12)


def test_macro_f1_matches_sklearn_over_the_true_classes():
    y_true, y_pred = _codes(seed=1)
    y_pred = np.where(y_pred == 3, 0, y_pred)
    expected = f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro",
                        zero_division=0)
    value = macro_f1(y_true, y_pred)
    assert type(value) is float
    assert value == pytest.approx(expected, abs=1e-12)


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, size=100).astype(float)
    b = np.exp(a) + rng.integers(0, 3, size=100)
    value = spearman(a, b)
    assert type(value) is float
    assert value == pytest.approx(spearmanr(a, b)[0], abs=1e-12)
    assert value != pytest.approx(np.corrcoef(a, b)[0, 1], abs=1e-6)


def test_r2_matches_sklearn_and_is_not_clipped():
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=100)
    y_pred = y_true + 0.3 * rng.normal(size=100)
    value = r2(y_true, y_pred)
    assert type(value) is float
    assert value == pytest.approx(r2_score(y_true, y_pred), abs=1e-12)

    bad = -3.0 * y_true
    assert r2(y_true, bad) < 0
    assert r2(y_true, bad) == pytest.approx(r2_score(y_true, bad), abs=1e-12)


def test_constant_vectors_are_unavailable():
    a = np.arange(10, dtype=float)
    const = np.full(10, 2.0)
    with pytest.raises(MeasurementUnavailable):
        spearman(a, const)
    with pytest.raises(MeasurementUnavailable):
        spearman(const, a)
    with pytest.raises(MeasurementUnavailable):
        r2(const, a)
    assert np.isfinite(r2(a, const))


def test_non_finite_and_empty_inputs():
    a = np.array([1.0, np.nan, 3.0])
    b = np.array([1.0, 2.0, 3.0])
    with pytest.raises(MeasurementUnavailable):
        spearman(a, b)
    with pytest.raises(MeasurementUnavailable):
        r2(b, a)
    empty_int = np.array([], dtype=np.int64)
    empty_float = np.array([], dtype=float)
    for fn, empty in ((balanced_accuracy, empty_int), (macro_f1, empty_int),
                      (spearman, empty_float), (r2, empty_float)):
        with pytest.raises(MeasurementUnavailable):
            fn(empty, empty)
    for fn, x, y in ((balanced_accuracy, np.array([0, 1, 1]), np.array([0, 1])),
                     (macro_f1, np.array([0, 1, 1]), np.array([0, 1])),
                     (spearman, np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0])),
                     (r2, np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))):
        with pytest.raises(ValueError) as info:
            fn(x, y)
        assert not isinstance(info.value, MeasurementUnavailable)


def test_chance_levels():
    y_codes = np.array([0, 1, 3, 3, 1, 0])
    assert MEASURES["balanced_accuracy"].chance(y_codes) == pytest.approx(1 / 3)
    assert MEASURES["macro_f1"].chance(y_codes) is None
    y_float = np.array([0.5, 1.5, 2.5])
    assert MEASURES["spearman"].chance(y_float) == 0.0
    assert MEASURES["r2"].chance(y_float) == 0.0


def test_constant_predictor_scores_chance():
    y_true = np.array([0, 0, 2, 2, 2, 3, 3, 0, 3])
    y_pred = np.zeros_like(y_true)
    assert balanced_accuracy(y_true, y_pred) == 1 / 3


def test_primary_table():
    assert PRIMARY == {"categorical": ("knn", "balanced_accuracy"),
                       "continuous": ("knn", "spearman")}
    assert is_primary("categorical", "knn", "balanced_accuracy") is True
    assert is_primary("continuous", "knn", "spearman") is True
    assert is_primary("categorical", "linear", "balanced_accuracy") is False
    assert is_primary("categorical", "knn", "macro_f1") is False
    assert is_primary("continuous", "knn", "r2") is False


def test_measures_for_kind():
    categorical = measures_for("categorical")
    continuous = measures_for("continuous")
    assert [m.name for m in categorical] == ["balanced_accuracy", "macro_f1"]
    assert [m.name for m in continuous] == ["spearman", "r2"]
    assert all(isinstance(m, Measure) and m.kind == "categorical" for m in categorical)
    assert all(isinstance(m, Measure) and m.kind == "continuous" for m in continuous)
    with pytest.raises(ValueError):
        measures_for("ordinal")
