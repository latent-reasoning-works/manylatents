"""Tests of manylatents.benchmarking.readers: resolution, knn against sklearn, guards, sparse
input."""
import functools
import json

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from manylatents.benchmarking.readers import (
    BUILTIN_READERS,
    KNN_NEIGHBORS,
    FoldNeighbors,
    FoldPredictions,
    ReaderSpec,
    factory_name,
    fit_predict_holdout,
    holdout_knn_predict,
    holdout_neighbors,
    knn_neighbors,
    knn_predict,
    knn_size,
    out_of_fold,
    reader_params,
    resolve_readers,
)
from manylatents.utils.exceptions import MeasurementUnavailable


def _kfold_vector(n, k=5, seed=0):
    fold = np.empty(n, dtype=np.int64)
    for i, (_, test) in enumerate(
            KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros((n, 1)))):
        fold[test] = i
    return fold


def _codes(labels):
    return np.unique(labels, return_inverse=True)[1].astype(np.int64)


def _refit(make, X, y, fold):
    out = np.empty(len(y), dtype=y.dtype)
    for f in np.unique(fold):
        train, test = fold != f, fold == f
        out[test] = make().fit(X[train], y[train]).predict(X[test])
    return out


def _knn_classifier(k=KNN_NEIGHBORS):
    return Pipeline([("scale", StandardScaler()),
                     ("model", KNeighborsClassifier(n_neighbors=k))])


def _module_factory(kind, seed):
    return DummyClassifier(strategy="most_frequent")


def _module_factory_with_arg(extra, kind, seed):
    return DummyClassifier(strategy="most_frequent")


def test_resolve_default_readers():
    specs = resolve_readers(("baseline", "knn", "linear"))
    assert [s.name for s in specs] == ["baseline", "knn", "linear"]
    assert all(isinstance(s, ReaderSpec) for s in specs)
    assert all(s.builtin and s.factory is None for s in specs)
    assert [s.name for s in resolve_readers(("linear", "knn"))] == ["linear", "knn"]
    assert BUILTIN_READERS == ("baseline", "knn", "linear")

    mixed = resolve_readers({"knn": None, "mine": _module_factory})
    assert [s.name for s in mixed] == ["knn", "mine"]
    assert [s.builtin for s in mixed] == [True, False]
    assert mixed[1].factory is _module_factory


BAD_READERS = {
    "bare_string": "knn",
    "unknown_name": ("knn", "nope"),
    "duplicates": ("knn", "knn"),
    "empty_tuple": (),
    "empty_mapping": {},
    "custom_named_knn": {"knn": _module_factory},
    "none_under_unknown_name": {"nope": None},
    "not_callable": {"mine": 3},
}


@pytest.mark.parametrize("case", list(BAD_READERS), ids=list(BAD_READERS))
def test_resolve_refuses_bad_readers(case):
    with pytest.raises(ValueError):
        resolve_readers(BAD_READERS[case])


def test_custom_factory_gets_kind_and_seed(synth):
    calls = []

    def recording(kind, seed):
        calls.append((kind, seed))
        return DummyClassifier(strategy="most_frequent")

    (spec,) = resolve_readers({"recording": recording})
    assert spec.builtin is False
    X, labels = synth.blobs(n=120)
    y = _codes(labels)
    pred = out_of_fold(spec, X, y, _kfold_vector(120), kind="categorical", seed=7, n_classes=3)
    assert isinstance(pred, FoldPredictions)
    assert calls == [("categorical", 7)] * 5
    assert pred.neighbors is None


@pytest.mark.parametrize("kind", ["categorical", "continuous"])
def test_knn_matches_sklearn(synth, kind):
    X, labels = synth.blobs(n=300, separation=1.5)
    fold = _kfold_vector(300)
    spec = ReaderSpec("knn")
    if kind == "categorical":
        y = _codes(labels)
        pred = out_of_fold(spec, X, y, fold, kind=kind, seed=0, n_classes=3)
        expected = _refit(_knn_classifier, X, y, fold)
        assert pred.values.dtype == np.int64
        np.testing.assert_array_equal(pred.values, expected)
    else:
        y = X[:, 0] + 0.5 * np.random.default_rng(3).normal(size=300)
        pred = out_of_fold(spec, X, y, fold, kind=kind, seed=0)

        def make():
            return Pipeline([("scale", StandardScaler()),
                             ("model", KNeighborsRegressor(n_neighbors=KNN_NEIGHBORS))])

        expected = _refit(make, X, y, fold)
        assert pred.values.dtype == np.float64
        assert np.allclose(pred.values, expected)
    assert isinstance(pred.neighbors, FoldNeighbors)
    assert pred.neighbors.n_neighbors == KNN_NEIGHBORS
    pairs = zip(pred.neighbors.test_rows, pred.neighbors.neighbor_rows, strict=True)
    for f, (rows, nb) in enumerate(pairs):
        np.testing.assert_array_equal(rows, np.flatnonzero(fold == f))
        assert nb.shape == (rows.size, KNN_NEIGHBORS)
        assert np.all(fold[nb] != f)


def test_knn_revote_with_permuted_labels_equals_refit(synth):
    X, labels = synth.blobs(n=300, separation=1.5)
    y = _codes(labels)
    fold = _kfold_vector(300)
    neighbors = knn_neighbors(X, fold)
    for seed in (0, 1, 2):
        y_perm = y[np.random.default_rng(seed).permutation(300)]
        got = knn_predict(neighbors, y_perm, "categorical", n_classes=3)
        np.testing.assert_array_equal(got, _refit(_knn_classifier, X, y_perm, fold))


def test_knn_size_is_capped():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 3))
    fold = rng.permutation(np.repeat([0, 1, 2], 4))
    y = rng.permutation(np.array([0, 1] * 6))
    assert knn_size(fold) == 7
    assert knn_neighbors(X, fold).n_neighbors == 7
    pred = out_of_fold(ReaderSpec("knn"), X, y, fold, kind="categorical", seed=0, n_classes=2)
    assert pred.neighbors.n_neighbors == 7
    np.testing.assert_array_equal(pred.values, _refit(lambda: _knn_classifier(7), X, y, fold))


def test_knn_on_wide_sparse_is_unavailable():
    y = np.random.default_rng(0).integers(0, 2, size=50)
    fold = _kfold_vector(50)
    wide = sp.random(50, 1001, density=0.05, format="csr", random_state=0)
    with pytest.raises(MeasurementUnavailable, match="reduced representation"):
        out_of_fold(ReaderSpec("knn"), wide, y, fold, kind="categorical", seed=0, n_classes=2)
    at_limit = sp.random(50, 1000, density=0.05, format="csr", random_state=0)
    pred = out_of_fold(ReaderSpec("knn"), at_limit, y, fold, kind="categorical", seed=0,
                       n_classes=2)
    assert pred.values.shape == (50,)


def test_knn_sparse_equals_dense():
    Xs = sp.random(200, 50, density=0.3, format="csr", random_state=0)
    assert Xs.getnnz(axis=1).min() > 0
    y = np.random.default_rng(0).integers(0, 2, size=200)
    fold = _kfold_vector(200)
    spec = ReaderSpec("knn")
    sparse_pred = out_of_fold(spec, Xs, y, fold, kind="categorical", seed=0, n_classes=2)
    dense_pred = out_of_fold(spec, Xs.toarray(), y, fold, kind="categorical", seed=0,
                             n_classes=2)
    np.testing.assert_array_equal(sparse_pred.values, dense_pred.values)


def test_linear_accepts_sparse():
    Xs = sp.random(200, 50, density=0.3, format="csr", random_state=1)
    y = np.random.default_rng(1).integers(0, 2, size=200)
    pred = out_of_fold(ReaderSpec("linear"), Xs, y, _kfold_vector(200), kind="categorical",
                       seed=0, n_classes=2)
    assert pred.values.shape == (200,)
    assert pred.values.dtype == np.int64
    assert set(np.unique(pred.values)) <= {0, 1}


def test_every_row_is_predicted_once(synth):
    X, labels = synth.blobs(n=200, separation=1.5)
    y = _codes(labels)
    fold = np.random.default_rng(5).permutation(np.arange(200) % 4)

    def baseline():
        return DummyClassifier(strategy="most_frequent")

    def linear():
        return Pipeline([("scale", StandardScaler()),
                         ("model", LogisticRegression(max_iter=1000, random_state=0))])

    for name, make in (("baseline", baseline), ("linear", linear)):
        pred = out_of_fold(ReaderSpec(name), X, y, fold, kind="categorical", seed=0,
                           n_classes=3)
        assert pred.values.shape == (200,)
        np.testing.assert_array_equal(pred.values, _refit(make, X, y, fold))

    knn = out_of_fold(ReaderSpec("knn"), X, y, fold, kind="categorical", seed=0, n_classes=3)
    test_rows = knn.neighbors.test_rows
    assert len(test_rows) == 4
    for rows in test_rows:
        assert np.all(np.diff(rows) > 0)
    np.testing.assert_array_equal(np.sort(np.concatenate(test_rows)), np.arange(200))


def test_single_class_training_fold_predicts_that_class():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = np.array([0] * 20 + [1] * 10)
    fold = np.repeat([0, 1, 2], 10)
    for name in ("linear", "knn"):
        pred = out_of_fold(ReaderSpec(name), X, y, fold, kind="categorical", seed=0,
                           n_classes=2)
        assert (pred.values[fold == 2] == 0).all()
        assert pred.single_class_folds == 1


def test_baseline_predicts_most_frequent_and_mean():
    rng = np.random.default_rng(0)
    fold = np.repeat([0, 1, 2], 10)
    y = np.array([0] * 8 + [1] * 2 + [1] * 8 + [2] * 2 + [2] * 8 + [0] * 2)
    order = rng.permutation(30)
    fold, y = fold[order], y[order]
    X = rng.normal(size=(30, 3))
    pred = out_of_fold(ReaderSpec("baseline"), X, y, fold, kind="categorical", seed=0,
                       n_classes=3)
    expected_class = {0: 2, 1: 0, 2: 1}
    for f, cls in expected_class.items():
        assert (pred.values[fold == f] == cls).all()

    y_float = rng.normal(size=30)
    pred = out_of_fold(ReaderSpec("baseline"), X, y_float, fold, kind="continuous", seed=0)
    for f in range(3):
        assert np.allclose(pred.values[fold == f], y_float[fold != f].mean())


def test_convergence_warnings_are_counted(synth):
    X, labels = synth.blobs(n=200)
    y = _codes(labels)
    (spec,) = resolve_readers({"slow": lambda kind, seed: LogisticRegression(max_iter=1)})
    pred = out_of_fold(spec, X, y, _kfold_vector(200), kind="categorical", seed=0, n_classes=3)
    assert pred.convergence_warning_folds == 5
    assert pred.single_class_folds == 0


def test_reader_params_are_json():
    for name in BUILTIN_READERS:
        for kind in ("categorical", "continuous"):
            for sparse in (False, True):
                params = reader_params(ReaderSpec(name), kind, sparse=sparse)
                json.dumps(params, sort_keys=True)

    assert reader_params(ReaderSpec("baseline"), "categorical", sparse=False) == {
        "model": "DummyClassifier", "strategy": "most_frequent"}
    assert reader_params(ReaderSpec("baseline"), "continuous", sparse=False) == {
        "model": "DummyRegressor", "strategy": "mean"}
    knn = reader_params(ReaderSpec("knn"), "categorical", sparse=False, n_neighbors=7)
    assert knn == {"model": "KNeighborsClassifier", "n_neighbors": 7, "weights": "uniform",
                   "scaler": "standard"}
    knn_sparse = reader_params(ReaderSpec("knn"), "continuous", sparse=True)
    assert knn_sparse["model"] == "KNeighborsRegressor"
    assert knn_sparse["n_neighbors"] == 15
    assert knn_sparse["scaler"] == "standard_without_mean"
    assert reader_params(ReaderSpec("linear"), "categorical", sparse=False) == {
        "model": "LogisticRegression", "max_iter": 1000, "scaler": "standard"}
    assert reader_params(ReaderSpec("linear"), "continuous", sparse=True) == {
        "model": "Ridge", "alpha": 1.0, "scaler": "standard_without_mean"}

    (custom,) = resolve_readers({"mine": _module_factory})
    params = reader_params(custom, "categorical", sparse=False)
    assert params == {"factory": factory_name(_module_factory)}
    assert params["factory"].endswith("test_readers._module_factory")

    (partial,) = resolve_readers({"p": functools.partial(_module_factory_with_arg, 3)})
    assert reader_params(partial, "categorical", sparse=False) == {
        "factory": "functools.partial"}

    lam = factory_name(lambda kind, seed: None)
    assert lam.endswith("test_reader_params_are_json.<locals>.<lambda>")
    for value in (params["factory"], lam, factory_name(partial.factory)):
        assert "0x" not in value


class _NoDense(sp.csr_matrix):
    def toarray(self, *args, **kwargs):
        raise AssertionError("the reader densified a sparse matrix")

    def todense(self, *args, **kwargs):
        raise AssertionError("the reader densified a sparse matrix")


def test_sparse_input_is_not_densified():
    base = sp.random(120, 30, density=0.3, format="csr", random_state=2)
    Xs = _NoDense(base)
    y = np.random.default_rng(2).integers(0, 2, size=120)
    for name in ("baseline", "linear"):
        pred = out_of_fold(ReaderSpec(name), Xs, y, _kfold_vector(120), kind="categorical",
                           seed=0, n_classes=2)
        assert pred.values.shape == (120,)


# --------------------------------------------------------------------------------------------
# Red tests of G3a (the benchmarking plan, section 5): the holdout fit
# --------------------------------------------------------------------------------------------


def _halves(n=300, seed=0):
    from .conftest import make_blobs

    X, y = make_blobs(n=n, n_classes=3, dim=6, seed=seed)
    codes = np.unique(y, return_inverse=True)[1].astype(np.int64)
    fold = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
    return X, codes, fold, np.flatnonzero(fold == 1), np.flatnonzero(fold == 0)


@pytest.mark.parametrize("reader", ["knn", "linear"])
def test_holdout_matches_the_two_fold_fit(reader):
    X, y, fold, train, test = _halves()
    spec = ReaderSpec(reader)
    oof = out_of_fold(spec, X, y, fold, kind="categorical", seed=0, n_classes=3)
    hold = fit_predict_holdout(spec, X, y, train, test, kind="categorical", seed=0,
                               n_classes=3)
    np.testing.assert_array_equal(hold.values, oof.values[fold == 0])
    assert len(hold.values) == len(test)


def test_holdout_knn_predict_equals_a_refit():
    X, y, _, train, test = _halves()
    y_perm = np.random.default_rng(1).permutation(y)
    neighbors = holdout_neighbors(X, train, test)
    np.testing.assert_array_equal(neighbors.test_rows[0], test)
    assert neighbors.neighbor_rows[0].shape == (len(test), neighbors.n_neighbors)
    assert set(np.unique(neighbors.neighbor_rows[0])) <= set(train)
    refit = fit_predict_holdout(ReaderSpec("knn"), X, y_perm, train, test, kind="categorical",
                                seed=0, n_classes=3)
    np.testing.assert_array_equal(holdout_knn_predict(neighbors, y_perm, "categorical", 3),
                                  refit.values)


@pytest.mark.parametrize("reader", ["knn", "linear"])
def test_holdout_never_reads_test_labels(reader):
    X, y, _, train, test = _halves()
    changed = y.copy()
    changed[test] = (changed[test] + 1) % 3
    spec = ReaderSpec(reader)
    a = fit_predict_holdout(spec, X, y, train, test, kind="categorical", seed=0, n_classes=3)
    b = fit_predict_holdout(spec, X, changed, train, test, kind="categorical", seed=0,
                            n_classes=3)
    np.testing.assert_array_equal(a.values, b.values)


def _one_iter(kind, seed):
    return LogisticRegression(max_iter=1)


def test_holdout_counters():
    X, y, _, train, test = _halves()
    single = y.copy()
    single[train] = 0
    linear = fit_predict_holdout(ReaderSpec("linear"), X, single, train, test,
                                 kind="categorical", seed=0, n_classes=3)
    assert linear.single_class_folds == 1
    assert linear.convergence_warning_folds == 0
    np.testing.assert_array_equal(linear.values, np.zeros(len(test)))
    spec = ReaderSpec("one_iter", functools.partial(_one_iter))
    slow = fit_predict_holdout(spec, X, y, train, test, kind="categorical", seed=0,
                               n_classes=3)
    assert slow.convergence_warning_folds == 1
    assert slow.single_class_folds == 0


def test_holdout_knn_guards():
    wide = sp.random(40, 1200, density=0.01, random_state=0, format="csr")
    train, test = np.arange(20), np.arange(20, 40)
    with pytest.raises(MeasurementUnavailable, match="more than 1,000 features"):
        holdout_neighbors(wide, train, test)
    X = np.random.default_rng(0).normal(size=(10, 3))
    with pytest.raises(MeasurementUnavailable, match="too few training rows for knn"):
        holdout_neighbors(X, np.array([0]), np.arange(1, 10))
    small = holdout_neighbors(X, np.arange(5), np.arange(5, 10))
    assert small.n_neighbors == 4
