"""The readers of ``manylatents.benchmarking``: baseline, knn and linear, and custom factories.

The readers use scikit-learn `NearestNeighbors` directly, not `manylatents.utils.knn`, because
those helpers refuse sparse input, convert to float32 and use FAISS when it is installed, and each
of these breaks the exact equality with `KNeighborsClassifier` that the permutation null relies on.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import issparse
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from manylatents.utils.exceptions import MeasurementUnavailable

BUILTIN_READERS = ("baseline", "knn", "linear")
KNN_NEIGHBORS = 15
KNN_SPARSE_MAX_FEATURES = 1000
ReaderFactory = Callable[[str, int], Any]


def _validate_kind(kind: str) -> None:
    """Reject unsupported target kinds."""
    if kind not in ("categorical", "continuous"):
        raise ValueError("unknown target kind")


def _validate_fold(fold: np.ndarray) -> np.ndarray:
    """Check a fold vector and return it as int64.

    Raises:
        ValueError: The vector is not 1-D, empty, not integer, or its values are not 0..F-1
            with every fold non-empty.
    """
    fold = np.asarray(fold)
    if fold.ndim != 1 or fold.dtype.kind not in "iu" or fold.size == 0:
        raise ValueError("fold must be a non-empty 1-D integer vector")
    if fold.min() < 0:
        raise ValueError("fold values must be non-negative")
    fold = fold.astype(np.int64)
    if np.any(np.bincount(fold) == 0):
        raise ValueError("fold values must be 0..F-1 with no empty fold")
    return fold


def _knn_sparse_guard(X) -> None:
    """Refuse knn on a wide sparse matrix."""
    if issparse(X) and X.shape[1] > KNN_SPARSE_MAX_FEATURES:
        raise MeasurementUnavailable(
            "knn on a sparse representation with more than 1,000 features; "
            "use a reduced representation"
        )


def _knn_guards(X, fold: np.ndarray) -> None:
    """Refuse knn on a wide sparse matrix or on training folds that are too small.

    Raises:
        MeasurementUnavailable: X is sparse with more than ``KNN_SPARSE_MAX_FEATURES`` columns,
            or ``knn_size(fold) < 1``.
    """
    _knn_sparse_guard(X)
    if knn_size(fold) < 1:
        raise MeasurementUnavailable("too few training rows for knn")


@dataclass(frozen=True)
class ReaderSpec:
    """A reader name and its factory (None for the built-in of that name)."""

    name: str
    factory: ReaderFactory | None = None

    @property
    def builtin(self) -> bool:
        """True for a built-in reader."""
        return self.factory is None


@dataclass(frozen=True, eq=False)
class FoldNeighbors:
    """Per fold: the test rows and the row indices of their train neighbours."""

    test_rows: tuple[np.ndarray, ...]
    neighbor_rows: tuple[np.ndarray, ...]
    n_neighbors: int


@dataclass(frozen=True, eq=False)
class FoldPredictions:
    """Pooled out-of-fold predictions of one reader, with fold counters."""

    values: np.ndarray
    neighbors: FoldNeighbors | None
    single_class_folds: int
    convergence_warning_folds: int


def resolve_readers(readers) -> tuple[ReaderSpec, ...]:
    """Turn a sequence of built-in names or a {name: factory | None} mapping into specs.

    Args:
        readers: A sequence of built-in names, or a mapping from a name to ``None`` (a built-in
            name) or to a factory ``factory(kind, seed)`` (a name that is not built-in).

    Returns:
        One spec per reader, in the order of the input.

    Raises:
        ValueError: A bare string, an empty input, an unknown or duplicate built-in name, a
            custom factory under a built-in name, or a value that is neither None nor callable.
    """
    if isinstance(readers, (str, bytes)):
        raise ValueError("readers must be a mapping or iterable of names")
    specs = []
    if isinstance(readers, Mapping):
        for name, value in readers.items():
            if not isinstance(name, str) or not name:
                raise ValueError("reader names must be nonempty strings")
            if value is None:
                if name not in BUILTIN_READERS:
                    raise ValueError("unknown built-in reader")
                specs.append(ReaderSpec(name))
            elif callable(value):
                if name in BUILTIN_READERS:
                    raise ValueError("a custom reader cannot use a built-in name")
                specs.append(ReaderSpec(name, value))
            else:
                raise ValueError("a reader factory must be callable or None")
    else:
        try:
            items = iter(readers)
        except TypeError as exc:
            raise ValueError("readers must be iterable") from exc
        seen = set()
        for name in items:
            if not isinstance(name, str) or name not in BUILTIN_READERS:
                raise ValueError("unknown built-in reader")
            if name in seen:
                raise ValueError("duplicate reader name")
            seen.add(name)
            specs.append(ReaderSpec(name))
    if not specs:
        raise ValueError("at least one reader is required")
    return tuple(specs)


def knn_size(fold: np.ndarray) -> int:
    """The k of the knn reader: ``min(KNN_NEIGHBORS, smallest train-fold size - 1)``.

    One k serves every fold, so the neighbours of all folds have the same shape.

    Raises:
        ValueError: The fold vector is malformed.
    """
    fold = _validate_fold(fold)
    counts = np.bincount(fold)
    return min(KNN_NEIGHBORS, int((len(fold) - counts).min()) - 1)


def knn_neighbors(X, fold: np.ndarray) -> FoldNeighbors:
    """The train neighbours of each test row, per fold, without reading labels.

    In each fold the scaler and the neighbour search are fitted on the train rows only, so a
    test row is never its own neighbour.

    Args:
        X: A dense array or a CSR sparse matrix, one row per entry of ``fold``.
        fold: The fold of each row, values 0..F-1.

    Returns:
        The test rows and their ``knn_size(fold)`` train neighbours, per fold.

    Raises:
        MeasurementUnavailable: The knn guards refuse X or the folds.
        ValueError: The fold vector is malformed or does not match X.
    """
    _knn_guards(X, fold)
    fold = _validate_fold(fold)
    if X.shape[0] != len(fold):
        raise ValueError("X and fold must have the same number of rows")
    k = knn_size(fold)
    test_rows, neighbor_rows = [], []
    for f in range(int(fold.max()) + 1):
        train = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        scaler = StandardScaler(with_mean=not issparse(X))
        scaled_train = scaler.fit_transform(X[train])
        nn = NearestNeighbors(n_neighbors=k).fit(scaled_train)
        ind = nn.kneighbors(scaler.transform(X[test]), return_distance=False)
        test_rows.append(test.astype(np.int64))
        neighbor_rows.append(train[ind].astype(np.int64))
    return FoldNeighbors(tuple(test_rows), tuple(neighbor_rows), k)


def knn_predict(neighbors: FoldNeighbors, y: np.ndarray, kind: str,
                n_classes: int | None = None) -> np.ndarray:
    """Vote (categorical) or average (continuous) the fixed neighbours; output in row order.

    The result for any label vector equals a refit of the knn pipeline with those labels in
    every fold. A tied vote gives the smallest code, as ``KNeighborsClassifier`` does.

    Args:
        neighbors: The output of ``knn_neighbors``.
        y: One label per row: int codes (categorical) or floats (continuous).
        kind: ``"categorical"`` or ``"continuous"``.
        n_classes: The number of codes; defaults to ``y.max() + 1``.

    Returns:
        One prediction per row, int64 (categorical) or float64 (continuous).

    Raises:
        ValueError: An unknown kind, or labels that do not match the neighbours.
    """
    _validate_kind(kind)
    y = np.asarray(y)
    n = sum(len(rows) for rows in neighbors.test_rows)
    if y.ndim != 1 or len(y) != n:
        raise ValueError("y must have one entry per test row")
    if kind == "categorical":
        if y.dtype.kind not in "iu" or np.any(y < 0):
            raise ValueError("categorical codes must be nonnegative integers")
        if n_classes is None:
            if not y.size:
                raise ValueError("cannot infer classes from empty labels")
            n_classes = int(y.max()) + 1
        if not isinstance(n_classes, (int, np.integer)) or n_classes < 1:
            raise ValueError("n_classes must be a positive integer")
        if np.any(y >= n_classes):
            raise ValueError("categorical codes must be smaller than n_classes")
    out = np.empty(n, dtype=np.int64 if kind == "categorical" else np.float64)
    for rows, nb in zip(neighbors.test_rows, neighbors.neighbor_rows, strict=True):
        if kind == "categorical":
            counts = np.zeros((len(rows), n_classes), np.int64)
            for j in range(neighbors.n_neighbors):
                counts[np.arange(len(rows)), y[nb[:, j]]] += 1
            out[rows] = counts.argmax(axis=1)
        else:
            out[rows] = y[nb].mean(axis=1)
    return out


def make_estimator(name: str, kind: str, seed: int, *, sparse: bool,
                   n_neighbors: int = KNN_NEIGHBORS):
    """Build a new built-in estimator.

    Args:
        name: ``"baseline"``, ``"knn"`` or ``"linear"``.
        kind: ``"categorical"`` or ``"continuous"``.
        seed: The ``random_state`` of ``LogisticRegression``.
        sparse: True for a sparse X: the scaler then does not center.
        n_neighbors: The k of the knn reader.

    Returns:
        A new, unfitted scikit-learn estimator.

    Raises:
        ValueError: An unknown name or kind.
    """
    _validate_kind(kind)
    categorical = kind == "categorical"
    if name == "baseline":
        return (DummyClassifier(strategy="most_frequent") if categorical
                else DummyRegressor(strategy="mean"))
    scale = StandardScaler(with_mean=not sparse)
    if name == "knn":
        model = (KNeighborsClassifier(n_neighbors=n_neighbors) if categorical
                 else KNeighborsRegressor(n_neighbors=n_neighbors))
    elif name == "linear":
        model = (LogisticRegression(max_iter=1000, random_state=seed) if categorical
                 else Ridge(alpha=1.0))
    else:
        raise ValueError("unknown built-in reader")
    return Pipeline([("scale", scale), ("model", model)])


def out_of_fold(spec: ReaderSpec, X, y: np.ndarray, fold: np.ndarray, *, kind: str, seed: int,
                n_classes: int | None = None) -> FoldPredictions:
    """Fit the reader on the train rows of each fold and predict its test rows.

    A categorical fold whose train rows hold one class predicts that class without a fit. A
    fit that emits a ``ConvergenceWarning`` is counted; its other warnings are re-emitted.

    Args:
        spec: The reader.
        X: A dense array or a CSR sparse matrix (never densified).
        y: One label per row: int codes (categorical) or floats (continuous).
        fold: The fold of each row, values 0..F-1.
        kind: ``"categorical"`` or ``"continuous"``.
        seed: Passed to the estimator.
        n_classes: The number of codes, for the knn vote.

    Returns:
        The predictions of every row, each from the fold that held it out, and the counters.

    Raises:
        MeasurementUnavailable: The knn guards refuse the input, or a continuous reader
            returned a non-finite prediction.
        ValueError: Malformed inputs, or a prediction of the wrong shape.
    """
    _validate_kind(kind)
    fold = _validate_fold(fold)
    y = np.asarray(y)
    if y.ndim != 1 or X.shape[0] != len(y) or len(y) != len(fold):
        raise ValueError("X, y and fold must have the same number of rows")
    categorical = kind == "categorical"
    single_class_folds = 0
    convergence_warning_folds = 0
    if spec.builtin and spec.name == "knn":
        neighbors = knn_neighbors(X, fold)
        values = knn_predict(neighbors, y, kind, n_classes)
        if categorical:
            single_class_folds = sum(
                int(np.unique(y[fold != f]).size == 1) for f in range(int(fold.max()) + 1)
            )
        return FoldPredictions(values, neighbors, single_class_folds, 0)
    values = np.empty(len(y), dtype=np.int64 if categorical else np.float64)
    for f in range(int(fold.max()) + 1):
        train = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        if categorical and np.unique(y[train]).size == 1:
            p = np.full(len(test), y[train[0]])
            single_class_folds += 1
        else:
            estimator = (spec.factory(kind, seed) if not spec.builtin else
                         make_estimator(spec.name, kind, seed, sparse=issparse(X)))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                estimator.fit(X[train], y[train])
            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                convergence_warning_folds += 1
            for w in caught:
                if not issubclass(w.category, ConvergenceWarning):
                    warnings.warn(w.message, w.category, stacklevel=2)
            p = np.asarray(estimator.predict(X[test]))
        if p.shape != (len(test),):
            raise ValueError("reader predictions must have one entry per test row")
        p = p.astype(np.int64 if categorical else np.float64)
        if not categorical and not np.all(np.isfinite(p)):
            raise MeasurementUnavailable("the reader returned non-finite predictions")
        values[test] = p
    return FoldPredictions(values, None, single_class_folds, convergence_warning_folds)


def reader_params(spec: ReaderSpec, kind: str, *, sparse: bool,
                  n_neighbors: int | None = None) -> dict:
    """A JSON-able description of the reader.

    Args:
        spec: The reader.
        kind: ``"categorical"`` or ``"continuous"``.
        sparse: True for a sparse X (the scaler does not center).
        n_neighbors: The k used by knn; defaults to ``KNN_NEIGHBORS``.

    Returns:
        ``{"factory": ...}`` for a custom reader, else the model and its settings.

    Raises:
        ValueError: An unknown kind or built-in name.
    """
    _validate_kind(kind)
    if not spec.builtin:
        return {"factory": factory_name(spec.factory)}
    categorical = kind == "categorical"
    scaler = "standard_without_mean" if sparse else "standard"
    if spec.name == "baseline":
        return {"model": "DummyClassifier" if categorical else "DummyRegressor",
                "strategy": "most_frequent" if categorical else "mean"}
    if spec.name == "knn":
        return {"model": "KNeighborsClassifier" if categorical else "KNeighborsRegressor",
                "n_neighbors": KNN_NEIGHBORS if n_neighbors is None else int(n_neighbors),
                "weights": "uniform", "scaler": scaler}
    if spec.name == "linear":
        if categorical:
            return {"model": "LogisticRegression", "max_iter": 1000, "scaler": scaler}
        return {"model": "Ridge", "alpha": 1.0, "scaler": scaler}
    raise ValueError("unknown built-in reader")


def factory_name(factory: ReaderFactory) -> str:
    """``module.qualname`` of a factory; never its repr, which holds a memory address.

    A ``functools.partial`` gives ``"functools.partial"``.
    """
    module = getattr(factory, "__module__", None) or type(factory).__module__
    qualname = getattr(factory, "__qualname__", None) or type(factory).__qualname__
    return f"{module}.{qualname}"


def _validate_holdout(X, train, test) -> tuple[np.ndarray, np.ndarray]:
    """Validate disjoint, non-empty vectors of unique row positions."""
    train, test = np.asarray(train), np.asarray(test)
    for rows in (train, test):
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or rows.size == 0:
            raise ValueError("train and test must be non-empty 1-D integer vectors")
        if np.any(rows < 0) or np.any(rows >= X.shape[0]):
            raise ValueError("train and test positions must be within X")
        if np.unique(rows).size != rows.size:
            raise ValueError("train and test must not contain duplicate positions")
    if np.intersect1d(train, test).size:
        raise ValueError("train and test must be disjoint")
    return train, test


def holdout_neighbors(X, train, test) -> FoldNeighbors:
    """Find train neighbours for each test row using only train rows for fitting.

    Args:
        X: A dense array or a CSR sparse matrix.
        train: Non-empty, unique integer positions of train rows in X.
        test: Non-empty, unique integer positions of test rows, disjoint from train.

    Returns:
        One fold with test rows and their train neighbours in the row space of X.

    Raises:
        ValueError: Train or test positions are malformed, overlapping, or out of bounds.
        MeasurementUnavailable: X is too wide and sparse, or too few train rows exist.
    """
    _knn_sparse_guard(X)
    train, test = _validate_holdout(X, train, test)
    k = min(KNN_NEIGHBORS, len(train) - 1)
    if k < 1:
        raise MeasurementUnavailable("too few training rows for knn")
    scaler = StandardScaler(with_mean=not issparse(X))
    scaled_train = scaler.fit_transform(X[train])
    nn = NearestNeighbors(n_neighbors=k).fit(scaled_train)
    ind = nn.kneighbors(scaler.transform(X[test]), return_distance=False)
    return FoldNeighbors((test.astype(np.int64),), (train[ind].astype(np.int64),), k)


def holdout_knn_predict(neighbors: FoldNeighbors, y: np.ndarray, kind: str,
                        n_classes: int | None = None) -> np.ndarray:
    """Vote or average fixed neighbours in concatenated test-row order.

    Args:
        neighbors: Test rows and their train neighbours, indexed in the row space of X.
        y: One label per kept row of X, including train and test rows.
        kind: ``"categorical"`` or ``"continuous"``.
        n_classes: The number of categorical codes; defaults to ``y.max() + 1``.

    Returns:
        One prediction per test row, int64 for categorical or float64 for continuous.
        Tied votes select the smallest code.

    Raises:
        ValueError: An unknown kind, insufficient labels, or invalid categorical codes.
    """
    _validate_kind(kind)
    y = np.asarray(y)
    max_row = max(
        (int(rows.max()) for rows in neighbors.neighbor_rows + neighbors.test_rows if rows.size),
        default=-1,
    )
    if y.ndim != 1 or len(y) <= max_row:
        raise ValueError("y must have one entry per kept row")
    if kind == "categorical":
        if y.dtype.kind not in "iu" or np.any(y < 0):
            raise ValueError("categorical codes must be nonnegative integers")
        if n_classes is None:
            if not y.size:
                raise ValueError("cannot infer classes from empty labels")
            n_classes = int(y.max()) + 1
        if not isinstance(n_classes, (int, np.integer)) or n_classes < 1:
            raise ValueError("n_classes must be a positive integer")
        if np.any(y >= n_classes):
            raise ValueError("categorical codes must be smaller than n_classes")
    n = sum(len(rows) for rows in neighbors.test_rows)
    out = np.empty(n, dtype=np.int64 if kind == "categorical" else np.float64)
    offset = 0
    for rows, nb in zip(neighbors.test_rows, neighbors.neighbor_rows, strict=True):
        if kind == "categorical":
            counts = np.zeros((len(rows), n_classes), np.int64)
            for j in range(neighbors.n_neighbors):
                counts[np.arange(len(rows)), y[nb[:, j]]] += 1
            out[offset:offset + len(rows)] = counts.argmax(axis=1)
        else:
            out[offset:offset + len(rows)] = y[nb].mean(axis=1)
        offset += len(rows)
    return out


def fit_predict_holdout(spec: ReaderSpec, X, y: np.ndarray, train, test, *, kind: str,
                        seed: int, n_classes: int | None = None) -> FoldPredictions:
    """Fit a reader on train rows and predict test rows in their supplied order.

    Args:
        spec: The reader name and optional custom factory.
        X: A dense array or a CSR sparse matrix.
        y: One label per row of X. Only train labels are used for fitting and counters.
        train: Non-empty, unique integer positions of train rows in X.
        test: Non-empty, unique integer positions of test rows, disjoint from train.
        kind: ``"categorical"`` or ``"continuous"``.
        seed: Passed to the estimator.
        n_classes: The number of categorical codes for the knn vote.

    Returns:
        Predictions in test order, optional neighbours, and counters for the single fold.

    Raises:
        ValueError: Malformed inputs, invalid categorical codes for knn, or predictions
            with the wrong shape.
        MeasurementUnavailable: The knn guards refuse the input, or a continuous reader
            returns non-finite predictions.
    """
    _validate_kind(kind)
    y = np.asarray(y)
    if y.ndim != 1 or X.shape[0] != len(y):
        raise ValueError("X and y must have the same number of rows")
    train, test = _validate_holdout(X, train, test)
    categorical = kind == "categorical"
    single_class_folds = 0
    convergence_warning_folds = 0
    if spec.builtin and spec.name == "knn":
        neighbors = holdout_neighbors(X, train, test)
        values = holdout_knn_predict(neighbors, y, kind, n_classes)
        if categorical:
            single_class_folds = int(np.unique(y[train]).size == 1)
        return FoldPredictions(values, neighbors, single_class_folds, 0)
    if categorical and np.unique(y[train]).size == 1:
        p = np.full(len(test), y[train[0]])
        single_class_folds = 1
    else:
        estimator = (spec.factory(kind, seed) if not spec.builtin else
                     make_estimator(spec.name, kind, seed, sparse=issparse(X)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(X[train], y[train])
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            convergence_warning_folds = 1
        for w in caught:
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn(w.message, w.category, stacklevel=2)
        p = np.asarray(estimator.predict(X[test]))
    if p.shape != (len(test),):
        raise ValueError("reader predictions must have one entry per test row")
    p = p.astype(np.int64 if categorical else np.float64)
    if not categorical and not np.all(np.isfinite(p)):
        raise MeasurementUnavailable("the reader returned non-finite predictions")
    return FoldPredictions(p, None, single_class_folds, convergence_warning_folds)
