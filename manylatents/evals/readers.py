"""The readers of ``manylatents.evals``: baseline, knn and linear, and custom factories.

The readers use scikit-learn `NearestNeighbors` directly, not `manylatents.utils.knn`, because
those helpers refuse sparse input, convert to float32 and use FAISS when it is installed, and each
of these breaks the exact equality with `KNeighborsClassifier` that the permutation null relies on.

Stub module: every function raises ``NotImplementedError`` until it is built.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

BUILTIN_READERS = ("baseline", "knn", "linear")
KNN_NEIGHBORS = 15
KNN_SPARSE_MAX_FEATURES = 1000
ReaderFactory = Callable[[str, int], Any]


def _todo(name: str) -> NotImplementedError:
    return NotImplementedError(f"manylatents.evals.readers.{name} is not built yet")


@dataclass(frozen=True)
class ReaderSpec:
    """A reader name and its factory (None for the built-in of that name)."""

    name: str
    factory: ReaderFactory | None = None

    @property
    def builtin(self) -> bool:
        """True for a built-in reader."""
        raise _todo("ReaderSpec.builtin")


@dataclass(frozen=True, eq=False)
class FoldNeighbors:
    """Per fold: the test rows and the row indices of their train neighbours."""

    test_rows: tuple[np.ndarray, ...]
    neighbor_rows: tuple[np.ndarray, ...]
    n_neighbors: int


@dataclass(frozen=True, eq=False)
class Predictions:
    """Pooled out-of-fold predictions of one reader, with fold counters."""

    values: np.ndarray
    neighbors: FoldNeighbors | None
    single_class_folds: int
    convergence_warning_folds: int


def resolve_readers(readers) -> tuple[ReaderSpec, ...]:
    """Turn a sequence of built-in names or a {name: factory | None} mapping into specs."""
    raise _todo("resolve_readers")


def knn_size(fold: np.ndarray) -> int:
    """min(KNN_NEIGHBORS, smallest train-fold size - 1)."""
    raise _todo("knn_size")


def knn_neighbors(X, fold: np.ndarray) -> FoldNeighbors:
    """The train neighbours of each test row, per fold, without reading labels."""
    raise _todo("knn_neighbors")


def knn_predict(neighbors: FoldNeighbors, y: np.ndarray, kind: str,
                n_classes: int | None = None) -> np.ndarray:
    """Vote (categorical) or average (continuous) the fixed neighbours; output in row order."""
    raise _todo("knn_predict")


def make_estimator(name: str, kind: str, seed: int, *, sparse: bool,
                   n_neighbors: int = KNN_NEIGHBORS):
    """Build a new built-in estimator."""
    raise _todo("make_estimator")


def out_of_fold(spec: ReaderSpec, X, y: np.ndarray, fold: np.ndarray, *, kind: str, seed: int,
                n_classes: int | None = None) -> Predictions:
    """Fit the reader on the train rows of each fold and predict its test rows."""
    raise _todo("out_of_fold")


def reader_params(spec: ReaderSpec, kind: str, *, sparse: bool,
                  n_neighbors: int | None = None) -> dict:
    """A JSON-able description of the reader."""
    raise _todo("reader_params")


def factory_name(factory: ReaderFactory) -> str:
    """``module.qualname`` of a factory; never its repr."""
    raise _todo("factory_name")
