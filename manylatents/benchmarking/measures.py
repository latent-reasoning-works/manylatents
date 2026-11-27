"""The four measures of ``manylatents.benchmarking``, their chance levels, and the primary table."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from manylatents.utils.exceptions import MeasurementUnavailable


def _validated_pair(y_true, y_pred, *, categorical: bool):
    """Check the inputs of a measure and convert them to int64 codes or float64 values.

    Args:
        y_true: The truth, a 1-D vector.
        y_pred: The prediction, a 1-D vector of the same length.
        categorical: True for int codes 0..K-1, False for float values.

    Returns:
        The two vectors, as int64 (categorical) or float64 (continuous).

    Raises:
        ValueError: The inputs are not 1-D, differ in length, or are not non-negative int codes.
        MeasurementUnavailable: The inputs are empty, or continuous inputs are non-finite.
    """
    a, b = np.asarray(y_true), np.asarray(y_pred)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("truth and prediction must be equal-length vectors")
    if a.size == 0:
        raise MeasurementUnavailable("no rows to score")
    if categorical:
        if a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
            raise ValueError("categorical codes must have integer dtype")
        if np.any(a < 0) or np.any(b < 0):
            raise ValueError("categorical codes must be nonnegative")
        return a.astype(np.int64), b.astype(np.int64)
    a, b = a.astype(np.float64), b.astype(np.float64)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise MeasurementUnavailable("the truth or the prediction holds non-finite values")
    return a, b


@dataclass(frozen=True)
class Measure:
    """A measure: its name, its target kind, ``fn(y_true, y_pred)`` and ``chance(y_true)``."""

    name: str
    kind: str
    fn: Callable[[np.ndarray, np.ndarray], float]
    chance: Callable[[np.ndarray], float | None]


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The mean recall over the classes present in ``y_true``.

    A code in ``y_pred`` that is absent from ``y_true`` lowers the recall of the true class and
    adds no class to the mean. The value equals ``sklearn.metrics.balanced_accuracy_score``.

    Args:
        y_true: Int codes 0..K-1, 1-D.
        y_pred: Int codes, 1-D, of the same length.

    Returns:
        The balanced accuracy, a Python float in [0, 1].

    Raises:
        ValueError: The inputs are not 1-D int code vectors of equal length.
        MeasurementUnavailable: The inputs are empty.
    """
    a, b = _validated_pair(y_true, y_pred, categorical=True)
    m = 1 + max(a.max(), b.max())
    total = np.bincount(a, minlength=m)
    hit = np.bincount(a[a == b], minlength=m)
    present = total > 0
    return float((hit[present] / total[present]).mean())


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The mean F1 over the classes present in ``y_true``.

    The F1 of a class is ``2 tp / (n_true + n_pred)``. The value equals ``f1_score(y_true,
    y_pred, labels=np.unique(y_true), average="macro", zero_division=0)``.

    Args:
        y_true: Int codes 0..K-1, 1-D.
        y_pred: Int codes, 1-D, of the same length.

    Returns:
        The macro F1, a Python float in [0, 1].

    Raises:
        ValueError: The inputs are not 1-D int code vectors of equal length.
        MeasurementUnavailable: The inputs are empty.
    """
    a, b = _validated_pair(y_true, y_pred, categorical=True)
    m = 1 + max(a.max(), b.max())
    tp = np.bincount(a[a == b], minlength=m)
    n_true = np.bincount(a, minlength=m)
    n_pred = np.bincount(b, minlength=m)
    present = n_true > 0
    return float((2 * tp[present] / (n_true[present] + n_pred[present])).mean())


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The Spearman rank correlation (average ranks for ties).

    The Pearson correlation of the two rank vectors, clipped to [-1, 1]. The value equals
    ``scipy.stats.spearmanr(y_true, y_pred)[0]``.

    Args:
        y_true: Float values, 1-D.
        y_pred: Float values, 1-D, of the same length.

    Returns:
        The rank correlation, a Python float in [-1, 1].

    Raises:
        ValueError: The inputs are not 1-D or differ in length.
        MeasurementUnavailable: The inputs are empty, hold a non-finite value, or one of them is
            constant.
    """
    a, b = _validated_pair(y_true, y_pred, categorical=False)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        raise MeasurementUnavailable(
            "spearman is undefined when the truth or the prediction is constant"
        )
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    correlation = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(correlation, -1, 1))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The coefficient of determination, not clipped.

    ``1 - ss_res / ss_tot``. It is negative when the prediction is worse than the mean of the
    truth. The value equals ``sklearn.metrics.r2_score``.

    Args:
        y_true: Float values, 1-D.
        y_pred: Float values, 1-D, of the same length.

    Returns:
        The coefficient of determination, a Python float of at most 1.

    Raises:
        ValueError: The inputs are not 1-D or differ in length.
        MeasurementUnavailable: The inputs are empty, hold a non-finite value, or the truth is
            constant.
    """
    a, b = _validated_pair(y_true, y_pred, categorical=False)
    ss_tot = ((a - a.mean()) ** 2).sum()
    if np.ptp(a) == 0 or ss_tot == 0:
        raise MeasurementUnavailable("r2 is undefined for a constant truth")
    ss_res = ((a - b) ** 2).sum()
    return float(1 - ss_res / ss_tot)


def chance_one_over_k(y_true: np.ndarray) -> float | None:
    """The chance level of balanced accuracy: 1/K over the classes in the scored rows.

    Raises:
        MeasurementUnavailable: ``y_true`` is empty.
    """
    classes = np.unique(y_true).size
    if classes == 0:
        raise MeasurementUnavailable("no rows to score")
    return float(1 / classes)


def chance_none(y_true: np.ndarray) -> float | None:
    """No chance level (macro F1)."""
    return None


def chance_zero(y_true: np.ndarray) -> float | None:
    """The chance level 0.0 (spearman and r2)."""
    return 0.0


MEASURES: dict[str, Measure] = {
    "balanced_accuracy": Measure("balanced_accuracy", "categorical", balanced_accuracy,
                                 chance_one_over_k),
    "macro_f1": Measure("macro_f1", "categorical", macro_f1, chance_none),
    "spearman": Measure("spearman", "continuous", spearman, chance_zero),
    "r2": Measure("r2", "continuous", r2, chance_zero),
}

PRIMARY: dict[str, tuple[str, str]] = {
    "categorical": ("knn", "balanced_accuracy"),
    "continuous": ("knn", "spearman"),
}


def measures_for(kind: str) -> tuple[Measure, ...]:
    """The measures of a target kind, in their fixed order.

    Args:
        kind: ``"categorical"`` or ``"continuous"``.

    Returns:
        (balanced_accuracy, macro_f1) or (spearman, r2).

    Raises:
        ValueError: Another kind.
    """
    if kind == "categorical":
        return MEASURES["balanced_accuracy"], MEASURES["macro_f1"]
    if kind == "continuous":
        return MEASURES["spearman"], MEASURES["r2"]
    raise ValueError("unknown target kind")


def is_primary(kind: str, reader: str, measure: str) -> bool:
    """True when (reader, measure) is the primary pair of the kind."""
    return PRIMARY.get(kind) == (reader, measure)


# Stubs of G4a (the benchmarking plan): item measures and the registry.

ITEM_MEASURES: dict[str, Measure] = {}


def absolute_error(truth, prediction) -> float:
    """``|truth - prediction|`` of one item (G4a)."""
    raise NotImplementedError("absolute_error comes in G4a")


def squared_error(truth, prediction) -> float:
    """``(truth - prediction) ** 2`` of one item (G4a)."""
    raise NotImplementedError("squared_error comes in G4a")


def correct(truth, prediction) -> float:
    """1.0 when the codes of one item are equal (G4a)."""
    raise NotImplementedError("correct comes in G4a")


def get_measure(name: str) -> Measure:
    """A set or item measure by name (G4a)."""
    raise NotImplementedError("get_measure comes in G4a")


def register_measure(measure: Measure) -> None:
    """Register a measure under a new name (G4a)."""
    raise NotImplementedError("register_measure comes in G4a")


def list_measures() -> list[str]:
    """The sorted names of the registered measures (G4a)."""
    raise NotImplementedError("list_measures comes in G4a")
