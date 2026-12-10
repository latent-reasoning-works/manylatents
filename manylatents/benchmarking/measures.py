"""The measures of ``manylatents.benchmarking``: the four set measures, their chance levels, the
primary table, the item measures and the registry."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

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
    """A measure with its target kinds, direction, and aggregation settings.

    The argument order of ``fn`` is ``(y_true, y_pred)`` for a set measure and
    ``(truth, prediction)`` for an item measure. ``chance`` takes ``y_true``.
    """

    name: str
    level: Literal["item", "set"]
    kinds: frozenset[str]
    higher_is_better: bool
    fn: Callable | None
    chance: Callable | None = None
    aggregate: Literal["mean"] | None = None
    missing_value: float | None = None

    def __post_init__(self) -> None:
        """Validate the measure's level, kinds, and aggregation settings.

        Raises:
            ValueError: The level, kinds, or aggregation settings are invalid.
        """
        if self.level not in ("item", "set"):
            raise ValueError("level must be 'item' or 'set'")
        if not isinstance(self.kinds, frozenset) or not self.kinds:
            raise ValueError("kinds must be a non-empty frozenset")
        if self.level == "set":
            if self.aggregate is not None or self.missing_value is not None:
                raise ValueError("a set measure must have aggregate and missing_value set to None")
        elif self.aggregate != "mean":
            raise ValueError("an item measure must have aggregate='mean'")

    @property
    def kind(self) -> str:
        """Return the single target kind.

        Raises:
            ValueError: The measure does not have exactly one target kind.
        """
        if len(self.kinds) != 1:
            raise ValueError("kind requires exactly one target kind")
        return next(iter(self.kinds))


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
    "balanced_accuracy": Measure(
        "balanced_accuracy", "set", frozenset({"categorical"}), True,
        balanced_accuracy, chance_one_over_k,
    ),
    "macro_f1": Measure(
        "macro_f1", "set", frozenset({"categorical"}), True, macro_f1, chance_none,
    ),
    "spearman": Measure(
        "spearman", "set", frozenset({"continuous"}), True, spearman, chance_zero,
    ),
    "r2": Measure("r2", "set", frozenset({"continuous"}), True, r2, chance_zero),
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


def absolute_error(truth, prediction) -> float:
    """Return the absolute error of one item; lower is better.

    This measure gives reported rows. It cannot be a primary because the decision
    only uses higher-is-better measures.

    Args:
        truth: The true value, convertible to float.
        prediction: The predicted value, convertible to float.

    Returns:
        The absolute error as a Python float.

    Raises:
        MeasurementUnavailable: Either input is non-finite.
    """
    truth, prediction = float(truth), float(prediction)
    if not math.isfinite(truth) or not math.isfinite(prediction):
        raise MeasurementUnavailable("the truth or the prediction is non-finite")
    return float(abs(truth - prediction))


def squared_error(truth, prediction) -> float:
    """Return the squared error of one item; lower is better.

    This measure gives reported rows. It cannot be a primary because the decision
    only uses higher-is-better measures.

    Args:
        truth: The true value, convertible to float.
        prediction: The predicted value, convertible to float.

    Returns:
        The squared error as a Python float.

    Raises:
        MeasurementUnavailable: Either input is non-finite.
    """
    truth, prediction = float(truth), float(prediction)
    if not math.isfinite(truth) or not math.isfinite(prediction):
        raise MeasurementUnavailable("the truth or the prediction is non-finite")
    return float((truth - prediction) ** 2)


def correct(truth, prediction) -> float:
    """Return whether the categorical codes of one item are equal.

    Args:
        truth: The true categorical code, including Python and numpy integers.
        prediction: The predicted categorical code, including Python and numpy integers.

    Returns:
        1.0 when the codes are equal, otherwise 0.0.

    Raises:
        MeasurementUnavailable: Either input is a non-finite float.
    """
    for value in (truth, prediction):
        if isinstance(value, (float, np.floating)) and not math.isfinite(value):
            raise MeasurementUnavailable("the truth or the prediction is non-finite")
    return 1.0 if truth == prediction else 0.0


ITEM_MEASURES: dict[str, Measure] = {
    "absolute_error": Measure(
        "absolute_error", "item", frozenset({"continuous"}), False, absolute_error, None,
        aggregate="mean",
    ),
    "squared_error": Measure(
        "squared_error", "item", frozenset({"continuous"}), False, squared_error, None,
        aggregate="mean",
    ),
    "correct": Measure(
        "correct", "item", frozenset({"categorical"}), True, correct, None, aggregate="mean",
    ),
}


def get_measure(name: str) -> Measure:
    """Return a set or item measure by name.

    Args:
        name: The registered measure name.

    Returns:
        The registered measure.

    Raises:
        KeyError: The name is unknown.
    """
    if name in MEASURES:
        return MEASURES[name]
    if name in ITEM_MEASURES:
        return ITEM_MEASURES[name]
    raise KeyError(f"unknown measure {name!r}; known: {', '.join(list_measures())}")


def register_measure(measure: Measure) -> None:
    """Register a measure under a new name without overwriting an existing measure.

    Args:
        measure: The set or item measure to register.

    Raises:
        TypeError: The argument is not a Measure.
        ValueError: The name is already registered.
    """
    if not isinstance(measure, Measure):
        raise TypeError("measure must be a Measure")
    if measure.name in MEASURES or measure.name in ITEM_MEASURES:
        raise ValueError(f"measure {measure.name!r} is already registered")
    registry = MEASURES if measure.level == "set" else ITEM_MEASURES
    registry[measure.name] = measure


def list_measures() -> list[str]:
    """Return the sorted names of the registered set and item measures."""
    return sorted([*MEASURES, *ITEM_MEASURES])
