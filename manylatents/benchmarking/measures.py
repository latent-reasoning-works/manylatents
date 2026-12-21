"""Set and item measures, chance levels, the primary table, and the measure registries."""
from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from numbers import Integral
from typing import Literal

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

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
    ``(truth, prediction)`` for an item measure. With ``within``, a set measure also takes
    an aligned vector of group or stratum keys. ``chance`` takes only ``y_true``;
    with ``within``, the summary applies it within each key and weights it by row count.
    """

    name: str
    level: Literal["item", "set"]
    kinds: frozenset[str]
    higher_is_better: bool
    fn: Callable | None
    chance: Callable | None = None
    aggregate: Literal["mean"] | None = None
    missing_value: float | None = None
    within: Literal["groups", "strata"] | None = None

    def __post_init__(self) -> None:
        """Validate the measure's level, kinds, aggregation, and within settings.

        Raises:
            ValueError: The level, kinds, aggregation, or within settings are invalid.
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
        if self.within not in (None, "groups", "strata"):
            raise ValueError("within must be None, 'groups', or 'strata'")
        if self.within is not None and (self.level != "set" or self.fn is None):
            raise ValueError("a measure with within must be a set measure with a function")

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


def chance_half(y_true: np.ndarray) -> float | None:
    """Return the chance level 0.5 for area under the ROC curve.

    Args:
        y_true: The truth vector; its values do not change this chance level.

    Returns:
        0.5 as a Python float.
    """
    return 0.5


def chance_positive_rate(y_true: np.ndarray) -> float | None:
    """Return the share of positive truths for average precision.

    Args:
        y_true: The scored truth vector, with positives coded as 1.0.

    Returns:
        The share of entries equal to 1.0 as a Python float.

    Raises:
        MeasurementUnavailable: The truth is empty.
    """
    truth = np.asarray(y_true)
    if truth.size == 0:
        raise MeasurementUnavailable("no rows to score")
    return float(np.mean(truth == 1.0))


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the Pearson correlation, clipped to [-1, 1].

    Args:
        y_true: Float values, 1-D.
        y_pred: Float values, 1-D, of the same length.

    Returns:
        The correlation as a Python float in [-1, 1].

    Raises:
        ValueError: The inputs are not 1-D or differ in length.
        MeasurementUnavailable: The inputs are empty, non-finite, or constant.
    """
    truth, prediction = _validated_pair(y_true, y_pred, categorical=False)
    if np.all(truth == truth[0]) or np.all(prediction == prediction[0]):
        raise MeasurementUnavailable(
            "pearson is undefined when the truth or the prediction is constant"
        )
    # Scale before centering to avoid overflow with large finite values.
    truth = truth / np.max(np.abs(truth))
    prediction = prediction / np.max(np.abs(prediction))
    truth, prediction = truth - truth.mean(), prediction - prediction.mean()
    correlation = np.dot(truth / np.linalg.norm(truth), prediction / np.linalg.norm(prediction))
    return float(np.clip(correlation, -1, 1))


def _binary_truth(y_true: np.ndarray) -> np.ndarray:
    """Check binary truth and return the positive mask.

    Args:
        y_true: A nonempty, validated float vector.

    Returns:
        A boolean vector marking entries equal to 1.0.

    Raises:
        MeasurementUnavailable: The truth is not binary or holds only one class.
    """
    if np.any((y_true != 0.0) & (y_true != 1.0)):
        raise MeasurementUnavailable("the truth must hold only 0 and 1")
    positive = y_true == 1.0
    if np.all(positive) or not np.any(positive):
        raise MeasurementUnavailable("the truth holds one class")
    return positive


def auroc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the area under the receiver operating characteristic curve from average ranks.

    Args:
        y_true: Binary truth values 0.0 or 1.0, 1-D.
        y_pred: Float scores, 1-D, of the same length; larger means more positive.

    Returns:
        The area as a Python float in [0, 1].

    Raises:
        ValueError: The inputs are not 1-D or differ in length.
        MeasurementUnavailable: The inputs are empty or non-finite, or the truth is not
            binary or holds only one class.
    """
    truth, prediction = _validated_pair(y_true, y_pred, categorical=False)
    positive = _binary_truth(truth)
    n_positive = int(np.count_nonzero(positive))
    n_negative = truth.size - n_positive
    rank_sum = np.sum(rankdata(prediction, method="average")[positive])
    return float(
        (rank_sum - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)
    )


def average_precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return precision weighted by increases in recall at distinct score thresholds.

    Args:
        y_true: Binary truth values 0.0 or 1.0, 1-D.
        y_pred: Float scores, 1-D, of the same length; larger means more positive.

    Returns:
        Average precision as a Python float in [0, 1].

    Raises:
        ValueError: The inputs are not 1-D or differ in length.
        MeasurementUnavailable: The inputs are empty or non-finite, or the truth is not
            binary or holds only one class.
    """
    truth, prediction = _validated_pair(y_true, y_pred, categorical=False)
    positive = _binary_truth(truth)
    order = np.argsort(-prediction, kind="stable")
    scores = prediction[order]
    threshold_ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), truth.size - 1]
    true_positives = np.cumsum(positive[order])[threshold_ends]
    precision = true_positives / (threshold_ends + 1)
    recall_increments = np.diff(np.r_[0, true_positives]) / true_positives[-1]
    return float(np.dot(recall_increments, precision))


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the adjusted Rand index of two partitions, independent of their code names.

    Args:
        y_true: Nonnegative int codes for the reference partition, 1-D.
        y_pred: Nonnegative int codes for the predicted partition, 1-D, of the same length.

    Returns:
        The adjusted Rand index as a Python float, with 1.0 for equal partitions.

    Raises:
        ValueError: The inputs are not 1-D nonnegative int vectors of equal length.
        MeasurementUnavailable: The inputs are empty or the truth holds only one class.
    """
    truth, prediction = _validated_pair(y_true, y_pred, categorical=True)
    if np.unique(truth).size == 1:
        raise MeasurementUnavailable("the truth holds one class")
    return float(adjusted_rand_score(truth, prediction))


def normalized_mutual_information(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return mutual information divided by the arithmetic mean of the partition entropies.

    Args:
        y_true: Nonnegative int codes for the reference partition, 1-D.
        y_pred: Nonnegative int codes for the predicted partition, 1-D, of the same length.

    Returns:
        Normalized mutual information as a Python float in [0, 1].

    Raises:
        ValueError: The inputs are not 1-D nonnegative int vectors of equal length.
        MeasurementUnavailable: The inputs are empty or the truth holds only one class.
    """
    truth, prediction = _validated_pair(y_true, y_pred, categorical=True)
    if np.unique(truth).size == 1:
        raise MeasurementUnavailable("the truth holds one class")
    return float(normalized_mutual_info_score(truth, prediction, average_method="arithmetic"))


def _validated_k(k: int) -> int:
    """Return a positive integer ranking cutoff.

    Args:
        k: The requested cutoff, including numpy integers.

    Returns:
        The cutoff as a Python int.

    Raises:
        ValueError: The cutoff is not an integer of at least 1, or is a boolean.
    """
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or k < 1:
        raise ValueError("k must be an integer of at least 1")
    return int(k)


def top_k_concordance(y_true: np.ndarray, y_pred: np.ndarray, *, k: int) -> float:
    """Return normalized overlap summed over the first k prefixes of two descending rankings.

    Truth ties follow item order. Prediction ties are averaged over every order within
    each tied block. A constant prediction scores the chance level (2K + 1) / (3n).
    The cutoff is capped at the item count.

    Args:
        y_true: Reference evidence scores, 1-D; larger means more evidence.
        y_pred: Method evidence scores, 1-D, of the same length.
        k: Integer cutoff of at least 1.

    Returns:
        The expected sum of prefix intersections divided by K (K + 1) / 2, where
        K = min(k, n) and n is the item count, as a Python float in [0, 1].

    Raises:
        ValueError: The inputs are not 1-D, differ in length, or k is invalid.
        MeasurementUnavailable: The inputs are non-finite or contain fewer than two items.
    """
    k = _validated_k(k)
    truth, prediction = _validated_pair(y_true, y_pred, categorical=False)
    if truth.size < 2:
        raise MeasurementUnavailable("fewer than 2 items")
    cutoff = min(k, truth.size)
    truth_order = np.argsort(-truth, kind="stable")[:cutoff]
    prediction_order = np.argsort(-prediction, kind="stable")
    sorted_prediction = prediction[prediction_order]
    starts = np.r_[0, np.flatnonzero(sorted_prediction[1:] != sorted_prediction[:-1]) + 1]
    sizes = np.diff(np.r_[starts, truth.size])
    prediction_ranks = np.empty(truth.size, dtype=np.intp)
    prediction_ranks[prediction_order] = np.arange(truth.size)
    blocks = np.searchsorted(starts, prediction_ranks[truth_order], side="right") - 1
    starts, sizes = starts[blocks], sizes[blocks]
    truth_prefixes = np.arange(1, cutoff + 1)
    # Sum each item's linear inclusion probabilities, then its fully included prefixes.
    first = np.maximum(truth_prefixes, starts + 1)
    last = np.minimum(cutoff, starts + sizes)
    counts = np.maximum(0, last - first + 1)
    partial = counts * ((first - starts) + (last - starts)) / (2.0 * sizes)
    full = np.maximum(0, cutoff - np.maximum(truth_prefixes, starts + sizes + 1) + 1)
    total = np.sum(partial + full)
    return float(total / (cutoff * (cutoff + 1) / 2))


def _chance_top_k_concordance(y_true: np.ndarray, *, k: int) -> float:
    """Return expected concordance under a random ranking.

    Args:
        y_true: The scored truth vector.
        k: Validated positive integer cutoff.

    Returns:
        (2K + 1) / (3n), with K = min(k, n) and n the item count, as a Python float.

    Raises:
        MeasurementUnavailable: The truth holds fewer than two items.
    """
    n_items = len(y_true)
    if n_items < 2:
        raise MeasurementUnavailable("fewer than 2 items")
    return float((2 * min(k, n_items) + 1) / (3 * n_items))


def top_k_concordance_measure(k: int) -> Measure:
    """Return and register a set measure for top-k concordance, reusing it on later calls.

    Args:
        k: Integer cutoff of at least 1.

    Returns:
        The higher-is-better continuous measure named ``top_<k>_concordance``.

    Raises:
        ValueError: The cutoff is invalid or the name is registered in another registry.
    """
    k = _validated_k(k)
    name = f"top_{k}_concordance"
    if name in MEASURES or name in ITEM_MEASURES:
        raise ValueError(f"measure {name!r} is already registered")
    if name not in EXTENDED_MEASURES:
        EXTENDED_MEASURES[name] = Measure(
            name, "set", frozenset({"continuous"}), True,
            partial(top_k_concordance, k=k), partial(_chance_top_k_concordance, k=k),
        )
    return EXTENDED_MEASURES[name]


EXTENDED_MEASURES: dict[str, Measure] = {
    "pearson": Measure("pearson", "set", frozenset({"continuous"}), True, pearson, chance_zero),
    "auroc": Measure("auroc", "set", frozenset({"continuous"}), True, auroc, chance_half),
    "average_precision": Measure(
        "average_precision", "set", frozenset({"continuous"}), True,
        average_precision, chance_positive_rate,
    ),
    "adjusted_rand_index": Measure(
        "adjusted_rand_index", "set", frozenset({"categorical"}), True,
        adjusted_rand_index, chance_zero,
    ),
    "normalized_mutual_information": Measure(
        "normalized_mutual_information", "set", frozenset({"categorical"}), True,
        normalized_mutual_information, chance_none,
    ),
}


_PER_GROUP_DEFINITIONS: dict[str, tuple[str, str]] = {}


def per_group(base: str | Measure, *, by: str = "groups", name: str | None = None) -> Measure:
    """Register a set measure computed within each key and weighted by its row count.

    Args:
        base: Registered name or a set measure with a function and no within setting.
        by: Task keys to use, either ``groups`` or ``strata``.
        name: Registered name, or the base name with ``_per_group`` or ``_per_stratum``.

    Returns:
        The registered measure, reusing the object for the same base name, by, and name.
        Continuous measures retain the base chance function; other kinds have no chance.
        The summary applies the chance function within each key and weights it by row count.

    Raises:
        ValueError: The base or by is invalid, or the name has another definition.
        KeyError: A base name is not registered.
    """
    if isinstance(base, str):
        base = get_measure(base)
    if (not isinstance(base, Measure) or base.level != "set"
            or base.fn is None or base.within is not None):
        raise ValueError("base must be a set measure with a function and within=None")
    if by not in ("groups", "strata"):
        raise ValueError("by must be 'groups' or 'strata'")
    suffix = "per_group" if by == "groups" else "per_stratum"
    name = name if name is not None else f"{base.name}_{suffix}"
    definition = (base.name, by)
    if name in MEASURES or name in ITEM_MEASURES or name in EXTENDED_MEASURES:
        if (_PER_GROUP_DEFINITIONS.get(name) == definition
                and name in EXTENDED_MEASURES):
            return EXTENDED_MEASURES[name]
        raise ValueError(f"measure {name!r} is already registered with another definition")

    def grouped_value(y_true, y_pred, keys):
        """Compute the mean within keys, weighted by row counts including repetitions.

        Args:
            y_true: The truth vector.
            y_pred: The prediction vector, aligned with the truth.
            keys: A one-dimensional vector of group or stratum identifiers.

        Returns:
            The weighted mean as a Python float.

        Raises:
            ValueError: The inputs are not vectors of equal length.
            MeasurementUnavailable: No rows exist or any key has an unavailable value.
        """
        truth, prediction, keys = np.asarray(y_true), np.asarray(y_pred), np.asarray(
            keys, dtype=object,
        )
        if (truth.ndim != 1 or prediction.ndim != 1 or keys.ndim != 1
                or truth.size != prediction.size or truth.size != keys.size):
            raise ValueError("truth, prediction, and keys must be equal-length vectors")
        if truth.size == 0:
            raise MeasurementUnavailable("no rows to score")
        key_codes = {}
        codes = np.fromiter(
            (key_codes.setdefault(key, len(key_codes)) for key in keys),
            dtype=np.intp, count=keys.size,
        )
        positions = np.argsort(codes, kind="stable")
        boundaries = np.r_[0, np.cumsum(np.bincount(codes))]
        total = 0.0
        unavailable = 0
        first_reason = None
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            selected = positions[start:stop]
            try:
                value = base.fn(truth[selected], prediction[selected])
            except MeasurementUnavailable as exc:
                unavailable += 1
                if first_reason is None:
                    first_reason = str(exc)
            else:
                total += (stop - start) * value
        if unavailable:
            raise MeasurementUnavailable(
                f"{base.name} is unavailable in {unavailable} of {len(key_codes)} "
                f"groups: {first_reason}"
            )
        return float(total / truth.size)

    measure = Measure(
        name, "set", base.kinds, base.higher_is_better, grouped_value,
        base.chance if base.kinds == frozenset({"continuous"}) else chance_none, within=by,
    )
    EXTENDED_MEASURES[name] = measure
    _PER_GROUP_DEFINITIONS[name] = definition
    return measure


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
    """Return a set or item measure, resolving default factory names on demand.

    Args:
        name: A registered measure name or a default factory name.

    Returns:
        The registered measure.

    Raises:
        KeyError: The name is unknown.
    """
    if name in MEASURES:
        return MEASURES[name]
    if name in ITEM_MEASURES:
        return ITEM_MEASURES[name]
    if name in EXTENDED_MEASURES:
        return EXTENDED_MEASURES[name]
    try:
        match = re.fullmatch(r"top_([1-9][0-9]*)_concordance", name)
        if match is not None:
            return top_k_concordance_measure(int(match[1]))
        for suffix, by in (("_per_group", "groups"), ("_per_stratum", "strata")):
            if name.endswith(suffix):
                return per_group(get_measure(name[:-len(suffix)]), by=by)
    except (KeyError, ValueError):
        pass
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
    if (measure.name in MEASURES or measure.name in ITEM_MEASURES
            or measure.name in EXTENDED_MEASURES):
        raise ValueError(f"measure {measure.name!r} is already registered")
    registry = MEASURES if measure.level == "set" else ITEM_MEASURES
    registry[measure.name] = measure


def list_measures() -> list[str]:
    """Return the sorted names of the registered set and item measures."""
    return sorted([*MEASURES, *ITEM_MEASURES, *EXTENDED_MEASURES])
