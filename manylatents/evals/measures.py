"""The four measures of ``manylatents.evals``, their chance levels, and the primary table.

Stub module: every function raises ``NotImplementedError`` until it is built.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def _todo(name: str) -> NotImplementedError:
    return NotImplementedError(f"manylatents.evals.measures.{name} is not built yet")


@dataclass(frozen=True)
class Measure:
    """A measure: its name, its target kind, ``fn(y_true, y_pred)`` and ``chance(y_true)``."""

    name: str
    kind: str
    fn: Callable[[np.ndarray, np.ndarray], float]
    chance: Callable[[np.ndarray], float | None]


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The mean recall over the classes present in ``y_true``."""
    raise _todo("balanced_accuracy")


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The mean F1 over the classes present in ``y_true``."""
    raise _todo("macro_f1")


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The Spearman rank correlation (average ranks for ties)."""
    raise _todo("spearman")


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The coefficient of determination, not clipped."""
    raise _todo("r2")


def chance_one_over_k(y_true: np.ndarray) -> float | None:
    """The chance level of balanced accuracy: 1/K over the classes in the scored rows."""
    raise _todo("chance_one_over_k")


def chance_none(y_true: np.ndarray) -> float | None:
    """No chance level (macro F1)."""
    raise _todo("chance_none")


def chance_zero(y_true: np.ndarray) -> float | None:
    """The chance level 0.0 (spearman and r2)."""
    raise _todo("chance_zero")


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
    """The measures of a target kind, in their fixed order."""
    raise _todo("measures_for")


def is_primary(kind: str, reader: str, measure: str) -> bool:
    """True when (reader, measure) is the primary pair of the kind."""
    raise _todo("is_primary")
