"""The home of the prediction measures used by ``manylatents.benchmarking``.

The code is in ``manylatents.benchmarking.measures`` so that ``manylatents.benchmarking``
stays torch-free. This module re-exports it.
"""
from __future__ import annotations

from manylatents.benchmarking.measures import (
    MEASURES,
    PRIMARY,
    Measure,
    absolute_error,
    balanced_accuracy,
    chance_none,
    chance_one_over_k,
    chance_zero,
    correct,
    get_measure,
    is_primary,
    list_measures,
    macro_f1,
    measures_for,
    r2,
    register_measure,
    spearman,
    squared_error,
)

__all__ = [
    "Measure", "MEASURES", "PRIMARY", "balanced_accuracy", "macro_f1", "spearman", "r2",
    "chance_one_over_k", "chance_none", "chance_zero", "measures_for", "is_primary",
    "absolute_error", "squared_error", "correct", "get_measure", "register_measure",
    "list_measures",
]
