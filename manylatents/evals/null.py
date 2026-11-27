"""The permutation null of ``manylatents.evals``: units, exact enumeration, p and the decision.

Stub module: every function raises ``NotImplementedError`` until it is built.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DECISIONS = ("above_null", "not_above_null", "below_margin", "not_below_margin",
             "not_decidable", "descriptive", "reported")


def _todo(name: str) -> NotImplementedError:
    return NotImplementedError(f"manylatents.evals.null.{name} is not built yet")


@dataclass(frozen=True, eq=False)
class PermutationPlan:
    """The permuted target vectors of one target, in row space."""

    unit: str
    exact: bool
    values: np.ndarray
    n_permutations: int
    min_p_bound: float
    note: str | None


def permutation_unit(values: np.ndarray, group_codes: np.ndarray | None) -> str:
    """"rows", "groups" or "within_groups"."""
    raise _todo("permutation_unit")


def count_arrangements(blocks: Sequence[np.ndarray], cap: int) -> int | None:
    """The count of distinct arrangements when it is at most ``cap``, else None."""
    raise _todo("count_arrangements")


def plan_permutations(values: np.ndarray, group_codes: np.ndarray | None, n_permutations: int,
                      rng: np.random.Generator) -> PermutationPlan:
    """An exact enumeration or ``n_permutations`` random draws."""
    raise _todo("plan_permutations")


def p_value(observed: float, null: np.ndarray) -> float:
    """(b + 1) / (m + 1), with b the null values at least as good as the observed one."""
    raise _todo("p_value")


def compute_min_attainable_p(observed: float, null: np.ndarray, *, exact: bool) -> float:
    """The smallest p that any arrangement can get (ties count for an exact plan)."""
    raise _todo("compute_min_attainable_p")


def null_summary(null: np.ndarray) -> dict[str, float | None]:
    """The null mean, its ddof-1 standard deviation and its 95th percentile."""
    raise _todo("null_summary")


def decide(*, primary: bool, role: str, descriptive: bool, status: str,
           p_value: float | None, min_attainable_p: float | None, ci_high: float | None,
           null_mean: float | None, chance: float | None, n_rows_unreachable: int | None,
           few_groups: bool, few_resamples: bool, alpha: float, margin: float) -> str:
    """The decision of a row, one of DECISIONS."""
    raise _todo("decide")
