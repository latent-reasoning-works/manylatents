"""Fold assignment of a target: removed rows, encoded labels, label-free folds, unreachable rows.

Stub module: every function raises ``NotImplementedError`` until it is built.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from manylatents.evals.inputs import Target

MIN_GROUPS = 3


def _todo(name: str) -> NotImplementedError:
    return NotImplementedError(f"manylatents.evals.folds.{name} is not built yet")


@dataclass(frozen=True, eq=False)
class TargetDesign:
    """The kept rows, the codes, the fold vectors and the counts of one target."""

    name: str
    kind: str
    role: str
    source: str
    rows: np.ndarray
    y: np.ndarray
    classes: tuple[str, ...] | None
    groups: np.ndarray | None
    n_rows: int
    n_missing: int
    removed_classes: tuple[str, ...]
    n_rows_rare: int
    n_rows_removed: int
    n_groups: int | None
    n_classes: int | None
    min_class_count: int | None
    groups_per_class_min: int | None
    unreachable_classes: tuple[str, ...]
    n_rows_unreachable: int | None
    fold_scheme: str | None
    n_folds: int | None
    seeds: tuple[int, ...]
    fold_vectors: tuple[np.ndarray, ...]
    split_ids: tuple[str, ...]
    unavailable: str | None


def prepare_target(target: Target, *, folds: int, seeds: Sequence[int]) -> TargetDesign:
    """Remove missing rows and rare classes, encode the labels and make one fold vector per seed."""
    raise _todo("prepare_target")


def group_folds(group_codes: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign whole groups to folds without reading labels (largest group first)."""
    raise _todo("group_folds")


def split_id(fold: np.ndarray) -> str:
    """Return the first 12 hex digits of the sha256 of the int64 fold vector."""
    raise _todo("split_id")


def unreachable_rows(y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Return a bool mask of the rows whose class has no row in their training fold."""
    raise _todo("unreachable_rows")
