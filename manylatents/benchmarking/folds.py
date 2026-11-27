"""Fold assignment of a target: removed rows, encoded labels, label-free folds, unreachable rows.

Fold assignments depend only on row positions and optional groups, never on labels.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from sklearn.model_selection import KFold

from manylatents.benchmarking.inputs import Target

MIN_GROUPS = 3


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
    """Remove missing and rare rows, encode values, and assign label-free folds.

    Args:
        target: Target values and optional groups for the original rows.
        folds: Requested number of folds, at least two.
        seeds: Nonempty sequence of random seeds for fold assignments.

    Returns:
        The prepared design, or an unavailable design with the counts known at the stop.
    """
    seeds = tuple(int(s) for s in seeds)
    keep = ~target.missing()
    rows = np.flatnonzero(keep).astype(np.int64)
    n_missing = int((~keep).sum())
    categorical = target.kind == "categorical"
    removed_classes = ()
    n_rows_rare = 0
    n_groups = None
    k = int(folds)

    def empty_design(reason: str | None) -> TargetDesign:
        """Build a design with current row counts and no encoded values or folds.

        Args:
            reason: Unavailability reason, or None for a design to populate.

        Returns:
            A design retaining the current rows and removal counts.
        """
        return TargetDesign(
            name=target.name, kind=target.kind, role=target.role, source=target.source,
            rows=rows, y=np.empty(0, dtype=np.int64 if categorical else np.float64),
            classes=None, groups=None, n_rows=len(rows), n_missing=n_missing,
            removed_classes=removed_classes, n_rows_rare=n_rows_rare,
            n_rows_removed=n_missing + n_rows_rare, n_groups=n_groups, n_classes=None,
            min_class_count=None, groups_per_class_min=None, unreachable_classes=(),
            n_rows_unreachable=None, fold_scheme=None, n_folds=None, seeds=seeds,
            fold_vectors=(), split_ids=(), unavailable=reason,
        )

    if target.groups is not None:
        n_groups = len(np.unique(target.groups[rows]))
        if n_groups < MIN_GROUPS:
            return empty_design(f"fewer than {MIN_GROUPS} groups ({n_groups})")
        k = min(k, n_groups)

    if categorical:
        labels, inverse, counts = np.unique(
            target.values[rows], return_inverse=True, return_counts=True
        )
        rare = counts < k
        removed_classes = tuple(str(label) for label in labels[rare])
        rare_rows = rare[inverse]
        n_rows_rare = int(rare_rows.sum())
        rows = rows[~rare_rows]
        if target.groups is not None:
            n_groups = len(np.unique(target.groups[rows]))
            if n_groups < MIN_GROUPS:
                return empty_design(f"fewer than {MIN_GROUPS} groups ({n_groups})")
            k = min(k, n_groups)

    n = len(rows)
    if n == 0:
        return empty_design("no rows left")
    values = target.values[rows]
    distinct, codes = np.unique(values, return_inverse=True)
    if categorical and len(distinct) < 2:
        return empty_design(f"fewer than 2 classes ({len(distinct)})")
    if not categorical and len(distinct) < 2:
        return empty_design("the target is constant")
    if target.groups is None and n < k:
        return empty_design(f"fewer rows ({n}) than folds ({k})")

    classes = tuple(str(label) for label in distinct) if categorical else None
    y = codes.astype(np.int64) if categorical else values.astype(np.float64)
    groups = None
    if target.groups is not None:
        _, group_codes = np.unique(target.groups[rows], return_inverse=True)
        groups = group_codes.astype(np.int64)

    fold_vectors = []
    fold_scheme = "kfold"
    if groups is not None:
        fold_scheme = "leave_one_group_out" if k == n_groups else "group_kfold"
    for seed in seeds:
        if groups is not None:
            fold = group_folds(groups, k, seed)
        else:
            kf = KFold(n_splits=k, shuffle=True, random_state=seed)
            fold = np.empty(n, dtype=np.int64)
            for i, (_, test) in enumerate(kf.split(np.zeros((n, 1)))):
                fold[test] = i
        fold_vectors.append(fold)

    n_classes = None
    min_class_count = None
    groups_per_class_min = None
    n_rows_unreachable = None
    unreachable_classes = ()
    if categorical:
        n_classes = len(classes)
        min_class_count = int(np.bincount(y, minlength=n_classes).min())
        if groups is not None:
            groups_per_class_min = min(
                len(np.unique(groups[y == code])) for code in range(n_classes)
            )
        masks = [unreachable_rows(y, fold) for fold in fold_vectors]
        n_rows_unreachable = max(int(mask.sum()) for mask in masks)
        unreachable_codes = {int(code) for mask in masks for code in np.unique(y[mask])}
        unreachable_classes = tuple(classes[code] for code in sorted(unreachable_codes))

    return replace(
        empty_design(None), y=y, classes=classes, groups=groups, n_classes=n_classes,
        min_class_count=min_class_count, groups_per_class_min=groups_per_class_min,
        unreachable_classes=unreachable_classes, n_rows_unreachable=n_rows_unreachable,
        fold_scheme=fold_scheme, n_folds=k, fold_vectors=tuple(fold_vectors),
        split_ids=tuple(split_id(fold) for fold in fold_vectors),
    )


def group_folds(group_codes: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign whole groups to folds without reading labels, largest group first.

    Args:
        group_codes: Nonempty array of contiguous group codes starting at zero.
        n_folds: Positive number of folds.
        seed: Random seed used to break ties between equally sized groups.

    Returns:
        An int64 fold assignment for each row.

    Raises:
        ValueError: If the number of folds exceeds the number of groups.
    """
    group_codes = np.asarray(group_codes, dtype=np.int64)
    n_groups = int(group_codes.max()) + 1
    if n_folds > n_groups:
        raise ValueError(f"more folds ({n_folds}) than groups ({n_groups})")
    sizes = np.bincount(group_codes, minlength=n_groups)
    order = np.random.default_rng(seed).permutation(n_groups)
    order = order[np.argsort(-sizes[order], kind="stable")]
    load = np.zeros(n_folds, dtype=np.int64)
    assign = np.empty(n_groups, dtype=np.int64)
    for group in order:
        fold = int(np.argmin(load))
        assign[group] = fold
        load[fold] += sizes[group]
    return assign[group_codes]


def split_id(fold: np.ndarray) -> str:
    """Return the first 12 hex digits of the SHA-256 of the int64 fold vector.

    Args:
        fold: Fold assignment for each row.

    Returns:
        A 12-character hexadecimal identifier.
    """
    return hashlib.sha256(np.ascontiguousarray(fold, dtype=np.int64).tobytes()).hexdigest()[:12]


def unreachable_rows(y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Find rows whose class has no row outside their held-out fold.

    Args:
        y: Integer class codes starting at zero.
        fold: Fold assignment for each row.

    Returns:
        A bool mask that is true for unreachable rows, or empty for empty input.
    """
    y = np.asarray(y, dtype=np.int64)
    fold = np.asarray(fold)
    mask = np.zeros(len(y), dtype=bool)
    if len(y) == 0:
        return mask
    n_classes = int(y.max()) + 1
    total = np.bincount(y, minlength=n_classes)
    for f in np.unique(fold):
        in_fold = fold == f
        labels = y[in_fold]
        counts = np.bincount(labels, minlength=n_classes)
        mask[in_fold] = counts[labels] == total[labels]
    return mask


# Stubs of G2 (the benchmarking plan): G2 renames this module to splits.py and builds them.


class SplitPlan:
    """Train and test items per seed for one task (G2)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("SplitPlan comes in G2")


def prepare_task(task, *, kind, folds, seeds, test_items=None):
    """The design of a task for a split kind (G2)."""
    raise NotImplementedError("prepare_task comes in G2")


def make_splits(task, *, folds=5, seeds=(0,)):
    """A fold split plan: kfold, group_kfold or leave_one_group_out (G2)."""
    raise NotImplementedError("make_splits comes in G2")


def holdout_split(task, test_items, *, seeds=(0,)):
    """A holdout split plan (G2)."""
    raise NotImplementedError("holdout_split comes in G2")


def external_split(task, *, training_cutoff=None):
    """An external split plan: every item is scored, none is trained on (G2)."""
    raise NotImplementedError("external_split comes in G2")
