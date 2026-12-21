"""Fold assignment of a target: removed rows, encoded labels, label-free folds, unreachable rows.

Fold assignments depend only on row positions and optional groups, never on labels.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from sklearn.model_selection import KFold

from manylatents.benchmarking.inputs import Target, _is_missing
from manylatents.benchmarking.tasks import Task

MIN_GROUPS = 3
FOLD_KINDS = ("kfold", "group_kfold", "leave_one_group_out")
SPLIT_KINDS = FOLD_KINDS + ("holdout", "external")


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


@dataclass(frozen=True, eq=False)
class SplitPlan:
    """Train and test items in task order, with one assignment per seed."""

    task: str
    kind: str | None
    item_ids: tuple[str, ...]
    seeds: tuple[int, ...]
    assignments: tuple[np.ndarray, ...]
    split_ids: tuple[str, ...]
    design: TargetDesign
    training_cutoff: str | None = None

    @property
    def split_id(self) -> str:
        """Return the joined identifiers of the assignments."""
        return "|".join(self.split_ids)

    def _assignment(self, seed: int) -> np.ndarray:
        """Return the assignment for a seed, or raise ValueError if unavailable."""
        if not self.assignments:
            raise ValueError(f"split of task {self.task!r} is unavailable: "
                             f"{self.design.unavailable or 'no assignments'}")
        if seed not in self.seeds:
            raise ValueError(f"split of task {self.task!r}: unknown seed {seed!r}")
        return self.assignments[self.seeds.index(seed)]

    def test_folds(self, seed: int) -> tuple[int, ...]:
        """Return sorted test fold numbers for the given seed."""
        return tuple(int(fold) for fold in np.unique(self._assignment(seed)) if fold != -1)

    def test_items(self, seed: int, fold: int) -> tuple[str, ...]:
        """Return items assigned to the given test fold, in task order."""
        return tuple(item for item, value in zip(
            self.item_ids, self._assignment(seed), strict=True
        ) if value == fold)

    def train_items(self, seed: int, fold: int) -> tuple[str, ...]:
        """Return training items for a fold, or no items for an external split."""
        assignment = self._assignment(seed)
        if self.kind == "external":
            return ()
        mask = assignment == -1 if self.kind == "holdout" else assignment != fold
        return tuple(item for item, keep in zip(self.item_ids, mask, strict=True) if keep)

    def scored_items(self, seed: int) -> tuple[str, ...]:
        """Return items scored for the given seed, in task order."""
        return tuple(self.item_ids[i] for i in self.scored_positions(seed))

    def scored_positions(self, seed: int) -> np.ndarray:
        """Return int64 positions of scored items within the kept items."""
        return np.flatnonzero(self._assignment(seed) != -1).astype(np.int64)


def prepare_task(
    task: Task, *, kind: str, folds: int, seeds: Sequence[int],
    test_items: Iterable[str] | None = None,
) -> TargetDesign:
    """Prepare task values and assignments for folds, holdout, or external scoring.

    Args:
        task: Truth and item identifiers in task order.
        kind: One of SPLIT_KINDS.
        folds: Requested number of folds for a fold split.
        seeds: Seeds for the assignments.
        test_items: Test identifiers, required only for holdout.

    Returns:
        Encoded values and assignments, or a design with an unavailability reason.

    Raises:
        ValueError: If the split kind or test identifiers are invalid for the task.
    """
    if kind not in SPLIT_KINDS:
        raise ValueError(f"task {task.name!r}: kind must be one of {SPLIT_KINDS}")
    seeds = tuple(int(seed) for seed in seeds)
    prefix = f"task {task.name!r}: "
    if kind in FOLD_KINDS:
        if task.kind == "object":
            raise ValueError(prefix + "an object task takes only a holdout or an external split")
        if test_items is not None:
            raise ValueError(prefix + "test_items must be None for a fold split")
        target = Target(task.name, task.truth, task.kind, task.role, task.source, task.groups)
        return prepare_target(target, folds=folds, seeds=seeds)

    if kind == "holdout":
        if test_items is None:
            raise ValueError(prefix + "test_items is required for a holdout split")
        test_ids = {str(item) for item in test_items}
        if not test_ids:
            raise ValueError(prefix + "test_items must be non-empty")
        index = task.index
        for item in sorted(test_ids):
            if item not in index:
                raise ValueError(prefix + f"unknown test item id {item!r}")
        if len(test_ids) == task.n_items:
            raise ValueError(prefix + "at least one item must be a train item")
    else:
        if test_items is not None:
            raise ValueError(prefix + "test_items must be None for an external split")
        test_ids = set(task.item_ids)

    rows = np.flatnonzero(~task.missing()).astype(np.int64)
    n_missing = task.n_items - len(rows)
    assignment = np.array(
        [0 if task.item_ids[i] in test_ids else -1 for i in rows], dtype=np.int64
    )
    scored = assignment != -1
    categorical = task.kind == "categorical"
    is_object = task.kind == "object"
    groups = None
    n_groups = None
    if task.groups is not None:
        distinct_groups, group_codes = np.unique(task.groups[rows], return_inverse=True)
        groups = group_codes.astype(np.int64)
        n_groups = len(distinct_groups)

    empty = TargetDesign(
        name=task.name, kind=task.kind, role=task.role, source=task.source,
        rows=rows, y=None if is_object else np.empty(
            0, dtype=np.int64 if categorical else np.float64
        ),
        classes=None, groups=None, n_rows=len(rows), n_missing=n_missing,
        removed_classes=(), n_rows_rare=0, n_rows_removed=n_missing, n_groups=n_groups,
        n_classes=None, min_class_count=None, groups_per_class_min=None,
        unreachable_classes=(), n_rows_unreachable=None, fold_scheme=None, n_folds=None,
        seeds=seeds, fold_vectors=(), split_ids=(), unavailable=None,
    )
    if groups is not None:
        scored_groups = len(np.unique(groups[scored]))
        if scored_groups < MIN_GROUPS:
            return replace(empty, unavailable=f"fewer than {MIN_GROUPS} groups ({scored_groups})")
    if not scored.any():
        return replace(empty, unavailable="no rows left")
    if not is_object and kind == "holdout" and scored.all():
        return replace(empty, unavailable="no train rows left")
    if not is_object:
        scored_distinct = np.unique(task.truth[rows[scored]])
        if len(scored_distinct) < 2:
            reason = (f"fewer than 2 classes ({len(scored_distinct)})" if categorical
                      else "the target is constant")
            return replace(empty, unavailable=reason)

    y = None
    classes = None
    n_classes = None
    min_class_count = None
    groups_per_class_min = None
    unreachable_classes = ()
    n_rows_unreachable = None
    if not is_object:
        values = task.truth[rows]
        distinct, codes = np.unique(values, return_inverse=True)
        y = codes.astype(np.int64) if categorical else values.astype(np.float64)
        if categorical:
            classes = tuple(str(value) for value in distinct)
            n_classes = len(classes)
            min_class_count = int(np.bincount(y, minlength=n_classes).min())
            if groups is not None:
                groups_per_class_min = min(
                    len(np.unique(groups[y == code])) for code in range(n_classes)
                )
            if kind == "holdout":
                unreachable = scored & ~np.isin(y, y[~scored])
                n_rows_unreachable = int(unreachable.sum())
                unreachable_classes = tuple(classes[code] for code in np.unique(y[unreachable]))

    fold_vectors = tuple(assignment.copy() for _ in seeds)
    return replace(
        empty, y=y, classes=classes, groups=groups, n_classes=n_classes,
        min_class_count=min_class_count, groups_per_class_min=groups_per_class_min,
        unreachable_classes=unreachable_classes, n_rows_unreachable=n_rows_unreachable,
        fold_scheme=kind, n_folds=1, fold_vectors=fold_vectors,
        split_ids=tuple(split_id(vector) for vector in fold_vectors),
    )


def _plan(
    task: Task, design: TargetDesign, kind: str | None, training_cutoff: str | None = None,
) -> SplitPlan:
    """Build a plan from a design while preserving the task's item order."""
    return SplitPlan(
        task=task.name, kind=kind, item_ids=tuple(task.item_ids[i] for i in design.rows),
        seeds=design.seeds, assignments=design.fold_vectors, split_ids=design.split_ids,
        design=design, training_cutoff=training_cutoff,
    )


def make_splits(task: Task, *, folds: int = 5, seeds: Sequence[int] = (0,)) -> SplitPlan:
    """Build a plan with label-free folds.

    Args:
        task: Task with categorical or continuous truth.
        folds: Requested number of folds.
        seeds: Seeds used to assign folds.

    Returns:
        A plan retaining the design's fold scheme and assignments.
    """
    design = prepare_task(task, kind="kfold", folds=folds, seeds=seeds)
    return _plan(task, design, design.fold_scheme)


def holdout_split(
    task: Task, test_items: Iterable[str], *, seeds: Sequence[int] = (0,),
    disjoint_groups: bool = False,
) -> SplitPlan:
    """Build a plan with fixed test items and remaining items used for training.

    Args:
        task: Task to split.
        test_items: Non-empty test identifiers leaving at least one training item.
        seeds: Seeds associated with copies of the fixed assignment.
        disjoint_groups: Require task groups and refuse groups on both sides of an
            available holdout. False preserves the caller's item selection without a check.

    Returns:
        A holdout plan, possibly unavailable after checking scored truth.

    Raises:
        ValueError: If test identifiers are invalid, or disjoint_groups is True and
            task groups are absent or appear on both sides of an available holdout.
    """
    if disjoint_groups and task.groups is None:
        raise ValueError(f"task {task.name!r}: disjoint_groups requires task.groups")
    design = prepare_task(task, kind="holdout", folds=1, seeds=seeds, test_items=test_items)
    plan = _plan(task, design, "holdout")
    if disjoint_groups and plan.assignments:
        leakage = group_leakage(task, plan)
        if leakage:
            labels = ", ".join(leakage[:5])
            if len(leakage) > 5:
                labels += f" (and {len(leakage) - 5} more)"
            raise ValueError(
                f"task {task.name!r}: groups on both sides of the holdout: {labels}"
            )
    return plan


def _split_labels(task: Task, labels) -> tuple[str, ...]:
    """Validate one group label per task item and convert the labels to strings.

    Args:
        task: Task supplying item count and default groups.
        labels: Labels in task order, or None to use task.groups.

    Returns:
        One string label per task item.

    Raises:
        ValueError: If labels are absent, missing, or not one label per task item.
    """
    prefix = f"task {task.name!r}: "
    if labels is None:
        labels = task.groups
    if labels is None:
        raise ValueError(prefix + "labels are required when task.groups is None")
    try:
        labels = np.asarray(labels, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(prefix + "labels must have one label per item") from exc
    if labels.ndim != 1 or len(labels) != task.n_items:
        raise ValueError(prefix + "labels must have one label per item")
    if any(_is_missing(label) for label in labels):
        raise ValueError(prefix + "labels contain missing values")
    return tuple(str(label) for label in labels)


def group_leakage(task: Task, split: SplitPlan, *, labels=None) -> tuple[str, ...]:
    """Return labels shared by train and test items across every seed and test fold.

    Args:
        task: Task whose item order defines the labels.
        split: Plan for this task. Dropped items are ignored.
        labels: One label per task item, converted to strings. Defaults to task.groups.

    Returns:
        A sorted tuple of shared labels. External plans and plans without assignments
        return an empty tuple.

    Raises:
        ValueError: If the plan belongs to another task, labels and task groups are both
            absent, the label count differs from task.n_items, or a label is missing.
            None, NaN and empty strings are missing labels.
    """
    if split.task != task.name:
        raise ValueError(f"task {task.name!r}: split belongs to task {split.task!r}")
    labels = _split_labels(task, labels)
    if not split.assignments:
        return ()
    label_of = dict(zip(task.item_ids, labels, strict=True))
    leakage = set()
    for seed in split.seeds:
        for fold in split.test_folds(seed):
            train = {label_of[item] for item in split.train_items(seed, fold)}
            test = {label_of[item] for item in split.test_items(seed, fold)}
            leakage.update(train & test)
    return tuple(sorted(leakage))


def group_holdout_split(
    task: Task, test_groups: Iterable, *, labels=None, seeds: Sequence[int] = (0,),
) -> SplitPlan:
    """Build a holdout with every item of each selected group on the test side.

    The minimum of three scored groups still counts task.groups, not labels. To hold
    out one label, pass its label vector through labels= on a task whose groups are None or whose
    held-out items contain at least three scored task groups.

    Args:
        task: Task to split.
        test_groups: Non-empty collection of labels converted to strings. A single
            string is refused, and at least one group must stay in train.
        labels: One label per task item, converted to strings. Defaults to task.groups.
        seeds: Seeds associated with copies of the fixed assignment.

    Returns:
        A holdout plan, possibly unavailable after checking scored truth.

    Raises:
        ValueError: If test_groups is empty, a string, contains an unknown label, or
            selects every group. Also raised if labels and task groups are both absent,
            the label count differs from task.n_items, or a label is missing.
            None, NaN and empty strings are missing labels.
    """
    labels = _split_labels(task, labels)
    prefix = f"task {task.name!r}: "
    if isinstance(test_groups, str):
        raise ValueError(prefix + "test_groups must be a collection of labels, not a string")
    test_groups = {str(label) for label in test_groups}
    if not test_groups:
        raise ValueError(prefix + "test_groups must be non-empty")
    known_groups = set(labels)
    for label in sorted(test_groups - known_groups):
        raise ValueError(prefix + f"unknown test group {label!r}")
    if test_groups == known_groups:
        raise ValueError(prefix + "at least one group must stay in train")
    test_items = tuple(
        item for item, label in zip(task.item_ids, labels, strict=True) if label in test_groups
    )
    plan = holdout_split(task, test_items, seeds=seeds)
    if plan.assignments:
        assert group_leakage(task, plan, labels=labels) == ()
    return plan


def external_split(task: Task, *, training_cutoff: str | None = None) -> SplitPlan:
    """Build a plan that scores every kept item without training items.

    Args:
        task: Task to score.
        training_cutoff: Optional description of the training cutoff.

    Returns:
        An external plan with seed zero and the supplied training cutoff.
    """
    design = prepare_task(task, kind="external", folds=1, seeds=(0,))
    return _plan(task, design, "external", training_cutoff)
