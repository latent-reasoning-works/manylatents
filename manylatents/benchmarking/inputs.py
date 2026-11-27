"""Input dataclasses of ``manylatents.benchmarking``, their checks, and the small shared helpers.

``Representation`` and ``Target`` normalize their fields when they are made and raise
``ValueError`` on bad input. ``check_inputs`` checks them together, ``subsample_rows`` draws the
seeded stratified row subsample, and the hash helpers give seeds that do not depend on
PYTHONHASHSEED.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

if TYPE_CHECKING:
    from manylatents.benchmarking.tasks import Task

STAGES = ("pre", "post")
FIT_SCOPES = ("all_rows", "train_rows", "unknown", "external")
TARGET_KINDS = ("categorical", "continuous")
TARGET_ROLES = ("signal", "nuisance")
TARGET_SOURCES = ("provided", "derived")


def _is_missing(value: Any) -> bool:
    """Return whether a scalar is missing; treat non-scalars as not missing."""
    if isinstance(value, str):
        return value == ""
    if not pd.api.types.is_scalar(value):
        return False
    missing = pd.isna(value)
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def sha12(text: str) -> str:
    """Return the first 12 hex digits of the sha256 of ``text`` (UTF-8)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def stable_int(text: str) -> int:
    """Return an integer from the sha256 of ``text`` that does not depend on PYTHONHASHSEED."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def rng_for(seed: int, name: str, stream: int) -> np.random.Generator:
    """Return ``np.random.default_rng([seed, stable_int(name), stream])``."""
    return np.random.default_rng([int(seed), stable_int(name), int(stream)])


def as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    """Return ``int(value)`` for a ``numbers.Integral`` that is not a ``bool``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {result}")
    return result


@dataclass(frozen=True, eq=False)
class Representation:
    """One representation of the rows: a dense (n, d) array or a scipy sparse (n, d) matrix."""

    name: str
    array: Any
    stage: str
    fit_scope: str = "unknown"
    target_seen_by_pipeline: bool | str | Iterable[str] = frozenset()
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and normalize the array, target names, and metadata."""
        prefix = f"representation {self.name!r}: "
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(prefix + "name must be a non-empty string")
        if not isinstance(self.stage, str) or self.stage not in STAGES:
            raise ValueError(prefix + f"stage must be one of {STAGES}")
        if not isinstance(self.fit_scope, str) or self.fit_scope not in FIT_SCOPES:
            raise ValueError(prefix + f"fit_scope must be one of {FIT_SCOPES}")

        try:
            X = self.array.tocsr() if sp.issparse(self.array) else np.asarray(self.array)
        except (TypeError, ValueError) as exc:
            raise ValueError(prefix + "array cannot be converted") from exc
        if X.ndim != 2 or min(X.shape) < 1:
            raise ValueError(prefix + "array must be 2-D with at least one row and column")
        if X.dtype.kind not in "biuf":
            raise ValueError(prefix + "array must have a real numeric or bool dtype")
        if X.dtype not in (np.float32, np.float64):
            X = X.astype(np.float64)
        if not np.isfinite(X.data if sp.issparse(X) else X).all():
            raise ValueError(prefix + "has non-finite values")

        seen = self.target_seen_by_pipeline
        if isinstance(seen, (bool, np.bool_)):
            seen = True if seen else frozenset()
        elif seen is None:
            seen = frozenset()
        elif isinstance(seen, str):
            seen = frozenset({seen})
        else:
            try:
                seen = frozenset(seen)
            except (TypeError, ValueError) as exc:
                raise ValueError(prefix + "target_seen_by_pipeline must contain strings") from exc
            if not all(isinstance(name, str) for name in seen):
                raise ValueError(prefix + "target_seen_by_pipeline must contain strings")

        if not isinstance(self.meta, Mapping):
            raise ValueError(prefix + "meta must be a mapping")
        meta = {}
        for key, value in self.meta.items():
            if not isinstance(key, str) or not key:
                raise ValueError(prefix + "meta keys must be non-empty strings")
            if isinstance(value, np.generic):
                value = value.item()
            if value is not None and not isinstance(value, (bool, int, float, str)):
                raise ValueError(prefix + f"meta value for {key!r} must be a scalar")
            if isinstance(value, float) and not math.isfinite(value):
                # NaN is a missing value (an unused parameter in a sweep table): None.
                if not math.isnan(value):
                    raise ValueError(prefix + f"meta value for {key!r} must be finite")
                value = None
            meta[key] = value
        object.__setattr__(self, "array", X)
        object.__setattr__(self, "target_seen_by_pipeline", seen)
        object.__setattr__(self, "meta", meta)

    @property
    def n_rows(self) -> int:
        """The row count."""
        return self.array.shape[0]

    @property
    def dim(self) -> int:
        """The column count."""
        return self.array.shape[1]

    @property
    def sparse(self) -> bool:
        """True when the array is a scipy sparse matrix."""
        return bool(sp.issparse(self.array))

    def saw(self, target_name: str) -> bool:
        """True when the pipeline of this representation saw the target."""
        return self.target_seen_by_pipeline is True or target_name in self.target_seen_by_pipeline


def _normalize_values(raw_values: Any, kind: str, prefix: str) -> np.ndarray:
    """Normalize target values with the supplied error prefix."""
    try:
        raw = np.asarray(raw_values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(prefix + "values must be a non-empty 1-D array") from exc
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(prefix + "values must be a non-empty 1-D array")
    if kind == "categorical":
        values = np.array([None if _is_missing(v) else str(v) for v in raw], dtype=object)
    else:
        try:
            values = np.array(
                [np.nan if _is_missing(v) else float(v) for v in raw], dtype=np.float64
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(prefix + "is continuous but has non-numeric values") from exc
        if np.isinf(values).any():
            raise ValueError(prefix + "has infinite values")

    return values


def _normalize_groups(raw_groups: Any, n_rows: int, prefix: str) -> np.ndarray | None:
    """Normalize group identifiers with the supplied error prefix."""
    groups = None
    if raw_groups is not None:
        try:
            groups = np.asarray(raw_groups, dtype=object)
        except (TypeError, ValueError) as exc:
            raise ValueError(prefix + "groups must have one id per row") from exc
        if groups.ndim != 1 or len(groups) != n_rows:
            raise ValueError(prefix + "groups must have one id per row")
        if any(_is_missing(v) for v in groups):
            raise ValueError(prefix + "groups contain missing ids")
        groups = np.array([str(v) for v in groups], dtype=object)
    return groups


@dataclass(frozen=True, eq=False)
class Target:
    """One target: n values, a kind, a role, a source and optional group ids."""

    name: str
    values: Any
    kind: str
    role: str = "signal"
    source: str = "provided"
    groups: Any = None

    def __post_init__(self) -> None:
        """Validate and normalize target values and optional group identifiers."""
        prefix = f"target {self.name!r}: "
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(prefix + "name must be a non-empty string")
        for label, allowed in (
            ("kind", TARGET_KINDS), ("role", TARGET_ROLES), ("source", TARGET_SOURCES)
        ):
            value = getattr(self, label)
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(prefix + f"{label} must be one of {allowed}")
        values = _normalize_values(self.values, self.kind, prefix)
        groups = _normalize_groups(self.groups, len(values), prefix)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "groups", groups)

    @property
    def n_rows(self) -> int:
        """The row count."""
        return len(self.values)

    def missing(self) -> np.ndarray:
        """A bool mask, one entry per row, true where the value is missing."""
        if self.kind == "categorical":
            return np.array([v is None for v in self.values], dtype=bool)
        return np.isnan(self.values)

    def as_task(self, item_ids: Any = None) -> Task:
        """Return this target as a row-aligned task.

        Args:
            item_ids: Identifiers in row order, or None to use string row numbers.

        Returns:
            A task containing this target's values and groups in row order.
        """
        from manylatents.benchmarking.tasks import Task, row_item_ids

        return Task(
            self.name, item_ids if item_ids is not None else row_item_ids(self.n_rows),
            self.values, self.kind, self.role, self.source, self.groups,
        )


def check_inputs(representations: Sequence[Representation], targets: Sequence[Target]) -> int:
    """Check the types, the names and the row counts; return the row count n."""
    for rep in representations:
        if not isinstance(rep, Representation):
            raise TypeError("representations must contain only Representation instances")
    for target in targets:
        if not isinstance(target, Target):
            raise TypeError("targets must contain only Target instances")
    if len(representations) == 0:
        raise ValueError("representations is empty: give at least one Representation")
    if len(targets) == 0:
        raise ValueError("targets is empty: give at least one Target")
    for label, items in (("representation", representations), ("target", targets)):
        names = set()
        for item in items:
            if item.name in names:
                raise ValueError(f"duplicate {label} name {item.name!r}")
            names.add(item.name)
    reference = representations[0]
    n = int(reference.n_rows)
    for label, items in (("representation", representations), ("target", targets)):
        for item in items:
            if item.n_rows != n:
                raise ValueError(
                    f"row counts differ: representation {reference.name!r} has {n} rows, "
                    f"{label} {item.name!r} has {item.n_rows} rows"
                )
    target_names = {target.name for target in targets}
    for rep in representations:
        if rep.target_seen_by_pipeline is not True:
            for name in sorted(rep.target_seen_by_pipeline):
                if name not in target_names:
                    raise ValueError(f"representation {rep.name!r}: unknown target {name!r}")
    return n


def subsample_rows(n_rows: int, max_rows: int | None, strata: np.ndarray | None,
                   seed: int) -> np.ndarray | None:
    """Return the sorted row indices of a stratified subsample, or None below the cap."""
    if max_rows is None or n_rows <= max_rows:
        return None
    rng = np.random.default_rng(seed)
    if strata is None:
        return np.sort(rng.choice(n_rows, size=max_rows, replace=False)).astype(np.int64)
    rows_by_key = {}
    for i in range(n_rows):
        key = "\x00missing" if strata[i] is None else str(strata[i])
        rows_by_key.setdefault(key, []).append(i)
    rows = [np.array(rows_by_key[key], dtype=np.int64) for key in sorted(rows_by_key)]
    # The quota max_rows * c_s / n_rows in integer arithmetic: floor(quota) and the numerator of
    # its fractional part are exact, so equal fractional parts tie and the earlier stratum wins.
    scaled = [max_rows * len(group) for group in rows]
    allocations = np.array([value // n_rows for value in scaled], dtype=np.int64)
    remainders = np.array([value % n_rows for value in scaled], dtype=np.int64)
    remaining = max_rows - int(allocations.sum())
    order = np.argsort(-remainders, kind="stable")
    allocations[order[:remaining]] += 1
    samples = [
        rng.choice(group, size=allocation, replace=False)
        for group, allocation in zip(rows, allocations, strict=True)
        if allocation > 0
    ]
    if not samples:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(samples)).astype(np.int64)
