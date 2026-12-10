"""Tasks with unique item identifiers, normalized truth, groups, and strata."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from manylatents.benchmarking.inputs import (
    TARGET_ROLES,
    TARGET_SOURCES,
    _is_missing,
    _normalize_groups,
    _normalize_values,
)

TASK_KINDS = ("categorical", "continuous", "object")


def row_item_ids(n: int) -> tuple[str, ...]:
    """Return string identifiers for rows numbered from zero.

    Args:
        n: Number of rows.

    Returns:
        Row numbers converted to strings in increasing order.
    """
    return tuple(str(i) for i in range(n))


@dataclass(frozen=True, eq=False)
class Task:
    """Truth associated with unique items and optional groups and strata.

    Attributes:
        name: Non-empty task name.
        item_ids: Unique identifiers stored as strings in item order.
        truth: Normalized values or a tuple of objects in item order.
        kind: One of categorical, continuous, or object.
        role: Signal or nuisance.
        source: Provided or derived.
        groups: Optional group identifiers in item order.
        strata: Optional stratum labels in item order.
    """

    name: str
    item_ids: Any
    truth: Any
    kind: str
    role: str = "signal"
    source: str = "provided"
    groups: Any = None
    strata: Any = None

    def __post_init__(self) -> None:
        """Validate fields and store normalized values in item order."""
        prefix = f"task {self.name!r}: "
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(prefix + "name must be a non-empty string")
        for label, allowed in (
            ("kind", TASK_KINDS), ("role", TARGET_ROLES), ("source", TARGET_SOURCES)
        ):
            value = getattr(self, label)
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(prefix + f"{label} must be one of {allowed}")
        try:
            item_ids = tuple(str(value) for value in self.item_ids)
        except (TypeError, ValueError) as exc:
            raise ValueError(prefix + "item_ids must be an iterable of identifiers") from exc
        if not item_ids:
            raise ValueError(prefix + "item_ids must be non-empty")
        seen = set()
        for item_id in item_ids:
            if item_id in seen:
                raise ValueError(prefix + f"duplicate item id {item_id!r}")
            seen.add(item_id)

        truth = self.truth
        if isinstance(truth, Mapping):
            mapped = {}
            for key, value in truth.items():
                key = str(key)
                if key not in seen:
                    raise ValueError(prefix + f"unknown truth item id {key!r}")
                mapped[key] = value
            if self.kind == "object":
                for item_id in item_ids:
                    if item_id not in mapped:
                        raise ValueError(prefix + f"missing truth for item id {item_id!r}")
            truth = [mapped.get(item_id) for item_id in item_ids]

        if self.kind == "object":
            if (
                isinstance(truth, (str, bytes))
                or not isinstance(truth, (Sequence, np.ndarray))
                or (isinstance(truth, np.ndarray) and truth.ndim != 1)
            ):
                raise ValueError(
                    prefix + "object truth must be a sequence with one object per item"
                )
            truth = tuple(truth)
            if len(truth) != len(item_ids):
                raise ValueError(prefix + "truth must have one value per item")
            for item_id, value in zip(item_ids, truth, strict=True):
                if value is None:
                    raise ValueError(prefix + f"truth is None for item id {item_id!r}")
        else:
            truth = _normalize_values(truth, self.kind, prefix)
            if len(truth) != len(item_ids):
                raise ValueError(prefix + "truth must have one value per item")

        groups = _normalize_groups(self.groups, len(item_ids), prefix)
        strata = None
        if self.strata is not None:
            try:
                strata = np.asarray(self.strata, dtype=object)
            except (TypeError, ValueError) as exc:
                raise ValueError(prefix + "strata must have one label per item") from exc
            if strata.ndim != 1 or len(strata) != len(item_ids):
                raise ValueError(prefix + "strata must have one label per item")
            if any(_is_missing(value) for value in strata):
                raise ValueError(prefix + "strata contain missing labels")
            strata = np.array([str(value) for value in strata], dtype=object)
            if any(value == "all" for value in strata):
                raise ValueError(prefix + "stratum label 'all' is reserved")

        object.__setattr__(self, "item_ids", item_ids)
        object.__setattr__(self, "truth", truth)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "strata", strata)

    @property
    def n_items(self) -> int:
        """Return the number of items."""
        return len(self.item_ids)

    @property
    def index(self) -> dict[str, int]:
        """Return the position of each item identifier."""
        return {item_id: i for i, item_id in enumerate(self.item_ids)}

    def missing(self) -> np.ndarray:
        """Return a boolean mask marking missing truth for each item."""
        if self.kind == "object":
            return np.zeros(self.n_items, dtype=bool)
        if self.kind == "categorical":
            return np.array([value is None for value in self.truth], dtype=bool)
        return np.isnan(self.truth)
