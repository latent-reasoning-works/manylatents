"""Input dataclasses of ``manylatents.evals``, their checks, and the small shared helpers.

Stub module: every function and check raises ``NotImplementedError`` until it is built.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

STAGES = ("pre", "post")
FIT_SCOPES = ("all_rows", "train_rows", "unknown")
TARGET_KINDS = ("categorical", "continuous")
TARGET_ROLES = ("signal", "nuisance")
TARGET_SOURCES = ("provided", "derived")


def _todo(name: str) -> NotImplementedError:
    return NotImplementedError(f"manylatents.evals.inputs.{name} is not built yet")


def sha12(text: str) -> str:
    """Return the first 12 hex digits of the sha256 of ``text`` (UTF-8)."""
    raise _todo("sha12")


def stable_int(text: str) -> int:
    """Return an integer from the sha256 of ``text`` that does not depend on PYTHONHASHSEED."""
    raise _todo("stable_int")


def rng_for(seed: int, name: str, stream: int) -> np.random.Generator:
    """Return ``np.random.default_rng([seed, stable_int(name), stream])``."""
    raise _todo("rng_for")


def as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    """Return ``int(value)`` for a ``numbers.Integral`` that is not a ``bool``."""
    raise _todo("as_int")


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
        raise _todo("Representation.__post_init__")

    @property
    def n_rows(self) -> int:
        """The row count."""
        raise _todo("Representation.n_rows")

    @property
    def dim(self) -> int:
        """The column count."""
        raise _todo("Representation.dim")

    @property
    def sparse(self) -> bool:
        """True when the array is a scipy sparse matrix."""
        raise _todo("Representation.sparse")

    def saw(self, target_name: str) -> bool:
        """True when the pipeline of this representation saw the target."""
        raise _todo("Representation.saw")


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
        raise _todo("Target.__post_init__")

    @property
    def n_rows(self) -> int:
        """The row count."""
        raise _todo("Target.n_rows")

    def missing(self) -> np.ndarray:
        """A bool mask, one entry per row, true where the value is missing."""
        raise _todo("Target.missing")


def check_inputs(representations: Sequence[Representation], targets: Sequence[Target]) -> int:
    """Check the types, the names and the row counts; return the row count n."""
    raise _todo("check_inputs")


def subsample_rows(n_rows: int, max_rows: int | None, strata: np.ndarray | None,
                   seed: int) -> np.ndarray | None:
    """Return the sorted row indices of a stratified subsample, or None below the cap."""
    raise _todo("subsample_rows")
