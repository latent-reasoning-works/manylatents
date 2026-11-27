"""The bootstrap of ``manylatents.evals``: index matrices, intervals, paired differences.

Stub module: every function raises ``NotImplementedError`` until it is built.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

FEW_GROUPS = 10
FEW_RESAMPLES = 200


def _todo(name: str) -> NotImplementedError:
    return NotImplementedError(f"manylatents.evals.resample.{name} is not built yet")


@dataclass(frozen=True, eq=False)
class Bootstrap:
    """The resample draws of one target, over rows or over whole groups."""

    unit: str
    draws: np.ndarray
    unit_rows: tuple[np.ndarray, ...] | None

    @property
    def n_boot(self) -> int:
        """The resample count."""
        raise _todo("Bootstrap.n_boot")

    def rows(self, b: int) -> np.ndarray:
        """The row indices of resample b."""
        raise _todo("Bootstrap.rows")


def draw_bootstrap(n_rows: int, group_codes: np.ndarray | None, n_boot: int,
                   rng: np.random.Generator) -> Bootstrap:
    """Draw the resamples of one target once."""
    raise _todo("draw_bootstrap")


def resampled(stat: Callable[[np.ndarray], float], boot: Bootstrap) -> np.ndarray:
    """``stat(boot.rows(b))`` for each resample b; every resample must succeed."""
    raise _todo("resampled")


def percentile_interval(stats: np.ndarray) -> tuple[float, float, float]:
    """(2.5th percentile, 97.5th percentile, ddof-1 standard deviation)."""
    raise _todo("percentile_interval")


def paired_interval(stats_a: np.ndarray, stats_b: np.ndarray) -> tuple[float, float, float]:
    """The percentile interval of the paired differences a - b."""
    raise _todo("paired_interval")


def interval_note(n_groups: int | None) -> str | None:
    """"few_groups" below FEW_GROUPS groups, else None."""
    raise _todo("interval_note")


def resample_note(n_boot: int) -> str | None:
    """"few_resamples" when 0 < n_boot < FEW_RESAMPLES, else None."""
    raise _todo("resample_note")
