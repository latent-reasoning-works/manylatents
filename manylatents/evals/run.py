"""``run_benchmark``: the loop over representations, targets and readers, and its result.

Stub module: every function raises ``NotImplementedError`` until it is built.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

from manylatents.evals.inputs import Representation, Target
from manylatents.evals.readers import ReaderFactory
from manylatents.evals.result import BenchmarkResult

logger = logging.getLogger(__name__)


def _todo(name: str) -> NotImplementedError:
    return NotImplementedError(f"manylatents.evals.run.{name} is not built yet")


def run_benchmark(
    representations: Sequence[Representation],
    targets: Sequence[Target],
    *,
    readers: Sequence[str] | Mapping[str, ReaderFactory | None] = ("baseline", "knn", "linear"),
    folds: int = 5,
    seeds: Sequence[int] = (0,),
    n_boot: int = 1000,
    n_permutations: int = 99,
    alpha: float = 0.05,
    margin: float = 0.05,
    max_rows: int | None = 50_000,
) -> BenchmarkResult:
    """Benchmark each representation against each target with each reader."""
    raise _todo("run_benchmark")


def _comparisons(rows, stats_by_cell, *, representations, targets, specs, n_boot) -> list[dict]:
    """The paired comparisons of the rows."""
    raise _todo("_comparisons")
