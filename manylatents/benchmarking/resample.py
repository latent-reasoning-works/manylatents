"""The bootstrap of ``manylatents.benchmarking``: index matrices, intervals, paired differences."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real

import numpy as np

from manylatents.utils.exceptions import MeasurementUnavailable

FEW_GROUPS = 10
FEW_RESAMPLES = 200


@dataclass(frozen=True, eq=False)
class Bootstrap:
    """The resample draws of one target, over rows or over whole groups.

    Attributes:
        unit: Either "rows" or "groups".
        draws: Int32 unit indices, with one row per resample.
        unit_rows: Row indices for each group, or None for row sampling.
    """

    unit: str
    draws: np.ndarray
    unit_rows: tuple[np.ndarray, ...] | None

    @property
    def n_boot(self) -> int:
        """Return the number of resamples.

        Returns:
            The number of rows in the draws matrix.
        """
        return int(self.draws.shape[0])

    def rows(self, b: int) -> np.ndarray:
        """Return the row indices of resample b.

        Args:
            b: The resample index.

        Returns:
            Row indices, including repetitions of drawn units.
        """
        if self.unit == "rows":
            return self.draws[b].astype(np.int64)
        return np.concatenate([self.unit_rows[g] for g in self.draws[b]])


def draw_bootstrap(n_rows: int, group_codes: np.ndarray | None, n_boot: int,
                   rng: np.random.Generator) -> Bootstrap:
    """Draw the resamples of one target once.

    Row draws use n_boot × n_rows × 4 bytes: 200 MB at 1,000 × 50,000.
    ``run_benchmark`` holds one bootstrap per target for the whole run, for a
    total of targets × n_boot × n_rows × 4 bytes.

    Args:
        n_rows: Number of rows, at least one.
        group_codes: Nonnegative integer group codes, or None to sample rows.
        n_boot: Number of resamples, at least ten.
        rng: Random generator used for all draws.

    Returns:
        The shared bootstrap for cells of this target.

    Raises:
        ValueError: A count or the group codes are invalid. The group codes must be 0..G-1
            with each code used at least once.
    """
    for value, minimum, name in ((n_rows, 1, "n_rows"), (n_boot, 10, "n_boot")):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer of at least {minimum}")
        if value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    if group_codes is None:
        draws = rng.integers(0, n_rows, size=(n_boot, n_rows), dtype=np.int32)
        return Bootstrap("rows", draws, None)
    group_codes = np.asarray(group_codes)
    if (group_codes.ndim != 1 or len(group_codes) != n_rows
            or not np.issubdtype(group_codes.dtype, np.integer) or np.any(group_codes < 0)):
        raise ValueError("group_codes must be a nonnegative integer vector of length n_rows")
    if np.bincount(group_codes).min() == 0:
        raise ValueError("group_codes must use every code from 0 to G - 1")
    n_groups = int(group_codes.max()) + 1
    unit_rows = tuple(np.flatnonzero(group_codes == g) for g in range(n_groups))
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups), dtype=np.int32)
    return Bootstrap("groups", draws, unit_rows)


def resampled(stat: Callable[[np.ndarray], float], boot: Bootstrap) -> np.ndarray:
    """Evaluate a statistic for every resample; every resample must succeed.

    Args:
        stat: Callable taking row indices and returning a finite real scalar.
        boot: Shared bootstrap draws.

    Returns:
        One float64 statistic per resample.

    Raises:
        MeasurementUnavailable: A statistic is unavailable or is not a finite real scalar.
    """
    stats = np.empty(boot.n_boot, dtype=np.float64)
    for b in range(boot.n_boot):
        try:
            value = stat(boot.rows(b))
        except MeasurementUnavailable as exc:
            raise MeasurementUnavailable(f"bootstrap resample {b} is unavailable: {exc}") from exc
        if np.ndim(value) == 0:
            value = np.asarray(value).item()
        if np.ndim(value) != 0 or not isinstance(value, Real) or not np.isfinite(value):
            raise MeasurementUnavailable(f"bootstrap resample {b} gave a non-finite value")
        stats[b] = value
    return stats


def percentile_interval(stats: np.ndarray) -> tuple[float, float, float]:
    """Compute a percentile interval and sample standard deviation.

    Args:
        stats: One-dimensional array of at least two statistics.

    Returns:
        The 2.5th percentile, 97.5th percentile, and standard deviation with ddof 1.

    Raises:
        ValueError: The array is not one-dimensional or has fewer than two values.
    """
    stats = np.asarray(stats, dtype=np.float64)
    if stats.ndim != 1 or stats.size < 2:
        raise ValueError("stats must be a one-dimensional array of at least two values")
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(low), float(high), float(np.std(stats, ddof=1))


def paired_interval(stats_a: np.ndarray, stats_b: np.ndarray) -> tuple[float, float, float]:
    """Compute the percentile interval of paired differences.

    Args:
        stats_a: Statistics from shared bootstrap draws.
        stats_b: Statistics from the same draws, with the same shape.

    Returns:
        The interval and sample standard deviation of stats_a minus stats_b.

    Raises:
        ValueError: Shapes differ or the differences are not a valid statistics vector.
    """
    stats_a, stats_b = np.asarray(stats_a), np.asarray(stats_b)
    if stats_a.shape != stats_b.shape:
        raise ValueError("paired statistics must have equal shapes")
    return percentile_interval(stats_a - stats_b)


def interval_note(n_groups: int | None) -> str | None:
    """Flag intervals based on few groups.

    The interval holds fitted readers fixed and leaves out training variance.

    Args:
        n_groups: Group count, or None when rows are sampled.

    Returns:
        "few_groups" below FEW_GROUPS, otherwise None.
    """
    return "few_groups" if n_groups is not None and n_groups < FEW_GROUPS else None


def resample_note(n_boot: int) -> str | None:
    """Flag intervals based on few resamples.

    With few resamples the 97.5th percentile is low most of the time, weakening the bound.

    Args:
        n_boot: Number of bootstrap resamples.

    Returns:
        "few_resamples" when 0 < n_boot < FEW_RESAMPLES, otherwise None.
    """
    return "few_resamples" if 0 < n_boot < FEW_RESAMPLES else None
