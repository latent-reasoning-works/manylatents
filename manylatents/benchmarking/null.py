"""The permutation null of ``manylatents.benchmarking``: units, exact enumeration, p and the
decision."""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

from manylatents.utils.exceptions import MeasurementUnavailable

DECISIONS = ("above_null", "not_above_null", "below_margin", "not_below_margin",
             "not_decidable", "descriptive", "reported")


@dataclass(frozen=True, eq=False)
class PermutationPlan:
    """The permuted target vectors of one target, in row space.

    Attributes:
        unit: "groups", "within_groups", "rows", "within_strata", or "groups_within_strata".
        exact: Whether all distinct arrangements other than the observed one are included.
        values: Permuted vectors, stored as int32 codes or float64 continuous values.
        n_permutations: Number of permuted vectors.
        min_p_bound: Smallest p before ties, equal to 1 / (n_permutations + 1).
        note: "group_sizes_unequal" for unequal whole groups, otherwise None.
    """

    unit: str
    exact: bool
    values: np.ndarray
    n_permutations: int
    min_p_bound: float
    note: str | None


def permutation_unit(values: np.ndarray, group_codes: np.ndarray | None) -> str:
    """Choose which units to permute.

    Args:
        values: Kept target vector.
        group_codes: Integer group codes, or None.

    Returns:
        "rows" without groups, "groups" for constant groups, otherwise "within_groups".
    """
    if group_codes is None:
        return "rows"
    values, group_codes = np.asarray(values), np.asarray(group_codes)
    if all(np.unique(values[group_codes == g]).size == 1 for g in np.unique(group_codes)):
        return "groups"
    return "within_groups"


def count_arrangements(blocks: Sequence[np.ndarray], cap: int) -> int | None:
    """Count distinct arrangements up to a cap.

    Args:
        blocks: Blocks that can be permuted independently.
        cap: Largest count to return.

    Returns:
        The product of multinomial counts, or None when it exceeds cap.
    """
    if cap < 1:
        return None
    counts = [np.unique(block, return_counts=True)[1] for block in blocks]
    log_count = sum(math.lgamma(int(c.sum()) + 1)
                    - sum(math.lgamma(int(n) + 1) for n in c) for c in counts)
    if log_count > math.log(cap) + 1:
        return None
    count = 1
    for block_counts in counts:
        remaining = int(block_counts.sum())
        for frequency in block_counts:
            frequency = int(frequency)
            count *= math.comb(remaining, frequency)
            if count > cap:
                return None
            remaining -= frequency
    return count


def _arrangements(block: np.ndarray) -> Iterator[list]:
    """Yield each distinct arrangement of a block once, in lexicographic order."""
    values = sorted(block.tolist())
    yield values.copy()
    while True:
        i = len(values) - 2
        while i >= 0 and values[i] >= values[i + 1]:
            i -= 1
        if i < 0:
            return
        j = len(values) - 1
        while values[j] <= values[i]:
            j -= 1
        values[i], values[j] = values[j], values[i]
        values[i + 1:] = reversed(values[i + 1:])
        yield values.copy()


def plan_permutations(values: np.ndarray, group_codes: np.ndarray | None, n_permutations: int,
                      rng: np.random.Generator) -> PermutationPlan:
    """Build an exact enumeration or random draws of target arrangements.

    The plan is held for the whole run. Storage is m × n × 4 bytes for class codes
    and m × n × 8 bytes for continuous targets: about 20 MB and 40 MB at m = 99,
    n = 50,000, or 2 GB and 4 GB at m = 9,999 with the same row count.
    Unequal whole groups change class counts by rows, which balanced accuracy permits.

    Args:
        values: One-dimensional target vector, integer codes or continuous values.
        group_codes: Nonnegative integer group codes, or None.
        n_permutations: Positive integer cap for exact enumeration or random draw count.
        rng: Random generator used for random plans.

    Returns:
        Permuted vectors and their enumeration metadata.

    Raises:
        ValueError: The permutation count, values shape, or group codes are invalid. The
            group codes must be 0..G-1 with each code used at least once.
        MeasurementUnavailable: The target has only one arrangement.
    """
    if (isinstance(n_permutations, (bool, np.bool_))
            or not isinstance(n_permutations, (int, np.integer)) or n_permutations < 1):
        raise ValueError("n_permutations must be an integer of at least one")
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if group_codes is not None:
        group_codes = np.asarray(group_codes)
        if (group_codes.ndim != 1 or len(group_codes) != len(values)
                or not np.issubdtype(group_codes.dtype, np.integer)
                or np.any(group_codes < 0)):
            raise ValueError("group_codes must be a nonnegative integer vector matching values")
        if np.bincount(group_codes).min() == 0:
            raise ValueError("group_codes must use every code from 0 to G - 1")
    dtype = np.int32 if np.issubdtype(values.dtype, np.integer) else np.float64
    observed = values.astype(dtype)
    unit = permutation_unit(values, group_codes)
    rows = ()
    note = None
    if group_codes is not None:
        n_groups = int(group_codes.max()) + 1
        rows = tuple(np.flatnonzero(group_codes == g) for g in range(n_groups))
    if unit == "rows":
        blocks = [values]
    elif unit == "groups":
        blocks = [np.array([values[r[0]] for r in rows])]
        if len({len(r) for r in rows}) > 1:
            note = "group_sizes_unequal"
    else:
        blocks = [values[r] for r in rows]
    count = count_arrangements(blocks, cap=n_permutations)
    if count == 1:
        raise MeasurementUnavailable("the target has only one arrangement")
    exact = count is not None
    m = count - 1 if exact else int(n_permutations)
    permutations = np.empty((m, len(values)), dtype=dtype)

    def row_space(arrangements):
        if unit == "rows":
            return np.asarray(arrangements[0], dtype=dtype)
        if unit == "groups":
            return np.asarray(arrangements[0], dtype=dtype)[group_codes]
        out = np.empty(len(values), dtype=dtype)
        for indices, arrangement in zip(rows, arrangements, strict=True):
            out[indices] = arrangement
        return out

    if exact:
        b = 0
        for arrangements in product(*(_arrangements(block) for block in blocks)):
            out = row_space(arrangements)
            if np.array_equal(out, observed):
                continue
            permutations[b] = out
            b += 1
    else:
        for b in range(m):
            arrangements = [block[rng.permutation(len(block))] for block in blocks]
            permutations[b] = row_space(arrangements)
    return PermutationPlan(unit, exact, permutations, m, 1 / (m + 1), note)


def _stratum_plan_codes(codes, values, name):
    """Validate contiguous nonnegative integer codes aligned with the target rows."""
    codes = np.asarray(codes)
    if (codes.ndim != 1 or len(codes) != len(values)
            or not np.issubdtype(codes.dtype, np.integer) or np.any(codes < 0)):
        raise ValueError(f"{name} must be a nonnegative integer vector matching values")
    distinct = np.unique(codes)
    if not np.array_equal(distinct, np.arange(len(distinct))):
        raise ValueError(f"{name} must use every code from zero to its maximum")
    return codes.astype(np.intp)


def plan_stratum_permutations(values: np.ndarray, strata_codes: np.ndarray,
                             group_codes: np.ndarray | None, n_permutations: int,
                             rng: np.random.Generator) -> PermutationPlan:
    """Build target permutations that preserve each stratum's truths.

    Without groups, permute truths independently within each stratum. With a complete
    crossing, apply one permutation of whole groups across all strata together.

    Args:
        values: One-dimensional target vector, integer codes or continuous values.
        strata_codes: Nonnegative integer stratum codes, using every code from 0 to S-1.
        group_codes: Nonnegative integer group codes from 0 to G-1, or None.
        n_permutations: Positive integer cap for exact enumeration or random draw count.
        rng: Random generator used for random plans.

    Returns:
        A row-space plan with int32 or float64 values and no note. Exact plans omit
        the observed vector and duplicates. Crossed plans are exact when G! fits the cap.

    Raises:
        ValueError: The permutation count, target shape, or aligned codes are invalid.
        MeasurementUnavailable: Groups and strata are not completely crossed, or the
            target has only one arrangement.
    """
    if (isinstance(n_permutations, (bool, np.bool_))
            or not isinstance(n_permutations, (int, np.integer)) or n_permutations < 1):
        raise ValueError("n_permutations must be an integer of at least one")
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    strata_codes = _stratum_plan_codes(strata_codes, values, "strata_codes")
    if group_codes is not None:
        group_codes = _stratum_plan_codes(group_codes, values, "group_codes")
    dtype = np.int32 if np.issubdtype(values.dtype, np.integer) else np.float64
    observed = values.astype(dtype)
    if not len(values):
        raise MeasurementUnavailable("the target has only one arrangement")
    n_strata = int(strata_codes.max()) + 1
    if group_codes is None:
        unit = "within_strata"
        rows = tuple(np.flatnonzero(strata_codes == code) for code in range(n_strata))
        blocks = [values[row] for row in rows]
        count = count_arrangements(blocks, cap=n_permutations)
        if count == 1:
            raise MeasurementUnavailable("the target has only one arrangement")
        exact = count is not None

        def row_space(arrangements):
            out = np.empty(len(values), dtype=dtype)
            for indices, arrangement in zip(rows, arrangements, strict=True):
                out[indices] = arrangement
            return out

        if exact:
            candidates = (row_space(arrangement) for arrangement in product(
                *(_arrangements(block) for block in blocks),
            ))
        else:
            candidates = (row_space([rng.permutation(block) for block in blocks])
                          for _ in range(n_permutations))
    else:
        unit = "groups_within_strata"
        n_groups = int(group_codes.max()) + 1
        pairs = group_codes * n_strata + strata_codes
        if len(values) != n_groups * n_strata or len(np.unique(pairs)) != len(values):
            raise MeasurementUnavailable("groups and strata are not completely crossed")
        matrix = np.empty((n_groups, n_strata), dtype=dtype)
        matrix[group_codes, strata_codes] = observed
        if np.all(matrix == matrix[0]):
            raise MeasurementUnavailable("the target has only one arrangement")
        count = 1
        for factor in range(2, n_groups + 1):
            count *= factor
            if count > n_permutations:
                break
        exact = count <= n_permutations
        orders = (permutations(range(n_groups)) if exact else
                  (rng.permutation(n_groups) for _ in range(n_permutations)))
        candidates = (matrix[np.asarray(order)[group_codes], strata_codes] for order in orders)
    if exact:
        distinct = {}
        for out in candidates:
            if not np.array_equal(out, observed):
                distinct.setdefault(tuple(out), out)
        if not distinct:
            raise MeasurementUnavailable("the target has only one arrangement")
        permuted = np.stack(list(distinct.values()))
    else:
        permuted = np.stack(list(candidates))
    count = len(permuted)
    return PermutationPlan(unit, exact, permuted, count, 1 / (count + 1), None)


def p_value(observed: float, null: np.ndarray) -> float:
    """Compute the one-sided p value with larger statistics considered better.

    Args:
        observed: Observed statistic.
        null: Statistics from at least one permutation.

    Returns:
        (b + 1) / (m + 1), counting ties within 1e-12 among b successes.

    Raises:
        ValueError: The null is empty.
    """
    if len(null) < 1:
        raise ValueError("null must contain at least one value")
    b = int(np.sum(np.asarray(null) >= observed - 1e-12))
    return (b + 1) / (len(null) + 1)


def compute_min_attainable_p(observed: float, null: np.ndarray, *, exact: bool) -> float:
    """Compute the smallest attainable p, counting ties for an exact plan.

    Args:
        observed: Observed statistic.
        null: Statistics from at least one permutation.
        exact: Whether the null and observed statistic cover all arrangements.

    Returns:
        The best arrangement's p for an exact plan, or 1 / (m + 1) otherwise.

    Raises:
        ValueError: The null is empty.
    """
    if len(null) < 1:
        raise ValueError("null must contain at least one value")
    if not exact:
        return 1 / (len(null) + 1)
    stats = np.append(null, observed)
    top = stats.max()
    return int(np.sum(stats >= top - 1e-12)) / stats.size


def null_summary(null: np.ndarray) -> dict[str, float | None]:
    """Summarize permutation statistics.

    Args:
        null: Statistics from at least one permutation.

    Returns:
        Mean, sample standard deviation, and 95th percentile. Standard deviation
        is None for a single permutation.

    Raises:
        ValueError: The null is empty.
    """
    if len(null) < 1:
        raise ValueError("null must contain at least one value")
    return {
        "null_mean": float(np.mean(null)),
        "null_sd": float(np.std(null, ddof=1)) if len(null) >= 2 else None,
        "null_quantile": float(np.percentile(null, 95)),
    }


def decide(*, primary: bool, role: str, descriptive: bool, status: str,
           p_value: float | None, min_attainable_p: float | None, ci_high: float | None,
           null_mean: float | None, chance: float | None, n_rows_unreachable: int | None,
           few_groups: bool, few_resamples: bool, alpha: float, margin: float) -> str:
    """Apply the ordered decision rules for a row.

    Args:
        primary: Whether this is the primary cell.
        role: "signal" or "nuisance".
        descriptive: Whether inference is excluded by target provenance.
        status: "ok" when measurement succeeded.
        p_value: One-sided permutation p value, or None.
        min_attainable_p: Smallest attainable p including exact ties, or None.
        ci_high: Bootstrap 97.5th percentile, or None.
        null_mean: Mean permutation statistic, or None.
        chance: Chance reference, or None.
        n_rows_unreachable: Count of unreachable rows, or None.
        few_groups: Whether the interval uses too few groups.
        few_resamples: Whether the interval uses too few resamples.
        alpha: Significance threshold.
        margin: Strict upper limit on nuisance excess above the reference.

    Returns:
        One of DECISIONS.

    Raises:
        ValueError: The role is unknown after the earlier decision rules apply.
    """
    if not primary:
        return "reported"
    if descriptive:
        return "descriptive"
    if status != "ok" or any(x is None for x in (p_value, min_attainable_p, ci_high, null_mean)):
        return "not_decidable"
    # Design §4.6, D1: not_decidable when even the best arrangement cannot meet alpha.
    if min_attainable_p > alpha:
        return "not_decidable"
    # D25: not_decidable for nuisance measurements with unreachable rows.
    if role == "nuisance" and n_rows_unreachable is not None and n_rows_unreachable > 0:
        return "not_decidable"
    # D26, D30: not_decidable for nuisance intervals with insufficient sampling.
    if role == "nuisance" and (few_groups or few_resamples):
        return "not_decidable"
    if role == "signal":
        return "above_null" if p_value <= alpha else "not_above_null"
    if role == "nuisance":
        # D16, D29: below_margin uses a 97.5% bound and the lower reference.
        reference = null_mean if chance is None else min(null_mean, chance)
        return "below_margin" if ci_high - reference < margin else "not_below_margin"
    raise ValueError("role must be signal or nuisance")
