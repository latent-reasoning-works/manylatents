"""Scale score values between named baseline and ceiling producers."""
from __future__ import annotations

import numpy as np

from manylatents.benchmarking.resample import percentile_interval
from manylatents.benchmarking.scores import ScoreTable
from manylatents.benchmarking.stats import Primary, _value_rows, check_counts

SCALED_FIELDS = (
    "task", "producer", "measure", "stratum", "baseline", "ceiling", "value",
    "baseline_value", "ceiling_value", "scaled", "ci_low", "ci_high", "se", "n_boot",
    "status", "note",
)


def scaled_scores(table: ScoreTable, *, measure: str, baseline: str, ceiling: str,
                  n_boot: int = 1000, by_stratum: bool = False) -> list[dict]:
    """Scale each producer's value between a baseline of zero and a ceiling of one.

    The scaled score is ``(value - baseline_value) / (ceiling_value - baseline_value)``.
    It is always higher-is-better, including when the measure is lower-is-better.
    Values are not clipped to zero and one. Intervals use the same paired bootstrap
    draws as ``summarize``. This function has no null and no decision. A caller can
    check ``ci_low > 0`` to find a producer above the baseline on the scaled score.

    Args:
        table: Score table with predictions and split designs.
        measure: Name of a set, item, or external measure in the table.
        baseline: Producer whose value defines zero.
        ceiling: Different producer whose better value defines one.
        n_boot: Bootstrap count, zero to disable intervals or at least ten.
        by_stratum: Whether to also return rows for each task stratum.

    Returns:
        One dict per task, producer, and stratum, with plain values in SCALED_FIELDS
        order. Missing or unavailable reference rows, an unavailable producer row,
        or a ceiling no better than the baseline give an unavailable scaled score.
        Missing bootstrap vectors or any zero or reversed bootstrap denominator
        leave the scaled score available but the interval unavailable. Baseline and
        ceiling intervals have zero width when the paired interval is available.
        These dicts are separate from the result rows returned by ``summarize``.

    Raises:
        ValueError: A measure or producer is unknown, the producers are equal, or
            the bootstrap count is invalid.
    """
    n_boot, _ = check_counts(n_boot, 0)
    if measure not in table.measures:
        raise ValueError(f"unknown measure {measure!r}")
    if baseline == ceiling:
        raise ValueError("baseline and ceiling must be different producers")
    producers = {pred.model for pred in table.predictions.values()}
    for role, name in (("baseline", baseline), ("ceiling", ceiling)):
        if name not in producers:
            raise ValueError(f"unknown {role} producer {name!r}")

    pairs = [
        (row, stats) for row, stats in _value_rows(
            table, primary=Primary(measure), n_boot=n_boot, alpha=0.05, margin=0.05,
            by_stratum=by_stratum,
        ) if row["measure"] == measure
    ]
    lookup = {(row["target"], row["stratum"], row["producer"]): (row, stats)
              for row, stats in pairs}
    higher_is_better = table.measures[measure].higher_is_better
    results = []
    for row, stats in pairs:
        task, stratum = row["target"], row["stratum"]
        baseline_row, baseline_stats = lookup.get((task, stratum, baseline), (None, None))
        ceiling_row, ceiling_stats = lookup.get((task, stratum, ceiling), (None, None))
        result = dict.fromkeys(SCALED_FIELDS)
        result.update(
            task=task, producer=row["producer"], measure=measure, stratum=stratum,
            baseline=baseline, ceiling=ceiling, value=row["value"],
            baseline_value=baseline_row["value"] if baseline_row is not None else None,
            ceiling_value=ceiling_row["value"] if ceiling_row is not None else None,
            n_boot=n_boot, status="unavailable",
        )
        for role, source in (("baseline", baseline_row), ("ceiling", ceiling_row),
                             ("producer", row)):
            if source is None:
                result["note"] = f"no row for the {role}"
                break
            if source["status"] != "ok":
                result["note"] = f"{role} is unavailable: {source['note']}"
                break
        else:
            denominator = result["ceiling_value"] - result["baseline_value"]
            better = denominator > 0 if higher_is_better else denominator < 0
            if not better:
                result["note"] = "the ceiling is not better than the baseline"
            else:
                result.update(
                    status="ok", scaled=(result["value"] - result["baseline_value"]) / denominator,
                )
                if n_boot == 0:
                    result["note"] = "interval_off"
                else:
                    result.update(_scaled_interval(
                        stats, baseline_stats, ceiling_stats, denominator,
                    ))
        results.append({key: value.item() if isinstance(value, np.generic) else value
                        for key, value in result.items()})
    return results


def _scaled_interval(stats, baseline_stats, ceiling_stats, denominator):
    """Compute an interval only when all paired denominators have the observed sign.

    Args:
        stats: Producer bootstrap vector, or None.
        baseline_stats: Baseline bootstrap vector, or None.
        ceiling_stats: Ceiling bootstrap vector, or None.
        denominator: Nonzero observed ceiling value minus baseline value.

    Returns:
        Interval fields or a note explaining why the interval is unavailable.
    """
    for role, vector in (("producer", stats), ("baseline", baseline_stats),
                         ("ceiling", ceiling_stats)):
        if vector is None:
            return {"note": f"interval unavailable: {role} has no bootstrap vector"}
    denominators = ceiling_stats - baseline_stats
    invalid = denominators <= 0 if denominator > 0 else denominators >= 0
    count = int(np.count_nonzero(invalid))
    if count:
        return {"note": "interval unavailable: the denominator changes sign or is zero "
                        f"in {count} of {len(denominators)} resamples"}
    low, high, se = percentile_interval((stats - baseline_stats) / denominators)
    return {"ci_low": low, "ci_high": high, "se": se}
