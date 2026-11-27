"""Row, null and comparison builders used by ``run_benchmark``.

This module also holds shared argument checks. The remaining names are stubs for
later groups of the benchmarking plan.
"""
from __future__ import annotations

import json
import math
from numbers import Real

import numpy as np

from manylatents.benchmarking.inputs import as_int
from manylatents.benchmarking.measures import is_primary, measures_for
from manylatents.benchmarking.null import (
    compute_min_attainable_p,
    decide,
    null_summary,
    p_value,
)
from manylatents.benchmarking.readers import knn_predict, reader_params
from manylatents.benchmarking.resample import (
    interval_note,
    paired_interval,
    percentile_interval,
    resample_note,
    resampled,
)
from manylatents.benchmarking.result import (
    COMPARISON_FIELDS,
    MODULE_VERSION,
    ROW_FIELDS,
    cell_id,
    pair_id,
)
from manylatents.utils.exceptions import MeasurementUnavailable


def _todo(name, group):
    raise NotImplementedError(f"{name} comes in {group}")


def _null_fields(measure, design, preds, plan, plan_error, *, primary, status, value,
                 n_permutations):
    """Compute permutation fields for one primary score.

    Args:
        measure: Scoring function and metadata.
        design: Shared target design.
        preds: Predictions with fixed neighbors for each seed.
        plan: Shared permutation plan, or None.
        plan_error: Reason the plan is unavailable, or None.
        primary: Whether this score is primary.
        status: Availability of the observed score.
        value: Observed score, or None.
        n_permutations: Requested permutation count.

    Returns:
        Null fields, including a note when computation is disabled or unavailable.
    """
    fields = dict.fromkeys((
        "null_mean", "null_sd", "null_quantile", "null_unit", "n_permutations", "exact",
        "p_value", "min_attainable_p", "null_note",
    ))
    if not primary:
        return fields
    if n_permutations == 0:
        fields["null_note"] = "null_off"
    elif plan_error is not None:
        fields["null_note"] = f"null unavailable: {plan_error}"
    elif status == "ok" and plan is not None:
        try:
            null = np.empty(plan.n_permutations, dtype=np.float64)
            for j in range(plan.n_permutations):
                y = plan.values[j]
                null[j] = np.mean([
                    measure.fn(y, knn_predict(p.neighbors, y, design.kind, design.n_classes))
                    for p in preds
                ])
        except MeasurementUnavailable as exc:
            fields["null_note"] = f"null unavailable: {exc}"
        else:
            fields.update(null_summary(null))
            fields.update(
                null_unit=plan.unit, n_permutations=plan.n_permutations, exact=plan.exact,
                p_value=p_value(value, null),
                min_attainable_p=compute_min_attainable_p(value, null, exact=plan.exact),
                null_note=plan.note,
            )
    return fields


def _row(rep, target, spec, measure, design, boot, plan, plan_error, preds, block_error,
         *, seeds, n_boot, n_permutations, alpha, margin, null_kind=None):
    """Build one score row and its bootstrap statistics.

    Args:
        rep: Representation being scored.
        target: Target being predicted.
        spec: Resolved reader.
        measure: Scoring function and metadata.
        design: Shared target design.
        boot: Shared bootstrap, or None.
        plan: Shared permutation plan, or None.
        plan_error: Permutation planning failure, or None.
        preds: Predictions for each seed.
        block_error: Design or reader failure, or None.
        seeds: Normalized seeds.
        n_boot: Requested bootstrap count.
        n_permutations: Requested permutation count.
        alpha: Significance threshold.
        margin: Nuisance margin.
        null_kind: Name of the null used by the procedure, or None.

    Returns:
        An ordered row and its bootstrap statistics, or None without an interval.
    """
    row = dict.fromkeys(ROW_FIELDS)
    primary = bool(spec.builtin and is_primary(target.kind, spec.name, measure.name))
    status = "unavailable" if block_error is not None else "ok"
    note = block_error
    value = ci_low = ci_high = se = stats = None
    interval_parts = [interval_note(design.n_groups), resample_note(n_boot)]
    if n_boot == 0:
        interval_parts.append("interval_off")
    if status == "ok":
        try:
            value = float(np.mean([measure.fn(design.y, p.values) for p in preds]))
        except MeasurementUnavailable as exc:
            status, note = "unavailable", str(exc)
        else:
            notes = []
            for field in ("single_class_folds", "convergence_warning_folds"):
                count = sum(getattr(p, field) for p in preds)
                label = "single_class_train_folds" if field == "single_class_folds" else field
                if count > 0:
                    notes.append(f"{label}={count}")
            note = "; ".join(notes) or None
            if boot is not None:
                try:
                    stats = resampled(
                        lambda idx: float(np.mean([
                            measure.fn(design.y[idx], p.values[idx]) for p in preds
                        ])), boot,
                    )
                    ci_low, ci_high, se = percentile_interval(stats)
                except MeasurementUnavailable as exc:
                    ci_low = ci_high = se = stats = None
                    interval_parts.append(f"unavailable: {exc}")
    chance = measure.chance(design.y) if design.unavailable is None else None
    row.update(_null_fields(
        measure, design, preds, plan, plan_error, primary=primary, status=status,
        value=value, n_permutations=n_permutations,
    ))
    decision = decide(
        primary=primary, role=target.role,
        descriptive=rep.saw(target.name) or target.source == "derived", status=status,
        p_value=row["p_value"], min_attainable_p=row["min_attainable_p"], ci_high=ci_high,
        null_mean=row["null_mean"], chance=chance, n_rows_unreachable=design.n_rows_unreachable,
        few_groups=interval_note(design.n_groups) is not None,
        few_resamples=resample_note(n_boot) is not None, alpha=alpha, margin=margin,
    )
    k = None
    if block_error is None and spec.builtin and spec.name == "knn":
        k = min(p.neighbors.n_neighbors for p in preds)
    row.update(
        cell_id=cell_id(rep.name, target.name, spec.name, measure.name),
        representation=rep.name, stage=rep.stage, target=target.name, target_kind=target.kind,
        target_role=target.role, target_source=target.source, reader=spec.name,
        measure=measure.name, primary=primary, value=value, ci_low=ci_low, ci_high=ci_high,
        se=se, chance=chance, higher_is_better=target.role == "signal", status=status, note=note,
        alpha=alpha if primary else None, margin=margin if primary else None, decision=decision,
        n_rows=design.n_rows, n_rows_removed=design.n_rows_removed, n_groups=design.n_groups,
        n_classes=design.n_classes, min_class_count=design.min_class_count,
        groups_per_class_min=design.groups_per_class_min,
        unreachable_classes=json.dumps(list(design.unreachable_classes)),
        n_rows_unreachable=design.n_rows_unreachable, fold_scheme=design.fold_scheme,
        folds=design.n_folds, seeds="|".join(map(str, seeds)),
        split_id="|".join(design.split_ids) or None,
        interval_note="; ".join(part for part in interval_parts if part) or None,
        dim=rep.dim, sparse=rep.sparse, fit_scope=rep.fit_scope,
        target_seen_by_pipeline=rep.saw(target.name),
        reader_params=json.dumps(
            reader_params(spec, target.kind, sparse=rep.sparse, n_neighbors=k), sort_keys=True,
        ),
        module_version=MODULE_VERSION,
        producer=f"{rep.name}/{spec.name}", stratum="all",
        null_kind=null_kind if primary else None,
    )
    row.update((key, rep.meta[key]) for key in sorted(rep.meta))
    return {key: val.item() if isinstance(val, np.generic) else val
            for key, val in row.items()}, stats


def _manifest_target(target, design, plan):
    """Describe a target and its shared design for the manifest.

    Args:
        target: Target after any subsampling.
        design: Shared target design.
        plan: Shared permutation plan, or None.

    Returns:
        Target counts, provenance, split identifiers, and permutation metadata.
    """
    return {
        "name": target.name, "kind": target.kind, "role": target.role, "source": target.source,
        "groups": target.groups is not None,
        "status": "ok" if design.unavailable is None else "unavailable",
        "note": design.unavailable, "n_rows": design.n_rows, "n_missing": design.n_missing,
        "removed_classes": list(design.removed_classes), "n_rows_rare": design.n_rows_rare,
        "n_groups": design.n_groups, "n_classes": design.n_classes,
        "fold_scheme": design.fold_scheme, "folds": design.n_folds,
        "split_ids": ({str(seed): split for seed, split in zip(design.seeds, design.split_ids,
                                                               strict=True)}
                      if design.split_ids else {}),
        "unreachable_classes": list(design.unreachable_classes),
        "n_rows_unreachable": design.n_rows_unreachable,
        "null_unit": plan.unit if plan is not None else None,
        "exact": plan.exact if plan is not None else None,
        "n_permutations": plan.n_permutations if plan is not None else None,
        "null_note": plan.note if plan is not None else None,
    }


def _comparisons(rows, stats_by_cell, *, representations, targets, specs, n_boot) -> list[dict]:
    """Build post-minus-pre comparisons, then reader-minus-baseline comparisons.

    Args:
        rows: Ordered score rows.
        stats_by_cell: Shared-draw bootstrap statistics keyed by cell identifier.
        representations: Representations after any subsampling.
        targets: Targets after any subsampling.
        specs: Resolved readers.
        n_boot: Requested bootstrap count.

    Returns:
        All post-minus-pre comparisons followed by all reader-minus-baseline comparisons.
    """
    by_cell = {row["cell_id"]: row for row in rows}
    pre = [rep for rep in representations if rep.stage == "pre"]
    post = [rep for rep in representations if rep.stage == "post"]
    comparisons = []
    for target in targets:
        for spec in specs:
            for measure in measures_for(target.kind):
                for a in post:
                    for b in pre:
                        row_a = by_cell[cell_id(a.name, target.name, spec.name, measure.name)]
                        row_b = by_cell[cell_id(b.name, target.name, spec.name, measure.name)]
                        comparisons.append(_comparison(
                            "post_minus_pre", row_a, row_b, stats_by_cell, n_boot,
                        ))
    if any(spec.name == "baseline" for spec in specs):
        for rep in representations:
            for target in targets:
                for spec in specs:
                    if spec.name == "baseline":
                        continue
                    for measure in measures_for(target.kind):
                        row_a = by_cell[cell_id(rep.name, target.name, spec.name, measure.name)]
                        row_b = by_cell[cell_id(rep.name, target.name, "baseline", measure.name)]
                        comparisons.append(_comparison(
                            "reader_minus_baseline", row_a, row_b, stats_by_cell, n_boot,
                        ))
    return comparisons


def _comparison(name, row_a, row_b, stats_by_cell, n_boot) -> dict:
    """Build one ordered comparison with an interval from paired resamples.

    Args:
        name: Comparison kind.
        row_a: Score row to subtract from.
        row_b: Score row to subtract.
        stats_by_cell: Shared-draw bootstrap statistics keyed by cell identifier.
        n_boot: Requested bootstrap count.

    Returns:
        A comparison with plain Python values and fields in schema order.
    """
    comparison = dict.fromkeys(COMPARISON_FIELDS)
    comparison.update(
        comparison=name, pair_id=pair_id(name, row_a["cell_id"], row_b["cell_id"]),
        n_boot=int(n_boot), module_version=MODULE_VERSION,
        producer_a=row_a["producer"], producer_b=row_b["producer"], stratum=row_a["stratum"],
    )
    for field in ("target", "target_kind", "target_role", "target_source", "measure",
                  "primary", "higher_is_better", "split_id"):
        comparison[field] = row_a[field]
    for side, row in (("a", row_a), ("b", row_b)):
        for field in ("cell_id", "representation", "stage", "reader", "value"):
            comparison[f"{field}_{side}"] = row[field]
        comparison[f"descriptive_{side}"] = bool(
            row["target_seen_by_pipeline"] or row["target_source"] == "derived"
        )
    ok = row_a["status"] == "ok" and row_b["status"] == "ok"
    comparison["status"] = "ok" if ok else "unavailable"
    parts = [interval_note(row_a["n_groups"]), resample_note(n_boot)]
    if n_boot == 0:
        parts.append("interval_off")
    if ok:
        comparison["difference"] = float(row_a["value"] - row_b["value"])
        stats_a = stats_by_cell[row_a["cell_id"]]
        stats_b = stats_by_cell[row_b["cell_id"]]
        if stats_a is not None and stats_b is not None:
            comparison["ci_low"], comparison["ci_high"], comparison["se"] = paired_interval(
                stats_a, stats_b,
            )
        if n_boot > 0:
            if stats_a is None:
                parts.append("unavailable: no resamples for a")
            if stats_b is None:
                parts.append("unavailable: no resamples for b")
    else:
        comparison["note"] = "; ".join(
            f"{side} unavailable: {row['note']}"
            for side, row in (("a", row_a), ("b", row_b)) if row["status"] != "ok"
        )
    comparison["interval_note"] = "; ".join(part for part in parts if part is not None) or None
    return {key: value.item() if isinstance(value, np.generic) else value
            for key, value in comparison.items()}


def check_counts(n_boot, n_permutations) -> tuple[int, int]:
    """Check bootstrap and permutation counts and return plain ints.

    Args:
        n_boot: Bootstrap count, zero or at least ten.
        n_permutations: Nonnegative permutation count.

    Returns:
        The bootstrap and permutation counts as plain ints.

    Raises:
        ValueError: A count is invalid.
    """
    n_boot = as_int(n_boot, "n_boot", minimum=0)
    if 0 < n_boot < 10:
        raise ValueError("n_boot must be zero or at least 10")
    n_permutations = as_int(n_permutations, "n_permutations", minimum=0)
    return n_boot, n_permutations


def check_thresholds(alpha, margin) -> tuple[float, float]:
    """Check alpha and margin and return plain floats.

    Args:
        alpha: Significance threshold strictly between zero and one.
        margin: Finite nonnegative nuisance margin.

    Returns:
        The significance threshold and nuisance margin as plain floats.

    Raises:
        ValueError: A threshold is invalid.
    """
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real) or not 0 < alpha < 1:
        raise ValueError("alpha must be a real number strictly between zero and one")
    if (isinstance(margin, (bool, np.bool_)) or not isinstance(margin, Real)
            or not math.isfinite(margin) or margin < 0):
        raise ValueError("margin must be a finite nonnegative real number")
    return float(alpha), float(margin)


def check_statistics_arguments(n_boot, n_permutations, alpha, margin):
    """Check counts, then thresholds, and return normalized arguments.

    Args:
        n_boot: Bootstrap count, zero or at least ten.
        n_permutations: Nonnegative permutation count.
        alpha: Significance threshold strictly between zero and one.
        margin: Finite nonnegative nuisance margin.

    Returns:
        The checked n_boot, n_permutations, alpha, and margin, in that order.

    Raises:
        ValueError: A count or threshold is invalid.
    """
    n_boot, n_permutations = check_counts(n_boot, n_permutations)
    alpha, margin = check_thresholds(alpha, margin)
    return n_boot, n_permutations, alpha, margin


class Primary:
    """The primary measure, and the reader or producers it applies to (G5b1)."""

    def __init__(self, *args, **kwargs):
        _todo("Primary", "G5b1")


def _value_rows(table, *, primary, n_boot, alpha, margin):
    """The value, interval and row fields per (task, model, measure) (G5b1)."""
    _todo("_value_rows", "G5b1")


def summarize(table, **kwargs):
    """Rows, comparisons and manifest of a score table (G5b2)."""
    _todo("summarize", "G5b2")


def build_summary_manifest(*args, **kwargs):
    """The manifest of ``summarize`` (G5b2)."""
    _todo("build_summary_manifest", "G5b2")


def merge_scores(tables):
    """Merge the score tables of several jobs (G5d)."""
    _todo("merge_scores", "G5d")
