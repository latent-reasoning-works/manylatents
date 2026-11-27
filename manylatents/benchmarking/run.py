"""``run_benchmark``: the loop over representations, targets and readers, and its result.

The loop checks the arguments, subsamples the rows once, prepares each target once (its kept
rows, folds, bootstrap and permutation plan), then makes one row per representation, target,
reader and measure: the pooled out-of-fold value, its interval, the permutation null of the
primary row, and the decision. It returns the rows, paired comparisons built by
``_comparisons``, and the manifest.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from numbers import Real

import numpy as np

from manylatents.benchmarking.inputs import (
    Representation,
    Target,
    as_int,
    check_inputs,
    rng_for,
    subsample_rows,
)
from manylatents.benchmarking.measures import is_primary, measures_for
from manylatents.benchmarking.null import (
    compute_min_attainable_p,
    decide,
    null_summary,
    p_value,
    plan_permutations,
)
from manylatents.benchmarking.readers import (
    ReaderFactory,
    factory_name,
    knn_predict,
    out_of_fold,
    reader_params,
    resolve_readers,
)
from manylatents.benchmarking.resample import (
    draw_bootstrap,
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
    BenchmarkResult,
    build_manifest,
    cell_id,
    pair_id,
)
from manylatents.benchmarking.splits import prepare_target
from manylatents.utils.exceptions import MeasurementUnavailable

logger = logging.getLogger(__name__)


def _arguments(folds, seeds, n_boot, n_permutations, alpha, margin, max_rows):
    """Validate and normalize the numerical arguments.

    Args:
        folds: Requested fold count.
        seeds: Iterable of distinct unsigned 32-bit seeds.
        n_boot: Bootstrap count, zero or at least ten.
        n_permutations: Nonnegative permutation count.
        alpha: Significance threshold strictly between zero and one.
        margin: Finite nonnegative nuisance margin.
        max_rows: Positive row cap, or None.

    Returns:
        The arguments in the same order, with plain Python scalar types.

    Raises:
        ValueError: An argument is invalid.
    """
    folds = as_int(folds, "folds", minimum=2)
    n_boot = as_int(n_boot, "n_boot", minimum=0)
    if 0 < n_boot < 10:
        raise ValueError("n_boot must be zero or at least 10")
    n_permutations = as_int(n_permutations, "n_permutations", minimum=0)
    if max_rows is not None:
        max_rows = as_int(max_rows, "max_rows", minimum=1)
    if isinstance(seeds, str):
        raise ValueError("seeds must be an iterable of integers")
    try:
        seeds = tuple(as_int(seed, "seed", minimum=0) for seed in seeds)
    except TypeError as exc:
        raise ValueError("seeds must be an iterable of integers") from exc
    if not seeds or max(seeds) > 2**32 - 1 or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty, distinct, and in [0, 2**32 - 1]")
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real) or not 0 < alpha < 1:
        raise ValueError("alpha must be a real number strictly between zero and one")
    if (isinstance(margin, (bool, np.bool_)) or not isinstance(margin, Real)
            or not math.isfinite(margin) or margin < 0):
        raise ValueError("margin must be a finite nonnegative real number")
    return folds, seeds, n_boot, n_permutations, float(alpha), float(margin), max_rows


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
         *, seeds, n_boot, n_permutations, alpha, margin):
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
    """Benchmark representations with shared folds, bootstrap draws, and permutations.

    The whole run holds targets × n_boot × n_rows × 4 bytes for bootstrap unit
    "rows": 200 MB per target at the defaults. Permutations hold targets ×
    n_permutations × n_rows × 4 bytes for class codes, or × 8 bytes for a continuous
    target: about 20 MB or 40 MB per target at the defaults.

    Args:
        representations: Named arrays with matching rows, preserved without mutation.
        targets: Named categorical or continuous targets with optional groups.
        readers: Built-in names or a mapping of names to reader factories.
        folds: Requested number of folds, at least two.
        seeds: Distinct unsigned 32-bit seeds for fold assignments and fitting.
        n_boot: Bootstrap count, zero to disable or at least ten.
        n_permutations: Permutation count, zero to disable.
        alpha: Significance threshold strictly between zero and one.
        margin: Finite nonnegative nuisance margin.
        max_rows: Shared row cap, or None to retain all input rows.

    Returns:
        Ordered score rows, paired comparisons, and the run manifest.

    Raises:
        ValueError: Arguments, metadata keys, or input alignment are invalid.
        TypeError: Inputs contain objects of the wrong type.
    """
    folds, seeds, n_boot, n_permutations, alpha, margin, max_rows = _arguments(
        folds, seeds, n_boot, n_permutations, alpha, margin, max_rows,
    )
    specs = resolve_readers(readers)
    n = check_inputs(representations, targets)
    for rep in representations:
        clash = sorted(set(rep.meta).intersection(ROW_FIELDS))
        if clash:
            raise ValueError(f"representation {rep.name!r}: meta keys {clash} are row fields")
    original_representations = representations
    categorical = next((target for target in targets if target.kind == "categorical"), None)
    strata = categorical.values if categorical is not None else None
    idx = subsample_rows(n, max_rows, strata, seeds[0])
    subsample = None
    if idx is not None:
        representations = [replace(rep, array=rep.array[idx]) for rep in representations]
        targets = [replace(target, values=target.values[idx],
                           groups=None if target.groups is None else target.groups[idx])
                   for target in targets]
        subsample = {
            "n_rows_input": n, "n_rows_used": len(idx), "max_rows": max_rows, "seed": seeds[0],
            "stratified_by": categorical.name if categorical is not None else None,
            "rows_sha256": hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest(),
        }
    prepared = []
    for target in targets:
        design = prepare_target(target, folds=folds, seeds=seeds)
        boot = plan = plan_error = None
        if design.unavailable is None:
            if n_boot > 0:
                boot = draw_bootstrap(
                    design.n_rows, design.groups, n_boot, rng_for(seeds[0], target.name, 0),
                )
            if n_permutations > 0:
                try:
                    plan = plan_permutations(
                        design.y, design.groups, n_permutations,
                        rng_for(seeds[0], target.name, 1),
                    )
                except MeasurementUnavailable as exc:
                    plan_error = str(exc)
        prepared.append((design, boot, plan, plan_error))
    rows, stats_by_cell = [], {}
    for rep in representations:
        for target, (design, boot, plan, plan_error) in zip(targets, prepared, strict=True):
            pair_start = time.perf_counter()
            pair_row_start = len(rows)
            X = rep.array[design.rows] if design.unavailable is None else None
            for spec in specs:
                start = time.perf_counter()
                preds = []
                block_error = design.unavailable
                if block_error is None:
                    try:
                        preds = [out_of_fold(
                            spec, X, design.y, fold, kind=target.kind, seed=seed,
                            n_classes=design.n_classes,
                        ) for seed, fold in zip(design.seeds, design.fold_vectors,
                                                strict=True)]
                    except MeasurementUnavailable as exc:
                        block_error = str(exc)
                block = []
                for measure in measures_for(target.kind):
                    row, stats = _row(
                        rep, target, spec, measure, design, boot, plan, plan_error,
                        preds, block_error, seeds=seeds, n_boot=n_boot,
                        n_permutations=n_permutations, alpha=alpha, margin=margin,
                    )
                    stats_by_cell[row["cell_id"]] = stats
                    block.append(row)
                seconds = float(time.perf_counter() - start)
                for row in block:
                    row["seconds"] = seconds
                rows.extend(block)
            logger.info("representation=%s target=%s rows=%d seconds=%.6f", rep.name,
                        target.name, len(rows) - pair_row_start, time.perf_counter() - pair_start)
    comparisons = _comparisons(
        rows, stats_by_cell, representations=representations, targets=targets,
        specs=specs, n_boot=n_boot,
    )
    arguments = {
        "readers": [{"name": spec.name, "builtin": spec.builtin,
                     "factory": None if spec.builtin else factory_name(spec.factory)}
                    for spec in specs],
        "folds": folds, "seeds": list(seeds), "n_boot": n_boot,
        "n_permutations": n_permutations, "alpha": alpha, "margin": margin, "max_rows": max_rows,
    }
    manifest = build_manifest(
        arguments=arguments, representations=original_representations,
        targets=[_manifest_target(target, design, plan)
                 for target, (design, _, plan, _) in zip(targets, prepared, strict=True)],
        subsample=subsample,
    )
    for row in rows:
        row["benchmark_id"] = manifest["benchmark_id"]
    for comparison in comparisons:
        comparison["benchmark_id"] = manifest["benchmark_id"]
    return BenchmarkResult(rows, comparisons, manifest)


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
