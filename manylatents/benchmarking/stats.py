"""Build rows for ``run_benchmark`` and value rows of a score table.

This module also holds shared argument checks. The remaining names are stubs for
later groups of the benchmarking plan.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np

from manylatents.benchmarking.inputs import as_int, rng_for
from manylatents.benchmarking.measures import is_primary, measures_for
from manylatents.benchmarking.null import (
    compute_min_attainable_p,
    decide,
    null_summary,
    p_value,
)
from manylatents.benchmarking.readers import knn_predict, reader_params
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


@dataclass(frozen=True)
class Primary:
    """Select primary rows by measure and optionally reader or producer.

    Args:
        measure: A measure name or a mapping from task kinds to measure names.
        reader: Reader name to select, or None.
        producers: Producer names to select, or None for every producer.

    Raises:
        ValueError: Both reader and producers are set.
        TypeError: Names are not strings or measure is not a string or mapping.
    """

    measure: str | Mapping[str, str]
    reader: str | None = None
    producers: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Validate names and copy the supplied containers."""
        if self.reader is not None and self.producers is not None:
            raise ValueError("reader and producers cannot both be set")
        if isinstance(self.measure, Mapping):
            if not all(isinstance(k, str) and isinstance(v, str)
                       for k, v in self.measure.items()):
                raise TypeError("measure must map string task kinds to string names")
            object.__setattr__(self, "measure", dict(self.measure))
        elif not isinstance(self.measure, str):
            raise TypeError("measure must be a string or a mapping of strings to strings")
        if self.reader is not None and not isinstance(self.reader, str):
            raise TypeError("reader must be a string or None")
        if self.producers is not None:
            if isinstance(self.producers, str):
                raise TypeError("producers must be a collection of strings")
            producers = tuple(self.producers)
            if not all(isinstance(name, str) for name in producers):
                raise TypeError("producers must contain only strings")
            object.__setattr__(self, "producers", producers)

    def measure_for(self, kind: str) -> str | None:
        """Return the selected measure name for a task kind.

        Args:
            kind: Task kind to look up.

        Returns:
            The measure name, or None when the mapping has no matching kind.
        """
        return self.measure if isinstance(self.measure, str) else self.measure.get(kind)

    def marks(self, *, kind, measure, model, reader, stratum="all") -> bool:
        """Return whether a row is primary.

        Args:
            kind: Task kind.
            measure: Row's measure name.
            model: Producer name.
            reader: Reader name from prediction metadata, or None.
            stratum: Row's stratum name.

        Returns:
            True when the measure, producer selection, and stratum match.
        """
        if stratum != "all" or measure != self.measure_for(kind):
            return False
        if self.reader is not None:
            return reader == self.reader
        if self.producers is not None:
            return model in self.producers
        return True


def _value_rows(table, *, primary, n_boot, alpha, margin) -> list[tuple[dict, np.ndarray | None]]:
    """Build values and intervals in task, producer, and measure order.

    Args:
        table: Score table with predictions and split designs.
        primary: Selection of primary rows.
        n_boot: Requested bootstrap count.
        alpha: Significance threshold for primary rows.
        margin: Nuisance margin for primary rows.

    Returns:
        Row and bootstrap vector pairs, with None vectors without an interval.

    Raises:
        NotImplementedError: A matching measure is an item measure.
    """
    pairs = []
    for task in table.tasks.values():
        split = table.splits[task.name]
        design, seeds = split.design, split.seeds
        boot = None
        if n_boot > 0 and design.unavailable is None:
            boot = draw_bootstrap(
                design.n_rows, design.groups, n_boot, rng_for(seeds[0], task.name, 0),
            )
        for (task_name, _), pred in table.predictions.items():
            if task_name != task.name:
                continue
            start = time.perf_counter()
            meta = pred.meta
            rf = meta["row_fields"]
            block = []
            missing = {item for sp in pred.per_seed
                       for item, absent in zip(sp.item_ids, sp.missing, strict=True) if absent}
            for measure in table.measures.values():
                if task.kind not in measure.kinds:
                    continue
                if measure.level == "item":
                    raise NotImplementedError("item measures come in G5c2")
                status = "unavailable" if pred.error is not None else "ok"
                note = pred.error
                if status == "ok" and missing:
                    status, note = "unavailable", f"no prediction for {len(missing)} items"
                value = ci_low = ci_high = se = stats = None
                interval_parts = [interval_note(design.n_groups), resample_note(n_boot)]
                if n_boot == 0:
                    interval_parts.append("interval_off")
                if status == "ok":
                    try:
                        value = float(np.mean([
                            measure.fn(design.y, sp.values) for sp in pred.per_seed
                        ]))
                    except MeasurementUnavailable as exc:
                        status, note = "unavailable", str(exc)
                    else:
                        notes = []
                        for field in ("single_class_folds", "convergence_warning_folds"):
                            count = sum(getattr(sp.fold_result, field) for sp in pred.per_seed
                                        if sp.fold_result is not None)
                            label = ("single_class_train_folds"
                                     if field == "single_class_folds" else field)
                            if count > 0:
                                notes.append(f"{label}={count}")
                        note = "; ".join(notes) or None
                        if boot is not None:
                            try:
                                stats = resampled(
                                    lambda idx, fn=measure.fn, y=design.y,
                                    per_seed=pred.per_seed: float(np.mean([
                                        fn(y[idx], sp.values[idx]) for sp in per_seed
                                    ])), boot,
                                )
                                ci_low, ci_high, se = percentile_interval(stats)
                            except MeasurementUnavailable as exc:
                                ci_low = ci_high = se = stats = None
                                interval_parts.append(f"unavailable: {exc}")
                chance = measure.chance(design.y) if design.unavailable is None else None
                marked = primary.marks(kind=task.kind, measure=measure.name,
                                       model=pred.model, reader=meta.get("reader"))
                identifier = (cell_id(rf["representation"], task.name, meta["reader"],
                                      measure.name) if meta.get("reader") is not None
                              else cell_id(pred.model, task.name, "", measure.name))
                row = dict.fromkeys(ROW_FIELDS)
                row.update(rf)
                row.update(
                    cell_id=identifier, target=task.name, target_kind=task.kind,
                    target_role=task.role, target_source=task.source, measure=measure.name,
                    primary=marked, value=value, ci_low=ci_low, ci_high=ci_high, se=se,
                    chance=chance,
                    higher_is_better=(task.role == "signal") == measure.higher_is_better,
                    status=status, note=note, alpha=alpha if marked else None,
                    margin=margin if marked else None, n_rows=design.n_rows,
                    n_rows_removed=design.n_rows_removed, n_groups=design.n_groups,
                    n_classes=design.n_classes, min_class_count=design.min_class_count,
                    groups_per_class_min=design.groups_per_class_min,
                    unreachable_classes=json.dumps(list(design.unreachable_classes)),
                    n_rows_unreachable=design.n_rows_unreachable, fold_scheme=design.fold_scheme,
                    folds=design.n_folds, seeds="|".join(map(str, seeds)),
                    split_id="|".join(design.split_ids) or None,
                    interval_note="; ".join(part for part in interval_parts if part) or None,
                    module_version=MODULE_VERSION, producer=pred.model, stratum="all",
                )
                block.append(({key: val.item() if isinstance(val, np.generic) else val
                               for key, val in row.items()}, stats))
            seconds = float(meta.get("seconds", 0.0)) + (time.perf_counter() - start)
            for row, _ in block:
                row["seconds"] = seconds
            pairs.extend(block)
    return pairs


def summarize(table, **kwargs):
    """Rows, comparisons and manifest of a score table (G5b2)."""
    _todo("summarize", "G5b2")


def build_summary_manifest(*args, **kwargs):
    """The manifest of ``summarize`` (G5b2)."""
    _todo("build_summary_manifest", "G5b2")


def merge_scores(tables):
    """Merge the score tables of several jobs (G5d)."""
    _todo("merge_scores", "G5d")
