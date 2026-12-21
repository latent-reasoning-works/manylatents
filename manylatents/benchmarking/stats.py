"""Build rows for ``run_benchmark`` and value rows of a score table.

This module also holds shared argument checks. The remaining names are stubs for
later groups of the benchmarking plan.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
import pandas as pd

from manylatents.benchmarking.inputs import as_int, rng_for, sha12
from manylatents.benchmarking.measures import is_primary, measures_for
from manylatents.benchmarking.null import (
    compute_min_attainable_p,
    decide,
    null_summary,
    p_value,
    plan_permutations,
    plan_stratum_permutations,
)
from manylatents.benchmarking.readers import holdout_knn_predict, knn_predict, reader_params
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
    COMPARISON_SCHEMA,
    MANIFEST_SCHEMA,
    MODULE_VERSION,
    ROW_FIELDS,
    ROW_SCHEMA,
    BenchmarkResult,
    _plain,
    _provenance,
    _versions,
    cell_id,
    pair_id,
)
from manylatents.benchmarking.scores import SCORE_FIELDS, SCORE_SCHEMA, ScoreTable, protocol_id
from manylatents.utils.exceptions import MeasurementUnavailable

MIN_STRATUM_ITEMS = 10

DEFAULT_COMPARISONS = ("post_minus_pre", "model_minus_baseline", "model_minus_model")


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


def _regroup(groups):
    """Re-encode group codes to 0..G-1, or return None without groups."""
    return None if groups is None else np.unique(groups, return_inverse=True)[1].astype(np.int64)


def _scored_positions(split):
    """Return scored positions in kept rows, or None for an unavailable design."""
    return split.scored_positions(split.seeds[0]) if split.design.unavailable is None else None


def _scored_task_rows(task, split):
    """Return the task row of each scored item, building the item lookup once.

    Args:
        task: Task that holds the items.
        split: Split defining the scored item order of the first seed.

    Returns:
        Integer task positions in scored-item order.
    """
    index = task.index
    return np.array([index[item] for item in split.scored_items(split.seeds[0])], dtype=np.intp)


def _item_arrays(table, task, pred, measure, split):
    """Align item values and validity flags with each seed's scored items.

    Args:
        table: Score table containing item rows.
        task: Task being summarized.
        pred: Predictions identifying the model.
        measure: Item measure being summarized.
        split: Split defining scored item order for each seed.

    Returns:
        One pair of float values and boolean validity flags per seed.
    """
    frame = table.rows
    frame = frame[(frame["task"] == task.name) & (frame["model"] == pred.model)
                  & (frame["measure"] == measure.name) & (frame["level"] == "item")]
    arrays = []
    for seed in split.seeds:
        items = split.scored_items(seed)
        positions = {item: i for i, item in enumerate(items)}
        values = np.full(len(items), np.nan, dtype=np.float64)
        ok = np.zeros(len(items), dtype=bool)
        for row in frame[frame["seed"] == seed].itertuples(index=False):
            if row.item_id is None or row.item_id not in positions:
                continue
            i = positions[row.item_id]
            if row.status == "ok":
                values[i], ok[i] = row.value, True
        arrays.append((values, ok))
    return arrays


def _item_stat(arrays, sel, missing_value):
    """Return the mean over seeds of item aggregates on a repeated selection.

    Args:
        arrays: Aligned values and validity flags for each seed.
        sel: Selected positions, possibly with repetitions.
        missing_value: Replacement for missing items, or None to omit them.

    Returns:
        Mean of the seed aggregates.

    Raises:
        MeasurementUnavailable: A seed has no valid selected items.
    """
    aggregates = []
    for values, ok in arrays:
        selected_ok = ok[sel]
        if selected_ok.sum() == 0:
            raise MeasurementUnavailable("no scored items")
        selected = values[sel]
        aggregates.append(np.mean(
            selected[selected_ok] if missing_value is None
            else np.where(selected_ok, selected, missing_value)
        ))
    return float(np.mean(aggregates))


def _set_value(measure, y_true, y_pred, keys):
    """Call a set measure, passing keys when computed within groups or strata.

    Args:
        measure: Set measure with a function.
        y_true: Selected truth vector.
        y_pred: Selected prediction vector.
        keys: Aligned group or stratum keys, or None without a within setting.

    Returns:
        The value returned by the set measure.

    Raises:
        MeasurementUnavailable: Required keys are absent or the measure is unavailable.
    """
    if measure.within is None:
        return measure.fn(y_true, y_pred)
    if keys is None:
        raise MeasurementUnavailable(f"measure {measure.name} needs task {measure.within}")
    return measure.fn(y_true, y_pred, keys)


def _chance_value(measure, y_true, keys):
    """Compute chance within the same keys and with the same weights as the value.

    Args:
        measure: Measure with an optional chance function and within setting.
        y_true: Selected truth vector.
        keys: Aligned group or stratum keys, or None.

    Returns:
        Chance weighted by row count, or None if any required chance is unavailable.
    """
    if measure.chance is None:
        return None
    try:
        if measure.within is None:
            return measure.chance(y_true)
        if keys is None:
            return None
        rows_by_key = {}
        for row, key in enumerate(keys):
            rows_by_key.setdefault(key, []).append(row)
        if not rows_by_key:
            return None
        total = 0.0
        for rows in rows_by_key.values():
            chance = measure.chance(y_true[rows])
            if chance is None:
                return None
            total += len(rows) * chance
        return float(total / len(y_true))
    except MeasurementUnavailable:
        return None


def _bootstrap_key_codes(keys, groups):
    """Encode keys and identify keys contained in one bootstrap group.

    Args:
        keys: Group or stratum keys in scored-item order, or None.
        groups: Bootstrap group codes in scored-item order, or None for row sampling.

    Returns:
        Integer key codes, a boolean mask of rows with nested keys, and the number of
        codes. A key is nested when all its scored rows belong to one bootstrap group.
        Absent keys return two None values and a zero count.
    """
    if keys is None:
        return None, None, 0
    codes = {}
    key_codes = np.fromiter(
        (codes.setdefault(key, len(codes)) for key in keys), dtype=np.intp, count=len(keys),
    )
    n_codes = len(codes)
    nested = np.zeros(len(keys), dtype=bool)
    if groups is not None:
        minimum = np.full(n_codes, len(groups), dtype=np.intp)
        maximum = np.full(n_codes, -1, dtype=np.intp)
        np.minimum.at(minimum, key_codes, groups)
        np.maximum.at(maximum, key_codes, groups)
        nested = (minimum == maximum)[key_codes]
    return key_codes, nested, n_codes


def _resampled_keys(key_codes, nested, n_codes, idx):
    """Give repeated copies of nested keys distinct integer codes.

    Args:
        key_codes: Integer key codes in scored-item order, or None.
        nested: Boolean mask of scored rows whose keys belong to one bootstrap group.
        n_codes: Number of distinct original keys.
        idx: Resampled row indices in draw order.

    Returns:
        Resampled key codes, or None without keys. Keys spanning bootstrap groups
        retain their codes. Row sampling retains the original grouping.
    """
    if key_codes is None:
        return None
    if not np.any(nested) or len(idx) == 0:
        return key_codes[idx]
    order = np.argsort(idx, kind="stable")
    sorted_rows = idx[order]
    positions = np.arange(len(idx))
    starts = np.r_[True, sorted_rows[1:] != sorted_rows[:-1]]
    offsets = np.maximum.accumulate(np.where(starts, positions, 0))
    occurrence = np.empty(len(idx), dtype=np.intp)
    occurrence[order] = positions - offsets
    return key_codes[idx] + n_codes * occurrence * nested[idx]


def _selection_statistic(measure, arrays, y_scored, per_seed, s_rows,
                         key_codes, nested, n_codes):
    """Return a bootstrap statistic on the shared draw, restricted to a stratum.

    Args:
        measure: Set or item measure.
        arrays: Aligned item values and validity flags per seed, for an item measure.
        y_scored: Truths of the scored items, for a set measure.
        per_seed: Seed predictions in scored-item order, for a set measure.
        s_rows: Positions of the stratum's scored items, or None for the stratum ``all``.
        key_codes: Integer key codes in scored-item order, or None.
        nested: Boolean mask of scored rows whose keys belong to one bootstrap group.
        n_codes: Number of distinct original keys.

    Returns:
        A callable that maps resample rows to the statistic. A stratum keeps the order and the
        repetitions of the resample rows.
    """
    def statistic(idx):
        """Compute the statistic on the resample rows that fall in the stratum."""
        sel = idx if s_rows is None else idx[np.isin(idx, s_rows)]
        if len(sel) == 0:
            raise MeasurementUnavailable("empty stratum")
        if measure.level == "item":
            return _item_stat(arrays, sel, measure.missing_value)
        keys = _resampled_keys(key_codes, nested, n_codes, sel)
        return float(np.mean([
            _set_value(measure, y_scored[sel], sp.values[sel], keys)
            for sp in per_seed
        ]))

    return statistic


def _value_rows(table, *, primary, n_boot, alpha, margin,
                by_stratum=False) -> list[tuple[dict, np.ndarray | None]]:
    """Build values and intervals in task, producer, and measure order.

    Args:
        table: Score table with predictions and split designs.
        primary: Selection of primary rows.
        n_boot: Requested bootstrap count.
        alpha: Significance threshold for primary rows.
        margin: Nuisance margin for primary rows.
        by_stratum: Whether to append rows for scored strata.

    Returns:
        Row and bootstrap vector pairs, with None vectors without an interval.
    """
    pairs = []
    for task in table.tasks.values():
        split = table.splits[task.name]
        design, seeds = split.design, split.seeds
        scored = _scored_positions(split)
        y_scored = design.y[scored] if design.y is not None and scored is not None else None
        groups = _regroup(design.groups[scored]) if (
            design.groups is not None and scored is not None
        ) else None
        n_groups = len(np.unique(groups)) if groups is not None else design.n_groups
        scored_rows = _scored_task_rows(task, split) if scored is not None else None
        boot = None
        if n_boot > 0 and design.unavailable is None:
            boot = draw_bootstrap(
                len(scored), groups, n_boot, rng_for(seeds[0], task.name, 0),
            )
        bootstrap_keys = {}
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
                task_keys = getattr(task, measure.within) if measure.within is not None else None
                keys = (task_keys[scored_rows]
                        if task_keys is not None and scored_rows is not None else None)
                if boot is not None:
                    if measure.name not in bootstrap_keys:
                        bootstrap_keys[measure.name] = _bootstrap_key_codes(keys, groups)
                    key_codes, nested, n_codes = bootstrap_keys[measure.name]
                arrays = (_item_arrays(table, task, pred, measure, split)
                          if measure.level == "item" and pred.error is None else None)
                selections = [("all", np.arange(len(scored)) if scored is not None else None)]
                if by_stratum and task.strata is not None and scored is not None:
                    scored_strata = task.strata[scored_rows]
                    selections.extend((label, np.flatnonzero(scored_strata == label))
                                      for label in sorted(set(scored_strata)))
                for selection, (label, rows) in enumerate(selections):
                    is_stratum = selection > 0
                    status = "unavailable" if pred.error is not None else "ok"
                    note = pred.error
                    if status == "ok" and measure.within is not None and keys is None:
                        status = "unavailable"
                        note = f"measure {measure.name} needs task {measure.within}"
                    if status == "ok" and is_stratum and len(rows) < MIN_STRATUM_ITEMS:
                        status = "unavailable"
                        note = f"fewer than 10 items in the stratum ({len(rows)})"
                    if status == "ok" and measure.level == "set" and missing:
                        status, note = "unavailable", f"no prediction for {len(missing)} items"
                    value = ci_low = ci_high = se = stats = None
                    interval_parts = [interval_note(n_groups), resample_note(n_boot)]
                    if n_boot == 0:
                        interval_parts.append("interval_off")
                    if status == "ok":
                        try:
                            if measure.level == "item":
                                value = _item_stat(arrays, rows, measure.missing_value)
                            elif is_stratum:
                                value = float(np.mean([
                                    _set_value(measure, y_scored[rows], sp.values[rows],
                                               keys[rows] if keys is not None else None)
                                    for sp in pred.per_seed
                                ]))
                            else:
                                value = float(np.mean([
                                    _set_value(measure, y_scored, sp.values, keys)
                                    for sp in pred.per_seed
                                ]))
                        except MeasurementUnavailable as exc:
                            status, note = "unavailable", str(exc)
                        else:
                            notes = []
                            for field in ("single_class_folds", "convergence_warning_folds"):
                                count = sum(getattr(sp.fold_result, field) for sp in pred.per_seed
                                            if sp.fold_result is not None)
                                counter_label = ("single_class_train_folds"
                                                 if field == "single_class_folds" else field)
                                if count > 0:
                                    notes.append(f"{counter_label}={count}")
                            if measure.level == "item" and measure.missing_value is None:
                                count = sum(np.count_nonzero(~ok[rows]) for _, ok in arrays)
                                if count > 0:
                                    notes.append(f"items_missing={count}")
                            note = "; ".join(notes) or None
                            if boot is not None:
                                try:
                                    if measure.level == "set" and not is_stratum:
                                        stats = resampled(
                                            lambda idx, measure=measure, y=y_scored,
                                            key_codes=key_codes, nested=nested, n_codes=n_codes,
                                            per_seed=pred.per_seed: float(np.mean([
                                                _set_value(measure, y[idx], sp.values[idx],
                                                           _resampled_keys(
                                                               key_codes, nested, n_codes, idx))
                                                for sp in per_seed
                                            ])), boot,
                                        )
                                    else:
                                        stats = resampled(_selection_statistic(
                                            measure, arrays, y_scored, pred.per_seed,
                                            rows if is_stratum else None,
                                            key_codes, nested, n_codes,
                                        ), boot)
                                    ci_low, ci_high, se = percentile_interval(stats)
                                except MeasurementUnavailable as exc:
                                    ci_low = ci_high = se = stats = None
                                    interval_parts.append(f"unavailable: {exc}")
                    chance = (_chance_value(
                        measure, y_scored[rows] if is_stratum and y_scored is not None
                        else y_scored,
                        keys[rows] if is_stratum and keys is not None else keys,
                    ) if design.unavailable is None else None)
                    marked = primary.marks(kind=task.kind, measure=measure.name,
                                           model=pred.model, reader=meta.get("reader"),
                                           stratum=label)
                    identifier = (cell_id(rf["representation"], task.name, meta["reader"],
                                          measure.name) if meta.get("reader") is not None
                                  else cell_id(pred.model, task.name, "", measure.name))
                    if is_stratum:
                        identifier = sha12(identifier + "\x1f" + label)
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
                        n_rows_removed=design.n_rows_removed, n_groups=n_groups,
                        n_classes=design.n_classes, min_class_count=design.min_class_count,
                        groups_per_class_min=design.groups_per_class_min,
                        unreachable_classes=json.dumps(list(design.unreachable_classes)),
                        n_rows_unreachable=design.n_rows_unreachable,
                        fold_scheme=design.fold_scheme,
                        folds=design.n_folds, seeds="|".join(map(str, seeds)),
                        split_id="|".join(design.split_ids) or None,
                        interval_note="; ".join(part for part in interval_parts if part) or None,
                        module_version=MODULE_VERSION, producer=pred.model, stratum=label,
                    )
                    block.append(({key: val.item() if isinstance(val, np.generic) else val
                                   for key, val in row.items()}, stats))
            seconds = float(meta.get("seconds", 0.0)) + (time.perf_counter() - start)
            for row, _ in block:
                row["seconds"] = seconds
            pairs.extend(block)
    return pairs


def _null_kind(table, pred) -> str:
    """Return the null kind supported by metadata or a live producer."""
    producer = table.producers.get(pred.model)
    if ((pred.meta.get("refit") and pred.meta.get("reader") == "knn")
            or (producer is not None and producer.refit)):
        return "refit"
    return "fixed_predictions"


def _fixed_prediction_statistic(measure, pred, y, kind, keys):
    """Recompute a set or item statistic with fixed predictions and permuted truths.

    Args:
        measure: Set or item measure with a scoring function.
        pred: Predictions in scored-item order for each seed.
        y: Permuted truths in scored-item order.
        kind: Categorical or continuous task kind.
        keys: Unpermuted group or stratum keys in scored-item order, or None.

    Returns:
        Mean statistic over seeds.

    Raises:
        MeasurementUnavailable: A set statistic is unavailable or a seed has no valid items.
    """
    return _permuted_statistic(
        measure, [(sp.values, sp.missing) for sp in pred.per_seed], y, kind, keys,
    )


def _permuted_statistic(measure, per_seed, y, kind, keys):
    """Score each seed's predictions against permuted truths and average over seeds.

    Args:
        measure: Set or item measure with a scoring function.
        per_seed: Predictions and missing flags (or None) per seed, in scored-item order.
        y: Permuted truths in scored-item order.
        kind: Categorical or continuous task kind.
        keys: Unpermuted group or stratum keys in scored-item order, or None.

    Returns:
        Mean statistic over seeds. An item measure scores one item at a time.

    Raises:
        MeasurementUnavailable: A set statistic is unavailable or a seed has no valid items.
    """
    if measure.level == "set":
        return float(np.mean([
            _set_value(measure, y, predictions, keys) for predictions, _ in per_seed
        ]))
    arrays = []
    convert = int if kind == "categorical" else float
    for predictions, missing in per_seed:
        values = np.full(len(y), np.nan, dtype=np.float64)
        ok = np.zeros(len(y), dtype=bool)
        present = np.arange(len(y)) if missing is None else np.flatnonzero(~missing)
        for i in present:
            truth, prediction = convert(y[i]), convert(predictions[i])
            try:
                value = measure.fn(truth, prediction)
            except MeasurementUnavailable:
                continue
            values[i], ok[i] = float(value), True
        arrays.append((values, ok))
    return _item_stat(arrays, np.arange(len(y)), measure.missing_value)


def _update_null_summary(fields, row, null, plan):
    """Fill the shared summary fields from a completed permutation distribution."""
    fields.update(null_summary(null))
    fields.update(
        null_unit=plan.unit, n_permutations=plan.n_permutations, exact=plan.exact,
        p_value=p_value(row["value"], null),
        min_attainable_p=compute_min_attainable_p(row["value"], null, exact=plan.exact),
        null_note=plan.note,
    )


def _summary_null_fields(table, pred, row, split, plan, plan_error, n_permutations):
    """Compute the primary null from refits or fixed predictions."""
    design = split.design
    scored = _scored_positions(split)
    predict = holdout_knn_predict if split.kind == "holdout" else knn_predict
    fields = dict.fromkeys((
        "null_mean", "null_sd", "null_quantile", "null_unit", "n_permutations", "exact",
        "p_value", "min_attainable_p", "null_note",
    ))
    if not row["primary"]:
        return fields
    measure = table.measures[row["measure"]]
    task = table.tasks[row["target"]]
    task_keys = getattr(task, measure.within) if measure.within is not None else None
    keys = (task_keys[_scored_task_rows(task, split)]
            if task_keys is not None and scored is not None else None)
    if n_permutations == 0:
        fields["null_note"] = "null_off"
    elif measure.level == "item" and measure.fn is None:
        fields["null_note"] = "null unavailable: item values come from an external scorer"
    elif measure.level == "item" and table.tasks[row["target"]].kind == "object":
        fields["null_note"] = "null unavailable: no permutation plan for object truths in v0.1"
    elif plan_error is not None:
        fields["null_note"] = f"null unavailable: {plan_error}"
    elif (row["status"] == "ok" and plan is not None
          and row["null_kind"] == "fixed_predictions"):
        try:
            null = np.empty(plan.n_permutations, dtype=np.float64)
            for j in range(plan.n_permutations):
                null[j] = _fixed_prediction_statistic(
                    measure, pred, plan.values[j], design.kind, keys,
                )
        except MeasurementUnavailable as exc:
            fields["null_note"] = f"null unavailable: {exc}"
        else:
            _update_null_summary(fields, row, null, plan)
    elif row["status"] == "ok" and plan is not None:
        producer = table.producers.get(pred.model)
        try:
            null = np.empty(plan.n_permutations, dtype=np.float64)
            for j in range(plan.n_permutations):
                y = plan.values[j]
                values = (producer.refit_values(pred, y) if producer is not None else [
                    predict(sp.fold_result.neighbors, y, design.kind, design.n_classes)
                    for sp in pred.per_seed
                ])
                null[j] = _permuted_statistic(
                    measure, [(value, None) for value in values], y[scored], design.kind, keys)
        except MeasurementUnavailable as exc:
            fields["null_note"] = f"null unavailable: {exc}"
        else:
            _update_null_summary(fields, row, null, plan)
    return fields


def _summary_comparisons(table, rows, stats_by_cell, requested, n_boot, *, baseline=None):
    """Build requested comparisons in fixed kind order, skipping absent cells."""
    readers, representations = {}, {}
    for pred in table.predictions.values():
        reader = pred.meta.get("reader")
        if reader is not None:
            readers.setdefault(reader, None)
        fields = pred.meta["row_fields"]
        representations.setdefault(fields["representation"], fields["stage"])
    by_cell = {row["cell_id"]: row for row in rows}
    comparisons = []

    def append(name, rep_a, rep_b, task, reader_a, reader_b, measure):
        """Append a comparison only when both cells exist."""
        a = by_cell.get(cell_id(rep_a, task.name, reader_a, measure.name))
        b = by_cell.get(cell_id(rep_b, task.name, reader_b, measure.name))
        if a is not None and b is not None:
            comparisons.append(_comparison(name, a, b, stats_by_cell, n_boot))

    if "post_minus_pre" in requested:
        for task in table.tasks.values():
            for reader in readers:
                for measure in table.measures.values():
                    if task.kind not in measure.kinds:
                        continue
                    for a, stage_a in representations.items():
                        if stage_a != "post":
                            continue
                        for b, stage_b in representations.items():
                            if stage_b == "pre":
                                append("post_minus_pre", a, b, task, reader, reader, measure)
    if "reader_minus_baseline" in requested and "baseline" in readers:
        for rep in representations:
            if rep is None:
                continue
            for task in table.tasks.values():
                for reader in readers:
                    if reader == "baseline":
                        continue
                    for measure in table.measures.values():
                        if task.kind in measure.kinds:
                            append("reader_minus_baseline", rep, rep, task,
                                   reader, "baseline", measure)
    by_model = {
        (row["target"], row["producer"], row["measure"], row["stratum"]): row for row in rows
    }
    strata = {}
    for target, model, measure, stratum in by_model:
        strata.setdefault((target, model, measure), []).append(stratum)
    models_by_task = {}
    for (target, _), pred in table.predictions.items():
        models_by_task.setdefault(target, {}).setdefault(pred.model, pred)

    def append_models(name, task, model_a, model_b):
        """Append matching strata in measure and first-model row order."""
        for measure in table.measures.values():
            if task.kind not in measure.kinds:
                continue
            for stratum in strata.get((task.name, model_a, measure.name), ()):
                a = by_model.get((task.name, model_a, measure.name, stratum))
                b = by_model.get((task.name, model_b, measure.name, stratum))
                if a is not None and b is not None:
                    comparisons.append(_comparison(name, a, b, stats_by_cell, n_boot))

    if "model_minus_baseline" in requested and baseline is not None:
        for task in table.tasks.values():
            for model in models_by_task.get(task.name, {}):
                if model != baseline:
                    append_models("model_minus_baseline", task, model, baseline)
    if "model_minus_model" in requested:
        for task in table.tasks.values():
            models = list(models_by_task.get(task.name, {}).values())
            for i, a in enumerate(models):
                for b in models[i + 1:]:
                    if a.meta.get("stage") != b.meta.get("stage"):
                        continue
                    reader_a, reader_b = a.meta.get("reader"), b.meta.get("reader")
                    if reader_a is not None and reader_b is not None and reader_a != reader_b:
                        continue
                    append_models("model_minus_model", task, a.model, b.model)
    return comparisons


def summarize(table, *, primary, n_boot=1000, n_permutations=99, alpha=0.05, margin=0.05,
              by_stratum=True, comparisons=DEFAULT_COMPARISONS, baseline=None) -> BenchmarkResult:
    """Summarize a score table with shared resampling and refit or fixed prediction nulls.

    Args:
        table: Score table containing predictions and split designs.
        primary: Primary measure and reader or producer selection.
        n_boot: Bootstrap count, zero to disable or at least ten.
        n_permutations: Nonnegative permutation count, zero to disable.
        alpha: Significance threshold strictly between zero and one.
        margin: Nonnegative nuisance margin.
        by_stratum: Whether to request summaries for task strata.
        comparisons: Requested comparison names in any order. Defaults to post_minus_pre,
            model_minus_baseline, and model_minus_model, emitted in that order.
        baseline: Optional model name for model_minus_baseline. Without a baseline, the
            default comparisons skip this kind; other requests containing it raise an error.

    Returns:
        Rows, comparisons, manifest, and the source score table.

    Raises:
        TypeError: Primary or comparison arguments have invalid types.
        ValueError: Statistics, split, protocol, measure, or baseline is invalid, or an
            explicit nondefault model_minus_baseline request has no baseline.
    """
    n_boot, n_permutations, alpha, margin = check_statistics_arguments(
        n_boot, n_permutations, alpha, margin,
    )
    if not isinstance(primary, Primary):
        raise TypeError("primary must be a Primary")
    if isinstance(comparisons, str):
        raise TypeError("comparisons must be a collection of names, not a string")
    comparisons = list(comparisons)
    allowed = ("post_minus_pre", "reader_minus_baseline",
               "model_minus_baseline", "model_minus_model")
    if any(name not in allowed for name in comparisons):
        raise ValueError(f"comparisons must be among {', '.join(allowed)}")
    for task in table.tasks.values():
        for (task_name, _), pred in table.predictions.items():
            if task_name == task.name and pred.split_id != table.splits[task.name].split_id:
                raise ValueError(
                    f"predictions of {pred.model} were made on another split: split_id differs"
                )
    protocol = table.protocol_id
    if isinstance(protocol, (set, frozenset, list, tuple)):
        distinct = set(protocol)
        if len(distinct) > 1:
            raise ValueError("score tables of different protocols: protocol_id differs")
        protocol = next(iter(distinct), None)
    if not isinstance(protocol, str):
        raise TypeError("protocol_id must be a string")
    for task in table.tasks.values():
        name = primary.measure_for(task.kind)
        measure = table.measures.get(name)
        if (measure is not None and task.kind in measure.kinds
                and not measure.higher_is_better):
            raise ValueError(
                f"primary measure {name} is lower-is-better; v0.1 decides only on "
                "higher-is-better measures (use a success rule)"
            )
    if baseline is not None and baseline not in {p.model for p in table.predictions.values()}:
        raise ValueError(f"baseline {baseline!r} is not a model in the score table")
    if (baseline is None and "model_minus_baseline" in comparisons
            and tuple(comparisons) != DEFAULT_COMPARISONS):
        raise ValueError("model_minus_baseline needs a baseline")
    pairs = _value_rows(table, primary=primary, n_boot=n_boot, alpha=alpha, margin=margin,
                        by_stratum=by_stratum)
    plans, plan_errors = {}, {}
    fixed_plans, fixed_plan_errors = {}, {}
    for task in table.tasks.values():
        split = table.splits[task.name]
        design = split.design
        plan = plan_error = fixed_plan = fixed_plan_error = None
        if n_permutations > 0 and design.unavailable is None and task.kind != "object":
            measure = table.measures.get(primary.measure_for(task.kind))
            within_strata = (measure is not None and task.kind in measure.kinds
                             and measure.within == "strata" and task.strata is not None)
            planner = plan_stratum_permutations if within_strata else plan_permutations
            strata = _regroup(task.strata[design.rows]) if within_strata else None
            strata_args = (strata,) if within_strata else ()
            try:
                plan = planner(
                    design.y, *strata_args, design.groups, n_permutations,
                    rng_for(split.seeds[0], task.name, 1),
                )
            except MeasurementUnavailable as exc:
                plan_error = str(exc)
            if split.kind == "holdout":
                scored = _scored_positions(split)
                groups = _regroup(design.groups[scored]) if design.groups is not None else None
                strata_args = (_regroup(strata[scored]),) if within_strata else ()
                try:
                    fixed_plan = planner(
                        design.y[scored], *strata_args, groups, n_permutations,
                        rng_for(split.seeds[0], task.name, 1),
                    )
                except MeasurementUnavailable as exc:
                    fixed_plan_error = str(exc)
            else:
                fixed_plan, fixed_plan_error = plan, plan_error
        plans[task.name], plan_errors[task.name] = plan, plan_error
        fixed_plans[task.name], fixed_plan_errors[task.name] = fixed_plan, fixed_plan_error
    rows = []
    for row, _ in pairs:
        task = table.tasks[row["target"]]
        split = table.splits[task.name]
        design = split.design
        pred = table.predictions[task.name, row["producer"]]
        measure = table.measures[row["measure"]]
        external_items = measure.level == "item" and measure.fn is None
        row["null_kind"] = (
            _null_kind(table, pred) if row["primary"] and not external_items else None
        )
        if row["null_kind"] == "fixed_predictions":
            plan, plan_error = fixed_plans[task.name], fixed_plan_errors[task.name]
        elif row["null_kind"] == "refit":
            plan, plan_error = plans[task.name], plan_errors[task.name]
        else:
            plan = plan_error = None
        row.update(_summary_null_fields(
            table, pred, row, split, plan, plan_error, n_permutations,
        ))
        if (row["primary"] and pred.meta.get("row_fields", {}).get("fit_scope") == "external"
                and pred.meta.get("training_cutoff") is None and split.training_cutoff is None):
            cutoff_note = (
                "external model without a training cutoff: it may have seen the evaluated items"
            )
            row["note"] = f"{row['note']}; {cutoff_note}" if row["note"] else cutoff_note
        row["decision"] = decide(
            primary=row["primary"], role=task.role,
            descriptive=bool(row["target_seen_by_pipeline"]) or task.source == "derived",
            status=row["status"], p_value=row["p_value"],
            min_attainable_p=row["min_attainable_p"], ci_high=row["ci_high"],
            null_mean=row["null_mean"], chance=row["chance"],
            n_rows_unreachable=design.n_rows_unreachable,
            few_groups=interval_note(row["n_groups"]) is not None,
            few_resamples=resample_note(n_boot) is not None, alpha=alpha, margin=margin,
        )
        rows.append({key: val.item() if isinstance(val, np.generic) else val
                     for key, val in row.items()})
    stats_by_cell = {row["cell_id"]: stats for row, stats in pairs}
    compared = _summary_comparisons(
        table, rows, stats_by_cell, comparisons, n_boot, baseline=baseline,
    )
    arguments = {
        "primary": {"measure": primary.measure, "reader": primary.reader,
                    "producers": primary.producers},
        "n_boot": n_boot, "n_permutations": n_permutations, "alpha": alpha, "margin": margin,
        "by_stratum": by_stratum, "comparisons": comparisons, "baseline": baseline,
    }
    manifest = build_summary_manifest(table, arguments=arguments, plans=plans, protocol=protocol)
    for row in rows:
        row["benchmark_id"] = manifest["benchmark_id"]
    for comparison in compared:
        comparison["benchmark_id"] = manifest["benchmark_id"]
    return BenchmarkResult(rows, compared, manifest, scores=table)


def build_summary_manifest(table, *, arguments, plans, protocol) -> dict:
    """Build a JSON-plain manifest and hash its defining fields.

    Args:
        table: Source score table.
        arguments: Normalized summarize options.
        plans: Shared permutation plans keyed by task name.
        protocol: Validated single protocol identifier.

    Returns:
        Manifest with task and producer descriptions and a benchmark identifier.
    """
    producers = {}
    for pred in table.predictions.values():
        producers.setdefault(pred.model, {
            "name": pred.model, "stage": pred.meta["stage"],
            "fingerprint": pred.meta.get("fingerprint"), "meta": pred.meta,
        })
    tasks = []
    for task in table.tasks.values():
        split = table.splits[task.name]
        tasks.append({
            **_manifest_target(task, split.design, plans[task.name]),
            "split_kind": split.kind, "training_cutoff": split.training_cutoff,
        })
    manifest = _plain({
        "schemas": {"row": ROW_SCHEMA, "comparison": COMPARISON_SCHEMA,
                    "manifest": MANIFEST_SCHEMA, "score": SCORE_SCHEMA},
        "benchmark_id": None, "module_version": MODULE_VERSION, "anonymized": False,
        "versions": _versions(), "provenance": _provenance(), "arguments": arguments,
        "tasks": tasks,
        "producers": list(producers.values()), "protocol_id": protocol,
    })
    keys = ("module_version", "arguments", "tasks", "producers", "protocol_id")
    manifest["benchmark_id"] = sha12(json.dumps(
        {key: manifest[key] for key in keys}, sort_keys=True,
    ))
    return manifest


def _same_predictions(a, b):
    """Check prediction errors, seeds, arrays, and saved neighbors for equality."""
    if a.error != b.error or len(a.per_seed) != len(b.per_seed):
        return False
    for own, other in zip(a.per_seed, b.per_seed, strict=True):
        if own.seed != other.seed:
            return False
        for field in ("item_ids", "folds", "missing"):
            if not np.array_equal(getattr(own, field), getattr(other, field)):
                return False
        present = ~np.asarray(own.missing, dtype=bool)
        if not np.array_equal(own.values[present], other.values[present]):
            return False
        own_result, other_result = own.fold_result, other.fold_result
        if own_result is None or other_result is None:
            if own_result is not other_result:
                return False
            continue
        own_neighbors, other_neighbors = own_result.neighbors, other_result.neighbors
        if own_neighbors is None or other_neighbors is None:
            if own_neighbors is not other_neighbors:
                return False
            continue
        if own_neighbors.n_neighbors != other_neighbors.n_neighbors:
            return False
        for field in ("test_rows", "neighbor_rows"):
            own_arrays = getattr(own_neighbors, field)
            other_arrays = getattr(other_neighbors, field)
            if len(own_arrays) != len(other_arrays):
                return False
            if not all(np.array_equal(x, y) for x, y in zip(own_arrays, other_arrays, strict=True)):
                return False
    return True


def merge_scores(tables: Mapping[str, ScoreTable]) -> ScoreTable:
    """Merge compatible jobs, prefixing post models and keeping shared predictions once.

    Args:
        tables: Nonempty mapping from string job labels to score tables, in merge order.
            The first table supplies the reference tasks, splits, and measures.

    Returns:
        A score table with prefixed post models and representations, deduplicated other
        models, and no live producers. Input tables are unchanged.

    Raises:
        TypeError: Tables is not a mapping of string labels to ScoreTable objects.
        ValueError: Tables is empty, tasks, splits, or protocols differ, shared predictions
            differ, or a renamed model collides with another model.
    """
    if not isinstance(tables, Mapping):
        raise TypeError("tables must be a mapping of string labels to ScoreTable objects")
    if not tables:
        raise ValueError("tables must not be empty")
    if not all(isinstance(label, str) and isinstance(table, ScoreTable)
               for label, table in tables.items()):
        raise TypeError("tables must map string labels to ScoreTable objects")
    first = next(iter(tables))
    reference = tables[first]
    for label, table in tables.items():
        if set(table.tasks) != set(reference.tasks):
            raise ValueError(f"score table {label!r} differs from {first!r}: tasks")
    for label, table in tables.items():
        for task in reference.tasks:
            if table.splits[task].split_id != reference.splits[task].split_id:
                raise ValueError(f"score table {label!r} differs from {first!r}: split_id")
    reference_protocols = {
        task: protocol_id({task: value}, {task: reference.splits[task]}, reference.measures)
        for task, value in reference.tasks.items()
    }
    for label, table in tables.items():
        for task in reference.tasks:
            current = protocol_id({task: table.tasks[task]}, {task: table.splits[task]},
                                  table.measures)
            if current != reference_protocols[task]:
                raise ValueError(f"score table {label!r} differs from {first!r}: protocol_id")

    predictions, kept_labels, renamed = {}, {}, set()
    frames = []
    for label, table in tables.items():
        frame = table.rows.copy()
        keep = np.ones(len(frame), dtype=bool)
        for (task, model), pred in table.predictions.items():
            selected = ((table.rows["task"] == task) & (table.rows["model"] == model))
            if pred.meta.get("stage") == "post":
                name = f"{label}:{model}"
                key = (task, name)
                if key in predictions:
                    raise ValueError(f"duplicate model {name!r}")
                rf = pred.meta["row_fields"]
                rep = rf["representation"]
                new_meta = {**pred.meta, "row_fields": {
                    **rf, "representation": f"{label}:{rep}" if rep is not None else None,
                }}
                predictions[key] = replace(pred, model=name, meta=new_meta)
                renamed.add(key)
                frame.loc[selected, "model"] = name
            else:
                key = (task, model)
                if key in renamed:
                    raise ValueError(f"duplicate model {model!r}")
                if key in predictions:
                    if not _same_predictions(predictions[key], pred):
                        kept_label = kept_labels[key]
                        raise ValueError(f"{model} differs between {kept_label} and {label}")
                    keep &= ~selected.to_numpy()
                    continue
                predictions[key] = pred
            kept_labels[key] = label
        frames.append(frame.loc[keep, list(SCORE_FIELDS)])
    rows = pd.concat(frames, ignore_index=True).astype(object)
    return ScoreTable(
        rows=rows, tasks=reference.tasks, splits=reference.splits,
        predictions=predictions, producers={}, measures=reference.measures,
        protocol_id=protocol_id(reference.tasks, reference.splits, reference.measures),
    )
