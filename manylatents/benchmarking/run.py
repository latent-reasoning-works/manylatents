"""``run_benchmark``: the loop over representations, targets and readers, and its result.

The loop checks the arguments, subsamples the rows once, prepares each target once (its kept
rows, folds, bootstrap and permutation plan), then makes one row per representation, target,
reader and measure: the pooled out-of-fold value, its interval, the permutation null of the
primary row, and the decision. It returns the rows, paired comparisons built by
``_comparisons``, and the manifest.
"""
from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np

from manylatents.benchmarking.inputs import (
    Representation,
    Target,
    as_int,
    check_inputs,
    rng_for,
    subsample_rows,
)
from manylatents.benchmarking.measures import measures_for
from manylatents.benchmarking.null import plan_permutations
from manylatents.benchmarking.readers import (
    ReaderFactory,
    factory_name,
    out_of_fold,
    resolve_readers,
)
from manylatents.benchmarking.resample import draw_bootstrap
from manylatents.benchmarking.result import (
    ROW_FIELDS,
    BenchmarkResult,
    build_manifest,
)
from manylatents.benchmarking.splits import prepare_target
from manylatents.benchmarking.stats import (
    _comparisons,
    _manifest_target,
    _row,
    check_counts,
    check_thresholds,
)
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
    n_boot, n_permutations = check_counts(n_boot, n_permutations)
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
    alpha, margin = check_thresholds(alpha, margin)
    return folds, seeds, n_boot, n_permutations, float(alpha), float(margin), max_rows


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
                        null_kind="refit",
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
