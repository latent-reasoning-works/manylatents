"""Compose tasks, splits, reader producers, scoring, and statistical summaries.

The run checks inputs and subsamples once, then uses the benchmarking layers to produce
rows and paired comparisons. It preserves the representation-major row order and the
run manifest.
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np

from manylatents.benchmarking.inputs import (
    Representation,
    Target,
    as_int,
    check_inputs,
    subsample_rows,
)
from manylatents.benchmarking.measures import PRIMARY, measures_for
from manylatents.benchmarking.producers import ReaderProducer
from manylatents.benchmarking.readers import (
    ReaderFactory,
    factory_name,
    resolve_readers,
)
from manylatents.benchmarking.result import (
    ROW_FIELDS,
    BenchmarkResult,
    build_manifest,
)
from manylatents.benchmarking.scores import score
from manylatents.benchmarking.splits import make_splits
from manylatents.benchmarking.stats import (
    Primary,
    check_counts,
    check_thresholds,
    summarize,
)

logger = logging.getLogger(__name__)

DEFAULT_COMPARISONS = ("post_minus_pre", "reader_minus_baseline")
ALLOWED_COMPARISONS = ("post_minus_pre", "reader_minus_baseline", "model_minus_model")


def _comparisons_argument(comparisons) -> tuple[str, ...]:
    """Validate comparison names and return them in the allowed order.

    Args:
        comparisons: Iterable of requested comparison names.

    Returns:
        Distinct comparison names in the order of ALLOWED_COMPARISONS.

    Raises:
        ValueError: Comparisons is a string, is not iterable, or contains an unknown name.
    """
    allowed = ", ".join(ALLOWED_COMPARISONS)
    collection_error = f"comparisons must be a collection of names among {allowed}"
    if isinstance(comparisons, str):
        raise ValueError(collection_error)
    try:
        names = tuple(comparisons)
    except TypeError as exc:
        raise ValueError(collection_error) from exc
    if any(name not in ALLOWED_COMPARISONS for name in names):
        raise ValueError(f"comparisons must be among {allowed}")
    return tuple(name for name in ALLOWED_COMPARISONS if name in names)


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
    comparisons: Sequence[str] = DEFAULT_COMPARISONS,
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
        comparisons: Names from ALLOWED_COMPARISONS, defaulting to post_minus_pre and
            reader_minus_baseline. Repeated names are included once in the allowed order.

    Returns:
        Ordered score rows, paired comparisons, and the run manifest with its protocol_id.

    Raises:
        ValueError: Arguments, metadata keys, or input alignment are invalid.
        TypeError: Inputs contain objects of the wrong type.
    """
    folds, seeds, n_boot, n_permutations, alpha, margin, max_rows = _arguments(
        folds, seeds, n_boot, n_permutations, alpha, margin, max_rows,
    )
    normalized_comparisons = _comparisons_argument(comparisons)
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
    item_ids = [str(i) for i in range(n)] if idx is None else [str(int(i)) for i in idx]
    tasks = [target.as_task(item_ids) for target in targets]
    producers = [ReaderProducer(rep, spec) for rep in representations for spec in specs]
    table = None
    for task in tasks:
        split = make_splits(task, folds=folds, seeds=seeds)
        predictions = [producer.produce(task, split) for producer in producers]
        part = score(task, split, predictions, measures_for(task.kind))
        table = part if table is None else table.concat(part)
        for rep in representations:
            logger.info("representation=%s target=%s", rep.name, task.name)
    summary = summarize(
        table,
        primary=Primary({kind: measure for kind, (_, measure) in PRIMARY.items()}, reader="knn"),
        n_boot=n_boot, n_permutations=n_permutations, alpha=alpha, margin=margin,
        by_stratum=False, comparisons=normalized_comparisons,
    )
    representation_order = {rep.name: i for i, rep in enumerate(representations)}
    target_order = {target.name: i for i, target in enumerate(targets)}
    reader_order = {spec.name: i for i, spec in enumerate(specs)}
    measure_order = {
        (target.name, measure.name): i
        for target in targets for i, measure in enumerate(measures_for(target.kind))
    }
    rows = sorted(summary.rows, key=lambda row: (
        representation_order[row["representation"]], target_order[row["target"]],
        reader_order[row["reader"]], measure_order[row["target"], row["measure"]],
    ))
    comparisons = summary.comparisons
    arguments = {
        "readers": [{"name": spec.name, "builtin": spec.builtin,
                     "factory": None if spec.builtin else factory_name(spec.factory)}
                    for spec in specs],
        "folds": folds, "seeds": list(seeds), "n_boot": n_boot,
        "n_permutations": n_permutations, "alpha": alpha, "margin": margin, "max_rows": max_rows,
    }
    if normalized_comparisons != DEFAULT_COMPARISONS:
        arguments["comparisons"] = list(normalized_comparisons)
    manifest = build_manifest(
        arguments=arguments, representations=original_representations,
        targets=[{key: value for key, value in task.items()
                  if key not in {"split_kind", "training_cutoff"}}
                 for task in summary.manifest["tasks"]],
        subsample=subsample,
    )
    manifest["protocol_id"] = summary.manifest["protocol_id"]
    for row in rows:
        row["benchmark_id"] = manifest["benchmark_id"]
    for comparison in comparisons:
        comparison["benchmark_id"] = manifest["benchmark_id"]
    return BenchmarkResult(rows, comparisons, manifest, scores=table)
