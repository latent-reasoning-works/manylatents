"""Synthetic data for the manylatents.benchmarking tests: seeded, at most 3,000 rows, no network."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest


def make_blobs(n=600, n_classes=3, dim=10, separation=6.0, seed=0):
    """Gaussian classes. Returns X (n, dim) float64 and y, an object array of 'c0'..'c{K-1}'."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_classes, dim)) * separation
    codes = rng.permutation(np.arange(n) % n_classes)
    X = centers[codes] + rng.normal(size=(n, dim))
    return X, np.array([f"c{k}" for k in codes], dtype=object)


def make_noise(n=600, dim=10, seed=1):
    return np.random.default_rng(seed).normal(size=(n, dim))


def make_groups(n, n_groups, seed=2):
    """Near-equal groups 'g0'..: row i is in group i % n_groups, then the rows are shuffled."""
    ids = np.random.default_rng(seed).permutation(np.arange(n) % n_groups)
    return np.array([f"g{g}" for g in ids], dtype=object)


def make_grouped_classes(n_groups=6, rows_per_group=40, n_classes=2, dim=8, separation=6.0,
                         seed=0):
    """A target constant within each group: group g has class g % n_classes.
    Returns X, y ('c0'..), groups ('g0'..)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_classes, dim)) * separation
    group_of_row = np.repeat(np.arange(n_groups), rows_per_group)
    codes = (np.arange(n_groups) % n_classes)[group_of_row]
    offsets = 0.5 * rng.normal(size=(n_groups, dim))
    X = centers[codes] + offsets[group_of_row] + rng.normal(size=(codes.size, dim))
    y = np.array([f"c{k}" for k in codes], dtype=object)
    groups = np.array([f"g{g}" for g in group_of_row], dtype=object)
    return X, y, groups


@pytest.fixture
def synth():
    return SimpleNamespace(blobs=make_blobs, noise=make_noise, groups=make_groups,
                           grouped_classes=make_grouped_classes)


def fixture_table(name):
    """The score table of a golden fixture, built from the layers as run_benchmark builds it.

    It takes the inputs of ``build_fixtures()[name]`` (golden/make_golden.py) and follows G6a
    steps 1 to 5 of the benchmarking plan: ``target.as_task(item_ids)``, ``make_splits``, one
    ``ReaderProducer(rep, spec)`` per representation and reader (representation-major),
    ``produce``, and ``score`` with ``measures_for(task.kind)``, concatenated over tasks. It is
    not used for ``continuous_subsample`` (no subsample here). Like ``run_suite``, it attaches
    the live producers to the table.

    Returns:
        The table, and the fixture's options that ``summarize`` takes (``n_boot``,
        ``n_permutations``, ``alpha``, ``margin`` when the fixture sets them).
    """
    from manylatents.benchmarking.measures import measures_for
    from manylatents.benchmarking.producers import ReaderProducer
    from manylatents.benchmarking.readers import resolve_readers
    from manylatents.benchmarking.scores import score
    from manylatents.benchmarking.splits import make_splits

    from .golden.make_golden import build_fixtures

    if name == "continuous_subsample":
        raise ValueError("fixture_table does not subsample")
    fixture = build_fixtures()[name]
    options = dict(fixture["options"])
    specs = resolve_readers(options.pop("readers", ("baseline", "knn", "linear")))
    folds = options.pop("folds", 5)
    seeds = tuple(options.pop("seeds", (0,)))
    options.pop("max_rows", None)
    reps = fixture["representations"]
    item_ids = [str(i) for i in range(reps[0].n_rows)]
    producers = [ReaderProducer(rep, spec) for rep in reps for spec in specs]
    table = None
    for target in fixture["targets"]:
        task = target.as_task(item_ids)
        split = make_splits(task, folds=folds, seeds=seeds)
        predictions = [producer.produce(task, split) for producer in producers]
        part = score(task, split, predictions, measures_for(task.kind))
        table = part if table is None else table.concat(part)
    # run_suite attaches the live producers in the same way; with them a non-kNN reader
    # primary gets the refit null (docs/benchmarking.md, the null kinds).
    return replace(table, producers={producer.name: producer for producer in producers}), options


def run_benchmark_primary():
    """The primary of run_benchmark as a ``Primary``: kNN with the primary measure per kind."""
    from manylatents.benchmarking.measures import PRIMARY
    from manylatents.benchmarking.stats import Primary

    return Primary({kind: measure for kind, (_, measure) in PRIMARY.items()}, reader="knn")


def golden_record(name):
    """The recorded rows, comparisons and manifest of one golden fixture."""
    from .golden.make_golden import load_golden

    return load_golden()["fixtures"][name]


def skip_on_other_versions():
    """Skip a test that compares floats exactly with the golden record under other library versions."""
    import pytest

    from .golden.make_golden import load_golden, versions

    recorded = load_golden()["versions"]
    if versions() != recorded:
        pytest.skip(f"recorded with {recorded}, installed {versions()}")
