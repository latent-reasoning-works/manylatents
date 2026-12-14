"""evaluate() with targets: the metric path is unchanged, and targets add one "benchmark" key.

Without ``targets`` and ``benchmark``, evaluate() returns what it returned before the two
parameters existed; the golden values below were recorded from that code on this data. With
``targets``, evaluate() also calls ``manylatents.benchmarking.run_benchmark`` on the embedding
(stage post) and, when the dataset has a data matrix (``dataset.data``), on that matrix (stage pre).
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from manylatents.benchmarking import BenchmarkResult, Target
from manylatents.data.dummy import DummyDataset
from manylatents.evaluate import evaluate, evaluate_metrics
from manylatents.metrics.registry import _REGISTRY, MetricSpec
from manylatents.utils.metrics import flatten_and_unroll_metrics
from manylatents.utils.sampling import RandomSampling

from .conftest import make_blobs

BENCHMARK_OPTIONS = ("readers", "folds", "seeds", "n_boot", "n_permutations", "alpha", "margin",
                     "max_rows")
BENCHMARK_KEYS = BENCHMARK_OPTIONS + ("pre", "fit_scope", "training_cutoff")
FAST = {"readers": ("baseline", "knn"), "folds": 3, "n_boot": 0, "n_permutations": 0}
SPY_METRIC = "_evaluate_targets_spy"

# Recorded from evaluate() before the targets and benchmark parameters (commit 8b35ddb).
GOLDEN_REGISTRY = {"Trustworthiness": 0.7228374836173002}
GOLDEN_HYDRA = {"trustworthiness__n_neighbors_5": 0.7155357142857143,
                "trustworthiness__n_neighbors_10": 0.7287320574162679}
GOLDEN_HYDRA_SAMPLED = {"trustworthiness__n_neighbors_5": 0.728923611111111,
                        "trustworthiness__n_neighbors_10": 0.7279844961240309}


# --------------------------------------------------------------------------------------------
# Data, datasets and spies
# --------------------------------------------------------------------------------------------


def golden_data():
    """The data of the golden values: 120 rows, 6 columns; the embedding is the first 2."""
    data = np.random.default_rng(7).normal(size=(120, 6))
    return data, data[:, :2].copy()


def hydra_metrics():
    cfg = OmegaConf.create({"trustworthiness": {
        "_target_": "manylatents.metrics.trustworthiness.Trustworthiness",
        "_partial_": True, "n_neighbors": [5, 10], "metric": "euclidean", "at": "embedding",
    }})
    return flatten_and_unroll_metrics(cfg)


class Labelled:
    """A dataset with a data matrix and labels, like the synthetic datasets."""

    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def get_labels(self):
        return self.labels


class LabelsOnly:
    """A dataset with labels and no data matrix."""

    def __init__(self, labels):
        self.labels = labels

    def get_labels(self):
        return self.labels


def blobs(n=150, seed=0):
    """Separated blobs: data (n, 6), embedding (n, 2) = first two columns, int labels."""
    data, y = make_blobs(n=n, n_classes=3, dim=6, seed=seed)
    labels = np.array([int(v[1:]) for v in y])
    return data, data[:, :2].copy(), labels


@pytest.fixture
def bench_calls(monkeypatch):
    """Replace run_benchmark wherever evaluate() can import it; record each call's arguments."""
    import manylatents.benchmarking as evals_pkg
    import manylatents.benchmarking.run as run_mod
    import manylatents.evaluate as evaluate_mod

    real = run_mod.run_benchmark
    calls = []

    def spy(*args, **kwargs):
        calls.append(dict(inspect.signature(real).bind(*args, **kwargs).arguments))
        return real(*args, **kwargs)

    monkeypatch.setattr(evals_pkg, "run_benchmark", spy)
    monkeypatch.setattr(run_mod, "run_benchmark", spy)
    monkeypatch.setattr(evaluate_mod, "run_benchmark", spy, raising=False)
    return calls


@pytest.fixture
def metric_calls():
    """Register a registry metric that records the keyword arguments it receives."""
    calls = []

    def spy_metric(embeddings, dataset=None, module=None, cache=None, **kwargs):
        calls.append({"n_rows": len(embeddings), **kwargs})
        return 1.0

    _REGISTRY[SPY_METRIC] = MetricSpec(func=spy_metric)
    try:
        yield calls
    finally:
        del _REGISTRY[SPY_METRIC]


def reps_by_name(call):
    return {rep.name: rep for rep in call["representations"]}


# --------------------------------------------------------------------------------------------
# Without the new parameters: unchanged
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("explicit_none", [False, True])
def test_registry_path_unchanged_with_forwarded_kwarg(explicit_none, metric_calls, bench_calls):
    data, emb = golden_data()
    extra = {"targets": None, "benchmark": None} if explicit_none else {}
    result = evaluate(emb, dataset=SimpleNamespace(data=data),
                      metrics=["Trustworthiness", SPY_METRIC], n_neighbors=7, **extra)
    assert result == {**GOLDEN_REGISTRY, SPY_METRIC: 1.0}
    assert metric_calls == [{"n_rows": 120, "n_neighbors": 7}]
    assert bench_calls == []


@pytest.mark.parametrize("explicit_none", [False, True])
def test_hydra_path_unchanged(explicit_none, bench_calls):
    data, emb = golden_data()
    extra = {"targets": None, "benchmark": None} if explicit_none else {}
    result = evaluate(emb, dataset=SimpleNamespace(data=data), metrics=hydra_metrics(), **extra)
    assert result == GOLDEN_HYDRA
    assert bench_calls == []


def test_hydra_path_with_post_fit_sampling_unchanged(bench_calls):
    data, emb = golden_data()
    result = evaluate(emb, dataset=SimpleNamespace(data=data), metrics=hydra_metrics(),
                      sampling={"embedding": RandomSampling(seed=3, n_samples=80)},
                      targets=None, benchmark=None)
    assert result == GOLDEN_HYDRA_SAMPLED
    assert bench_calls == []


def test_metrics_none_without_targets_still_returns_empty_dict(bench_calls):
    _, emb = golden_data()
    assert evaluate(emb) == {}
    assert evaluate(emb, metrics=None, targets=None, benchmark=None) == {}
    assert bench_calls == []


def test_alias_unchanged_with_forwarded_kwarg(metric_calls, bench_calls):
    data, emb = golden_data()
    result = evaluate_metrics(emb, dataset=SimpleNamespace(data=data),
                              metrics=["Trustworthiness", SPY_METRIC], n_neighbors=7)
    assert result == {**GOLDEN_REGISTRY, SPY_METRIC: 1.0}
    assert metric_calls == [{"n_rows": 120, "n_neighbors": 7}]
    assert bench_calls == []


# --------------------------------------------------------------------------------------------
# targets: a Target, a sequence of Targets, or "labels"
# --------------------------------------------------------------------------------------------


def test_one_target_adds_benchmark_key_and_keeps_metric_keys(bench_calls):
    data, emb, labels = blobs()
    dataset = SimpleNamespace(data=data)
    target = Target("cls", labels, kind="categorical")
    before = evaluate(emb, dataset=dataset, metrics=["Trustworthiness"], n_neighbors=7)
    result = evaluate(emb, dataset=dataset, metrics=["Trustworthiness"], n_neighbors=7,
                      targets=target, benchmark=FAST)
    assert set(result) == set(before) | {"benchmark"}
    assert {k: v for k, v in result.items() if k != "benchmark"} == before
    assert isinstance(result["benchmark"], BenchmarkResult)
    assert len(bench_calls) == 1
    (call,) = bench_calls
    assert [t.name for t in call["targets"]] == ["cls"]
    assert {row["target"] for row in result["benchmark"].rows} == {"cls"}


@pytest.mark.parametrize("container", [list, tuple])
def test_sequence_of_targets_keeps_order(container, bench_calls):
    data, emb, labels = blobs()
    targets = container([
        Target("cls", labels, kind="categorical"),
        Target("x0", data[:, 0], kind="continuous"),
    ])
    result = evaluate(emb, dataset=SimpleNamespace(data=data), metrics=None, targets=targets,
                      benchmark=FAST)
    assert len(bench_calls) == 1
    assert [t.name for t in bench_calls[0]["targets"]] == ["cls", "x0"]
    assert {row["target"] for row in result["benchmark"].rows} == {"cls", "x0"}


def test_labels_string_makes_one_categorical_signal_target(bench_calls):
    data, emb, labels = blobs()
    evaluate(emb, dataset=Labelled(data, labels), metrics=None, targets="labels", benchmark=FAST)
    assert len(bench_calls) == 1
    (target,) = bench_calls[0]["targets"]
    assert isinstance(target, Target)
    assert (target.name, target.kind, target.role) == ("labels", "categorical", "signal")
    assert list(target.values) == [str(v) for v in labels]


def test_labels_from_a_real_dataset_class_with_torch_tensors(bench_calls):
    data, emb, labels = blobs()
    dataset = DummyDataset(torch.tensor(data, dtype=torch.float32), torch.tensor(labels))
    evaluate(torch.tensor(emb), dataset=dataset, metrics=None, targets="labels", benchmark=FAST)
    (call,) = bench_calls
    reps = reps_by_name(call)
    np.testing.assert_allclose(reps["data"].array, data.astype(np.float32))
    np.testing.assert_allclose(reps["embedding"].array, emb)
    assert list(call["targets"][0].values) == [str(v) for v in labels]


def test_metrics_none_with_targets_returns_only_benchmark(bench_calls):
    data, emb, labels = blobs()
    for metrics in (None, []):
        result = evaluate(emb, dataset=Labelled(data, labels), metrics=metrics,
                          targets="labels", benchmark=FAST)
        assert list(result) == ["benchmark"]
        assert isinstance(result["benchmark"], BenchmarkResult)
    assert len(bench_calls) == 2


@pytest.mark.parametrize("bad", ["species", 3, ["labels"], [object()]])
def test_targets_of_wrong_type_raise(bad, bench_calls):
    data, emb, labels = blobs()
    with pytest.raises((TypeError, ValueError)):
        evaluate(emb, dataset=Labelled(data, labels), metrics=None, targets=bad, benchmark=FAST)
    assert bench_calls == []


# --------------------------------------------------------------------------------------------
# Representations: post always, pre when the dataset has a data matrix
# --------------------------------------------------------------------------------------------


def test_pre_present_when_dataset_has_data(bench_calls):
    data, emb, labels = blobs()
    result = evaluate(emb, dataset=Labelled(data, labels), metrics=None, targets="labels",
                      benchmark=FAST)
    reps = reps_by_name(bench_calls[0])
    assert set(reps) == {"embedding", "data"}
    assert (reps["embedding"].stage, reps["data"].stage) == ("post", "pre")
    np.testing.assert_array_equal(reps["embedding"].array, emb)
    np.testing.assert_array_equal(reps["data"].array, data)
    assert {row["representation"] for row in result["benchmark"].rows} == {"embedding", "data"}
    assert any(c["comparison"] == "post_minus_pre" for c in result["benchmark"].comparisons)


@pytest.mark.parametrize("no_data", ["labels_only", "dataset_none", "data_attribute_none"])
def test_pre_absent_when_dataset_has_no_data(no_data, bench_calls):
    data, emb, labels = blobs()
    if no_data == "labels_only":
        dataset, targets = LabelsOnly(labels), "labels"
    elif no_data == "dataset_none":
        dataset, targets = None, Target("cls", labels, kind="categorical")
    else:
        dataset, targets = Labelled(None, labels), "labels"
    evaluate(emb, dataset=dataset, metrics=None, targets=targets, benchmark=FAST)
    reps = reps_by_name(bench_calls[0])
    assert set(reps) == {"embedding"}
    assert reps["embedding"].stage == "post"


# --------------------------------------------------------------------------------------------
# benchmark options
# --------------------------------------------------------------------------------------------


def test_benchmark_options_reach_run_benchmark(bench_calls):
    data, emb, labels = blobs()
    options = {"readers": ("baseline", "linear"), "folds": 4, "seeds": (3, 5), "n_boot": 10,
               "n_permutations": 9, "alpha": 0.1, "margin": 0.02, "max_rows": 120}
    result = evaluate(emb, dataset=Labelled(data, labels), metrics=None, targets="labels",
                      benchmark=options)
    assert len(bench_calls) == 1
    call = bench_calls[0]
    assert {key: call[key] for key in BENCHMARK_OPTIONS if key in call} == options
    assert set(call) == {"representations", "targets", *options}
    arguments = result["benchmark"].manifest["arguments"]
    assert (arguments["folds"], arguments["seeds"], arguments["max_rows"]) == (4, [3, 5], 120)


def test_targets_without_benchmark_use_run_benchmark_defaults(bench_calls):
    data, emb, labels = blobs(n=90)
    result = evaluate(emb, dataset=Labelled(data, labels), metrics=None, targets="labels")
    assert len(bench_calls) == 1
    assert set(bench_calls[0]) == {"representations", "targets"}
    assert isinstance(result["benchmark"], BenchmarkResult)


def test_unknown_benchmark_key_names_it_and_the_allowed_keys(bench_calls):
    data, emb, labels = blobs()
    with pytest.raises(ValueError) as info:
        evaluate(emb, dataset=Labelled(data, labels), metrics=None, targets="labels",
                 benchmark={"folds": 3, "n_bootstrap": 10})
    message = str(info.value)
    assert "n_bootstrap" in message
    for key in BENCHMARK_KEYS:
        assert key in message
    assert bench_calls == []


@pytest.mark.parametrize("benchmark", [FAST, {}])
@pytest.mark.parametrize("metrics", [None, ["Trustworthiness"]])
def test_benchmark_without_targets_raises(benchmark, metrics, bench_calls):
    data, emb, _ = blobs()
    with pytest.raises(ValueError, match="targets"):
        evaluate(emb, dataset=SimpleNamespace(data=data), metrics=metrics, benchmark=benchmark)
    assert bench_calls == []


def test_benchmark_must_be_a_mapping(bench_calls):
    data, emb, labels = blobs()
    with pytest.raises((TypeError, ValueError)):
        evaluate(emb, dataset=Labelled(data, labels), metrics=None, targets="labels",
                 benchmark=[("folds", 3)])
    assert bench_calls == []


# --------------------------------------------------------------------------------------------
# "labels" without labels
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["dataset_none", "no_get_labels", "get_labels_none"])
def test_labels_missing_raise_value_error(case, bench_calls):
    data, emb, _ = blobs()
    dataset = {"dataset_none": None, "no_get_labels": SimpleNamespace(data=data),
               "get_labels_none": Labelled(data, None)}[case]
    with pytest.raises(ValueError, match="labels"):
        evaluate(emb, dataset=dataset, metrics=None, targets="labels", benchmark=FAST)
    assert bench_calls == []


# --------------------------------------------------------------------------------------------
# Row alignment and post-fit sampling
# --------------------------------------------------------------------------------------------


def test_post_fit_sampling_keeps_rows_aligned(bench_calls, metric_calls):
    data, emb, labels = blobs()
    idx = RandomSampling(seed=3, n_samples=80).get_indices(emb)
    result = evaluate(emb, dataset=Labelled(data, labels), metrics=[SPY_METRIC],
                      sampling={"embedding": RandomSampling(seed=3, n_samples=80)},
                      targets="labels", benchmark=FAST)
    assert metric_calls == [{"n_rows": 80}]
    reps = reps_by_name(bench_calls[0])
    np.testing.assert_array_equal(reps["embedding"].array, emb[idx])
    np.testing.assert_array_equal(reps["data"].array, data[idx])
    assert list(bench_calls[0]["targets"][0].values) == [str(v) for v in labels[idx]]
    assert result[SPY_METRIC] == 1.0


def test_post_fit_sampling_slices_a_full_length_target(bench_calls):
    data, emb, labels = blobs()
    idx = RandomSampling(seed=3, n_samples=80).get_indices(emb)
    evaluate(emb, dataset=Labelled(data, labels), metrics=None,
             sampling={"embedding": RandomSampling(seed=3, n_samples=80)},
             targets=[Target("x0", data[:, 0], kind="continuous")], benchmark=FAST)
    (target,) = bench_calls[0]["targets"]
    np.testing.assert_array_equal(target.values, data[idx, 0])


class DataNoneWithMetadata:
    """A dataset whose data attribute is None but whose metadata has one row per sample."""

    def __init__(self, n):
        import pandas as pd
        self.data = None
        self._latitude = pd.Series(range(n))

    @property
    def latitude(self):
        return self._latitude


@pytest.mark.parametrize("with_targets", [False, True])
def test_post_fit_sampling_with_data_none_fails_the_same_with_and_without_targets(
        with_targets, metric_calls, bench_calls):
    """Targets must not turn the no-targets crash into metrics on misaligned metadata rows."""
    data, emb, labels = blobs()
    extra = ({"targets": Target("cls", labels, kind="categorical"), "benchmark": FAST}
             if with_targets else {})
    with pytest.raises(TypeError):
        evaluate(emb, dataset=DataNoneWithMetadata(len(emb)), metrics=[SPY_METRIC],
                 sampling={"embedding": RandomSampling(seed=3, n_samples=80)}, **extra)
    assert metric_calls == []
    assert bench_calls == []


def test_target_row_count_mismatch_raises(bench_calls):
    data, emb, labels = blobs()
    with pytest.raises(ValueError):
        evaluate(emb, dataset=SimpleNamespace(data=data), metrics=None,
                 targets=Target("cls", labels[:-1], kind="categorical"), benchmark=FAST)
    assert bench_calls == []


def test_data_row_count_mismatch_raises(bench_calls):
    data, emb, labels = blobs()
    with pytest.raises(ValueError):
        evaluate(emb[:-1], dataset=Labelled(data, labels[:-1]), metrics=None,
                 targets=Target("cls", labels[:-1], kind="categorical"), benchmark=FAST)
    assert bench_calls == []


# --------------------------------------------------------------------------------------------
# targets and benchmark never reach a metric
# --------------------------------------------------------------------------------------------


def test_targets_and_benchmark_never_reach_metric_kwargs(metric_calls, bench_calls):
    data, emb, labels = blobs()
    result = evaluate(emb, dataset=Labelled(data, labels), metrics=[SPY_METRIC], n_neighbors=7,
                      targets="labels", benchmark=FAST)
    assert metric_calls == [{"n_rows": 150, "n_neighbors": 7}]
    assert set(result) == {SPY_METRIC, "benchmark"}
    assert len(bench_calls) == 1


def test_alias_with_targets(metric_calls, bench_calls):
    data, emb, labels = blobs()
    before = evaluate_metrics(emb, dataset=Labelled(data, labels), metrics=[SPY_METRIC],
                              n_neighbors=7)
    result = evaluate_metrics(emb, dataset=Labelled(data, labels), metrics=[SPY_METRIC],
                              n_neighbors=7, targets="labels", benchmark=FAST)
    assert {k: v for k, v in result.items() if k != "benchmark"} == before
    assert isinstance(result["benchmark"], BenchmarkResult)
    assert metric_calls == [{"n_rows": 150, "n_neighbors": 7}] * 2
    assert len(bench_calls) == 1
    with pytest.raises(ValueError):
        evaluate_metrics(emb, metrics=[SPY_METRIC], benchmark=FAST)
