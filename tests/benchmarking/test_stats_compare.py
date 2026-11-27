"""Red tests of G5d (the benchmarking plan, section 17): model_minus_baseline,
model_minus_model, merge_scores and the refusals."""
import numpy as np
import pytest

from manylatents.benchmarking.inputs import Representation, rng_for
from manylatents.benchmarking.measures import balanced_accuracy
from manylatents.benchmarking.producers import GivenPredictions, ReaderProducer
from manylatents.benchmarking.resample import draw_bootstrap, resampled
from manylatents.benchmarking.scores import score
from manylatents.benchmarking.splits import external_split, make_splits
from manylatents.benchmarking.stats import Primary, merge_scores, summarize
from manylatents.benchmarking.tasks import Task

from .conftest import make_blobs

LABELS = np.array(["a", "b", "c"], dtype=object)


def _flip(codes, fraction, rng):
    out = codes.copy()
    chosen = rng.choice(len(codes), size=int(round(fraction * len(codes))), replace=False)
    out[chosen] = (out[chosen] + rng.integers(1, 3, size=len(chosen))) % 3
    return out


def _models():
    rng = np.random.default_rng(0)
    truth = rng.permutation(np.arange(300) % 3)
    good = _flip(truth, 0.15, rng)
    worse = _flip(good, 0.10, rng)
    noise = rng.integers(0, 3, size=300)
    task = Task("y", [f"i{i}" for i in range(300)], LABELS[truth], "categorical")
    return task, {"good": good, "worse": worse, "noise": noise}


def _given_table(task, models, split=None):
    split = split or external_split(task)
    preds = [GivenPredictions(name, dict(zip(task.item_ids, LABELS[codes], strict=True)))
             .produce(task, split) for name, codes in models.items()]
    return score(task, split, preds, ["balanced_accuracy"])


def _comparisons(result, kind):
    return [c for c in result.comparisons if c["comparison"] == kind]


def test_model_minus_model_has_a_paired_interval():
    task, models = _models()
    models = {k: models[k] for k in ("good", "worse")}
    n_boot = 1000
    result = summarize(_given_table(task, models), primary=Primary("balanced_accuracy"),
                       n_boot=n_boot, n_permutations=0, comparisons=("model_minus_model",))
    pair = [c for c in _comparisons(result, "model_minus_model")
            if (c["producer_a"], c["producer_b"]) == ("good", "worse")]
    assert len(pair) == 1
    pair = pair[0]
    assert pair["difference"] > 0 and pair["ci_low"] > 0
    truth = np.unique(task.truth, return_inverse=True)[1]
    first = draw_bootstrap(300, None, n_boot, rng_for(0, task.name, 0))
    second = draw_bootstrap(300, None, n_boot, rng_for(0, task.name, 2))
    stats_a = resampled(lambda idx: balanced_accuracy(truth[idx], models["good"][idx]), first)
    stats_b = resampled(lambda idx: balanced_accuracy(truth[idx], models["worse"][idx]), second)
    low, high = np.percentile(stats_a - stats_b, [2.5, 97.5])
    assert pair["ci_high"] - pair["ci_low"] < high - low


def test_model_minus_baseline_rules():
    task, models = _models()
    table = _given_table(task, models)
    kwargs = {"primary": Primary("balanced_accuracy"), "n_boot": 50, "n_permutations": 0}
    result = summarize(table, baseline="noise", **kwargs)
    against = _comparisons(result, "model_minus_baseline")
    assert sorted(c["producer_a"] for c in against) == ["good", "worse"]
    assert {c["producer_b"] for c in against} == {"noise"}
    assert _comparisons(summarize(table, **kwargs), "model_minus_baseline") == []
    with pytest.raises(ValueError, match="model_minus_baseline needs a baseline"):
        summarize(table, comparisons=("model_minus_baseline",), **kwargs)
    with pytest.raises(ValueError):
        summarize(table, baseline="no_such_model", **kwargs)


def _reader_table(readers=("knn",), reps=None, n=150):
    X, y = make_blobs(n=n, n_classes=3, dim=6, seed=0)
    task = Task("y", [str(i) for i in range(n)], y, "categorical")
    split = make_splits(task, folds=3)
    reps = reps or [Representation("data", X, stage="pre"),
                    Representation("l1", X[:, :3], stage="post"),
                    Representation("l2", X[:, 3:], stage="post")]
    preds = [ReaderProducer(rep, reader).produce(task, split)
             for rep in reps for reader in readers]
    return score(task, split, preds, ["balanced_accuracy"]), X, task, split


def test_model_minus_model_pairs_one_stage_and_one_reader():
    X, y = make_blobs(n=150, n_classes=3, dim=6, seed=0)
    task = Task("y", [str(i) for i in range(150)], y, "categorical")
    split = make_splits(task, folds=3)
    producers = [ReaderProducer(Representation("data", X, stage="pre"), "knn"),
                 ReaderProducer(Representation("l1", X[:, :3], stage="post"), "knn"),
                 ReaderProducer(Representation("l2", X[:, 3:], stage="post"), "knn"),
                 ReaderProducer(Representation("l1", X[:, :3], stage="post"), "linear")]
    table = score(task, split, [p.produce(task, split) for p in producers],
                  ["balanced_accuracy"])
    result = summarize(table, primary=Primary("balanced_accuracy", reader="knn"), n_boot=0,
                       n_permutations=0, comparisons=("model_minus_model",))
    pairs = {(c["producer_a"], c["producer_b"]) for c in _comparisons(result,
                                                                       "model_minus_model")}
    assert pairs == {("l1/knn", "l2/knn")}


def test_reader_minus_baseline_skips_without_a_baseline_reader():
    table, *_ = _reader_table(readers=("knn", "linear"))
    result = summarize(table, primary=Primary("balanced_accuracy", reader="knn"), n_boot=0,
                       n_permutations=0, comparisons=("post_minus_pre", "reader_minus_baseline"))
    assert _comparisons(result, "reader_minus_baseline") == []
    assert len(_comparisons(result, "post_minus_pre")) == 4


def _job(embedding_seed, *, folds=3, truth_shift=False, task_name="v", pre_shift=0.0):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    truth = X[:, 0] + 0.3 * rng.normal(size=120)
    if truth_shift:
        truth = truth.copy()
        truth[0] += 1.0
    task = Task(task_name, [str(i) for i in range(120)], truth, "continuous")
    split = make_splits(task, folds=folds)
    embedding = X[:, :2] + 0.1 * np.random.default_rng(embedding_seed).normal(size=(120, 2))
    pre = X.copy()
    pre[:, 1] += pre_shift * np.random.default_rng(9).normal(size=120)
    reps = [Representation("data", pre, stage="pre"),
            Representation("embedding", embedding, stage="post")]
    preds = [ReaderProducer(rep, "knn").produce(task, split) for rep in reps]
    return score(task, split, preds, ["spearman"])


def test_merge_refuses_another_protocol():
    with pytest.raises(ValueError, match="split_id"):
        merge_scores({"a": _job(1), "b": _job(2, folds=4)})
    with pytest.raises(ValueError, match="protocol_id"):
        merge_scores({"a": _job(1), "b": _job(2, truth_shift=True)})
    with pytest.raises(ValueError, match="tasks"):
        merge_scores({"a": _job(1), "b": _job(2, task_name="w")})


def test_merge_renames_post_and_keeps_pre_once():
    merged = merge_scores({"a": _job(1), "b": _job(2)})
    assert {model for _, model in merged.predictions} == {"data/knn", "a:embedding/knn",
                                                          "b:embedding/knn"}
    assert set(merged.rows["model"]) == {"data/knn", "a:embedding/knn", "b:embedding/knn"}
    fields = merged.predictions[("v", "a:embedding/knn")].meta["row_fields"]
    assert fields["representation"] == "a:embedding"
    assert merged.producers == {}


def test_merge_refuses_a_different_pre():
    with pytest.raises(ValueError, match="data/knn"):
        merge_scores({"a": _job(1), "b": _job(2, pre_shift=3.0)})


def test_merged_rows_equal_each_jobs_rows():
    jobs = {"a": _job(1), "b": _job(2)}
    kwargs = {"primary": Primary("spearman", reader="knn"), "n_boot": 200,
              "n_permutations": 19}
    merged = summarize(merge_scores(jobs), **kwargs)
    fields = ("value", "ci_low", "ci_high", "p_value", "decision")
    by_producer = {r["producer"]: r for r in merged.rows}
    for label, table in jobs.items():
        own = {r["producer"]: r for r in summarize(table, **kwargs).rows}
        for name, prefixed in (("embedding/knn", f"{label}:embedding/knn"),
                               ("data/knn", "data/knn")):
            assert ({f: by_producer[prefixed][f] for f in fields}
                    == {f: own[name][f] for f in fields}), (label, name)
