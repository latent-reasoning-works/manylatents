"""Tests for added set measures and their use by the existing statistics."""
from functools import partial
from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    normalized_mutual_info_score,
    roc_auc_score,
)

from manylatents.benchmarking.inputs import Representation, rng_for
from manylatents.benchmarking.measures import (
    EXTENDED_MEASURES,
    MEASURES,
    adjusted_rand_index,
    auroc,
    average_precision,
    chance_half,
    chance_none,
    chance_positive_rate,
    chance_zero,
    get_measure,
    list_measures,
    normalized_mutual_information,
    pearson,
    register_measure,
    top_k_concordance,
    top_k_concordance_measure,
)
from manylatents.benchmarking.producers import GivenPredictions, ReaderProducer
from manylatents.benchmarking.resample import draw_bootstrap, percentile_interval, resampled
from manylatents.benchmarking.scores import ScoreTable, score
from manylatents.benchmarking.splits import external_split, holdout_split
from manylatents.benchmarking.stats import Primary, summarize
from manylatents.benchmarking.tasks import Task
from manylatents.utils.exceptions import MeasurementUnavailable


def test_pearson_matches_scipy():
    rng = np.random.default_rng(2)
    truth = rng.normal(size=100)
    prediction = 0.6 * truth + rng.normal(size=100)
    value = pearson(truth, prediction)
    assert type(value) is float
    assert value == pytest.approx(pearsonr(truth, prediction)[0], abs=1e-12)
    for first, second in ((truth, np.ones(100)), (np.ones(100), prediction)):
        with pytest.raises(MeasurementUnavailable, match="constant"):
            pearson(first, second)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("fn, reference", [
    (auroc, roc_auc_score), (average_precision, average_precision_score),
])
def test_binary_ranking_matches_sklearn(fn, reference, tied):
    rng = np.random.default_rng(3)
    truth = rng.integers(0, 2, size=200).astype(float)
    prediction = rng.integers(0, 4, size=200) if tied else rng.normal(size=200)
    value = fn(truth, prediction)
    assert type(value) is float
    assert value == pytest.approx(reference(truth, prediction), abs=1e-12)
    assert fn(truth, np.zeros(200)) == pytest.approx(
        reference(truth, np.zeros(200)), abs=1e-12,
    )


@pytest.mark.parametrize("fn", [auroc, average_precision])
def test_binary_ranking_refuses_invalid_truth(fn):
    with pytest.raises(MeasurementUnavailable, match="the truth must hold only 0 and 1"):
        fn([0.0, 1.0, 2.0], [0.1, 0.4, 0.7])
    for label in (0.0, 1.0):
        with pytest.raises(MeasurementUnavailable, match="the truth holds one class"):
            fn(np.full(3, label), [0.1, 0.4, 0.7])


def test_auroc_of_binary_calls_equals_balanced_accuracy():
    rng = np.random.default_rng(4)
    truth = rng.integers(0, 2, size=200).astype(float)
    prediction = rng.integers(0, 2, size=200).astype(float)
    assert auroc(truth, prediction) == pytest.approx(
        balanced_accuracy_score(truth, prediction), abs=1e-12,
    )


def test_ranking_chance_levels():
    truth = np.array([0.0, 0.0, 1.0, 0.0, 1.0])
    assert chance_half(truth) == 0.5
    assert type(chance_half(truth)) is float
    assert chance_positive_rate(truth) == pytest.approx(2 / 5, abs=1e-12)
    assert type(chance_positive_rate(truth)) is float


@pytest.mark.parametrize("fn, reference", [
    (adjusted_rand_index, adjusted_rand_score),
    (normalized_mutual_information,
     partial(normalized_mutual_info_score, average_method="arithmetic")),
])
def test_partition_measures_match_sklearn(fn, reference):
    rng = np.random.default_rng(5)
    truth = rng.integers(0, 4, size=200)
    prediction = np.where(rng.random(200) < 0.8, truth, rng.integers(0, 4, size=200))
    value = fn(truth, prediction)
    assert type(value) is float
    assert value == pytest.approx(reference(truth, prediction), abs=1e-12)
    renamed = np.array([19, 8, 32, 5])[prediction]
    assert fn(truth, renamed) == pytest.approx(value, abs=1e-12)
    assert fn(truth, truth + 4) == pytest.approx(1.0, abs=1e-12)
    assert fn(truth, np.zeros(200, dtype=int)) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(MeasurementUnavailable, match="the truth holds one class"):
        fn(np.zeros(200, dtype=int), prediction)


def test_top_k_concordance_examples_and_ties():
    truth = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    prediction = np.array([5.0, 3.0, 6.0, 4.0, 2.0, 1.0])
    assert type(top_k_concordance(truth, prediction, k=3)) is float
    assert top_k_concordance(truth, truth, k=3) == 1.0
    # Top sets intersect in 0, 1, and 2 items, so the numerator is 3.
    assert top_k_concordance(truth, prediction, k=3) == pytest.approx(3 / 6, abs=1e-12)
    assert top_k_concordance(truth, prediction, k=20) == pytest.approx(18 / 21, abs=1e-12)
    assert top_k_concordance(truth, prediction, k=20) == top_k_concordance(
        truth, prediction, k=6,
    )
    assert top_k_concordance([1, 1, 0], [0, 1, 1], k=2) == pytest.approx(1 / 3)
    assert top_k_concordance([1, 1, 0], [1, 1, 0], k=2) == pytest.approx(5 / 6)
    assert top_k_concordance([1, 1, 0], [1, 0, 1], k=2) == pytest.approx(1 / 2)
    with pytest.raises(MeasurementUnavailable):
        top_k_concordance([1.0], [1.0], k=1)


def _prefix_concordance(truth_order, prediction_order, k):
    """Count prefix intersections directly for two item orders."""
    cutoff = min(k, len(truth_order))
    total = sum(len(set(truth_order[:j]) & set(prediction_order[:j]))
                for j in range(1, cutoff + 1))
    return total / (cutoff * (cutoff + 1) / 2)


@pytest.mark.parametrize("n_items,k", [(2, 1), (6, 3), (17, 8), (30, 50), (300, 50)])
@pytest.mark.parametrize("shuffled", [False, True])
def test_constant_top_k_concordance_equals_chance(n_items, k, shuffled):
    truth = np.arange(n_items, 0, -1, dtype=float)
    if shuffled:
        truth = np.random.default_rng(40).permutation(truth)
    expected = (2 * min(k, n_items) + 1) / (3 * n_items)
    assert top_k_concordance(truth, np.ones(n_items), k=k) == pytest.approx(
        expected, rel=0, abs=1e-12,
    )


def test_top_k_concordance_matches_untied_prefix_counts():
    rng = np.random.default_rng(41)
    for _ in range(500):
        n_items = int(rng.integers(2, 50))
        truth, prediction = rng.normal(size=(2, n_items))
        k = int(rng.integers(1, n_items + 10))
        expected = _prefix_concordance(np.argsort(-truth), np.argsort(-prediction), k)
        assert top_k_concordance(truth, prediction, k=k) == expected


@pytest.mark.parametrize("k", [1, 2, 4, 6, 9])
def test_top_k_concordance_averages_all_orders_of_tied_blocks(k):
    truth = np.array([6, 3, 5, 2, 4, 1])
    prediction = np.array([2, 1, 2, 1, 2, 1])
    orders = [first + second for first, second in product(
        permutations([0, 2, 4]), permutations([1, 3, 5]),
    )]
    expected = np.mean([
        _prefix_concordance(np.argsort(-truth), order, k) for order in orders
    ])
    assert top_k_concordance(truth, prediction, k=k) == pytest.approx(
        expected, rel=0, abs=1e-12,
    )


def test_top_k_concordance_preserves_item_permutations_and_increasing_transforms():
    rng = np.random.default_rng(42)
    truth = np.arange(40.0)
    prediction = rng.integers(0, 4, size=40)
    expected = top_k_concordance(truth, prediction, k=12)
    for _ in range(20):
        order = rng.permutation(40)
        assert top_k_concordance(truth[order], prediction[order], k=12) == pytest.approx(
            expected, rel=0, abs=1e-12,
        )
    assert top_k_concordance(truth, np.exp(prediction), k=12) == expected


def test_top_k_concordance_constant_prediction_is_not_above_null():
    rng = np.random.default_rng(43)
    truth = np.r_[rng.uniform(2, 3, 40), rng.uniform(0, 1, 260)]
    task = Task("ordered_evidence", [f"i{i}" for i in range(300)], truth, "continuous")
    measure = top_k_concordance_measure(50)
    table = score(task, external_split(task), [
        _given(task, "constant", np.ones(300)),
        _given(task, "informative", truth + rng.normal(scale=0.01, size=300)),
    ], [measure])
    result = summarize(table, primary=Primary("top_50_concordance"),
                       n_boot=200, n_permutations=99)
    rows = {row["producer"]: row for row in result.rows}
    assert rows["constant"]["value"] == pytest.approx(rows["constant"]["chance"], abs=1e-12)
    assert rows["constant"]["p_value"] == 1.0
    assert rows["constant"]["decision"] == "not_above_null"
    assert rows["informative"]["decision"] == "above_null"


def test_top_k_factory_name_resolves_on_demand(monkeypatch):
    monkeypatch.delitem(EXTENDED_MEASURES, "top_7_concordance", raising=False)
    assert "top_7_concordance" not in list_measures()
    measure = get_measure("top_7_concordance")
    assert measure is top_k_concordance_measure(7)
    assert "top_7_concordance" in list_measures()


@pytest.mark.parametrize("name", [
    "top_0_concordance", "top_07_concordance", "top_k_concordance",
])
def test_invalid_top_k_factory_names_remain_unknown(name):
    with pytest.raises(KeyError, match="unknown measure"):
        get_measure(name)


def test_top_k_table_resolves_factory_name_after_registry_removal(tmp_path, monkeypatch):
    task, informative, _ = _ranking_task()
    measure = top_k_concordance_measure(7)
    table = score(task, external_split(task), [_given(task, "informative", informative)],
                  [measure])
    table.write(tmp_path / "scores")
    monkeypatch.delitem(EXTENDED_MEASURES, measure.name)
    restored = ScoreTable.read(tmp_path / "scores")
    assert restored.measures[measure.name] is top_k_concordance_measure(7)
    pd.testing.assert_frame_equal(restored.rows, table.rows, check_dtype=False)


@pytest.mark.parametrize("k", [0, -1, 1.5, "2", True, np.bool_(True)])
def test_top_k_concordance_refuses_invalid_k(k):
    with pytest.raises(ValueError):
        top_k_concordance([1.0, 2.0], [2.0, 1.0], k=k)
    with pytest.raises(ValueError):
        top_k_concordance_measure(k)


def test_top_k_concordance_random_chance():
    rng = np.random.default_rng(6)
    truth = rng.normal(size=40)
    values = [top_k_concordance(truth, rng.permutation(truth), k=10) for _ in range(2000)]
    assert np.mean(values) == pytest.approx(21 / 120, abs=0.02)


def test_top_k_concordance_factory_is_idempotent(monkeypatch):
    monkeypatch.setattr(
        "manylatents.benchmarking.measures.EXTENDED_MEASURES", dict(EXTENDED_MEASURES),
    )
    measure = top_k_concordance_measure(10)
    assert measure is top_k_concordance_measure(np.int64(10))
    assert measure.name == "top_10_concordance"
    assert get_measure(measure.name) is measure
    assert measure.name in list_measures()
    assert measure.level == "set" and measure.aggregate is None
    assert measure.higher_is_better is True
    assert measure.kinds == frozenset({"continuous"})
    assert measure.fn([1, 2, 3], [1, 2, 3]) == 1.0
    assert measure.chance(np.arange(40)) == pytest.approx(21 / 120, abs=1e-12)
    assert measure.chance(np.arange(3)) == pytest.approx(7 / 9, abs=1e-12)
    with pytest.raises(ValueError):
        register_measure(measure)


def test_extended_registry_preserves_original_measures():
    assert list(MEASURES) == ["balanced_accuracy", "macro_f1", "spearman", "r2"]
    expected = {
        "pearson": (pearson, "continuous", chance_zero),
        "auroc": (auroc, "continuous", chance_half),
        "average_precision": (average_precision, "continuous", chance_positive_rate),
        "adjusted_rand_index": (adjusted_rand_index, "categorical", chance_zero),
        "normalized_mutual_information": (
            normalized_mutual_information, "categorical", chance_none,
        ),
    }
    assert expected.keys() <= EXTENDED_MEASURES.keys()
    assert expected.keys() <= set(list_measures())
    assert list_measures() == sorted(list_measures())
    for name, (fn, kind, chance) in expected.items():
        measure = get_measure(name)
        assert measure is EXTENDED_MEASURES[name]
        assert measure.fn is fn and measure.chance is chance
        assert measure.kinds == frozenset({kind})
        assert measure.level == "set" and measure.higher_is_better is True
        assert measure.aggregate is None and measure.missing_value is None
        with pytest.raises(ValueError):
            register_measure(measure)


@pytest.mark.parametrize("fn", [
    pearson, auroc, average_precision, adjusted_rand_index, normalized_mutual_information,
    partial(top_k_concordance, k=2),
])
def test_added_measures_validate_pairs(fn):
    with pytest.raises(ValueError):
        fn([0, 1], [0])
    with pytest.raises(ValueError):
        fn([[0, 1]], [[0, 1]])
    with pytest.raises(MeasurementUnavailable):
        fn(np.array([], dtype=int), np.array([], dtype=int))


@pytest.mark.parametrize("fn", [pearson, auroc, average_precision,
                                   partial(top_k_concordance, k=2)])
def test_continuous_measures_refuse_non_finite_values(fn):
    with pytest.raises(MeasurementUnavailable):
        fn([0.0, 1.0], [0.0, np.inf])
    with pytest.raises(MeasurementUnavailable):
        fn([np.nan, 1.0], [0.0, 1.0])


def _ranking_task():
    rng = np.random.default_rng(7)
    truth = (rng.permutation(np.arange(300)) < 60).astype(float)
    task = Task("doublet", [f"i{i}" for i in range(300)], truth, "continuous")
    return task, truth + rng.normal(scale=0.2, size=300), rng.normal(size=300)


def _given(task, name, values):
    producer = GivenPredictions(name, dict(zip(task.item_ids, values, strict=True)))
    return producer.produce(task, external_split(task))


def test_ranking_statistics_and_baseline():
    task, informative, noise = _ranking_task()
    table = score(task, external_split(task), [
        _given(task, "informative", informative), _given(task, "noise", noise),
    ], ["auroc", "average_precision"])
    result = summarize(table, primary=Primary("auroc"), n_boot=200,
                       n_permutations=99, baseline="noise")
    primary = {row["producer"]: row for row in result.rows if row["primary"]}
    assert primary["informative"]["decision"] == "above_null"
    assert primary["noise"]["decision"] == "not_above_null"
    for row in primary.values():
        assert row["chance"] == 0.5
        assert row["null_kind"] == "fixed_predictions"
        assert row["null_unit"] == "rows"
    for row in result.rows:
        prediction = informative if row["producer"] == "informative" else noise
        assert row["value"] == pytest.approx(
            get_measure(row["measure"]).fn(task.truth, prediction), abs=1e-12,
        )
        if row["measure"] == "average_precision":
            assert row["chance"] == pytest.approx(np.mean(task.truth), abs=1e-12)
            assert row["decision"] == "reported"
            assert row["null_kind"] is None and row["p_value"] is None
    comparison = next(row for row in result.comparisons
                      if row["comparison"] == "model_minus_baseline"
                      and row["measure"] == "auroc")
    assert comparison["ci_low"] > 0


def test_ranking_reader_uses_refit_null():
    task, _, _ = _ranking_task()
    rng = np.random.default_rng(8)
    features = 5 * task.truth[:, None] + rng.normal(scale=0.2, size=(300, 3))
    split = holdout_split(task, task.item_ids[::2])
    producer = ReaderProducer(Representation("x", features, stage="pre"), "knn")
    table = score(task, split, [producer.produce(task, split)], ["auroc"])
    table.producers[producer.name] = producer
    result = summarize(table, primary=Primary("auroc", reader="knn"),
                       n_boot=200, n_permutations=99)
    row, = result.rows
    assert row["null_kind"] == "refit"
    assert row["decision"] == "above_null"
    assert row["value"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("source", ["provided", "derived"])
def test_partition_statistics_with_unseen_cluster_names(source):
    rng = np.random.default_rng(9)
    truth = rng.permutation(np.arange(300) % 4)
    prediction = truth.copy()
    prediction[:20] = rng.integers(0, 4, size=20)
    names = np.array(["k0", "k1", "k2", "k3"])
    task = Task("clustering", [f"i{i}" for i in range(300)], truth, "categorical",
                source=source)
    table = score(task, external_split(task), [
        _given(task, "matching", names[prediction]),
        _given(task, "shuffled", names[rng.permutation(prediction)]),
    ], ["adjusted_rand_index"])
    result = summarize(table, primary=Primary("adjusted_rand_index"),
                       n_boot=200, n_permutations=99)
    rows = {row["producer"]: row for row in result.rows}
    assert rows["matching"]["value"] > 0.8
    assert abs(rows["shuffled"]["value"]) < 0.05
    assert rows["matching"]["decision"] == (
        "descriptive" if source == "derived" else "above_null"
    )
    assert rows["shuffled"]["decision"] == (
        "descriptive" if source == "derived" else "not_above_null"
    )


def test_auroc_score_table_round_trip(tmp_path):
    task, informative, _ = _ranking_task()
    table = score(task, external_split(task), [_given(task, "informative", informative)],
                  ["auroc"])
    table.write(tmp_path / "scores")
    restored = ScoreTable.read(tmp_path / "scores")
    assert restored.measures["auroc"].fn is auroc
    assert restored.protocol_id == table.protocol_id
    pd.testing.assert_frame_equal(restored.rows, table.rows, check_dtype=False)
    result = summarize(restored, primary=Primary("auroc"), n_boot=0, n_permutations=0)
    assert result.rows[0]["value"] == pytest.approx(auroc(task.truth, informative), abs=1e-12)


@pytest.mark.parametrize("name", ["auroc", "average_precision"])
def test_one_positive_keeps_value_without_interval(name):
    truth = np.zeros(40)
    truth[0] = 1.0
    task = Task("rare", [f"i{i}" for i in range(40)], truth, "continuous")
    table = score(task, external_split(task), [_given(task, "matching", truth)], [name])
    result = summarize(table, primary=Primary(name), n_boot=200, n_permutations=0)
    row, = result.rows
    assert row["status"] == "ok" and row["value"] == 1.0
    assert row["ci_low"] is None and row["ci_high"] is None
    assert "unavailable" in row["interval_note"]
    assert "the truth holds one class" in row["interval_note"]


@pytest.mark.parametrize("grouped", [False, True])
def test_ranking_interval_uses_paired_task_resamples(grouped):
    task, informative, _ = _ranking_task()
    groups = np.repeat(np.arange(15), 20) if grouped else None
    task = Task(task.name, task.item_ids, task.truth, task.kind, groups=groups)
    split = external_split(task)
    table = score(task, split, [_given(task, "informative", informative)], ["auroc"])
    result = summarize(table, primary=Primary("auroc"), n_boot=200, n_permutations=0)
    draws = draw_bootstrap(300, split.design.groups, 200, rng_for(0, task.name, 0))
    values = resampled(lambda idx: auroc(task.truth[idx], informative[idx]), draws)
    low, high, _ = percentile_interval(values)
    row, = result.rows
    assert row["ci_low"] == pytest.approx(low, abs=1e-12)
    assert row["ci_high"] == pytest.approx(high, abs=1e-12)


@pytest.mark.parametrize("name", ["auroc", "average_precision"])
def test_non_binary_task_gives_unavailable_row(name):
    task = Task("continuous", [f"i{i}" for i in range(40)], np.arange(40.0), "continuous")
    table = score(task, external_split(task), [_given(task, "matching", task.truth)], [name])
    result = summarize(table, primary=Primary(name), n_boot=200, n_permutations=99)
    row, = result.rows
    assert row["status"] == "unavailable"
    assert row["value"] is None
    assert row["note"].startswith("the truth must hold only 0 and 1")
