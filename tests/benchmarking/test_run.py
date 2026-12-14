"""End-to-end tests of run_benchmark: rows, the null, the decisions, the manifest, the arguments.

Two tests use the next-seed rule of the plan: if an assertion that can fail for one seed fails,
change the data seed to the next integer and run the test once more (one retry at most). Their
seeds are NOISE_DATA_SEED and GROUP_LEAK_DATA_SEED.
"""
import hashlib
import json
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from manylatents.benchmarking.inputs import Representation, Target, subsample_rows
from manylatents.benchmarking.result import ROW_FIELDS
from manylatents.benchmarking.run import run_benchmark

RUN = dict(n_boot=200, n_permutations=99)
NOISE_DATA_SEED = 1
GROUP_LEAK_DATA_SEED = 0


def _rows(result, **match):
    return [r for r in result.rows if all(r[k] == v for k, v in match.items())]


def _one(result, **match):
    hits = _rows(result, **match)
    assert len(hits) == 1, f"{len(hits)} rows match {match}"
    return hits[0]


def _primary(result, representation, target):
    return _one(result, representation=representation, target=target, primary=True)


def _is_hex(text, length):
    return isinstance(text, str) and len(text) == length and all(
        c in "0123456789abcdef" for c in text)


def _labels(prefix, codes):
    return np.array([f"{prefix}{c}" for c in codes], dtype=object)


def _data(X):
    return [Representation("data", X, stage="pre")]


def test_planted_signal_is_above_null(synth):
    X, y = synth.blobs(n=600, n_classes=3)
    result = run_benchmark(_data(X), [Target("y", y, kind="categorical")], **RUN)
    row = _one(result, representation="data", target="y", reader="knn",
               measure="balanced_accuracy")
    assert row["primary"] is True
    assert row["status"] == "ok"
    assert row["higher_is_better"] is True
    assert row["chance"] == pytest.approx(1 / 3)
    assert row["value"] > row["chance"]
    assert row["ci_low"] > 1 / 3
    assert row["null_unit"] == "rows"
    assert row["exact"] is False
    assert row["n_permutations"] == 99
    assert row["p_value"] == pytest.approx(0.01)
    assert row["decision"] == "above_null"


def test_noise_is_at_chance_and_not_above_null(synth):
    _, y = synth.blobs(n=600)
    X = synth.noise(n=600, dim=10, seed=NOISE_DATA_SEED)
    result = run_benchmark(_data(X), [Target("y", y, kind="categorical")], **RUN)
    row = _primary(result, "data", "y")
    assert row["ci_low"] <= 1 / 3 <= row["ci_high"]
    assert row["decision"] == "not_above_null"


def test_group_identity_does_not_leak_into_the_held_out_score():
    rng = np.random.default_rng(GROUP_LEAK_DATA_SEED)
    group_of_row = np.repeat(np.arange(12), 30)
    centroids = rng.normal(size=(12, 8))
    X = centroids[group_of_row] + 0.05 * rng.normal(size=(360, 8))
    classes = rng.permutation(np.arange(12) % 2)
    y = _labels("c", classes[group_of_row])
    groups = _labels("g", group_of_row)
    grouped = run_benchmark(_data(X), [Target("y", y, kind="categorical", groups=groups)],
                            readers=("knn",), **RUN)
    plain = run_benchmark(_data(X), [Target("y", y, kind="categorical")],
                          readers=("knn",), **RUN)
    assert _primary(grouped, "data", "y")["value"] < 0.8
    assert _primary(plain, "data", "y")["value"] > 0.95


def test_fewer_than_three_groups_is_unavailable(synth):
    X, y = synth.blobs(n=600)
    targets = [Target("grouped", y, kind="categorical", groups=synth.groups(600, 2)),
               Target("plain", y, kind="categorical")]
    result = run_benchmark(_data(X), targets, **RUN)
    grouped = _rows(result, target="grouped")
    assert len(grouped) == 6
    for row in grouped:
        assert row["status"] == "unavailable"
        assert row["note"] == "fewer than 3 groups (2)"
    assert _primary(result, "data", "grouped")["decision"] == "not_decidable"
    plain = _rows(result, target="plain")
    assert len(plain) == 6
    assert all(row["status"] == "ok" for row in plain)


def test_class_in_one_group_is_unreachable(synth):
    X, y = synth.blobs(n=600)
    others = synth.groups(600, 9)
    groups = np.array(["g0" if label == "c2" else f"g{int(g[1:]) + 1}"
                       for label, g in zip(y, others, strict=True)], dtype=object)
    result = run_benchmark(_data(X), [Target("y", y, kind="categorical", groups=groups)],
                           **RUN)
    n_c2 = int((y == "c2").sum())
    for row in _rows(result, target="y"):
        assert "c2" in json.loads(row["unreachable_classes"])
        assert row["groups_per_class_min"] == 1
        assert row["n_rows_unreachable"] >= n_c2


def test_six_groups_exact_null_is_not_decidable(synth):
    X, y, groups = synth.grouped_classes(n_groups=6, rows_per_group=40)
    result = run_benchmark(_data(X), [Target("y", y, kind="categorical", groups=groups)],
                           **RUN)
    row = _primary(result, "data", "y")
    assert row["null_unit"] == "groups"
    assert row["exact"] is True
    assert row["n_permutations"] == 19
    assert row["min_attainable_p"] == pytest.approx(0.1)
    assert row["p_value"] >= 0.1 - 1e-9
    assert row["decision"] == "not_decidable"
    assert "few_groups" in row["interval_note"]
    assert row["null_note"] is None


def test_unequal_group_sizes_are_noted_in_the_row():
    rng = np.random.default_rng(0)
    group_of_row = np.repeat(np.arange(6), [30, 40, 50, 60, 70, 80])
    codes = group_of_row % 2
    X = rng.normal(size=(330, 8)) + 3.0 * codes[:, None]
    target = Target("y", _labels("c", codes), kind="categorical",
                    groups=_labels("g", group_of_row))
    row = _primary(run_benchmark(_data(X), [target], **RUN), "data", "y")
    assert row["null_unit"] == "groups"
    assert row["null_note"] == "group_sizes_unequal"


def test_six_groups_in_three_classes_ties_raise_the_min_p(synth):
    X, y, groups = synth.grouped_classes(n_groups=6, n_classes=3)
    result = run_benchmark(_data(X), [Target("y", y, kind="categorical", groups=groups)],
                           **RUN)
    row = _primary(result, "data", "y")
    assert row["exact"] is True
    assert row["n_permutations"] == 89
    assert row["min_attainable_p"] >= 6 / 90 - 1e-9
    assert row["decision"] == "not_decidable"


def test_planted_batch_is_not_below_margin():
    rng = np.random.default_rng(0)
    codes = rng.permutation(np.arange(2000) % 2)
    X = rng.normal(size=(2000, 8)) + 2.0 * codes[:, None]
    target = Target("batch", _labels("b", codes), kind="categorical", role="nuisance")
    result = run_benchmark(_data(X), [target], **RUN)
    row = _primary(result, "data", "batch")
    assert row["higher_is_better"] is False
    assert all(r["higher_is_better"] is False for r in result.rows)
    assert row["decision"] == "not_below_margin"


def test_mixed_batch_is_below_margin():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8))
    codes = rng.permutation(np.arange(2000) % 2)
    target = Target("batch", _labels("b", codes), kind="categorical", role="nuisance")
    result = run_benchmark(_data(X), [target], **RUN)
    assert _primary(result, "data", "batch")["decision"] == "below_margin"


def test_nuisance_decision_uses_the_upper_bound():
    # A weak batch near the margin: the lower bound is within the margin and the upper bound is
    # not, so only the 97.5th percentile gives not_below_margin.
    rng = np.random.default_rng(0)
    codes = rng.permutation(np.arange(300) % 2)
    X = rng.normal(size=(300, 8)) + 0.3 * codes[:, None]
    target = Target("batch", _labels("b", codes), kind="categorical", role="nuisance")
    result = run_benchmark(_data(X), [target], readers=("knn",), n_boot=300, n_permutations=99)
    row = _primary(result, "data", "batch")
    reference = min(row["null_mean"], row["chance"])
    assert row["ci_low"] - reference < row["margin"] <= row["ci_high"] - reference
    assert row["decision"] == "not_below_margin"


def _offset_groups(seed):
    """12 groups of 50 rows, codes = group % 2 (constant within each group), and a random
    offset of scale 1.5 per group that does not depend on the codes."""
    rng = np.random.default_rng(seed)
    group_of_row = np.repeat(np.arange(12), 50)
    X = rng.normal(size=(600, 8)) + 1.5 * rng.normal(size=(12, 8))[group_of_row]
    return X, group_of_row % 2, group_of_row


def test_grouped_intervals_resample_whole_groups():
    # Whole-group draws over 12 groups give intervals about 0.3 wide here; row draws over the
    # same 600 rows give about 0.08, and the nuisance row would then become below_margin.
    X, codes, group_of_row = _offset_groups(seed=0)
    groups = _labels("g", group_of_row)
    targets = [Target("y", _labels("c", codes), kind="categorical", groups=groups),
               Target("batch", _labels("b", codes), kind="categorical", role="nuisance",
                      groups=groups)]
    result = run_benchmark(_data(X), targets, readers=("knn",), n_boot=300, n_permutations=99)
    for name in ("y", "batch"):
        row = _primary(result, "data", name)
        assert row["n_groups"] == 12
        assert row["ci_high"] - row["ci_low"] > 0.2
    batch = _primary(result, "data", "batch")
    assert batch["n_rows_unreachable"] == 0
    assert batch["ci_high"] - min(batch["null_mean"], batch["chance"]) >= batch["margin"]
    assert batch["decision"] == "not_below_margin"


def test_value_is_the_measure_of_the_pooled_predictions():
    # Four groups of unequal size, one class per group, leave one group out: every test fold
    # lacks a class, and the mean of the per-fold measures differs from the pooled measure.
    rng = np.random.default_rng(0)
    group_of_row = np.repeat(np.arange(4), [40, 120, 60, 180])
    codes = group_of_row % 2
    X = (rng.normal(size=(400, 6)) + 0.7 * codes[:, None]
         + rng.normal(size=(4, 6))[group_of_row])
    target = Target("y", _labels("c", codes), kind="categorical",
                    groups=_labels("g", group_of_row))
    result = run_benchmark(_data(X), [target], readers=("knn",), n_boot=0, n_permutations=0)
    pred = np.empty(400, dtype=np.int64)
    for train, test in LeaveOneGroupOut().split(X, codes, group_of_row):
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
        pred[test] = model.fit(X[train], codes[train]).predict(X[test])
    balanced = _one(result, measure="balanced_accuracy")
    assert balanced["fold_scheme"] == "leave_one_group_out"
    assert balanced["value"] == pytest.approx(balanced_accuracy_score(codes, pred), abs=1e-12)
    assert _one(result, measure="macro_f1")["value"] == pytest.approx(
        f1_score(codes, pred, average="macro"), abs=1e-12)


def test_batch_with_one_group_per_class_is_not_decidable():
    rng = np.random.default_rng(0)
    group_of_row = np.repeat(np.arange(12), 50)
    centroids = 6 * rng.normal(size=(12, 8))
    X = centroids[group_of_row] + rng.normal(size=(600, 8))
    target = Target("batch", _labels("b", group_of_row), kind="categorical", role="nuisance",
                    groups=_labels("g", group_of_row))
    result = run_benchmark(_data(X), [target], **RUN)
    row = _primary(result, "data", "batch")
    assert row["n_rows_unreachable"] == 600
    assert "few_groups" not in (row["interval_note"] or "")
    assert row["decision"] == "not_decidable"


def test_batch_mostly_constant_within_groups_is_not_below_margin():
    rng = np.random.default_rng(0)
    group_of_row = np.repeat(np.arange(12), 50)
    batch = group_of_row % 2
    split = np.flatnonzero(group_of_row == 11)
    batch[split[:25]] = 0
    batch[split[25:]] = 1
    X = rng.normal(size=(600, 8)) + 3.0 * batch[:, None]
    target = Target("batch", _labels("b", batch), kind="categorical", role="nuisance",
                    groups=_labels("g", group_of_row))
    result = run_benchmark(_data(X), [target], **RUN)
    row = _primary(result, "data", "batch")
    assert row["null_unit"] == "within_groups"
    assert row["n_rows_unreachable"] == 0
    assert row["value"] > 0.95
    assert row["null_mean"] > 0.9
    assert row["decision"] == "not_below_margin"


def test_sparse_input_is_never_densified():
    Xs = sp.random(2000, 10_000, density=5e-4, format="csr", random_state=0)
    y = _labels("c", np.random.default_rng(0).integers(0, 2, size=2000))
    rep = Representation("sparse", Xs, stage="post")
    target = Target("y", y, kind="categorical")
    tracemalloc.start()
    try:
        result = run_benchmark([rep], [target], folds=3, n_boot=50, n_permutations=0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 50 * 2**20
    knn = _rows(result, reader="knn")
    assert knn
    for row in knn:
        assert row["status"] == "unavailable"
        assert "reduced representation" in row["note"]
    linear = _rows(result, reader="linear")
    assert linear
    assert all(row["status"] == "ok" for row in linear)
    assert sp.issparse(rep.array)


def test_descriptive_when_seen_or_derived(synth):
    X, y = synth.blobs(n=600)
    reps = [Representation("seen", X, stage="post", target_seen_by_pipeline={"y"}),
            Representation("plain", X, stage="pre")]
    targets = [Target("y", y, kind="categorical"),
               Target("clusters", y, kind="categorical", source="derived")]
    result = run_benchmark(reps, targets, **RUN)
    seen = _primary(result, "seen", "y")
    plain = _primary(result, "plain", "y")
    assert seen["decision"] == "descriptive"
    assert seen["target_seen_by_pipeline"] is True
    assert plain["decision"] == "above_null"
    assert plain["target_seen_by_pipeline"] is False
    for rep in ("seen", "plain"):
        derived = _primary(result, rep, "clusters")
        assert derived["target_source"] == "derived"
        assert derived["decision"] == "descriptive"


def test_continuous_target_uses_spearman(synth):
    X = synth.noise(n=600)
    y = X[:, 0] + 0.1 * np.random.default_rng(4).normal(size=600)
    result = run_benchmark(_data(X), [Target("t", y, kind="continuous")], **RUN)
    row = _primary(result, "data", "t")
    assert (row["reader"], row["measure"]) == ("knn", "spearman")
    assert row["target_kind"] == "continuous"
    assert row["chance"] == 0.0
    assert row["n_rows_unreachable"] is None
    assert row["decision"] == "above_null"
    r2 = _one(result, representation="data", target="t", reader="knn", measure="r2")
    assert r2["primary"] is False
    assert r2["decision"] == "reported"
    assert {r["measure"] for r in result.rows} == {"spearman", "r2"}


def test_missing_values_reduce_rows_for_one_target_only(synth):
    X, y = synth.blobs(n=600)
    with_holes = y.copy()
    with_holes[np.random.default_rng(0).choice(600, size=50, replace=False)] = None
    targets = [Target("a", with_holes, kind="categorical"), Target("b", y, kind="categorical")]
    result = run_benchmark(_data(X), targets, **RUN)
    for row in _rows(result, target="a"):
        assert row["n_rows"] == 550
        assert row["n_rows_removed"] == 50
    for row in _rows(result, target="b"):
        assert row["n_rows"] == 600
        assert row["n_rows_removed"] == 0


def test_several_seeds_average_the_pooled_values(synth):
    X, y = synth.blobs(n=600, separation=1.5)
    target = Target("y", y, kind="categorical")

    def knn_row(seeds):
        result = run_benchmark(_data(X), [target], seeds=seeds, **RUN)
        return _one(result, representation="data", target="y", reader="knn",
                    measure="balanced_accuracy")

    both = knn_row((0, 1))
    assert both["seeds"] == "0|1"
    assert len(both["split_id"].split("|")) == 2
    first, second = knn_row((0,))["value"], knn_row((1,))["value"]
    assert first != second
    assert both["value"] == pytest.approx((first + second) / 2)


@pytest.mark.parametrize("seeds", [(0,), (0, 1)], ids=["one_seed", "two_seeds"])
def test_max_rows_subsamples_once(synth, seeds):
    X, y = synth.blobs(n=1200)
    t = X[:, 0] + 0.1 * np.random.default_rng(5).normal(size=1200)
    targets = [Target("t", t, kind="continuous"), Target("y", y, kind="categorical")]
    result = run_benchmark(_data(X), targets, max_rows=600, seeds=seeds, **RUN)
    assert all(row["n_rows"] == 600 for row in result.rows)
    subsample = result.manifest["subsample"]
    assert subsample["n_rows_input"] == 1200
    assert subsample["n_rows_used"] == 600
    assert subsample["max_rows"] == 600
    assert subsample["seed"] == 0
    assert subsample["stratified_by"] == "y"
    assert _is_hex(subsample["rows_sha256"], 64)
    first_seed_rows = subsample_rows(1200, 600, targets[1].values, 0)
    assert subsample["rows_sha256"] == hashlib.sha256(
        first_seed_rows.astype(np.int64).tobytes()).hexdigest()
    for row in _rows(result, target="y"):
        assert row["n_classes"] == 3
        assert row["min_class_count"] == 200


def test_null_off_and_interval_off(synth):
    X, y = synth.blobs(n=300)
    target = Target("y", y, kind="categorical")
    null_off = _primary(run_benchmark(_data(X), [target], n_boot=200, n_permutations=0),
                        "data", "y")
    assert null_off["null_note"] == "null_off"
    assert null_off["p_value"] is None
    assert null_off["decision"] == "not_decidable"
    result = run_benchmark(_data(X), [target], n_boot=0, n_permutations=99)
    interval_off = _primary(result, "data", "y")
    assert interval_off["ci_low"] is None
    assert interval_off["ci_high"] is None
    assert interval_off["se"] is None
    assert "interval_off" in interval_off["interval_note"]
    assert interval_off["decision"] == "not_decidable"
    assert all("interval_off" in row["interval_note"] for row in result.rows)


def test_few_groups_or_few_resamples_make_a_nuisance_row_not_decidable():
    rng = np.random.default_rng(0)
    group_of_row = np.repeat(np.arange(9), 50)
    X = rng.normal(size=(450, 8))
    target = Target("batch", _labels("b", group_of_row % 2), kind="categorical",
                    role="nuisance", groups=_labels("g", group_of_row))
    row = _primary(run_benchmark(_data(X), [target], **RUN), "data", "batch")
    assert row["n_groups"] == 9
    assert row["null_unit"] == "groups"
    assert row["exact"] is False
    assert row["min_attainable_p"] == pytest.approx(0.01)
    assert row["n_rows_unreachable"] == 0
    assert "few_groups" in row["interval_note"]
    assert row["decision"] == "not_decidable"

    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 8))
    codes = rng.permutation(np.arange(600) % 2)
    target = Target("batch", _labels("b", codes), kind="categorical", role="nuisance")
    result = run_benchmark(_data(X), [target], n_boot=20, n_permutations=99)
    assert all("few_resamples" in (r["interval_note"] or "") for r in result.rows)
    assert _primary(result, "data", "batch")["decision"] == "not_decidable"


def test_custom_reader_is_reported(synth):
    X, y = synth.blobs(n=300)
    readers = {"knn": None, "nearest_centroid": lambda kind, seed: NearestCentroid()}
    result = run_benchmark(_data(X), [Target("y", y, kind="categorical")], readers=readers,
                           **RUN)
    custom = _rows(result, reader="nearest_centroid")
    assert len(custom) == 2
    for row in custom:
        assert row["status"] == "ok"
        assert row["primary"] is False
        assert row["decision"] == "reported"
        assert "factory" in json.loads(row["reader_params"])
    assert _primary(result, "data", "y")["reader"] == "knn"


def test_row_fields_and_order(synth):
    X, y = synth.blobs(n=300)
    rep = Representation("data", X, stage="pre", meta={"zeta": 1, "algorithm": "pca"})
    result = run_benchmark([rep], [Target("y", y, kind="categorical")], **RUN)
    assert result.rows
    for row in result.rows:
        keys = list(row)
        assert keys[:len(ROW_FIELDS)] == list(ROW_FIELDS)
        assert keys[len(ROW_FIELDS):] == ["algorithm", "zeta"]
        assert row["algorithm"] == "pca"
        assert row["zeta"] == 1
        assert row["benchmark_id"] == result.manifest["benchmark_id"]
        assert _is_hex(row["benchmark_id"], 12)
        assert _is_hex(row["cell_id"], 12)
        assert row["module_version"] == "0.1.0"
        assert row["producer"] == f"data/{row['reader']}"
        assert row["stratum"] == "all"
        assert row["null_kind"] == ("refit" if row["primary"] else None)


BAD_ARGUMENTS = {
    "folds_one": {"folds": 1},
    "folds_bool": {"folds": True},
    "seeds_empty": {"seeds": ()},
    "seeds_repeated": {"seeds": (0, 0)},
    "n_boot_five": {"n_boot": 5},
    "n_permutations_negative": {"n_permutations": -1},
    "alpha_zero": {"alpha": 0},
    "margin_negative": {"margin": -1},
    "max_rows_zero": {"max_rows": 0},
    "meta_key_value": {},
}


@pytest.mark.parametrize("case", list(BAD_ARGUMENTS), ids=list(BAD_ARGUMENTS))
def test_invalid_arguments_are_refused(synth, case):
    X, y = synth.blobs(n=60)
    meta = {"value": 1} if case == "meta_key_value" else {}
    rep = Representation("data", X, stage="pre", meta=meta)
    name = next(iter(BAD_ARGUMENTS[case]), "meta")
    with pytest.raises(ValueError, match=name):
        run_benchmark([rep], [Target("y", y, kind="categorical")],
                      **{**RUN, **BAD_ARGUMENTS[case]})


def test_numpy_integers_are_accepted(synth):
    X, y = synth.blobs(n=300)
    result = run_benchmark(_data(X), [Target("y", y, kind="categorical")],
                           folds=np.int64(3), seeds=np.array([0, 1]), n_boot=np.int64(20),
                           n_permutations=np.int64(9), max_rows=np.int64(600))
    row = _primary(result, "data", "y")
    assert type(row["folds"]) is int
    assert row["folds"] == 3
    assert row["seeds"] == "0|1"
    assert type(row["n_permutations"]) is int
    arguments = result.manifest["arguments"]
    for key in ("folds", "n_boot", "n_permutations", "max_rows"):
        assert type(arguments[key]) is int
    assert arguments["seeds"] == [0, 1]
    assert all(type(s) is int for s in arguments["seeds"])
    json.dumps(result.manifest)


# Red test of G5a (the benchmarking plan, section 11, D3).


@pytest.mark.parametrize("key", ["producer", "stratum", "null_kind"])
def test_meta_keys_that_are_new_row_fields_are_refused(synth, key):
    X, y = synth.blobs(n=60, n_classes=2)
    rep = Representation("data", X, stage="pre", meta={key: "x"})
    with pytest.raises(ValueError, match="row fields"):
        run_benchmark([rep], [Target("y", y, kind="categorical")], n_boot=0, n_permutations=0)


# --------------------------------------------------------------------------------------------
# Red tests of G6a (the benchmarking plan, section 18): run_benchmark on the layers
# --------------------------------------------------------------------------------------------


def test_run_benchmark_scores_hold_the_table(synth):
    from manylatents.benchmarking.scores import ScoreTable

    X, y = synth.blobs(n=120, n_classes=3)
    reps = [Representation("data", X, stage="pre"),
            Representation("embedding", X[:, :2], stage="post")]
    result = run_benchmark(reps, [Target("y", y, kind="categorical")], seeds=(0, 1), n_boot=0,
                           n_permutations=0)
    assert isinstance(result.scores, ScoreTable)
    set_rows = result.scores.rows[result.scores.rows["level"] == "set"]
    assert len(set_rows) == 1 * 2 * 6 * 2   # targets x seeds x models x measures
    assert set(set_rows["model"]) == {f"{r}/{k}" for r in ("data", "embedding")
                                      for k in ("baseline", "knn", "linear")}


def _golden_fixture(name):
    from .conftest import golden_record
    from .golden.make_golden import build_fixtures, run_fixture

    fixture = build_fixtures()[name]
    return fixture, run_fixture(fixture), golden_record(name)


def test_manifest_keeps_benchmark_id_and_adds_protocol_id():
    _, result, golden = _golden_fixture("quick_start")
    assert result.manifest["benchmark_id"] == golden["benchmark_id"]
    assert _is_hex(result.manifest["protocol_id"], 12)
    assert result.manifest["protocol_id"] == result.scores.protocol_id
    assert "suite_digest" not in result.manifest and "suite" not in result.manifest


def test_comparisons_argument(synth):
    fixture, default, golden = _golden_fixture("grouped_exact")
    assert default.manifest["benchmark_id"] == golden["benchmark_id"]
    assert len(default.comparisons) == len(golden["comparisons"])
    assert "comparisons" not in default.manifest["arguments"]
    only = run_benchmark(fixture["representations"], fixture["targets"],
                         comparisons=("post_minus_pre",), **fixture["options"])
    assert only.comparisons and {c["comparison"] for c in only.comparisons} == {
        "post_minus_pre"}
    assert only.manifest["arguments"]["comparisons"] == ["post_minus_pre"]
    assert only.manifest["benchmark_id"] != golden["benchmark_id"]
    X, y = synth.blobs(n=120, n_classes=3)
    reps = [Representation("data", X, stage="pre"),
            Representation("e1", X[:, :2], stage="post"),
            Representation("e2", X[:, 2:4], stage="post")]
    layers = run_benchmark(reps, [Target("y", y, kind="categorical")], n_boot=0,
                           n_permutations=0, readers=("knn", "linear"),
                           comparisons=("model_minus_model",))
    pairs = {(c["producer_a"], c["producer_b"]) for c in layers.comparisons}
    assert pairs == {("e1/knn", "e2/knn"), ("e1/linear", "e2/linear")}
    with pytest.raises(ValueError, match="model_minus_model"):
        run_benchmark(reps, [Target("y", y, kind="categorical")], comparisons=("everything",))
