"""Red tests of G6c (the benchmarking plan, section 20): the new evaluate() inputs. A ``pre``
only from a numeric matrix or a named ``pre``, ``fit_scope="external"``, a mapping of layers.

``test_single_array_call_is_unchanged`` passes today; it guards the call that must not change.
"""
import numpy as np
import pytest

from manylatents.benchmarking.inputs import Representation, Target
from manylatents.benchmarking.run import run_benchmark
from manylatents.evaluate import evaluate

from .conftest import make_blobs

FAST = {"readers": ("baseline", "knn"), "folds": 3, "n_boot": 0, "n_permutations": 0}
CUTOFF_NOTE = "external model without a training cutoff: it may have seen the evaluated items"


class Labelled:
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def get_labels(self):
        return self.labels


def _blobs(n=150):
    data, y = make_blobs(n=n, n_classes=3, dim=6, seed=0)
    return data, data[:, :2].copy(), np.array([int(v[1:]) for v in y])


def _rows(out):
    return out["benchmark"].rows


def test_sequence_data_gives_post_only():
    _, emb, labels = _blobs()
    sequences = np.array(["ACGT" * 3] * len(labels), dtype=object)
    out = evaluate(emb, dataset=Labelled(sequences, labels), targets="labels", benchmark=FAST)
    assert {row["stage"] for row in _rows(out)} == {"post"}


def test_named_pre_replaces_the_data():
    data, emb, labels = _blobs()
    kmer = np.random.default_rng(0).poisson(2.0, size=(len(labels), 16)).astype(float)
    out = evaluate(emb, dataset=Labelled(data, labels), targets="labels",
                   benchmark={**FAST, "pre": {"kmer": kmer}})
    reps = {(row["representation"], row["stage"]) for row in _rows(out)}
    assert reps == {("kmer", "pre"), ("embedding", "post")}


def test_pre_false_gives_post_only():
    data, emb, labels = _blobs()
    out = evaluate(emb, dataset=Labelled(data, labels), targets="labels",
                   benchmark={**FAST, "pre": False})
    assert {row["representation"] for row in _rows(out)} == {"embedding"}


def _primary_post(out):
    return next(r for r in _rows(out) if r["primary"] and r["stage"] == "post")


def test_fit_scope_external_without_cutoff_is_noted():
    data, emb, labels = _blobs()
    out = evaluate(emb, dataset=Labelled(data, labels), targets="labels",
                   benchmark={**FAST, "fit_scope": "external"})
    post = [r for r in _rows(out) if r["stage"] == "post"]
    assert post and all(r["fit_scope"] == "external" for r in post)
    assert CUTOFF_NOTE in (_primary_post(out)["note"] or "")


def test_fit_scope_external_with_cutoff():
    data, emb, labels = _blobs()
    out = evaluate(emb, dataset=Labelled(data, labels), targets="labels",
                   benchmark={**FAST, "fit_scope": "external", "training_cutoff": "2024-01"})
    row = _primary_post(out)
    assert row["training_cutoff"] == "2024-01"
    assert CUTOFF_NOTE not in (row["note"] or "")


def test_mapping_of_layers():
    data, _, labels = _blobs()
    layers = {"l1": data[:, :2], "l2": data[:, 2:4], "l3": data[:, 4:]}
    out = evaluate(layers, dataset=Labelled(data, labels), metrics=None, targets="labels",
                   benchmark=FAST)
    rows = _rows(out)
    assert {r["representation"] for r in rows if r["stage"] == "post"} == set(layers)
    comparisons = out["benchmark"].comparisons
    between = {(c["producer_a"], c["producer_b"]) for c in comparisons
               if c["comparison"] == "model_minus_model"}
    assert between == {(f"{a}/{reader}", f"{b}/{reader}") for reader in ("baseline", "knn")
                       for a, b in (("l1", "l2"), ("l1", "l3"), ("l2", "l3"))}
    post_pre = {c["representation_a"] for c in comparisons
                if c["comparison"] == "post_minus_pre"}
    assert post_pre == set(layers)
    assert all(c["representation_b"] == "data" for c in comparisons
               if c["comparison"] == "post_minus_pre")


def test_mapping_needs_targets_and_no_metrics():
    data, _, labels = _blobs()
    layers = {"l1": data[:, :2], "l2": data[:, 2:4]}
    with pytest.raises(ValueError, match="a mapping of layers needs targets and metrics=None"):
        evaluate(layers, dataset=Labelled(data, labels), metrics=["trustworthiness"],
                 targets="labels", benchmark=FAST)
    with pytest.raises(ValueError, match="a mapping of layers needs targets and metrics=None"):
        evaluate(layers, dataset=Labelled(data, labels), metrics=None)


def test_unknown_benchmark_key_names_the_eleven_keys():
    data, emb, labels = _blobs()
    with pytest.raises(ValueError) as info:
        evaluate(emb, dataset=Labelled(data, labels), targets="labels",
                 benchmark={"n_bootstrap": 10})
    for key in ("readers", "folds", "seeds", "n_boot", "n_permutations", "alpha", "margin",
                "max_rows", "pre", "fit_scope", "training_cutoff"):
        assert key in str(info.value)


def test_single_array_call_is_unchanged():
    data, emb, labels = _blobs()
    out = evaluate(emb, dataset=Labelled(data, labels), targets="labels", benchmark=FAST)
    direct = run_benchmark([Representation("embedding", emb, stage="post"),
                            Representation("data", data, stage="pre")],
                           [Target("labels", labels, kind="categorical")], **FAST)

    def plain(rows):
        return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]

    assert plain(_rows(out)) == plain(direct.rows)
    assert out["benchmark"].comparisons == direct.comparisons


def test_layer_named_data_is_refused_when_the_dataset_gives_the_pre():
    data, emb, labels = _blobs()
    with pytest.raises(ValueError, match="'data' is reserved"):
        evaluate({"data": emb, "b": data[:, 2:4]}, dataset=Labelled(data, labels),
                 targets="labels", benchmark=FAST)


def test_layer_named_data_is_allowed_without_the_automatic_pre():
    data, emb, labels = _blobs()
    out = evaluate({"data": emb, "b": data[:, 2:4]}, dataset=Labelled(data, labels),
                   targets="labels", benchmark={**FAST, "pre": False})
    assert {row["representation"] for row in _rows(out)} == {"data", "b"}


def test_a_layer_that_is_not_an_array_raises_type_error():
    data, emb, labels = _blobs()
    with pytest.raises(TypeError, match="layer 'a'"):
        evaluate({"a": emb.tolist()}, dataset=Labelled(data, labels), targets="labels",
                 benchmark=FAST)
