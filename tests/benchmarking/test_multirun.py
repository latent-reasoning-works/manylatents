"""Red tests of G7b (the benchmarking plan, section 22): the score tables of two jobs merge, and
mismatched ones are refused.

The plan's second algorithm is ``noop`` (one ``api.run`` call on 300 rows takes well under 5 s
here). The dataset's ``api.run`` name is ``gaussian_blob``.
"""
import pytest

from manylatents.benchmarking.scores import ScoreTable
from manylatents.benchmarking.stats import Primary, merge_scores, summarize

RUN = {"data": "gaussian_blob", "data_kwargs": {"n_samples": 300}, "seed": 0}
TARGETS = [{"from": "labels", "kind": "categorical", "role": "signal"}]
OPTIONS = {"n_boot": 200, "n_permutations": 19}
PRIMARY = {"categorical": "balanced_accuracy", "continuous": "spearman"}


def _job(tmp_path, label, algorithm, *, targets=TARGETS, folds=5):
    from manylatents.api import run

    result = run(algorithm=algorithm, targets=targets,
                 benchmark={**OPTIONS, "folds": folds}, **RUN)
    result["benchmark"].scores.write(tmp_path / label)
    return result["benchmark"], ScoreTable.read(tmp_path / label)


def _key(row):
    return (row["representation"], row["target"], row["reader"], row["measure"])


def test_two_jobs_merge(tmp_path):
    own_pca, pca = _job(tmp_path, "pca", "pca")
    own_noop, noop = _job(tmp_path, "noop", "noop")
    merged = summarize(merge_scores({"pca": pca, "noop": noop}),
                       primary=Primary(PRIMARY, reader="knn"), by_stratum=False,
                       comparisons=("post_minus_pre", "reader_minus_baseline"), **OPTIONS)
    reps = {row["representation"] for row in merged.rows}
    assert reps == {"data", "pca:embedding", "noop:embedding"}
    fields = ("value", "ci_low", "ci_high", "p_value", "decision")
    by_key = {_key(row): row for row in merged.rows}
    for label, own in (("pca", own_pca), ("noop", own_noop)):
        for row in own.rows:
            rep = row["representation"]
            merged_rep = f"{label}:{rep}" if row["stage"] == "post" else rep
            got = by_key[(merged_rep, *_key(row)[1:])]
            assert {f: got[f] for f in fields} == {f: row[f] for f in fields}, _key(row)
    assert len([r for r in merged.rows if r["representation"] == "data"]) == len(
        [r for r in own_pca.rows if r["representation"] == "data"])


def test_jobs_with_different_folds_are_refused(tmp_path):
    _, pca = _job(tmp_path, "pca", "pca")
    _, noop = _job(tmp_path, "noop", "noop", folds=3)
    with pytest.raises(ValueError, match="split_id"):
        merge_scores({"pca": pca, "noop": noop})


def test_jobs_with_different_targets_are_refused(tmp_path):
    _, pca = _job(tmp_path, "pca", "pca")
    other = [{"from": "labels", "kind": "categorical", "role": "nuisance"}]
    _, noop = _job(tmp_path, "noop", "noop", targets=other)
    with pytest.raises(ValueError, match="protocol_id"):
        merge_scores({"pca": pca, "noop": noop})
