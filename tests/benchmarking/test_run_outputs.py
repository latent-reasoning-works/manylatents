"""End-to-end tests of run_benchmark outputs: comparisons, identical reruns, the written files."""
import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from manylatents.benchmarking import COMPARISON_FIELDS, Representation, Target, run_benchmark
from manylatents.benchmarking.result import pair_id

RUN = dict(n_boot=200, n_permutations=99)


def _comparisons(result, **match):
    return [c for c in result.comparisons if all(c[k] == v for k, v in match.items())]


def _one(result, **match):
    hits = _comparisons(result, **match)
    assert len(hits) == 1, f"{len(hits)} comparisons match {match}"
    return hits[0]


def _pre_and_post(synth, n=600):
    X, y = synth.blobs(n=n)
    reps = [Representation("pre", X, stage="pre"),
            Representation("post", synth.noise(n=n), stage="post")]
    return reps, y


def test_post_minus_pre_detects_a_dropped_signal(synth):
    reps, y = _pre_and_post(synth)
    result = run_benchmark(reps, [Target("y", y, kind="categorical")], **RUN)
    comparison = _one(result, comparison="post_minus_pre", target="y", reader_a="knn",
                      measure="balanced_accuracy")
    assert comparison["representation_a"] == "post"
    assert comparison["representation_b"] == "pre"
    assert comparison["stage_a"] == "post"
    assert comparison["stage_b"] == "pre"
    assert comparison["reader_b"] == "knn"
    assert comparison["primary"] is True
    assert comparison["status"] == "ok"
    assert comparison["difference"] == pytest.approx(comparison["value_a"] - comparison["value_b"])
    assert comparison["difference"] < 0
    assert comparison["ci_high"] < 0


def test_post_minus_pre_pairs_the_bootstrap_draws(synth):
    # post = pre + small noise: on shared draws the two resamples move together, so the paired
    # interval is much narrower than either row's own interval. Separate draws per
    # representation would make it about 1.4 times wider than a row's interval instead.
    X, y = synth.blobs(n=600, separation=0.8)
    post = X + 1e-2 * np.random.default_rng(7).normal(size=X.shape)
    reps = [Representation("pre", X, stage="pre"), Representation("post", post, stage="post")]
    result = run_benchmark(reps, [Target("y", y, kind="categorical")], readers=("knn",),
                           n_boot=200, n_permutations=0)
    comparison = _one(result, comparison="post_minus_pre", measure="balanced_accuracy")
    widths = [row["ci_high"] - row["ci_low"] for row in result.rows
              if row["measure"] == "balanced_accuracy"]
    assert len(widths) == 2
    assert min(widths) > 0.02
    assert comparison["ci_high"] - comparison["ci_low"] < 0.5 * min(widths)


def test_reader_minus_baseline(synth):
    X, y = synth.blobs(n=600)
    result = run_benchmark([Representation("pre", X, stage="pre")],
                           [Target("y", y, kind="categorical")], **RUN)
    comparison = _one(result, comparison="reader_minus_baseline", reader_a="knn",
                      measure="balanced_accuracy")
    assert comparison["reader_b"] == "baseline"
    assert comparison["ci_low"] > 0
    assert comparison["pair_id"] == pair_id(comparison["comparison"], comparison["cell_id_a"],
                                            comparison["cell_id_b"])
    cells = {row["cell_id"]: row for row in result.rows}
    assert cells[comparison["cell_id_a"]]["reader"] == "knn"
    assert cells[comparison["cell_id_b"]]["reader"] == "baseline"
    assert len(result.comparisons) == 4
    assert not _comparisons(result, comparison="post_minus_pre")
    assert not _comparisons(result, reader_a="baseline")
    for item in result.comparisons:
        assert list(item) == list(COMPARISON_FIELDS)
        assert item["benchmark_id"] == result.manifest["benchmark_id"]
        assert item["cell_id_a"] in cells and item["cell_id_b"] in cells


def test_comparison_status_follows_its_rows(synth):
    X, y = synth.blobs(n=300)
    post = sp.random(300, 1001, density=0.01, format="csr", random_state=0)
    reps = [Representation("pre", X, stage="pre"), Representation("post", post, stage="post")]
    result = run_benchmark(reps, [Target("y", y, kind="categorical")], n_boot=0,
                           n_permutations=0)
    knn = _one(result, comparison="post_minus_pre", reader_a="knn", measure="balanced_accuracy")
    assert knn["status"] == "unavailable"
    assert knn["difference"] is None
    assert knn["ci_low"] is None
    assert knn["note"].startswith("a unavailable: ")
    assert "reduced representation" in knn["note"]
    linear = _one(result, comparison="post_minus_pre", reader_a="linear",
                  measure="balanced_accuracy")
    assert linear["status"] == "ok"
    assert linear["note"] is None
    assert linear["difference"] == pytest.approx(linear["value_a"] - linear["value_b"])
    assert linear["ci_low"] is None
    assert "interval_off" in linear["interval_note"]


def test_comparisons_flag_descriptive_rows(synth):
    X, y = synth.blobs(n=600)
    reps = [Representation("pre", X, stage="pre"),
            Representation("post", synth.noise(n=600), stage="post",
                           target_seen_by_pipeline={"y"})]
    targets = [Target("y", y, kind="categorical"),
               Target("clusters", y, kind="categorical", source="derived")]
    result = run_benchmark(reps, targets, **RUN)

    post_minus_pre = _comparisons(result, comparison="post_minus_pre", target="y")
    assert post_minus_pre
    for item in post_minus_pre:
        assert item["descriptive_a"] is True
        assert item["descriptive_b"] is False

    for representation, flag in (("post", True), ("pre", False)):
        items = _comparisons(result, comparison="reader_minus_baseline", target="y",
                             representation_a=representation)
        assert items
        for item in items:
            assert item["descriptive_a"] is flag
            assert item["descriptive_b"] is flag

    derived = _comparisons(result, target="clusters")
    assert derived
    for item in derived:
        assert item["descriptive_a"] is True
        assert item["descriptive_b"] is True


def test_same_inputs_give_identical_results(synth):
    reps, y = _pre_and_post(synth, n=300)
    groups = synth.groups(300, 12)
    batch = np.array([f"b{int(g[1:]) % 2}" for g in groups], dtype=object)
    targets = [Target("y", y, kind="categorical"),
               Target("batch", batch, kind="categorical", role="nuisance", groups=groups)]
    first = run_benchmark(reps, targets, n_boot=50, n_permutations=19)
    second = run_benchmark(reps, targets, n_boot=50, n_permutations=19)

    def without_seconds(rows):
        return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]

    batch_row = [r for r in first.rows if r["target"] == "batch" and r["primary"]][0]
    assert batch_row["exact"] is False
    assert without_seconds(first.rows) == without_seconds(second.rows)
    assert first.comparisons == second.comparisons
    assert first.manifest == second.manifest


def test_write_round_trip(synth, tmp_path):
    X, y = synth.blobs(n=300)
    y = np.array([label.replace("c", "klass_qx7_") for label in y], dtype=object)
    y[0] = "klass_qx7_rare"
    y[1] = "klass_qx7_rare"
    result = run_benchmark([Representation("pre_data", X, stage="pre")],
                           [Target("celltype_qx7", y, kind="categorical")], n_boot=50,
                           n_permutations=19)

    plain = result.write(tmp_path / "plain")
    assert len(plain["results"].read_text().splitlines()) == len(result.rows) + 1
    table = pd.read_csv(plain["results"], dtype=str)
    assert len(table) == len(result.rows)
    manifest = json.loads(plain["manifest"].read_text())
    assert set(table["benchmark_id"]) == {manifest["benchmark_id"]}
    assert manifest["benchmark_id"] == result.manifest["benchmark_id"]
    entry = manifest["targets"][0]
    assert entry["split_ids"] == {"0": result.rows[0]["split_id"]}
    assert result.manifest["targets"][0]["split_ids"] == {"0": result.rows[0]["split_id"]}
    assert entry["removed_classes"] == ["klass_qx7_rare"]
    plain_text = "".join(path.read_text() for path in plain.values())
    assert "celltype_qx7" in plain_text
    assert "klass_qx7_rare" in plain_text

    anon = result.write(tmp_path / "anon", anonymize=True)
    for path in anon.values():
        assert "qx7" not in path.read_text()


def test_written_integer_fields_parse_as_integers(synth, tmp_path):
    X, y = synth.blobs(n=300)
    reps = [Representation("pre", X, stage="pre", meta={"k": 15}),
            Representation("post", synth.noise(n=300), stage="post")]
    targets = [Target("y", y, kind="categorical", groups=synth.groups(300, 12)),
               Target("few", y, kind="categorical", groups=synth.groups(300, 2))]
    result = run_benchmark(reps, targets, n_boot=50, n_permutations=19)
    paths = result.write(tmp_path)
    table = pd.read_csv(paths["results"], dtype=str, keep_default_na=False)
    integer_fields = ("n_permutations", "n_rows", "n_rows_removed", "n_groups", "n_classes",
                      "min_class_count", "groups_per_class_min", "n_rows_unreachable", "dim",
                      "folds", "k")
    for field in integer_fields:
        cells = [text for text in table[field] if text != ""]
        assert cells, field
        assert all(str(int(text)) == text for text in cells), field
    primary = table[(table["representation"] == "pre") & (table["target"] == "y")
                    & (table["primary"] == "True")]
    assert primary["n_permutations"].tolist() == ["19"]
    assert primary["n_groups"].tolist() == ["12"]
    assert set(table.loc[table["target"] == "few", "folds"]) == {""}
    assert set(table.loc[table["representation"] == "post", "k"]) == {""}
    comparisons = pd.read_csv(paths["comparisons"], dtype=str, keep_default_na=False)
    assert set(comparisons["n_boot"]) == {"50"}


def test_target_values_never_enter_the_files(synth, tmp_path):
    values = 987654.321 + 1e-4 * np.arange(300)
    result = run_benchmark([Representation("noise", synth.noise(n=300), stage="pre")],
                           [Target("t", values, kind="continuous")], n_boot=50,
                           n_permutations=19)
    for anonymize, folder in ((False, "plain"), (True, "anon")):
        paths = result.write(tmp_path / folder, anonymize=anonymize)
        for path in paths.values():
            assert "987654.3" not in path.read_text()


def test_scores_are_written_only_when_asked(tmp_path):
    from manylatents.benchmarking import Representation, Target, run_benchmark
    import numpy as np
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 4))
    labels = np.repeat(np.arange(3), 20)
    result = run_benchmark([Representation("pre", x, stage="pre")], [Target("t", labels, kind="categorical")],
                           n_boot=10, n_permutations=9)
    assert result.scores is not None
    assert "scores" not in result.write(tmp_path / "plain")
    assert not (tmp_path / "plain" / "scores").exists()
    paths = result.write(tmp_path / "full", include_scores=True)
    assert paths["scores"].is_dir()
    with pytest.raises(ValueError, match="anonymize"):
        result.write(tmp_path / "anon", anonymize=True, include_scores=True)
