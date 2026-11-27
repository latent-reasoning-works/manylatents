"""Tests of manylatents.benchmarking.result on hand-built rows: ids, manifest, files, anonymize."""
import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from manylatents.benchmarking.inputs import Representation
from manylatents.benchmarking.result import (
    COMPARISON_FIELDS,
    COMPARISON_SCHEMA,
    MANIFEST_SCHEMA,
    MODULE_VERSION,
    ROW_FIELDS,
    ROW_SCHEMA,
    BenchmarkResult,
    anonymized,
    benchmark_id,
    build_manifest,
    cell_id,
    fingerprint,
    pair_id,
)

EXPECTED_ROW_FIELDS = """
benchmark_id cell_id representation stage target target_kind target_role target_source reader
measure primary
value ci_low ci_high se chance higher_is_better status note
null_mean null_sd null_quantile null_unit n_permutations exact p_value min_attainable_p alpha
margin decision null_note
n_rows n_rows_removed n_groups n_classes min_class_count groups_per_class_min unreachable_classes
n_rows_unreachable fold_scheme folds seeds split_id interval_note
dim sparse fit_scope target_seen_by_pipeline
reader_params
module_version seconds
producer stratum null_kind
""".split()

EXPECTED_COMPARISON_FIELDS = """
benchmark_id pair_id comparison cell_id_a cell_id_b target target_kind target_role target_source
measure primary representation_a stage_a reader_a descriptive_a representation_b stage_b reader_b
descriptive_b value_a value_b difference ci_low ci_high se higher_is_better status note n_boot
interval_note split_id module_version
producer_a producer_b stratum
""".split()

MANIFEST_KEYS = {"schemas", "benchmark_id", "module_version", "anonymized", "versions", "provenance",
                 "arguments", "representations", "targets", "subsample"}
TARGET_KEYS = ("name", "kind", "role", "source", "groups", "status", "note", "n_rows",
               "n_missing", "removed_classes", "n_rows_rare", "n_groups", "n_classes",
               "fold_scheme", "folds", "split_ids", "unreachable_classes",
               "n_rows_unreachable", "null_unit", "exact", "n_permutations", "null_note")


def _sha12(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _is_hex(text, length):
    return isinstance(text, str) and len(text) == length and all(
        c in "0123456789abcdef" for c in text)


def _arguments(folds=5):
    return {"readers": [{"name": "knn", "builtin": True, "factory": None}], "folds": folds,
            "seeds": [0], "n_boot": 200, "n_permutations": 99, "alpha": 0.05, "margin": 0.05,
            "max_rows": 50000}


def _target_entry(name, **overrides):
    entry = {key: None for key in TARGET_KEYS}
    entry.update(name=name, kind="categorical", role="signal", source="provided", groups=False,
                 status="ok", n_rows=100, n_missing=0, removed_classes=[], n_rows_rare=0,
                 n_classes=2, fold_scheme="kfold", folds=5, split_ids={"0": "abcdef012345"},
                 unreachable_classes=[], n_rows_unreachable=0)
    entry.update(overrides)
    return entry


def _row(**fields):
    row = {f: None for f in ROW_FIELDS}
    row.update(benchmark_id="0123456789ab", cell_id="abcdefabcdef", representation="pre_x",
               stage="pre", target="y", reader="knn", measure="balanced_accuracy",
               primary=True, value=0.9, status="ok", decision="above_null",
               unreachable_classes="[]", module_version="0.1.0", seconds=0.1)
    row.update(fields)
    return row


def _comparison(**fields):
    comparison = {f: None for f in COMPARISON_FIELDS}
    comparison.update(benchmark_id="0123456789ab", pair_id="fedcbafedcba",
                      comparison="reader_minus_baseline", cell_id_a="abcdefabcdef",
                      cell_id_b="bcdefabcdefa", target="y", measure="balanced_accuracy",
                      status="ok", difference=0.4, n_boot=200, module_version="0.1.0")
    comparison.update(fields)
    return comparison


def _manifest(**fields):
    manifest = {
        "schemas": {"row": ROW_SCHEMA, "comparison": COMPARISON_SCHEMA,
                    "manifest": MANIFEST_SCHEMA},
        "benchmark_id": "0123456789ab",
        "module_version": "0.1.0",
        "anonymized": False,
        "versions": {"manylatents": "0", "python": "3", "numpy": "2", "scipy": "1",
                     "pandas": "2", "scikit-learn": "1"},
        "arguments": _arguments(),
        "representations": [{"name": "pre_x", "stage": "pre", "shape": [100, 4],
                             "dtype": "float64", "sparse": False, "fingerprint": "0" * 64,
                             "fit_scope": "unknown", "target_seen_by_pipeline": [],
                             "meta": {}}],
        "targets": [_target_entry("y")],
        "subsample": None,
    }
    manifest.update(fields)
    return manifest


def test_constants_and_field_order():
    assert isinstance(ROW_FIELDS, tuple)
    assert list(ROW_FIELDS) == EXPECTED_ROW_FIELDS
    assert isinstance(COMPARISON_FIELDS, tuple)
    assert list(COMPARISON_FIELDS) == EXPECTED_COMPARISON_FIELDS
    for field in ("cell_id", "n_rows_unreachable"):
        assert field in ROW_FIELDS
    for field in ("descriptive_a", "descriptive_b"):
        assert field in COMPARISON_FIELDS
    assert ROW_SCHEMA == "manylatents.benchmarking/row@1"
    assert COMPARISON_SCHEMA == "manylatents.benchmarking/comparison@1"
    assert MANIFEST_SCHEMA == "manylatents.benchmarking/manifest@1"
    assert MODULE_VERSION == "0.1.0"


def test_cell_id_and_pair_id():
    assert cell_id("rep", "y", "knn", "balanced_accuracy") == _sha12(
        "rep\x1fy\x1fknn\x1fbalanced_accuracy")
    assert cell_id("ab", "c", "r", "m") != cell_id("a", "bc", "r", "m")
    a, b = cell_id("post", "y", "knn", "m"), cell_id("pre", "y", "knn", "m")
    assert pair_id("post_minus_pre", a, b) == _sha12(f"post_minus_pre|{a}|{b}")
    assert pair_id("post_minus_pre", a, b) != pair_id("reader_minus_baseline", a, b)
    assert _is_hex(pair_id("post_minus_pre", a, b), 12)


def test_fingerprint():
    rng = np.random.default_rng(0)
    one = Representation("one", rng.normal(size=(5, 3)), stage="pre")
    two = Representation("two", rng.normal(size=(5, 3)), stage="post")
    assert _is_hex(fingerprint(one), 64)
    assert fingerprint(one) == hashlib.sha256(b"[5, 3]|float64|dense").hexdigest()
    assert fingerprint(one) == fingerprint(two)
    csr = Representation("csr", sp.random(5, 3, density=0.5, format="csr", random_state=0),
                         stage="post")
    assert fingerprint(csr) != fingerprint(one)
    single = Representation("f32", rng.normal(size=(5, 3)).astype(np.float32), stage="pre")
    assert fingerprint(single) != fingerprint(one)
    other_shape = Representation("wide", rng.normal(size=(5, 4)), stage="pre")
    assert fingerprint(other_shape) != fingerprint(one)


def test_build_manifest():
    rng = np.random.default_rng(0)
    reps = [
        Representation("pre_x", rng.normal(size=(10, 4)), stage="pre",
                       target_seen_by_pipeline=["b", "a"], meta={"algorithm": "pca"}),
        Representation("post_x", sp.random(10, 3, density=0.5, format="csr", random_state=0),
                       stage="post", target_seen_by_pipeline=True),
    ]
    targets = [_target_entry("a", n_rows=np.int64(10), n_missing=np.int64(0),
                             n_classes=np.int64(2)),
               _target_entry("b")]
    manifest = build_manifest(arguments=_arguments(), representations=reps, targets=targets,
                              subsample=None)
    assert set(manifest) == MANIFEST_KEYS
    assert manifest["schemas"] == {"row": ROW_SCHEMA, "comparison": COMPARISON_SCHEMA,
                                   "manifest": MANIFEST_SCHEMA}
    assert manifest["module_version"] == "0.1.0"
    assert manifest["anonymized"] is False
    assert set(manifest["versions"]) == {"manylatents", "python", "numpy", "scipy", "pandas",
                                         "scikit-learn"}
    assert manifest["arguments"] == _arguments()
    assert manifest["subsample"] is None

    pre, post = manifest["representations"]
    assert pre["name"] == "pre_x" and post["name"] == "post_x"
    assert pre["shape"] == [10, 4] and isinstance(pre["shape"], list)
    assert post["shape"] == [10, 3]
    assert pre["dtype"] == "float64"
    assert pre["sparse"] is False and post["sparse"] is True
    assert _is_hex(pre["fingerprint"], 64)
    assert pre["fingerprint"] == fingerprint(reps[0])
    assert pre["target_seen_by_pipeline"] == ["a", "b"]
    assert post["target_seen_by_pipeline"] is True
    assert pre["meta"] == {"algorithm": "pca"}
    assert pre["fit_scope"] == "unknown" and pre["stage"] == "pre"

    entry = manifest["targets"][0]
    assert entry["name"] == "a"
    assert type(entry["n_rows"]) is int
    assert type(entry["n_classes"]) is int
    json.dumps(manifest)

    assert _is_hex(manifest["benchmark_id"], 12)
    assert manifest["benchmark_id"] == benchmark_id(manifest)
    definition = {k: manifest[k] for k in ("module_version", "arguments", "representations",
                                           "targets", "subsample")}
    assert manifest["benchmark_id"] == _sha12(json.dumps(definition, sort_keys=True))
    other = build_manifest(arguments=_arguments(folds=3), representations=reps,
                           targets=targets, subsample=None)
    assert other["benchmark_id"] != manifest["benchmark_id"]


def test_write_creates_three_files(tmp_path):
    rows = [_row(k=15, algorithm="pca"), _row(representation="post_x", k=30, algorithm="umap")]
    result = BenchmarkResult(rows=rows, comparisons=[_comparison()], manifest=_manifest())
    folder = tmp_path / "nested" / "out"
    paths = result.write(folder)
    assert set(paths) == {"results", "comparisons", "manifest"}
    for name, file in (("results", "results.csv"), ("comparisons", "comparisons.csv"),
                       ("manifest", "manifest.json")):
        assert paths[name] == folder / file
        assert paths[name].exists()
    results = pd.read_csv(paths["results"], dtype=str)
    assert list(results.columns) == [*ROW_FIELDS, "algorithm", "k"]
    assert len(results) == 2
    comparisons = pd.read_csv(paths["comparisons"], dtype=str)
    assert list(comparisons.columns) == list(COMPARISON_FIELDS)
    assert json.loads(paths["manifest"].read_text()) == _manifest()


def test_manifest_is_strict_json(tmp_path):
    def refuse(token):
        raise ValueError(f"non-standard JSON token {token}")

    rep = Representation("pre_x", np.ones((10, 4)), stage="pre",
                         meta={"perplexity": float("nan"), "k": 15})
    manifest = build_manifest(arguments=_arguments(), representations=[rep],
                              targets=[_target_entry("y")], subsample=None)
    paths = BenchmarkResult([_row()], [], manifest).write(tmp_path / "ok")
    loaded = json.loads(paths["manifest"].read_text(), parse_constant=refuse)
    assert loaded["representations"][0]["meta"] == {"perplexity": None, "k": 15}

    bad = BenchmarkResult([_row()], [], _manifest(subsample={"x": float("inf")}))
    with pytest.raises(ValueError):
        bad.write(tmp_path / "bad")


def test_no_comparisons_gives_a_header_only_file(tmp_path):
    result = BenchmarkResult(rows=[_row()], comparisons=[], manifest=_manifest())
    paths = result.write(tmp_path)
    assert paths["comparisons"].read_text().splitlines() == [",".join(COMPARISON_FIELDS)]


def test_write_overwrites(tmp_path):
    first = BenchmarkResult(rows=[_row(representation=f"first_{i}") for i in range(3)],
                            comparisons=[_comparison(), _comparison()],
                            manifest=_manifest(benchmark_id="aaaaaaaaaaaa"))
    second = BenchmarkResult(rows=[_row(representation="second")], comparisons=[],
                             manifest=_manifest(benchmark_id="bbbbbbbbbbbb"))
    first.write(tmp_path)
    paths = second.write(tmp_path)
    results = pd.read_csv(paths["results"], dtype=str)
    assert results["representation"].tolist() == ["second"]
    assert len(pd.read_csv(paths["comparisons"], dtype=str)) == 0
    assert json.loads(paths["manifest"].read_text()) == second.manifest
    assert "first_" not in paths["results"].read_text()


def _sensitive_result():
    rows = [
        _row(target="celltype_qx7", unreachable_classes=json.dumps(["klass_qx7_a"]),
             algorithm="algo_qx7"),
        _row(target="batch_qx7", measure="macro_f1", algorithm="algo_qx7"),
    ]
    comparisons = [_comparison(target="celltype_qx7"), _comparison(target="batch_qx7")]
    manifest = _manifest(
        representations=[{"name": "pre_x", "stage": "pre", "shape": [100, 4],
                          "dtype": "float64", "sparse": False, "fingerprint": "0" * 64,
                          "fit_scope": "unknown", "target_seen_by_pipeline": ["batch_qx7"],
                          "meta": {"algorithm": "algo_qx7"}}],
        targets=[_target_entry("celltype_qx7", removed_classes=["klass_qx7_b"],
                               unreachable_classes=["klass_qx7_a"]),
                 _target_entry("batch_qx7", role="nuisance")],
        subsample={"n_rows_input": 200, "n_rows_used": 100, "max_rows": 100, "seed": 0,
                   "stratified_by": "celltype_qx7", "rows_sha256": "0" * 64},
    )
    return rows, comparisons, manifest


def test_anonymize_leaves_no_target_name_class_label_or_meta(tmp_path):
    rows, comparisons, manifest = _sensitive_result()
    new_rows, new_comparisons, new_manifest = anonymized(rows, comparisons, manifest)
    assert [r["target"] for r in new_rows] == [_sha12("celltype_qx7"), _sha12("batch_qx7")]
    assert json.loads(new_rows[0]["unreachable_classes"]) == [_sha12("klass_qx7_a")]
    assert all("algorithm" not in r for r in new_rows)
    assert [c["target"] for c in new_comparisons] == [_sha12("celltype_qx7"),
                                                      _sha12("batch_qx7")]
    assert new_manifest["anonymized"] is True
    assert new_manifest["targets"][0]["name"] == _sha12("celltype_qx7")
    assert new_manifest["targets"][0]["removed_classes"] == [_sha12("klass_qx7_b")]
    assert new_manifest["targets"][0]["unreachable_classes"] == [_sha12("klass_qx7_a")]
    assert new_manifest["representations"][0]["target_seen_by_pipeline"] == [
        _sha12("batch_qx7")]
    assert "meta" not in new_manifest["representations"][0]
    assert new_manifest["subsample"]["stratified_by"] == _sha12("celltype_qx7")

    paths = BenchmarkResult(rows, comparisons, manifest).write(tmp_path, anonymize=True)
    text = "".join(p.read_text() for p in paths.values())
    for secret in ("celltype_qx7", "batch_qx7", "klass_qx7_a", "klass_qx7_b", "algo_qx7"):
        assert secret not in text
    assert "qx7" not in text
    results = pd.read_csv(paths["results"], dtype=str)
    assert results["target"].tolist() == [_sha12("celltype_qx7"), _sha12("batch_qx7")]
    assert "algorithm" not in results.columns
    assert json.loads(paths["manifest"].read_text())["anonymized"] is True


def test_anonymized_does_not_change_its_inputs(tmp_path):
    rows, comparisons, manifest = _sensitive_result()
    before = copy.deepcopy((rows, comparisons, manifest))
    anonymized(rows, comparisons, manifest)
    BenchmarkResult(rows, comparisons, manifest).write(tmp_path, anonymize=True)
    assert (rows, comparisons, manifest) == before
    assert rows[0]["target"] == "celltype_qx7"
    assert rows[0]["algorithm"] == "algo_qx7"
    assert manifest["targets"][0]["removed_classes"] == ["klass_qx7_b"]
    assert manifest["anonymized"] is False

