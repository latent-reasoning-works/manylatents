"""Record the rows, comparisons and manifest that run_benchmark returns today.

This is a script, not a test module (pytest collects only ``test_*.py``). Run it once from the
repository root to write ``run_benchmark.json`` next to it:

    .venv/bin/python tests/benchmarking/golden/make_golden.py

``build_fixtures()`` rebuilds the inputs of every fixture; ``test_golden.py`` imports it and
compares a live run with the recorded file field by field. Importing this module writes nothing.

The recorded fields exclude the wall-clock field ``seconds`` and the module version (rows,
comparisons and manifest). Schema names are recorded without their package prefix, so that the
file does not change when the package is renamed.
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tests.benchmarking.conftest import make_blobs, make_grouped_classes  # noqa: E402

from manylatents.benchmarking import Representation, Target, run_benchmark  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "run_benchmark.json"
EXCLUDED_ROW_KEYS = ("seconds", "module_version")
EXCLUDED_COMPARISON_KEYS = ("module_version",)
MANIFEST_KEYS = ("benchmark_id", "anonymized", "arguments", "representations", "targets",
                 "subsample")


def _ridge_factory(kind, seed):
    return RidgeClassifier() if kind == "categorical" else Ridge()


def _one_iter_factory(kind, seed):
    return LogisticRegression(max_iter=1) if kind == "categorical" else Ridge()


def _quick_start():
    """The quick start of docs/benchmarking.md, without its ``result.write(...)`` line."""
    rng = np.random.default_rng(0)
    n_donors, per_donor = 20, 30
    n = n_donors * per_donor
    donor = np.repeat([f"donor{i:02d}" for i in range(n_donors)], per_donor)
    batch = np.repeat(np.arange(n_donors) % 2, per_donor)
    cell_type = rng.integers(0, 3, size=n)
    centers = rng.normal(scale=3.0, size=(3, 20))
    X = centers[cell_type] + rng.normal(size=(n, 20))
    X[:, :5] += 2.0 * batch[:, None]
    embedding = X[:, 5:] @ rng.normal(size=(15, 2))
    return {
        "representations": [
            Representation("data", X, stage="pre"),
            Representation("embedding", embedding, stage="post", fit_scope="all_rows"),
        ],
        "targets": [
            Target("cell_type", np.array(["T", "B", "NK"])[cell_type], kind="categorical",
                   role="signal", groups=donor),
            Target("batch", np.array(["run1", "run2"])[batch], kind="categorical",
                   role="nuisance", groups=donor),
        ],
        "options": {},
    }


def _grouped_exact():
    """Six groups: the null enumerates the arrangements exactly."""
    X, y, groups = make_grouped_classes(n_groups=6, rows_per_group=40)
    return {
        "representations": [Representation("data", X, stage="pre"),
                            Representation("embedding", X[:, :2], stage="post")],
        "targets": [Target("y", y, kind="categorical", groups=groups)],
        "options": {"seeds": (0, 1), "n_boot": 200, "n_permutations": 99},
    }


def _continuous_subsample():
    """A continuous signal and a categorical nuisance with missing values; a subsample."""
    X, labels = make_blobs(n=300, n_classes=3, dim=6, seed=3)
    rng = np.random.default_rng(3)
    signal = X[:, 0] + 0.5 * rng.normal(size=300)
    nuisance = labels.copy()
    nuisance[rng.choice(300, size=12, replace=False)] = None
    embedding = X[:, :3] + 0.1 * rng.normal(size=(300, 3))
    return {
        "representations": [Representation("data", X, stage="pre"),
                            Representation("embedding", embedding, stage="post",
                                           fit_scope="train_rows")],
        "targets": [Target("signal", signal, kind="continuous"),
                    Target("cluster", nuisance, kind="categorical", role="nuisance")],
        "options": {"folds": 4, "max_rows": 250, "n_boot": 100, "n_permutations": 19},
    }


def _sparse_custom():
    """A sparse pre, a custom reader, a derived target seen by the pipeline, a nuisance."""
    rng = np.random.default_rng(4)
    n = 200
    codes = rng.permutation(np.arange(n) % 3)
    batch = rng.permutation(np.arange(n) % 2)
    noise = sp.random(n, 30, density=0.2, random_state=4, format="csr")
    shift = sp.csr_matrix((3.0 * codes + 1.0, (np.arange(n), np.zeros(n, dtype=int))),
                          shape=(n, 30))
    X = (noise + shift).tocsr()
    embedding = np.column_stack([codes + 0.3 * rng.normal(size=n), rng.normal(size=n)])
    return {
        "representations": [
            Representation("data", X, stage="pre"),
            Representation("embedding", embedding, stage="post", target_seen_by_pipeline={"y"},
                           meta={"model": "toy", "layer": 2}),
        ],
        "targets": [
            Target("y", np.array([f"k{c}" for c in codes], dtype=object), kind="categorical",
                   source="derived"),
            Target("batch", np.array(["b0", "b1"])[batch], kind="categorical",
                   role="nuisance"),
        ],
        "options": {
            "readers": {"baseline": None, "knn": None, "ridge": functools.partial(_ridge_factory)},
            "n_boot": 50, "n_permutations": 9,
        },
    }


def _unavailable_inputs():
    """300 rows that reach the unavailable paths of the branch.

    - ``data`` is a CSR matrix of 300 x 1,200: knn on it is unavailable.
    - ``two_groups`` has 2 group ids: the design is unavailable.
    - ``cont`` has 3 groups with the same integer multiset of values, so the leave-one-group-out
      train means are equal and the baseline prediction is constant: spearman is unavailable on
      the baseline rows.
    - ``confined`` has class ``b`` only in group 2: one leave-one-group-out fold has a
      single-class train set.
    - The reader ``one_iter`` is a logistic regression with one iteration: a convergence warning
      on every categorical fit.
    """
    rng = np.random.default_rng(5)
    n = 300
    group_of_row = np.repeat(np.arange(3), 100)
    groups3 = np.array([f"g{g}" for g in group_of_row], dtype=object)
    cont = np.concatenate([rng.permutation(np.arange(100) % 10) for _ in range(3)]).astype(float)
    confined = np.array(["a"] * 200 + ["a"] * 70 + ["b"] * 30, dtype=object)
    two = rng.permutation(np.arange(n) % 2)
    two_groups = np.array([f"t{v}" for v in two], dtype=object)
    two_group_ids = np.array([f"h{g}" for g in np.arange(n) % 2], dtype=object)
    codes = np.where(confined == "b", 1, 0)
    noise = sp.random(n, 1200, density=0.01, random_state=5, format="csr")
    shift = sp.csr_matrix((2.0 * codes + 1.0, (np.arange(n), np.zeros(n, dtype=int))),
                          shape=(n, 1200))
    data = (noise + shift).tocsr()
    embedding = np.column_stack([
        cont + 0.5 * rng.normal(size=n), codes + 0.3 * rng.normal(size=n),
        two + 0.3 * rng.normal(size=n), rng.normal(size=n),
    ])
    return {
        "representations": [Representation("data", data, stage="pre"),
                            Representation("embedding", embedding, stage="post")],
        "targets": [
            Target("two_groups", two_groups, kind="categorical", groups=two_group_ids),
            Target("cont", cont, kind="continuous", groups=groups3),
            Target("confined", confined, kind="categorical", groups=groups3),
        ],
    }


def _unavailable(n_boot, n_permutations):
    inputs = _unavailable_inputs()
    inputs["options"] = {
        "readers": {"baseline": None, "knn": None, "linear": None,
                    "one_iter": functools.partial(_one_iter_factory)},
        "n_boot": n_boot, "n_permutations": n_permutations,
    }
    return inputs


def build_fixtures() -> dict[str, dict]:
    """The inputs and options of every fixture, keyed by the fixture name.

    Returns:
        ``{name: {"representations": [...], "targets": [...], "options": {...}}}``. The options
        are the keyword arguments of ``run_benchmark``.
    """
    return {
        "quick_start": _quick_start(),
        "grouped_exact": _grouped_exact(),
        "continuous_subsample": _continuous_subsample(),
        "sparse_custom": _sparse_custom(),
        "unavailable_paths/main": _unavailable(50, 9),
        "unavailable_paths/no_boot": _unavailable(0, 9),
        "unavailable_paths/no_null": _unavailable(50, 0),
    }


def run_fixture(fixture: dict):
    """Run ``run_benchmark`` on one fixture."""
    return run_benchmark(fixture["representations"], fixture["targets"], **fixture["options"])


def versions() -> dict[str, str]:
    """The library versions that the recorded floats depend on."""
    return {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__}


def schema_suffixes(manifest: dict) -> dict[str, str]:
    """The schema names of a manifest without their package prefix (``row@1``, ...)."""
    return {key: name.split("/", 1)[1] for key, name in manifest["schemas"].items()}


def record(result) -> dict:
    """The recorded part of one result, as plain JSON values."""
    rows = [{k: v for k, v in row.items() if k not in EXCLUDED_ROW_KEYS} for row in result.rows]
    comparisons = [{k: v for k, v in c.items() if k not in EXCLUDED_COMPARISON_KEYS}
                   for c in result.comparisons]
    manifest = {key: result.manifest[key] for key in MANIFEST_KEYS}
    manifest["schemas"] = schema_suffixes(result.manifest)
    return json.loads(json.dumps({
        "rows": rows, "comparisons": comparisons,
        "benchmark_id": result.manifest["benchmark_id"], "manifest": manifest,
    }, allow_nan=False))


def _compact(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _pack(items: list[dict]) -> tuple[list[list[str]], list[list]]:
    """Key lists (one per distinct key order) and items as ``[key list index, *values]``."""
    keys, packed = [], []
    for item in items:
        names = list(item)
        if names not in keys:
            keys.append(names)
        packed.append([keys.index(names), *item.values()])
    return keys, packed


def _unpack(keys: list[list[str]], packed: list[list]) -> list[dict]:
    return [dict(zip(keys[item[0]], item[1:], strict=True)) for item in packed]


def dumps(payload: dict) -> str:
    """The JSON text. Rows and comparisons are packed (their keys once per fixture), one per
    line, so that the file stays small and a diff names the changed rows."""
    lines = ["{", f'"versions":{_compact(payload["versions"])},', '"fixtures":{']
    names = sorted(payload["fixtures"])
    for i, name in enumerate(names):
        fixture = payload["fixtures"][name]
        lines.append(f"{_compact(name)}:{{")
        lines.append(f'"benchmark_id":{_compact(fixture["benchmark_id"])},')
        lines.append(f'"manifest":{_compact(fixture["manifest"])},')
        for key, last in (("rows", False), ("comparisons", True)):
            keys, packed = _pack(fixture[key])
            lines.append(f'"{key}_keys":{_compact(keys)},')
            lines.append(f'"{key}":[')
            lines.extend(json.dumps(item, separators=(",", ":"), allow_nan=False)
                         + ("," if j < len(packed) - 1 else "")
                         for j, item in enumerate(packed))
            lines.append("]" if last else "],")
        lines.append("}" if i == len(names) - 1 else "},")
    lines.extend(["}", "}"])
    return "\n".join(lines) + "\n"


def load_golden(path: Path = GOLDEN) -> dict:
    """Read the recorded file: ``{"versions": ..., "fixtures": {name: record}}``, where each
    record has ``rows`` and ``comparisons`` as lists of dicts, ``benchmark_id`` and
    ``manifest``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for fixture in payload["fixtures"].values():
        for key in ("rows", "comparisons"):
            fixture[key] = _unpack(fixture.pop(f"{key}_keys"), fixture[key])
    return payload


def _check_coverage(results: dict) -> None:
    """Assert that the unavailable fixtures reach the paths that they must cover."""
    main = results["unavailable_paths/main"]
    notes = [row["note"] or "" for row in main.rows]
    assert any(row["note"] == "fewer than 3 groups (2)" for row in main.rows)
    assert any(row["representation"] == "data" and row["reader"] == "knn"
               and row["status"] == "unavailable" for row in main.rows)
    assert any(row["reader"] == "baseline" and row["measure"] == "spearman"
               and row["status"] == "unavailable" for row in main.rows)
    assert any("single_class_train_folds=" in note for note in notes)
    assert any("convergence_warning_folds=" in note for note in notes)
    assert any(row["interval_note"] and "interval_off" in row["interval_note"]
               for row in results["unavailable_paths/no_boot"].rows)
    assert any(row["null_note"] == "null_off"
               for row in results["unavailable_paths/no_null"].rows)
    assert results["continuous_subsample"].manifest["subsample"] is not None
    grouped = [row for row in results["grouped_exact"].rows if row["primary"]]
    assert grouped and all(row["exact"] for row in grouped if row["status"] == "ok")


def main() -> None:
    results = {name: run_fixture(fixture) for name, fixture in build_fixtures().items()}
    _check_coverage(results)
    payload = {"versions": versions(),
               "fixtures": {name: record(result) for name, result in results.items()}}
    text = dumps(payload)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else GOLDEN
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
