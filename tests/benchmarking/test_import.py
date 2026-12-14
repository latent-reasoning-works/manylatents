"""manylatents.benchmarking loads no torch, on import or on a run; its public names; its docs
page."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HEAVY = ("torch", "lightning", "pytorch_lightning", "torchmetrics", "hydra")
REPORT = ("import sys\n"
          f"print('LOADED=' + ','.join(m for m in {HEAVY!r} if m in sys.modules))\n")
RUN_CODE = """
import numpy as np
from manylatents.benchmarking import Representation, Target, run_benchmark
rng = np.random.default_rng(0)
codes = rng.permutation(np.arange(120) % 2)
X = rng.normal(size=(120, 4)) + codes[:, None]
y = np.array(["a", "b"], dtype=object)[codes]
result = run_benchmark([Representation("data", X, stage="pre")],
                       [Target("y", y, kind="categorical")], n_boot=20, n_permutations=9)
assert result.rows
"""
PUBLIC_NAMES = ["Representation", "Target", "run_benchmark", "BenchmarkResult", "ROW_SCHEMA",
                "COMPARISON_SCHEMA", "MANIFEST_SCHEMA", "ROW_FIELDS", "COMPARISON_FIELDS",
                "MODULE_VERSION"]
# Each group appends its names (the benchmarking plan, section 2.1); the lists after G2 and G3a.
PUBLIC_NAMES_G2 = PUBLIC_NAMES + ["Task", "SplitPlan", "make_splits", "holdout_split",
                                  "external_split"]
PUBLIC_NAMES_G3A = PUBLIC_NAMES_G2 + ["Producer", "Predictions", "SeedPredictions",
                                     "ReaderProducer", "GivenPredictions"]
PUBLIC_NAMES_G3B = PUBLIC_NAMES_G3A + ["LinearProbe", "fit_linear_probe", "LoadedProbe",
                                     "save_knn_reference"]

# G4b1 appends the score table names (the benchmarking plan, section 2.1).
PUBLIC_NAMES_G4B1 = PUBLIC_NAMES_G3B + ["ScoreTable", "score", "SCORE_SCHEMA", "SCORE_FIELDS"]
# G4c appends the external scores, success rules and sources.
PUBLIC_NAMES_G4C = PUBLIC_NAMES_G4B1 + ["ExternalMeasure", "ExternalScores", "SuccessRule",
                                       "BenchmarkSource", "LoadedBenchmark", "TableSource"]
# G5b1 appends Primary.
PUBLIC_NAMES_G5B1 = PUBLIC_NAMES_G4C + ["Primary"]
# G5b2 appends summarize.
PUBLIC_NAMES_G5B2 = PUBLIC_NAMES_G5B1 + ["summarize"]
# G5d appends merge_scores.
PUBLIC_NAMES_G5D = PUBLIC_NAMES_G5B2 + ["merge_scores"]
# G6b appends Suite and run_suite.
PUBLIC_NAMES_G6B = PUBLIC_NAMES_G5D + ["Suite", "run_suite"]


def _loaded_heavy_modules(code):
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=ROOT, timeout=120)
    assert proc.returncode == 0, proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.startswith("LOADED=")]
    assert lines, proc.stdout
    return [name for name in lines[-1][len("LOADED="):].split(",") if name]


def test_import_does_not_load_torch():
    assert _loaded_heavy_modules("import manylatents.benchmarking\n" + REPORT) == []


def test_a_run_does_not_load_torch():
    assert _loaded_heavy_modules(RUN_CODE + REPORT) == []


def test_public_names():
    import manylatents.benchmarking as evals

    assert evals.__all__ == PUBLIC_NAMES_G6B
    for name in PUBLIC_NAMES_G6B:
        assert hasattr(evals, name)
    assert evals.MODULE_VERSION == "0.1.0"
    assert not hasattr(evals, "__version__")
    assert evals.ROW_SCHEMA == "manylatents.benchmarking/row@1"


@pytest.mark.source_checkout
def test_docs_page_is_in_the_nav():
    import yaml

    nav = yaml.safe_load((ROOT / "mkdocs.yml").read_text())["nav"]
    assert {"Benchmarks": "benchmarking.md"} in nav
    page = ROOT / "docs" / "benchmarking.md"
    assert page.is_file()
    assert "run_benchmark" in page.read_text()


# Red test of G2 to G6b (the benchmarking plan, section 2.1): the public names after G6b. Each
# group appends its names; this test passes when G6b is built.
PUBLIC_NAMES_AFTER_THE_LAYERS = PUBLIC_NAMES + [
    "Task", "SplitPlan", "make_splits", "holdout_split", "external_split",
    "Producer", "Predictions", "SeedPredictions", "ReaderProducer", "GivenPredictions",
    "LinearProbe", "fit_linear_probe", "LoadedProbe", "save_knn_reference",
    "ScoreTable", "score", "SCORE_SCHEMA", "SCORE_FIELDS",
    "ExternalMeasure", "ExternalScores", "SuccessRule", "BenchmarkSource", "LoadedBenchmark",
    "TableSource",
    "Primary",
    "summarize",
    "merge_scores",
    "Suite", "run_suite"]


def test_public_names_after_the_layers():
    import manylatents.benchmarking as evals

    assert evals.__all__ == PUBLIC_NAMES_AFTER_THE_LAYERS
    for name in PUBLIC_NAMES_AFTER_THE_LAYERS:
        assert hasattr(evals, name)
