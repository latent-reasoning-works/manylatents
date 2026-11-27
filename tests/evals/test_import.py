"""manylatents.evals loads no torch, on import or on a run; its public names; its docs page."""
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
from manylatents.evals import Representation, Target, run_benchmark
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


def _loaded_heavy_modules(code):
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=ROOT, timeout=120)
    assert proc.returncode == 0, proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.startswith("LOADED=")]
    assert lines, proc.stdout
    return [name for name in lines[-1][len("LOADED="):].split(",") if name]


def test_import_does_not_load_torch():
    assert _loaded_heavy_modules("import manylatents.evals\n" + REPORT) == []


def test_a_run_does_not_load_torch():
    assert _loaded_heavy_modules(RUN_CODE + REPORT) == []


def test_public_names():
    import manylatents.evals as evals

    assert evals.__all__ == PUBLIC_NAMES
    for name in PUBLIC_NAMES:
        assert hasattr(evals, name)
    assert evals.MODULE_VERSION == "0.1.0"
    assert not hasattr(evals, "__version__")
    assert evals.ROW_SCHEMA == "manylatents.evals/row@1"


@pytest.mark.source_checkout
def test_docs_page_is_in_the_nav():
    import yaml

    nav = yaml.safe_load((ROOT / "mkdocs.yml").read_text())["nav"]
    assert {"Benchmarks": "evals.md"} in nav
    page = ROOT / "docs" / "evals.md"
    assert page.is_file()
    assert "run_benchmark" in page.read_text()
