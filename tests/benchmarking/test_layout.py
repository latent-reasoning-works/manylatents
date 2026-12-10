"""The package is called manylatents.benchmarking; the old name is gone."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Built by concatenation, so that this file does not hold the old names.
OLD = "manylatents." + "evals"
OLD_TESTS = "tests." + "evals"


def test_no_evals_package():
    """A stale local __pycache__/ folder at the old package path fails this test on purpose.

    A folder holding only __pycache__ is found as a namespace package; remove the folder.
    """
    assert importlib.util.find_spec(OLD) is None
    assert not (REPO / "manylatents" / "evals").exists()


def test_nothing_imports_the_old_name():
    patterns = [re.compile(re.escape(name) + r"(?![A-Za-z0-9_])") for name in (OLD, OLD_TESTS)]
    offending = []
    for root in (REPO / "manylatents", REPO / "tests" / "benchmarking"):
        for path in sorted(root.rglob("*.py")):
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if any(pattern.search(line) for pattern in patterns):
                    offending.append(f"{path.relative_to(REPO)}:{number}")
    assert not offending, "\n".join(offending)
