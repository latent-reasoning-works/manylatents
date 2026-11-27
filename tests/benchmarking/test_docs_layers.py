"""Red tests of G8 (the benchmarking plan, section 23): the guide, the CHANGELOG line and the
.plan lines. The plan gives these as checks; these tests make them executable.

The paths are those after the rename of G1 (``docs/benchmarking.md``). The old package name is
built by concatenation, so that the rename does not rewrite it.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OLD = "manylatents." + "evals"
NEW = "manylatents.benchmarking"
SECTIONS = ("What it answers", "A seam, not a host", "Terms", "Quick start", "The layers",
            "Tasks and splits", "Producers", "Measures", "The score table",
            "The reference table format", "Statistics", "Suites",
            "Trained and pretrained models", "Saved probes", "Wiring", "The result",
            "Not in v0.1")


def _headings(text):
    return {line[3:].strip() for line in text.splitlines() if line.startswith("## ")}


@pytest.mark.source_checkout
def test_guide_has_the_sections_of_the_layers():
    page = ROOT / "docs" / "benchmarking.md"
    assert page.is_file()
    text = page.read_text()
    missing = [name for name in SECTIONS if name not in _headings(text)]
    assert missing == []
    assert f"from {NEW} import" in text
    assert "manylatents.metrics.prediction" in text
    assert "Runs N' Poses" in text
    assert not re.search(re.escape(OLD) + r"(?![A-Za-z0-9_])", text)


@pytest.mark.source_checkout
def test_changelog_line():
    text = (ROOT / "CHANGELOG.md").read_text()
    assert f"- `{NEW}` (v0.1):" in text
    assert "`producer`, `stratum` or `null_kind`" in text
    assert not re.search(r"`" + re.escape(OLD) + r"`", text)


@pytest.mark.source_checkout
def test_plan_lines():
    text = (ROOT / "docs" / "notes" / "plan.md").read_text()
    assert f"* {OLD} is now {NEW}: tasks, splits, producers, score table, statistics." in text
    assert re.search(r"\* tests/benchmarking: \d+ passed\.", text)
