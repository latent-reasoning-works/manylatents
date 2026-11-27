"""Statistics over a score table (G5a to G5d of the benchmarking plan).

This module is a stub. Its names exist so that the red tests import; each raises
``NotImplementedError`` until its group builds it. G5a moves the row, null and comparison
builders of ``run.py`` here.
"""
from __future__ import annotations


def _todo(name, group):
    raise NotImplementedError(f"{name} comes in {group}")


class Primary:
    """The primary measure, and the reader or producers it applies to (G5b1)."""

    def __init__(self, *args, **kwargs):
        _todo("Primary", "G5b1")


def _value_rows(table, *, primary, n_boot, alpha, margin):
    """The value, interval and row fields per (task, model, measure) (G5b1)."""
    _todo("_value_rows", "G5b1")


def summarize(table, **kwargs):
    """Rows, comparisons and manifest of a score table (G5b2)."""
    _todo("summarize", "G5b2")


def build_summary_manifest(*args, **kwargs):
    """The manifest of ``summarize`` (G5b2)."""
    _todo("build_summary_manifest", "G5b2")


def merge_scores(tables):
    """Merge the score tables of several jobs (G5d)."""
    _todo("merge_scores", "G5d")
