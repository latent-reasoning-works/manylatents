"""The score table, its files, external scores and success rules (G4b1, G4b2, G4c of the
benchmarking plan).

This module is a stub. Its names exist so that the red tests import; each raises
``NotImplementedError`` until its group builds it.
"""
from __future__ import annotations

SCORE_SCHEMA = "manylatents.benchmarking/score@1"
SCORE_FIELDS = ("task", "split_id", "seed", "fold", "model", "item_id", "group", "stratum",
                "measure", "level", "value", "status", "note")


def _todo(name, group):
    raise NotImplementedError(f"{name} comes in {group}")


class ScoreTable:
    """Scored items and sets of one or more tasks (G4b1; files in G4b2)."""

    def __init__(self, *args, **kwargs):
        _todo("ScoreTable", "G4b1")

    @classmethod
    def read(cls, folder):
        _todo("ScoreTable.read", "G4b2")


def score(task, split, predictions, measures):
    """Score the predictions of a task (G4b1)."""
    _todo("score", "G4b1")


def protocol_id(tasks, splits, measures):
    """The hash of the tasks, split plans and measure names (G4b1)."""
    _todo("protocol_id", "G4b1")


def ExternalMeasure(name, higher_is_better, missing_value=None):  # noqa: N802
    """An item measure whose values come from an external scorer (G4c)."""
    _todo("ExternalMeasure", "G4c")


class ExternalScores:
    """Per-item scores from an external table (G4c)."""

    def __init__(self, *args, **kwargs):
        _todo("ExternalScores", "G4c")

    @classmethod
    def read(cls, source, *, task, split, measures):
        _todo("ExternalScores.read", "G4c")


class SuccessRule:
    """An item indicator from thresholds on other item measures (G4c)."""

    def __init__(self, *args, **kwargs):
        _todo("SuccessRule", "G4c")
