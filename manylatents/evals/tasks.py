"""Tasks: items with ids, a truth, and optional groups and strata (G2 of the benchmarking plan).

This module is a stub. Its names exist so that the red tests import; each raises
``NotImplementedError`` until G2 builds it.
"""
from __future__ import annotations

TASK_KINDS = ("categorical", "continuous", "object")


def row_item_ids(n):
    """The ids ``"0"`` .. ``str(n - 1)`` of row-aligned items (G2)."""
    raise NotImplementedError("row_item_ids comes in G2")


class Task:
    """Items with ids, a truth, a kind, a role, a source, and optional groups and strata (G2)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Task comes in G2")
