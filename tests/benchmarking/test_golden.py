"""The golden test: run_benchmark returns the rows, comparisons and manifest it returned before
the restructure, field by field.

``golden/run_benchmark.json`` was written by ``golden/make_golden.py``. Every recorded key must be
in the live output with an equal value: strings, ints, bools and None with ``==`` and the same
type, floats with ``==`` and no tolerance (the computation must not change). A live key that is
not recorded must be a wall-clock or version field, or in one of the allow-lists below. The
allow-lists are fixed; later groups do not edit them.

Schema names are recorded without their package prefix, and a live schema may carry the old or
the new package name (the old package name before the rename, ``manylatents.benchmarking`` after).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tests.benchmarking.golden.make_golden import (  # noqa: E402
    build_fixtures,
    load_golden,
    run_fixture,
    versions,
)

from manylatents.benchmarking.result import (  # noqa: E402
    COMPARISON_SCHEMA,
    MANIFEST_SCHEMA,
    ROW_SCHEMA,
)

ROW_KEYS_ADDED = {"producer", "stratum", "null_kind"}             # G5a
COMPARISON_KEYS_ADDED = {"producer_a", "producer_b", "stratum"}   # G5a
MANIFEST_KEYS_ADDED = {"protocol_id"}                             # G6a

ROW_KEYS_UNRECORDED = {"seconds", "module_version"}
COMPARISON_KEYS_UNRECORDED = {"module_version"}
MANIFEST_KEYS_UNRECORDED = {"versions", "provenance", "module_version"}
# Built by concatenation, so that the rename of the package does not rewrite these names.
PACKAGE_NAMES = ("manylatents." + "evals", "manylatents." + "benchmarking")

GOLDEN = load_golden()
FIXTURE_NAMES = sorted(GOLDEN["fixtures"])


@pytest.fixture(scope="module")
def live():
    """One run per fixture, shared by the tests of this module."""
    fixtures = build_fixtures()
    assert sorted(fixtures) == FIXTURE_NAMES
    return {name: run_fixture(fixture) for name, fixture in fixtures.items()}


def _skip_on_other_versions():
    if versions() != GOLDEN["versions"]:
        pytest.skip(f"recorded with {GOLDEN['versions']}, installed {versions()}")


def _plain(value):
    """The value after a JSON round trip (tuples become lists; floats stay exact)."""
    return json.loads(json.dumps(value, allow_nan=False))


def _assert_same(recorded: dict, live: dict, *, allowed: set, where: str) -> None:
    live_plain = _plain(live)
    for key, value in recorded.items():
        assert key in live_plain, f"{where}: recorded key {key!r} is missing"
        got = live_plain[key]
        assert type(got) is type(value) and got == value, (
            f"{where}: {key!r} is {got!r}, recorded {value!r}")
    extra = set(live_plain) - set(recorded)
    assert extra <= allowed, f"{where}: keys {sorted(extra - allowed)} are not recorded"


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_golden_rows_are_unchanged(live, name):
    _skip_on_other_versions()
    recorded = GOLDEN["fixtures"][name]["rows"]
    rows = live[name].rows
    assert len(rows) == len(recorded)
    for i, (rec, row) in enumerate(zip(recorded, rows, strict=True)):
        assert isinstance(row["seconds"], float)
        _assert_same(rec, row, allowed=ROW_KEYS_UNRECORDED | ROW_KEYS_ADDED,
                     where=f"{name} row {i}")


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_golden_comparisons_are_unchanged(live, name):
    _skip_on_other_versions()
    recorded = GOLDEN["fixtures"][name]["comparisons"]
    comparisons = live[name].comparisons
    assert len(comparisons) == len(recorded)
    for i, (rec, comparison) in enumerate(zip(recorded, comparisons, strict=True)):
        _assert_same(rec, comparison,
                     allowed=COMPARISON_KEYS_UNRECORDED | COMPARISON_KEYS_ADDED,
                     where=f"{name} comparison {i}")


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_golden_benchmark_id_and_manifest(live, name):
    _skip_on_other_versions()
    recorded = dict(GOLDEN["fixtures"][name]["manifest"])
    recorded_schemas = recorded.pop("schemas")
    manifest = dict(live[name].manifest)
    schemas = manifest.pop("schemas")
    assert manifest["benchmark_id"] == GOLDEN["fixtures"][name]["benchmark_id"]
    _assert_same(recorded, manifest, allowed=MANIFEST_KEYS_UNRECORDED | MANIFEST_KEYS_ADDED,
                 where=f"{name} manifest")
    assert set(schemas) == set(recorded_schemas)
    for key, suffix in recorded_schemas.items():
        assert schemas[key] in {f"{package}/{suffix}" for package in PACKAGE_NAMES}


def test_golden_schemas(live):
    for result in live.values():
        assert result.manifest["schemas"] == {
            "row": ROW_SCHEMA, "comparison": COMPARISON_SCHEMA, "manifest": MANIFEST_SCHEMA,
        }


# --------------------------------------------------------------------------------------------
# Red test of G5a (the benchmarking plan, section 11): the row fields producer, stratum and
# null_kind, and the comparison fields producer_a, producer_b and stratum.
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_golden_new_fields(live, name):
    result = live[name]
    for row in result.rows:
        assert row["producer"] == f"{row['representation']}/{row['reader']}"
        assert row["stratum"] == "all"
        assert row["null_kind"] == ("refit" if row["primary"] else None), row["cell_id"]
    for comparison in result.comparisons:
        assert comparison["stratum"] == "all"
        for side in ("a", "b"):
            assert comparison[f"producer_{side}"] == (
                f"{comparison[f'representation_{side}']}/{comparison[f'reader_{side}']}")
    if name == "unavailable_paths/no_null":
        off = [row for row in result.rows if row["primary"] and row["null_note"] == "null_off"]
        assert off and all(row["null_kind"] == "refit" for row in off)
