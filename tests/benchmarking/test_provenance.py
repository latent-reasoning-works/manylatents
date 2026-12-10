"""Every manifest carries when, from which code and lock, and on what machine it ran."""
import datetime as dt

import numpy as np

from manylatents.benchmarking import Representation, Target, run_benchmark
from manylatents.benchmarking.result import benchmark_id


def _result():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 4))
    labels = np.repeat(np.arange(3), 20)
    return run_benchmark([Representation("pre", x, stage="pre")],
                         [Target("t", labels, kind="categorical")], n_boot=10, n_permutations=9)


def test_manifest_has_provenance():
    prov = _result().manifest["provenance"]
    assert set(prov) == {"run_at", "code_commit", "code_dirty", "lock_sha256", "hardware"}
    assert dt.datetime.fromisoformat(prov["run_at"]).tzinfo is not None
    assert prov["code_commit"] is None or len(prov["code_commit"]) == 40
    assert prov["lock_sha256"] is None or len(prov["lock_sha256"]) == 64
    assert {"machine", "system", "cpu_count", "threads"} <= set(prov["hardware"])


def test_provenance_does_not_change_the_benchmark_id():
    manifest = _result().manifest
    changed = {**manifest, "provenance": {"run_at": "2000-01-01T00:00:00+00:00"}}
    assert benchmark_id(changed) == manifest["benchmark_id"]
