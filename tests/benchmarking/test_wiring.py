"""Red tests of G7a and G7b (the benchmarking plan, sections 21 and 22): target specs,
run_experiment, api.run, the benchmark config group and main._instantiate_benchmark.

The plan writes ``api.run(data="gaussian_blobs", ...)``; the registry name of that dataset for
``api.run`` is ``gaussian_blob`` (``gaussian_blobs`` is the Hydra config name), so these tests
use ``gaussian_blob``.
"""
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from manylatents.benchmarking.result import BenchmarkResult
from manylatents.evaluate import evaluate

from .conftest import make_blobs

CONFIGS = Path(__file__).resolve().parents[2] / "manylatents" / "configs"
FAST = {"readers": ("baseline", "knn"), "folds": 3, "n_boot": 0, "n_permutations": 0}
RUN = {"data": "gaussian_blob", "data_kwargs": {"n_samples": 300}, "seed": 0}


class _Dataset:
    def __init__(self, n=150):
        data, y = make_blobs(n=n, n_classes=3, dim=6, seed=0)
        self.data = data
        self.labels = np.array([int(v[1:]) for v in y])
        self.batch_ids = np.array(["b0", "b1", "b2"] * (n // 3), dtype=object)
        self.metadata = pd.DataFrame({"donor": [f"d{i % 5}" for i in range(n)]})

    def get_labels(self):
        return self.labels


@pytest.fixture
def bench_calls(monkeypatch):
    """Record the targets of each run_benchmark call that evaluate() makes."""
    import manylatents.benchmarking as evals_pkg
    import manylatents.benchmarking.run as run_mod
    import manylatents.evaluate as evaluate_mod

    real = run_mod.run_benchmark
    calls = []

    def spy(representations, targets, **kwargs):
        calls.append(list(targets))
        return real(representations, targets, **kwargs)

    monkeypatch.setattr(evals_pkg, "run_benchmark", spy)
    monkeypatch.setattr(run_mod, "run_benchmark", spy)
    monkeypatch.setattr(evaluate_mod, "run_benchmark", spy, raising=False)
    return calls


# ---------------------------------------------------------------- G7a: target specs


def test_target_specs_from_labels_attr_and_metadata(bench_calls):
    dataset = _Dataset()
    specs = [{"from": "labels", "kind": "categorical"},
             {"from": "attr:batch_ids", "kind": "categorical", "role": "nuisance"},
             {"from": "metadata.donor", "kind": "categorical", "name": "donor_t",
              "groups": "metadata.donor"}]
    out = evaluate(dataset.data[:, :2], dataset=dataset, targets=specs, benchmark=FAST)
    assert {r["target"] for r in out["benchmark"].rows} == {"labels", "batch_ids", "donor_t"}
    targets = {t.name: t for t in bench_calls[-1]}
    assert list(targets["labels"].values) == [str(v) for v in dataset.labels]
    assert list(targets["batch_ids"].values) == list(dataset.batch_ids)
    assert targets["batch_ids"].role == "nuisance"
    assert list(targets["donor_t"].values) == list(dataset.metadata["donor"])
    assert list(targets["donor_t"].groups) == list(dataset.metadata["donor"])


def test_target_spec_errors_name_the_source():
    dataset = _Dataset()
    with pytest.raises(ValueError, match="metadata.batch"):
        evaluate(dataset.data[:, :2], dataset=dataset,
                 targets=[{"from": "metadata.batch", "kind": "categorical"}], benchmark=FAST)
    with pytest.raises(ValueError, match="attr:nope"):
        evaluate(dataset.data[:, :2], dataset=dataset,
                 targets=[{"from": "attr:nope", "kind": "categorical"}], benchmark=FAST)


# ---------------------------------------------------------------- G7a: run_experiment


def _run_experiment(**kwargs):
    from manylatents.api import _resolve_algorithm, _resolve_datamodule
    from manylatents.experiment import run_experiment

    datamodule = _resolve_datamodule(data="gaussian_blob", seed=0, n_samples=300)
    algorithm = _resolve_algorithm(algorithm="pca", datamodule=datamodule, seed=0)
    return run_experiment(datamodule=datamodule, algorithm=algorithm, trainer=None, seed=0,
                          **kwargs)


def test_run_experiment_puts_the_benchmark_beside_the_scores():
    wandb_run = MagicMock()
    result = _run_experiment(metrics=["trustworthiness"], targets="labels", benchmark=FAST,
                             wandb_run=wandb_run)
    assert isinstance(result["benchmark"], BenchmarkResult)
    assert "benchmark" not in result["scores"]
    for call in wandb_run.log.call_args_list:
        for value in call.args[0].values():
            assert not isinstance(value, BenchmarkResult)


def test_run_experiment_with_targets_and_no_metrics():
    result = _run_experiment(metrics=None, targets="labels", benchmark=FAST)
    assert isinstance(result["benchmark"], BenchmarkResult)
    assert result["benchmark"].rows
    assert result["scores"] == {}


# ---------------------------------------------------------------- G7a: api.run


def _recorded(rows):
    return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]


def test_api_run_matches_a_direct_call():
    from manylatents.api import _resolve_datamodule, run

    benchmark = {"n_boot": 0, "n_permutations": 9}
    result = run(algorithm="pca", targets="labels", benchmark=benchmark, **RUN)
    datamodule = _resolve_datamodule(data="gaussian_blob", seed=0, n_samples=300)
    datamodule.setup()
    direct = evaluate(np.asarray(result["embeddings"]), dataset=datamodule.test_dataset,
                      targets="labels", benchmark=benchmark)
    assert _recorded(result["benchmark"].rows) == _recorded(direct["benchmark"].rows)


def test_api_run_refuses_benchmark_without_targets():
    from manylatents.api import run

    with pytest.raises(ValueError):
        run(algorithm="pca", benchmark={"n_boot": 0}, **RUN)


def test_api_run_does_not_forward_targets_to_the_algorithm(monkeypatch):
    import manylatents.algorithms.latent as latent_pkg
    from manylatents.algorithms.latent.dr_noop import NoOpModule
    from manylatents.api import run

    seen = []

    class Spy(NoOpModule):
        def __init__(self, **kwargs):
            seen.append(dict(kwargs))
            kwargs.pop("targets", None)
            kwargs.pop("benchmark", None)
            super().__init__(**kwargs)

    # The string form builds the algorithm from **kwargs, so a forwarded argument reaches Spy.
    monkeypatch.setattr(latent_pkg, "get_algorithm", lambda name: Spy)
    result = run(algorithm="spy", targets="labels", benchmark=FAST, **RUN)
    assert seen and all("targets" not in kw and "benchmark" not in kw for kw in seen)
    assert isinstance(result["benchmark"], BenchmarkResult)


# ---------------------------------------------------------------- G7b: config group and main


def _compose(overrides):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    import manylatents.configs  # noqa: F401  (ConfigStore registration)

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIGS.resolve()), version_base="1.3"):
        return compose(config_name="config", overrides=overrides)


@pytest.fixture
def restore_manylatents_logger():
    """main() calls setup_logging, which sets propagate=False on the manylatents logger.

    Without this, caplog in later test files sees no manylatents records.
    """
    import logging

    logger = logging.getLogger("manylatents")
    saved = (list(logger.handlers), logger.level, logger.propagate)
    yield
    logger.handlers[:] = saved[0]
    logger.setLevel(saved[1])
    logger.propagate = saved[2]


def test_main_with_benchmark_default_matches_api_run(restore_manylatents_logger):
    from manylatents.api import run
    from manylatents.main import main

    cfg = _compose(["algorithms/latent=pca", "data=gaussian_blobs", "data.n_samples=300",
                    "benchmark=default", "+benchmark.options.n_boot=0",
                    "benchmark.options.n_permutations=9", "logger=none", "seed=0"])
    result = main.__wrapped__(cfg) if hasattr(main, "__wrapped__") else main(cfg)
    targets = OmegaConf.to_container(cfg.benchmark.targets, resolve=True)
    # gaussian_blobs.yaml sets centers: 5; the datamodule's own default is None (3 centers).
    direct = run(algorithm="pca", targets=targets,
                 benchmark={"folds": 5, "n_boot": 0, "n_permutations": 9},
                 **{**RUN, "data_kwargs": {"n_samples": 300, "centers": cfg.data.centers}})
    assert _recorded(result["benchmark"].rows) == _recorded(direct["benchmark"].rows)


def test_instantiate_benchmark_refuses_unknown_keys():
    import manylatents.main as main_mod

    cfg = OmegaConf.create({"benchmark": {"target": [{"from": "labels",
                                                      "kind": "categorical"}],
                                          "options": {}}})
    with pytest.raises(ValueError, match="target"):
        main_mod._instantiate_benchmark(cfg)
    assert main_mod._instantiate_benchmark(OmegaConf.create({"benchmark": None})) == (None,
                                                                                     None)
