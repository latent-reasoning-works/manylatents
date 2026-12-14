"""Define reproducible benchmark suites and run their statistical summaries."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from manylatents.benchmarking.inputs import sha12
from manylatents.benchmarking.measures import Measure, get_measure
from manylatents.benchmarking.producers import Producer
from manylatents.benchmarking.result import BenchmarkResult
from manylatents.benchmarking.scores import ScoreTable, protocol_id, score
from manylatents.benchmarking.splits import SplitPlan, external_split, holdout_split, make_splits
from manylatents.benchmarking.stats import Primary, check_statistics_arguments, summarize
from manylatents.benchmarking.tasks import Task


def _split_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a split specification into JSON-compatible values.

    Args:
        spec: Split kind and its arguments.

    Returns:
        A plain dictionary with defaults for the selected kind.

    Raises:
        ValueError: A key or kind is unknown, or holdout items are missing.
    """
    allowed = {
        "kfold": {"kind", "folds", "seeds"},
        "holdout": {"kind", "test_items", "seeds"},
        "external": {"kind", "training_cutoff"},
    }
    kind = spec.get("kind", "kfold")
    if kind not in allowed:
        raise ValueError(f"unknown split kind {kind!r}")
    for key in spec:
        if key not in allowed[kind]:
            raise ValueError(f"split key {key!r} does not apply to {kind!r}")
    result = {"kind": str(kind)}
    if kind == "external":
        cutoff = spec.get("training_cutoff")
        result["training_cutoff"] = None if cutoff is None else str(cutoff)
    else:
        result["seeds"] = [int(seed) for seed in spec.get("seeds", [0])]
        if kind == "kfold":
            result["folds"] = int(spec.get("folds", 5))
        else:
            if "test_items" not in spec:
                raise ValueError("holdout splits require test_items")
            result["test_items"] = [str(item) for item in spec["test_items"]]
    return result


@dataclass(frozen=True, eq=False)
class Suite:
    """Collect tasks, producers, measures, splits, and statistics options.

    Args:
        name: Suite name recorded in the manifest.
        tasks: Tasks with unique names.
        producers: Producers with unique names, in execution order.
        measures: Registered measure names or Measure objects, in scoring order.
        primary: Selection of primary rows for decisions.
        splits: Shared split specification or specifications keyed by task name.
        options: Keyword arguments for summarize other than primary.

    Raises:
        TypeError: Primary or a measure has an invalid type.
        ValueError: Names repeat, a primary is lower-is-better, or options are invalid.
    """

    name: str
    tasks: tuple[Task, ...]
    producers: tuple[Producer, ...]
    measures: tuple[str | Measure, ...]
    primary: Primary
    splits: Mapping[str, Mapping[str, Any]] | Mapping[str, Any] | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    _resolved_measures: tuple[Measure, ...] = field(init=False, repr=False)
    _split_specs: dict[str, dict[str, Any]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate inputs and store normalized copies of their containers."""
        for name in ("tasks", "producers", "measures"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name, values in (("task", self.tasks), ("producer", self.producers)):
            names = [value.name for value in values]
            if len(names) != len(set(names)):
                raise ValueError(f"{name} names must be unique")
        if not isinstance(self.primary, Primary):
            raise TypeError("primary must be a Primary")
        resolved = []
        for measure in self.measures:
            if isinstance(measure, str):
                try:
                    resolved.append(get_measure(measure))
                except KeyError as exc:
                    raise ValueError(f"unknown measure {measure!r}") from exc
            elif isinstance(measure, Measure):
                resolved.append(measure)
            else:
                raise TypeError("measures must be names or Measure objects")
        measures = {measure.name: measure for measure in resolved}
        if len(measures) != len(resolved):
            raise ValueError("measure names must be unique")
        object.__setattr__(self, "_resolved_measures", tuple(resolved))
        for task in self.tasks:
            name = self.primary.measure_for(task.kind)
            measure = measures.get(name)
            if measure is None:
                if name is None:
                    continue
                try:
                    measure = get_measure(name)
                except KeyError:
                    continue
            if task.kind in measure.kinds and not measure.higher_is_better:
                raise ValueError(
                    f"primary measure {name} is lower-is-better; v0.1 decides only on "
                    "higher-is-better measures (use a success rule)"
                )
        supplied = {} if self.splits is None else dict(self.splits)
        task_names = {task.name for task in self.tasks}
        per_task = all(key in task_names and isinstance(value, Mapping)
                       for key, value in supplied.items())
        if per_task:
            specs = {task.name: _split_spec(supplied.get(task.name, {})) for task in self.tasks}
        else:
            shared = _split_spec(supplied)
            specs = {task.name: _split_spec(shared) for task in self.tasks}
        object.__setattr__(self, "_split_specs", specs)
        object.__setattr__(self, "splits", {
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in supplied.items()
        } if self.splits is not None else None)
        options = dict(self.options)
        allowed = {"n_boot", "n_permutations", "alpha", "margin", "by_stratum",
                   "comparisons", "baseline"}
        for key in options:
            if key not in allowed:
                raise ValueError(f"unknown option {key!r}")
        defaults = {"n_boot": 1000, "n_permutations": 99, "alpha": 0.05, "margin": 0.05}
        checked = check_statistics_arguments(
            **{key: options.get(key, value) for key, value in defaults.items()}
        )
        for key, value in zip(defaults, checked, strict=True):
            if key in options:
                options[key] = value
        if "comparisons" in options:
            comparisons = options["comparisons"]
            if isinstance(comparisons, str):
                raise TypeError("comparisons must be a collection of names, not a string")
            comparisons = list(comparisons)
            if not all(isinstance(name, str) for name in comparisons):
                raise TypeError("comparisons must contain only strings")
            options["comparisons"] = [str(name) for name in comparisons]
        object.__setattr__(self, "options", options)

    def split_plans(self) -> dict[str, SplitPlan]:
        """Build the specified plan for each task.

        Returns:
            Split plans keyed by task name.
        """
        plans = {}
        for task in self.tasks:
            spec = self._split_specs[task.name]
            if spec["kind"] == "kfold":
                plan = make_splits(task, folds=spec["folds"], seeds=spec["seeds"])
            elif spec["kind"] == "holdout":
                plan = holdout_split(task, spec["test_items"], seeds=spec["seeds"])
            else:
                plan = external_split(task, training_cutoff=spec["training_cutoff"])
            plans[task.name] = plan
        return plans

    def digest(self) -> str:
        """Hash the suite's tasks, producers, measures, primary, splits, and options.

        Returns:
            A deterministic twelve-character hexadecimal digest.
        """
        plans = self.split_plans()
        primary_measure = self.primary.measure
        payload = {
            "name": self.name,
            "tasks": [protocol_id({task.name: task}, {task.name: plans[task.name]}, ())
                      for task in sorted(self.tasks, key=lambda task: task.name)],
            "producers": [[producer.name, producer.fingerprint()] for producer in self.producers],
            "measures": [measure.name for measure in self._resolved_measures],
            "primary": {
                "measure": dict(primary_measure) if isinstance(primary_measure, Mapping)
                else primary_measure,
                "reader": self.primary.reader,
                "producers": None if self.primary.producers is None
                else list(self.primary.producers),
            },
            "splits": self._split_specs,
            "options": self.options,
        }
        return sha12(json.dumps(payload, sort_keys=True))

    def protocol_digest(self) -> str:
        """Hash tasks, splits, and measures independently of producers and options.

        Returns:
            The protocol identifier for the suite's generated score table.
        """
        return protocol_id(
            {task.name: task for task in self.tasks}, self.split_plans(), self._resolved_measures
        )


def run_suite(suite: Suite, *, external: ScoreTable | None = None) -> BenchmarkResult:
    """Produce scores and summarize a suite, optionally adding external scores.

    Args:
        suite: Validated suite to run.
        external: Optional scores with suite task names and matching split identifiers.

    Returns:
        Statistical results with the score table and suite identity in the manifest.

    Raises:
        TypeError: Suite or external has an invalid type.
        ValueError: External tasks or splits differ, or there are no scores.
    """
    if not isinstance(suite, Suite):
        raise TypeError("suite must be a Suite")
    if external is not None and not isinstance(external, ScoreTable):
        raise TypeError("external must be a ScoreTable or None")
    plans = suite.split_plans()
    table = None
    if suite.producers:
        for task in suite.tasks:
            predictions = [producer.produce(task, plans[task.name]) for producer in suite.producers]
            part = score(task, plans[task.name], predictions, suite._resolved_measures)
            table = part if table is None else table.concat(part)
        if table is not None:
            table = replace(
                table, producers={producer.name: producer for producer in suite.producers}
            )
    if external is not None:
        for name in external.tasks:
            if name not in plans:
                raise ValueError(f"external task {name!r} is not in the suite")
            if external.splits[name].split_id != plans[name].split_id:
                raise ValueError(f"external task {name!r} has a different split_id")
        table = external if table is None else table.concat(external)
    if table is None:
        raise ValueError("a suite without producers needs external scores")
    result = summarize(table, primary=suite.primary, **suite.options)
    result.manifest["suite"] = {"name": suite.name, "digest": suite.digest()}
    return result
