# `manylatents.benchmarking` v0.1: implementation plan

Status: draft, 2026-11-27. Branch `feat/evals-layers`. Base: `3ade43e`.
Contract: `docs/plans/2026-11-27-evals-layers-design.md` (the design). Where this plan and the design differ, the design
wins, except for the decisions in section 1. Those are deliberate, and César must confirm them before G1 starts.

Today the branch has `manylatents/evals/` (inputs, folds, readers, measures, resample, null, result, run), 206 tests in
`tests/evals/`, and `evaluate(targets=, benchmark=)`. This plan turns that code into the three layers of the design
without a change to any number that `run_benchmark` returns.

## 0. Order and shared rules

| Group | Builds | Needs |
|---|---|---|
| G1 | Pure refactor: the package rename, the golden rows, the measures' second import path | nothing |
| G2 | `Task`, `Target` as a row-aligned task, `SplitPlan` (`splits.py`) | G1 |
| G3 | `Producer`, `Predictions`, `ReaderProducer`, `GivenPredictions`, saved probes, `LoadedProbe` | G2 |
| G4 | `Measure` with `level` and `aggregate`, item measures, success rules, `ScoreTable`, `ExternalScores`, `BenchmarkSource`, `TableSource` | G3 |
| G5 | `summarize` over a score table: strata, `null_kind`, `model_minus_model`, refusals | G4 |
| G6 | `run_benchmark` on the layers, `Suite`, `run_suite`, the new `evaluate()` inputs | G5 |
| G7 | The `benchmark` config group, `main.py`, `api.run`, `run_experiment`, merged score tables | G6 |
| G8 | `docs/benchmarking.md`, the CHANGELOG line, `docs/notes/plan.md` | G7 |

Run the groups one after another, in the order of the table. No two groups run at the same time. They share one
worktree, one branch and one git index.

Shared rules (each brief repeats them):

- Work only in `/Users/cmvcordova/code/lrw/manylatents-evals-layers`, branch `feat/evals-layers`. Do not touch any other
  worktree.
- The env `.venv` is ready. Run Python as `.venv/bin/python`. Never pip, never `uv pip install`, never `uv add`. Do not
  change `pyproject.toml` dependencies, `uv.lock` or any pin.
- Test command base: `cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest`. Each brief
  names its own files first, then `tests/benchmarking -q`.
- Package code under `manylatents/benchmarking/` imports only the standard library, numpy, scipy, pandas,
  scikit-learn and `manylatents.utils.exceptions`. It never imports torch, lightning, hydra, `manylatents.metrics`,
  `manylatents.api`, `manylatents.evaluate` or `manylatents.experiment`. `test_import_does_not_load_torch` and
  `test_a_run_does_not_load_torch` must stay green after every commit.
- Style: `from __future__ import annotations`, a module docstring, Google-style docstrings, lines of at most 100
  characters.
- Only `MeasurementUnavailable` (`manylatents/utils/exceptions.py`, a `ValueError` subclass) becomes
  `status = "unavailable"`. Every other exception propagates.
- Tests: plain pytest functions, `np.random.default_rng(seed)`, synthetic data of at most 3,000 rows, no network, each
  test under 5 s. No memory-heavy job.
- **The golden test** (`tests/benchmarking/test_golden.py`, made in G1) must pass after every commit from G1 on. If a
  change alters any frozen field of a golden row, stop and report. Do not update the golden file, except where a brief
  says so (G1 step 2 only, for the schema names, which are not in the rows).
- Never put a rename or a move in the same commit as a behaviour change. Each brief lists its commits. Small commits.
  The body says what ran (command and pass counts). It ends, after a blank line, with exactly:

  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01KwMcWWsvcKggxJjAQBKj35
  ```

- Local commits only. Never push, merge, open a pull request or write to GitHub. Never `git add -f`. Never commit data
  outputs (`.csv`, `.npz`, `.json` written by a test run), except the golden file of G1.
- This repository is public. Name no downstream project, private repository, app or person in any file. Runs N' Poses
  may be named as a public example; write no adapter for it and add none of its data. Before each commit, read
  `git diff --cached` and search it for the forbidden words that the orchestrator appends to every brief.
- Mutation check: each brief names mutations and the tests that each one must break. For each mutation: copy the module
  to a scratch file outside the repo, apply the mutation, run only its named tests, see each of them fail, copy the
  module back, and see the group's tests pass. If a named test does not fail, make the test stronger, or stop and report.
  The commit body lists each mutation and the tests that failed.
- If a rule is unclear or the work keeps growing, stop and report. Do not guess.

## 1. Decisions to confirm before G1

The design leaves these points open, or two of its rules conflict with the code on the branch. Each row gives the
default that this plan builds.

| # | Point | Default in this plan | Reason |
|---|---|---|---|
| D1 | **Conflict.** Design §6 and §10 move the measures to `manylatents/metrics/prediction.py`. Importing any module under `manylatents/metrics/` runs `manylatents/metrics/__init__.py`, which imports the registry, which imports `LatentModule`, which imports torch (measured: `import manylatents.metrics` loads torch). `manylatents.benchmarking` must load no torch (design §7, "every rule test of the branch keeps passing"). | The code of the measures stays torch-free in `manylatents/benchmarking/measures.py`. `manylatents/metrics/prediction.py` is the documented home and re-exports every public name of it. The docs name `manylatents.metrics.prediction` as the place of the prediction measures, and say that `manylatents.benchmarking` imports them from its own torch-free module. | A lazy `manylatents/metrics/__init__.py` would change when the geometric metrics register, which is a change to the metrics package outside this work. The alternative (drop the no-torch rule) breaks a rule test. |
| D2 | Design §4.5 renames `reader_minus_baseline` to `model_minus_baseline`. The comparison name and its `pair_id` (a hash of the name) are in every golden comparison. | `run_benchmark` keeps `reader_minus_baseline` (a reader against the `baseline` reader on the same representation). `model_minus_baseline` is a new kind: any producer against the producer that a suite names as its `baseline`. | Golden comparisons stay identical. The two kinds answer different questions. |
| D3 | Rows need the producer and the stratum, and the null needs `null_kind`. The design convention puts `model` in a representation's `meta`, and a meta key may not be a row field. | Append three row fields at the end of `ROW_FIELDS`: `producer`, `stratum`, `null_kind`. Append `producer_a`, `producer_b`, `stratum` to `COMPARISON_FIELDS`. The score table column keeps the design name `model`. The schemas stay `row@1` and `comparison@1` (nothing is released). | A row field named `model` would refuse `meta={"model": ...}`. Appending keeps every existing column in place. |
| D4 | Design §5.1: `summarize` refuses rows whose suite digest differs. A Hydra multirun changes the algorithm per job, so the producers, and so `Suite.digest()`, differ per job. | Two digests. `Suite.digest()` hashes everything (tasks, splits, producers, measures, primary, options) and goes in the manifest. The score table carries `protocol_id`: the hash of the tasks, the split plans and the measure names, without producers or statistics options. Merging refuses a different `protocol_id` or `split_id`. | Jobs of one sweep share the protocol and differ in producers. A merge must accept them. |
| D5 | Two jobs of a multirun both name their output `embedding`, and both have the same `pre` producers. | `merge_scores({label: table, ...})` prefixes the producers of `post` representations with `<label>:`. A `pre` producer that is in several tables is kept once if its predictions are equal, and refused if they differ. | Producer names must be unique in one table. The data matrix gives the same `pre` rows in every job. |
| D6 | The refit null needs the fitted reader. A score table read from files has no producer. | `ScoreTable.write` also writes the kNN neighbour indices (`neighbors.npz`, int64, no pickle). A read table can revote kNN, so its `refit` null equals that of a direct run. A non-kNN reader primary read from files gets `null_kind = "fixed_predictions"`. | The default primary is kNN, so merged multirun rows equal the rows of each job. |
| D7 | Missing predictions. | A set measure needs a prediction for every scored item. Otherwise the row is `unavailable`, with the note `no prediction for <k> items`. An item measure declares `missing_value`. If it is None, the set value uses the items with `status = ok` and the note says `items_missing=<k>`. If it is a number, a missing item counts as that number. Success rules have `missing_value = 0.0`. | A model must not win by not predicting the hard items. A failed structure prediction is a failure. |
| D8 | **Gap.** The `fixed_predictions` null permutes the truths and recomputes the measure. An item value from an external scorer (RMSD from a structure tool) cannot be recomputed for a permuted truth. | For a measure with `fn = None` (external), the null is unavailable. `null_note = "null unavailable: item values come from an external scorer"`. A primary row then gets `not_decidable`. `model_minus_model` intervals are still reported. | The rule of the branch (no number without a defined procedure) wins over the design sentence in §5. César may want a different decision for structure benchmarks. |
| D9 | Object tasks and folds. | An `object` task takes only a `holdout` or an `external` split in v0.1. A fold kind raises `ValueError`. | No producer in v0.1 trains on object truths. |
| D10 | Design §6 maps `readers.py` to `producers.py` and `resample.py`, `null.py` to `stats.py`. | `folds.py` becomes `splits.py` (a pure rename in G2). `readers.py`, `resample.py` and `null.py` stay as internal modules. The new `producers.py` and `stats.py` import them. | Fewer moves, and each rule keeps its tests in place. |
| D11 | Config group name and `api.run` argument. Design §5.1 says `configs/evals/` and `evals=`. Design §10 says no package is called `evals`. | The config group is `configs/benchmark/`. Its node has `targets` and `options`. `api.run(targets=None, benchmark=None)` and `run_experiment(targets=None, benchmark=None)` take the same two arguments as `evaluate()`. `main.py` has `_instantiate_benchmark(cfg)`. | One name for one thing: the arguments of `evaluate()`. |
| D12 | `run_experiment` puts the `evaluate()` result in `results["scores"]`, and the wandb block calls `float()` on each scalar. A `BenchmarkResult` there raises `TypeError`. | `run_experiment` pops `"benchmark"` from the evaluate result and stores it at `results["benchmark"]`. `results["scores"]` holds metric values only. | The wandb block and every consumer of `scores` stay unchanged. |
| D13 | Layers in `evaluate()` (design §5.2). Paired differences between layers need a comparison of two `post` producers. | `run_benchmark` takes an optional `comparisons=` keyword. Its default is the legacy pair `("post_minus_pre", "reader_minus_baseline")`. `evaluate()` with a mapping of two or more layers adds `"model_minus_model"`, which compares two reader producers only when they use the same reader. | The default call gives the golden rows. Comparing kNN on one layer with a linear reader on another layer means nothing. |
| D14 | A kNN probe (design §5.3). | `save_knn_reference` writes a JSON record (the training representation's fingerprint and content hash, the split id, the train item ids, `n_neighbors`). There is no loader in v0.1. | The design asks for a reference, not a copy. A loader needs the training representation, which a caller must supply; that is later. |

## 2. The public API after G8

### 2.1 `manylatents.benchmarking`

`__all__`, in this order (each group appends its names; `test_public_names` checks the list after each group):

```python
["Representation", "Target", "run_benchmark", "BenchmarkResult", "ROW_SCHEMA", "COMPARISON_SCHEMA",
 "MANIFEST_SCHEMA", "ROW_FIELDS", "COMPARISON_FIELDS", "MODULE_VERSION",            # G1 (unchanged)
 "Task", "SplitPlan", "make_splits", "holdout_split", "external_split",            # G2
 "Producer", "Predictions", "SeedPredictions", "ReaderProducer", "GivenPredictions",
 "LinearProbe", "fit_linear_probe", "LoadedProbe", "save_knn_reference",           # G3
 "ScoreTable", "score", "SCORE_SCHEMA", "SCORE_FIELDS", "ExternalMeasure", "ExternalScores",
 "SuccessRule", "BenchmarkSource", "LoadedBenchmark", "TableSource",              # G4
 "Primary", "summarize", "merge_scores",                                           # G5
 "Suite", "run_suite"]                                                             # G6
```

Signatures (the briefs give the rules):

```python
# inputs.py (kept)
Representation(name, array, stage, fit_scope="unknown", target_seen_by_pipeline=frozenset(), meta={})
#   FIT_SCOPES gains "external" (G6).
Target(name, values, kind, role="signal", source="provided", groups=None)
Target.as_task(item_ids: Sequence[str] | None = None) -> Task                     # G2

# tasks.py (G2)
Task(name, item_ids, truth, kind, role="signal", source="provided", groups=None, strata=None)
#   kind in ("categorical", "continuous", "object")

# splits.py (G2; folds.py renamed)
make_splits(task: Task, *, folds: int = 5, seeds: Sequence[int] = (0,)) -> SplitPlan
holdout_split(task: Task, test_items: Sequence[str], *, seeds: Sequence[int] = (0,)) -> SplitPlan
external_split(task: Task, *, training_cutoff: str | None = None) -> SplitPlan
SplitPlan.kind, .task, .seeds, .split_ids, .split_id, .design, .training_cutoff
SplitPlan.test_folds(seed) -> tuple[int, ...]
SplitPlan.train_items(seed, fold) -> tuple[str, ...]
SplitPlan.test_items(seed, fold) -> tuple[str, ...]
SplitPlan.scored_items(seed) -> tuple[str, ...]

# producers.py (G3)
class Producer(Protocol):
    name: str
    stage: str | None
    refit: bool
    def produce(self, task: Task, split: SplitPlan) -> Predictions: ...
    def fingerprint(self) -> str: ...
    def row_fields(self, task: Task) -> dict: ...
ReaderProducer(representation: Representation, reader: str | tuple[str, ReaderFactory])
GivenPredictions(name, predictions, *, stage=None, training_cutoff=None, target_seen=False, meta={})

# probes.py (G3)
fit_linear_probe(representation, task, split, *, seed=None, fold=0) -> LinearProbe
LinearProbe.save(path) -> dict[str, Path]          # <path>.npz and <path>.json
LoadedProbe(path, representation, *, name=None)    # a Producer
save_knn_reference(path, *, representation, split, seed, fold=0, n_neighbors=15) -> Path

# scores.py, sources.py (G4)
score(task, split, predictions: Sequence[Predictions], measures: Sequence[str | Measure]) -> ScoreTable
ScoreTable.write(folder) -> dict[str, Path]; ScoreTable.read(folder) -> ScoreTable
ScoreTable.with_success(rule: SuccessRule) -> ScoreTable
ExternalMeasure(name, higher_is_better, missing_value=None)
ExternalScores.read(source, *, task, split, measures) -> ScoreTable
SuccessRule(name, all_of: tuple[tuple[str, str, float], ...], missing_value=0.0)
class BenchmarkSource(Protocol):
    name: str
    def load(self, path) -> LoadedBenchmark: ...
LoadedBenchmark(tasks, splits, producers, external, measures)
TableSource(kinds: Mapping[str, str], *, scores_path=None, name="table")

# stats.py (G5)
Primary(measure: str | Mapping[str, str], reader: str | None = None,
        producers: tuple[str, ...] | None = None)
summarize(table, *, primary, n_boot=1000, n_permutations=99, alpha=0.05, margin=0.05,
          by_stratum=True, comparisons=("post_minus_pre", "model_minus_baseline", "model_minus_model"),
          baseline=None) -> BenchmarkResult
merge_scores(tables: Mapping[str, ScoreTable]) -> ScoreTable

# run.py, suite.py (G6)
run_benchmark(representations, targets, *, readers=("baseline", "knn", "linear"), folds=5, seeds=(0,),
              n_boot=1000, n_permutations=99, alpha=0.05, margin=0.05, max_rows=50_000,
              comparisons=("post_minus_pre", "reader_minus_baseline")) -> BenchmarkResult
Suite(name, tasks, producers, measures, primary, splits=None, options={})
Suite.digest() -> str; Suite.protocol_digest() -> str
run_suite(suite) -> BenchmarkResult          # .scores holds the ScoreTable

# result.py
BenchmarkResult(rows, comparisons, manifest, scores=None)
```

### 2.2 `manylatents.metrics.prediction` (D1)

A re-export of `manylatents.benchmarking.measures`: `Measure`, `MEASURES`, `PRIMARY`, `balanced_accuracy`, `macro_f1`,
`spearman`, `r2`, `chance_one_over_k`, `chance_none`, `chance_zero`, `measures_for`, `is_primary` (G1); `absolute_error`,
`squared_error`, `correct`, `get_measure`, `register_measure`, `list_measures` (G4).

### 2.3 `evaluate()`, `api.run`, `run_experiment`, the config group

```python
evaluate(embeddings, *, dataset=None, module=None, metrics=None, sampling=None, cache_dir=None, cache=None,
         targets=None, benchmark=None, **kwargs)
#   embeddings: an array, or (with targets and metrics=None) a Mapping[str, array] of layers   (G6)
#   targets: a Target, a list/tuple of Targets, "labels", or a list of target specs (mappings)  (G7)
#   benchmark: run_benchmark options plus "pre", "fit_scope", "training_cutoff"                 (G6)
api.run(..., targets=None, benchmark=None, **kwargs)                                             (G7)
run_experiment(..., targets=None, benchmark=None)                                                (G7)
```

```yaml
# manylatents/configs/benchmark/default.yaml   (G7)
targets:
  - {from: labels, kind: categorical, role: signal}
options: {folds: 5, n_permutations: 99}
```

## 3. G1: pure refactor (rename to `manylatents.benchmarking`)

### Goal

Rename the package, its tests and its guide. Freeze the golden rows first. No behaviour change.

### Commits

1. `test(evals): freeze the run_benchmark golden rows` (test only, on the old package name).
2. `refactor(benchmarking): rename manylatents.evals to manylatents.benchmarking` (`git mv` only, plus import lines,
   schema strings, docs links, the nav entry, the CHANGELOG line).
3. `refactor(metrics): manylatents.metrics.prediction re-exports the prediction measures` (one new file and one test).

### Step 1: the golden file

Add `tests/evals/golden/make_golden.py` and `tests/evals/golden/run_benchmark.json`, and `tests/evals/test_golden.py`.

`make_golden.py` (a script, not collected by pytest: its name does not start with `test_`) builds four fixtures and writes
their outputs to the JSON file:

| Fixture | Inputs | Options |
|---|---|---|
| `quick_start` | The quick start of `docs/evals.md`, verbatim: 600 rows, `data` (pre) and `embedding` (post, `fit_scope="all_rows"`), `cell_type` (signal) and `batch` (nuisance), both with `groups=donor` | defaults |
| `grouped_exact` | `make_grouped_classes(n_groups=6, rows_per_group=40)` from `conftest.py`; `pre` is X, `post` is `X[:, :2]`; one signal target with groups | `seeds=(0, 1)`, `n_boot=200`, `n_permutations=99` |
| `continuous_subsample` | `make_blobs(n=300, n_classes=3, dim=6, seed=3)`; a continuous signal `X[:, 0] + noise`; a categorical nuisance with 12 missing values | `folds=4`, `max_rows=250`, `n_boot=100`, `n_permutations=19` |
| `sparse_custom` | A 200 × 30 CSR matrix (`scipy.sparse.random(density=0.2, random_state=4)` plus a class signal in column 0); a dense post; a `derived` target; the post with `target_seen_by_pipeline={"y"}`; readers `{"baseline": None, "knn": None, "ridge": functools.partial(_ridge_factory)}` | `n_boot=50`, `n_permutations=9` |

- Use `functools.partial` for the custom factory. `factory_name` then records `"functools.partial"`, which does not
  depend on the test module's path. The path changes in step 2, and a path in `reader_params` would change
  `benchmark_id`.
- The JSON holds, per fixture: `rows` (every field except `seconds`), `comparisons`, `benchmark_id`, the manifest without
  `versions` and `schemas`, and the versions of numpy, scipy, pandas and scikit-learn at the time of recording.
- Floats are written by `json.dumps` (exact round trip). None stays null.

`test_golden.py`:

| Test | Asserts |
|---|---|
| `test_golden_rows_are_unchanged[fixture]` | For each fixture, the rows have the same count and order. Every frozen field is equal: strings, ints and bools with `==`, floats with `==` (no tolerance). `seconds` is present and is a float. Skip with a reason when a recorded library version differs from the installed one. |
| `test_golden_comparisons_are_unchanged[fixture]` | The same for comparisons. |
| `test_golden_benchmark_id_and_manifest[fixture]` | `benchmark_id` is equal. The manifest without `versions` and `schemas` is equal. |
| `test_golden_schemas` | The manifest `schemas` equal the three constants of `result.py`. |

Run `make_golden.py` once, then the test. Commit the script, the JSON and the test.

### Step 2: the rename

- `git mv manylatents/evals manylatents/benchmarking`. `git mv tests/evals tests/benchmarking`.
  `git mv docs/evals.md docs/benchmarking.md`.
- Replace `manylatents.evals` with `manylatents.benchmarking` in every file under `manylatents/`, `tests/benchmarking/`
  and in `docs/benchmarking.md`, `docs/evaluation.md` (the link to `benchmarking.md#evaluate-with-targets`),
  `docs/notes/unreleased.md` (the name and the link `../benchmarking.md`) and `CHANGELOG.md` (the `[Unreleased]` line:
  the package name and `docs/benchmarking.md`). Do not edit `docs/notes/plan.md` (it is a log) or `docs/plans/`.
- `result.py`: `ROW_SCHEMA = "manylatents.benchmarking/row@1"`, `COMPARISON_SCHEMA = ".../comparison@1"`,
  `MANIFEST_SCHEMA = ".../manifest@1"`.
- `mkdocs.yml`: `- Benchmarks: benchmarking.md`.
- `tests/benchmarking/test_import.py`: the nav entry `{"Benchmarks": "benchmarking.md"}`, the page path, and the schema
  string.
- `tests/benchmarking/test_result.py`: the three schema strings.
- `tests/benchmarking/test_golden.py`: the import path. The JSON file is unchanged (it holds no schema name, see step 1).
- Module docstrings: `manylatents.evals` becomes `manylatents.benchmarking`. Nothing else in them changes.
- Add `tests/benchmarking/test_layout.py`:

| Test | Asserts |
|---|---|
| `test_no_evals_package` | `importlib.util.find_spec("manylatents.evals")` is None, and `manylatents/evals/` does not exist. |
| `test_nothing_imports_the_old_name` | No `.py` file under `manylatents/` contains the string `manylatents.evals` followed by a non-identifier character. |

### Step 3: the second import path of the measures (D1)

- Add `manylatents/metrics/prediction.py`: a module docstring that says it is the home of the prediction measures, that
  the code is in `manylatents.benchmarking.measures` so that `manylatents.benchmarking` stays torch-free, and
  `from manylatents.benchmarking.measures import (...)` of the twelve names of section 2.2 with `__all__`.
- Do not add it to `manylatents/metrics/__init__.py` (no registry change).
- Add `tests/benchmarking/test_prediction_path.py`: `test_prediction_module_reexports_the_measures` asserts that each
  name of `__all__` is the same object as in `manylatents.benchmarking.measures`.

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

Then the evaluate tests of the rest of the suite, to see that nothing else imported the old name:

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/test_evaluate_metrics.py tests/test_docs_coverage.py -q
```

Expected: 206 tests of the branch plus the new golden, layout and re-export tests, all green.

### Mutations

| Mutation | Tests that must fail |
|---|---|
| Change `n_boot` default of `run_benchmark` to 999 | `test_golden_rows_are_unchanged[quick_start]` |
| Change `KNN_NEIGHBORS` to 14 | `test_golden_rows_are_unchanged` (every fixture) |
| Add `import manylatents.evals` to `manylatents/evaluate.py` after restoring a stub package | `test_no_evals_package`, `test_nothing_imports_the_old_name` |

## 4. G2: tasks and splits

### Goal

A task has items with ids, a truth (an array or a mapping to objects), and optional groups and strata. A split plan
says which items are train and which are test, per seed. The fold kinds give the same fold vectors and `split_id` as
today.

### Commits

1. `refactor(benchmarking): folds.py becomes splits.py` (`git mv`, import lines, `tests/benchmarking/test_folds.py`
   becomes `test_splits_folds.py`; nothing else).
2. `feat(benchmarking): Task, and Target.as_task` (`tasks.py`, tests).
3. `feat(benchmarking): SplitPlan with kfold, group_kfold, leave_one_group_out, holdout and external` (tests).

### Files

- `manylatents/benchmarking/tasks.py` (new): `Task`, `TASK_KINDS = ("categorical", "continuous", "object")`,
  `row_item_ids(n) -> tuple[str, ...]`.
- `manylatents/benchmarking/inputs.py`: `Target.as_task`. `Target` keeps its fields, checks and behaviour.
- `manylatents/benchmarking/splits.py`: `TargetDesign`, `prepare_target`, `group_folds`, `split_id`, `unreachable_rows`
  (unchanged), and new `SplitPlan`, `make_splits`, `holdout_split`, `external_split`, `prepare_task`.
- `manylatents/benchmarking/__init__.py`: append the G2 names.

### `Task`

`@dataclass(frozen=True, eq=False) class Task(name, item_ids, truth, kind, role="signal", source="provided",
groups=None, strata=None)`.

Rules, checked in `__post_init__`; each failure raises `ValueError` with the prefix `task <name>: `:

- `name` is a non-empty string. `kind` is in `TASK_KINDS`. `role` and `source` as for `Target`.
- `item_ids` becomes a tuple of `str`. It is non-empty and unique.
- `truth` for `categorical` and `continuous`: an array with one value per item, or a mapping from item id to value. A
  mapping is read in the order of `item_ids`; an absent id is a missing value. An id in the mapping that is not an item
  raises. The values are normalized exactly as `Target` does (strings or None; float64 or nan; inf raises).
- `truth` for `object`: a mapping from item id to any object, or a sequence with one object per item. Every item has a
  truth that is not None. It is stored as a tuple in item order.
- `groups`: None, or one id per item, as for `Target` (strings, no missing id).
- `strata`: None, or one label per item, strings, no missing label. The label `"all"` is reserved and raises.
- Properties: `n_items`, `index` (a dict from id to position), `missing()` (as `Target.missing`; all false for
  `object`).

`Target.as_task(item_ids=None)` returns `Task(name, item_ids or row_item_ids(n), values, kind, role, source, groups)`.
`row_item_ids(n)` is `tuple(str(i) for i in range(n))`.

### `SplitPlan`

`@dataclass(frozen=True, eq=False) class SplitPlan`:

| Field | Meaning |
|---|---|
| `task` | The task name. |
| `kind` | `kfold`, `group_kfold`, `leave_one_group_out`, `holdout` or `external`. |
| `item_ids` | The kept items (rows of `design.rows`), in task order. |
| `seeds` | The seeds. |
| `assignments` | Per seed, an int64 vector over the kept items: the test fold, or -1 for an item that is only in training (holdout). |
| `split_ids` | Per seed, `split_id(assignment)`. |
| `design` | The `TargetDesign` (codes, classes, groups, counts). For `object` tasks, a design with `y = None`. |
| `training_cutoff` | For `external`: the declared cutoff, or None. |

- `split_id` (property) is `"|".join(split_ids)`, the value of the row field today.
- `test_folds(seed)`: the sorted distinct values of the assignment that are not -1.
- `test_items(seed, fold)`: the kept item ids whose assignment equals `fold`.
- `train_items(seed, fold)`: for fold kinds, the kept ids whose assignment is not `fold`. For `holdout`, the ids with -1.
  For `external`, empty.
- `scored_items(seed)`: the kept ids whose assignment is not -1.

`prepare_task(task, *, kind, folds, seeds, test_items=None) -> TargetDesign`:

- For `categorical` and `continuous` tasks with a fold kind: build a `Target(task.name, truth, kind, role, source,
  groups)` and call `prepare_target` unchanged. This keeps every rule of the branch.
- For `holdout` and `external` on array tasks: remove the missing rows only (no rare-class removal, no group minimum),
  encode as `prepare_target` does, `fold_scheme = kind`, `n_folds = 1`, `unreachable_*` from the train rows of the
  holdout (none for `external`).
- For `object` tasks: only `holdout` and `external` (D9); `y = None`, `classes = None`, every item kept.

`make_splits(task, *, folds=5, seeds=(0,))`: `prepare_task` with the fold kind, then `kind = design.fold_scheme`,
`assignments = design.fold_vectors`, `split_ids = design.split_ids`. An unavailable design gives a plan with no
assignments and `design.unavailable` set. It does not raise.

`holdout_split(task, test_items, *, seeds=(0,))`: every id in `test_items` is an item, and at least one item is train.
The assignment is 0 for a test item and -1 for a train item, the same for every seed.

`external_split(task, *, training_cutoff=None)`: one seed (0). Every kept item has assignment 0.

### Tests

`tests/benchmarking/test_tasks.py`:

| Test | Asserts |
|---|---|
| `test_task_ids_are_unique_strings` | Int ids become strings; a duplicate id raises; an empty list raises. |
| `test_truth_mapping_follows_item_order` | A mapping in another order gives the truth in item order; an absent id is missing; an unknown id raises. |
| `test_object_truth_needs_every_item` | A mapping without one item raises; None as a truth raises; a sequence is kept in order. |
| `test_strata_are_checked` | One label per item; a missing label raises; `"all"` raises. |
| `test_target_as_task_is_row_aligned` | `Target.as_task()` has ids `"0".."n-1"`, the same values, groups and kind. |
| `test_task_and_target_normalize_the_same` | For the same values (with None, nan, ints), `Task.truth` equals `Target.values`. |

`tests/benchmarking/test_splits.py`:

| Test | Asserts |
|---|---|
| `test_fold_kinds_keep_split_id` | For the quick start targets and the `grouped_exact` target, `make_splits(target.as_task(), ...)` gives the same fold vectors and `split_ids` as `prepare_target` (and as the golden rows' `split_id`). |
| `test_train_and_test_items_partition_the_kept_items` | For each seed and fold, train and test are disjoint and their union is the kept items. |
| `test_no_group_in_train_and_test` | With groups, no group id is in both sets of one fold. |
| `test_holdout_split_items` | `test_items(seed, 0)` is the given list in task order; `train_items` is the rest; an unknown id raises; all items as test raises. |
| `test_external_split_has_no_train_items` | `train_items` is empty; `test_items` is every kept item; `training_cutoff` is kept. |
| `test_object_task_refuses_folds` | `make_splits` on an `object` task raises `ValueError`; `external_split` works. |
| `test_holdout_keeps_rare_classes` | A class with one row stays in a holdout design, and is removed by a 5-fold design. |
| `test_unavailable_design_gives_a_plan_without_folds` | Two groups: the plan has `design.unavailable` set and no assignments. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_tasks.py tests/benchmarking/test_splits.py tests/benchmarking/test_splits_folds.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `train_items` returns the ids with assignment `== fold` | `test_train_and_test_items_partition_the_kept_items` |
| `holdout_split` assigns -1 to the test items | `test_holdout_split_items` |
| `prepare_task` sorts the items before encoding | `test_fold_kinds_keep_split_id` |
| Allow `"all"` as a stratum | `test_strata_are_checked` |

## 5. G3: producers and saved probes

### Goal

A producer makes predictions for the test items of a split. The built-in readers become one producer. A file of
predictions becomes another. A linear probe can be saved without pickle and applied to a new representation.

### Commits

1. `refactor(benchmarking): readers.Predictions becomes FoldPredictions` (rename only; `run.py` and tests follow).
2. `feat(benchmarking): Producer, Predictions, ReaderProducer, GivenPredictions`.
3. `feat(benchmarking): save a linear probe as npz and json, LoadedProbe, the kNN reference`.

### Files

- `manylatents/benchmarking/producers.py` (new): `Producer`, `SeedPredictions`, `Predictions`, `ReaderProducer`,
  `GivenPredictions`, `params_hash(obj) -> str`.
- `manylatents/benchmarking/probes.py` (new): `LinearProbe`, `fit_linear_probe`, `LoadedProbe`, `save_knn_reference`,
  `content_hash(array) -> str`.
- `manylatents/benchmarking/readers.py`: the rename of commit 1 only.

### Data classes

```python
@dataclass(frozen=True, eq=False)
class SeedPredictions:
    seed: int
    item_ids: tuple[str, ...]      # split.scored_items(seed), in task order
    folds: np.ndarray              # int64, the test fold of each item
    values: np.ndarray             # int64 codes, float64 values, or an object array (object tasks)
    missing: np.ndarray            # bool, true where the producer gave no prediction
    fold_result: FoldPredictions | None   # reader internals: neighbours and counters

@dataclass(frozen=True, eq=False)
class Predictions:
    model: str
    task: str
    split_id: str
    per_seed: tuple[SeedPredictions, ...]
    error: str | None              # a MeasurementUnavailable message; then per_seed is empty
    meta: Mapping[str, Any]        # params_hash, module_version, training_cutoff, seconds
```

### `Producer` protocol

`name: str`; `stage: str | None` (`pre`, `post` or None); `refit: bool`; `produce(task, split) -> Predictions`;
`fingerprint() -> str`; `row_fields(task) -> dict`.

- `row_fields` returns the row fields that describe the producer: `representation`, `stage`, `reader`, `dim`, `sparse`,
  `fit_scope`, `target_seen_by_pipeline`, `reader_params`, and the `meta` keys. The statistics (G5) copy them into rows.
- `produce` never raises `MeasurementUnavailable`. It returns `Predictions(error=str(exc))`.

### `ReaderProducer(representation, reader)`

- `reader` is a built-in name or a `(name, factory)` pair. It becomes a `ReaderSpec` through `resolve_readers`.
- `name = f"{representation.name}/{reader name}"`, `stage = representation.stage`, `refit = True`.
- `produce(task, split)`:
  - The task's kind is `categorical` or `continuous`, else `ValueError`.
  - `representation.n_rows == task.n_items`, else `ValueError` (rows are aligned with items).
  - If `split.design.unavailable` is set, return `Predictions(error=design.unavailable)`.
  - `X = representation.array[design.rows]`. For each seed and its assignment, call `out_of_fold(spec, X, design.y,
    assignment, kind=..., seed=seed, n_classes=design.n_classes)` exactly as `run.py` does today. For `holdout`, fit on
    the -1 rows and predict the 0 rows (one call of the estimator; kNN uses `knn_neighbors` on that split).
    For `external`, raise `ValueError("a reader cannot predict on an external split")`.
  - `meta["seconds"]` is the wall time of `produce`.
- `refit_values(pred, y_permuted) -> list[np.ndarray]`: for kNN, `knn_predict(fold_result.neighbors, y, kind,
  n_classes)` per seed (the rule of the branch). For other readers, `out_of_fold` again with the permuted codes.
- `row_fields(task)`: the values `run.py` writes today: `representation`, `stage`, `reader`, `dim`, `sparse`,
  `fit_scope`, `target_seen_by_pipeline = rep.saw(task.name)`, `reader_params` (JSON, with the kNN `k` used), and the
  sorted `meta`.
- `fingerprint()`: `sha12` of the reader name, `factory_name`, `result.fingerprint(rep)` and `content_hash(rep.array)`.
- `content_hash`: the SHA-256 of the array bytes (dense: C-contiguous bytes and dtype and shape; CSR: data, indices,
  indptr, shape).

### `GivenPredictions(name, predictions, *, stage=None, training_cutoff=None, target_seen=False, meta={})`

- `predictions`: a mapping from item id to prediction, or a `pandas.DataFrame` with columns `item_id` and `prediction`
  (and optionally `task`: then only the rows of the task are used). A duplicate item id raises.
- `refit = False`.
- `produce(task, split)`: for each seed, the scored items get their prediction.
  - `categorical`: the prediction is compared as a string. A label in `design.classes` gets its code. A label outside
    the classes gets a code from `n_classes` up, one per distinct unseen label in sorted order.
  - `continuous`: float; a non-finite value is missing.
  - `object`: kept as given (for example a path).
  - An item with no prediction, None or an empty string is missing (`missing[i] = True`; the value is 0 or nan).
  - An id in `predictions` that is not an item of the task raises `ValueError`.
- `row_fields(task)`: `representation = None`, `stage`, `reader = None`, `dim = None`, `sparse = None`,
  `fit_scope = "external"`, `target_seen_by_pipeline = target_seen`, `reader_params = None`, and the sorted `meta`.
- `fingerprint()`: `sha12` of the name and the sorted JSON of the predictions.

### Saved probes (`probes.py`)

`fit_linear_probe(representation, task, split, *, seed=None, fold=0) -> LinearProbe`: fit
`make_estimator("linear", kind, seed, sparse=...)` on `split.train_items(seed, fold)` (the first seed by default). It
raises `ValueError` for an `external` split. It keeps the fitted pipeline in memory.

`LinearProbe` fields: `kind`, `classes` (tuple of str or None), `with_mean`, `mean` (or None), `scale`, `coef`,
`intercept`, and `record` (dict). `record` holds `task`, `split_id`, `seed`, `fold`, `fingerprint` and `content_hash` of
the source representation, `dim`, `model`, `layer`, `pooling` (from the representation's `meta`, or None),
`measures` (the names of `measures_for(kind)`), `module_version` and `format = "manylatents.benchmarking/probe@1"`.

- `LinearProbe.predict(X)`: scale (`(X - mean) / scale`, or `X / scale` for sparse), then the linear map. Categorical:
  `argmax` of `X @ coef.T + intercept` for more than two classes, `(z > 0)` for two (as scikit-learn does). It returns
  class labels. Continuous: `X @ coef.T + intercept`.
- `save(path)`: `np.savez(path.npz, mean=..., scale=..., coef=..., intercept=..., classes=np.array(classes, dtype=str))`
  with no object arrays, and `path.json` with the record and the fields that are not arrays. It returns both paths.
- `LinearProbe.load(path)`: `np.load(..., allow_pickle=False)` and `json.load`. A wrong `format` raises.

`LoadedProbe(path, representation, *, name=None)` is a producer:

- `name` defaults to `f"probe:{record['model'] or 'probe'}/{record['layer']}"` when not given.
- `refit = False`, `stage = representation.stage`.
- At construction, `representation.dim != record["dim"]` raises `ValueError` that names both dims.
- `produce(task, split)`: `split.kind` must be `external`, else `ValueError`. It predicts every scored item and encodes
  labels as `GivenPredictions` does. `meta["training_split_id"] = record["split_id"]`.

`save_knn_reference(path, *, representation, split, seed, fold=0, n_neighbors=15) -> Path` (D14) writes JSON:
`format = "manylatents.benchmarking/knn_reference@1"`, the fingerprint and content hash, `split_id`, `seed`, `fold`, the
train item ids and `n_neighbors`. No array values.

### Tests

`tests/benchmarking/test_producers.py`:

| Test | Asserts |
|---|---|
| `test_reader_producer_matches_out_of_fold` | On `make_blobs(n=300)`, the `knn` and `linear` producers give the same values and counters as `out_of_fold` on the same design. |
| `test_reader_producer_name_and_stage` | `name == "data/knn"`, `stage == "pre"`, `refit is True`. |
| `test_reader_producer_refuses_misaligned_rows` | A representation with one row fewer than the task raises `ValueError`. |
| `test_reader_producer_reports_unavailable` | A wide sparse representation (> 1,000 columns) with `knn` gives `Predictions.error` and does not raise. |
| `test_knn_refit_values_equal_a_refit` | For a permuted label vector, `refit_values` equals `out_of_fold` refitted on it. |
| `test_holdout_producer_never_sees_a_test_item` | A spy factory records the rows it is fitted on. With a holdout split, the recorded rows are the train items only. |
| `test_external_split_refused_by_reader` | `ReaderProducer.produce` on an external split raises. |
| `test_given_predictions_encode_labels` | Known labels get their codes; an unseen label gets code `n_classes`; a missing item is marked. |
| `test_given_predictions_refuse_unknown_items` | An id not in the task raises. |
| `test_given_predictions_from_a_dataframe` | A frame with a `task` column uses only that task's rows. |
| `test_given_predictions_external_split_sees_every_item` | With an external split, every item is scored and `train_items` is empty (a spy on the split). |
| `test_fingerprint_changes_with_content` | Changing one array value changes `ReaderProducer.fingerprint()`; equal arrays give equal fingerprints. |

`tests/benchmarking/test_probes.py`:

| Test | Asserts |
|---|---|
| `test_saved_probe_gives_the_same_predictions[categorical-2, categorical-3, continuous]` | After `save` and `LoadedProbe`, the predictions on new data equal `pipeline.predict` of the fitted pipeline. |
| `test_probe_files_hold_no_pickle` | `np.load(path.npz, allow_pickle=False)` works; no array has `dtype == object`; the JSON parses. |
| `test_probe_record_fields` | The record has the split id, the fingerprint, the dim, `model`, `layer`, `pooling` from meta, the measure names and the module version. |
| `test_dimension_mismatch_is_refused` | A representation with another dim raises `ValueError` that names both dims. |
| `test_loaded_probe_needs_an_external_split` | A holdout split raises. |
| `test_sparse_probe_does_not_center` | A sparse source saves `with_mean = False` and predicts like the pipeline. |
| `test_knn_reference_holds_no_values` | The JSON has the train item ids and the fingerprint, and no array values of the representation. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_producers.py tests/benchmarking/test_probes.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `ReaderProducer` fits on all kept rows | `test_holdout_producer_never_sees_a_test_item`, `test_reader_producer_matches_out_of_fold` |
| `LinearProbe.predict` leaves out the intercept | `test_saved_probe_gives_the_same_predictions` (all three) |
| `LoadedProbe` skips the dim check | `test_dimension_mismatch_is_refused` |
| `GivenPredictions` maps an unseen label to code 0 | `test_given_predictions_encode_labels` |
| `save` writes `classes` as an object array | `test_probe_files_hold_no_pickle` |

## 6. G4: measures, the score table and the sources

### Goal

Measures declare their level. Item measures give one value per item. The score table is the contract between the
producers and the statistics. External per-item scores and a reference table format come in through the same table.

### Commits

1. `feat(benchmarking): Measure gains level, kinds, direction, aggregate and missing_value; item measures and the
   registry`.
2. `feat(benchmarking): the score table, score() and its CSV files`.
3. `feat(benchmarking): ExternalScores, SuccessRule`.
4. `feat(benchmarking): BenchmarkSource, LoadedBenchmark, TableSource`.

### Files

- `manylatents/benchmarking/measures.py`: the new `Measure`, item measures, registry.
- `manylatents/metrics/prediction.py`: add the new names to the re-export.
- `manylatents/benchmarking/scores.py` (new): `SCORE_SCHEMA`, `SCORE_FIELDS`, `ScoreTable`, `score`, `ExternalMeasure`,
  `ExternalScores`, `SuccessRule`, `protocol_id(...)`.
- `manylatents/benchmarking/sources.py` (new): `BenchmarkSource`, `LoadedBenchmark`, `TableSource`.

### `Measure`

```python
@dataclass(frozen=True)
class Measure:
    name: str
    level: Literal["item", "set"]
    kinds: frozenset[str]
    higher_is_better: bool
    fn: Callable | None            # set: (truths, predictions) -> float; item: (truth, prediction) -> float
    chance: Callable | None = None
    aggregate: Literal["mean"] | None = None
    missing_value: float | None = None
```

- The four measures of the branch: `level = "set"`, `kinds` of one kind, `higher_is_better = True`, the same `fn` and
  `chance` functions as today (`chance_none` stays a function that returns None). The argument order of `fn` stays
  `(y_true, y_pred)`.
- Property `kind`: the single kind when `kinds` has one element, else `ValueError`. Existing code and tests that read
  `measure.kind` keep working.
- `__post_init__`: a set measure has `aggregate = None` and `missing_value = None`; an item measure has
  `aggregate = "mean"`.
- Item measures: `absolute_error` (continuous, lower is better), `squared_error` (continuous, lower), `correct`
  (categorical, higher; 1.0 when the codes are equal). Each `fn` raises `MeasurementUnavailable` for a non-finite value.
- Registry: `MEASURES` holds the four set measures (unchanged key order, then the item measures are in a separate dict
  `ITEM_MEASURES`). `get_measure(name)` looks in both and raises `KeyError` with the known names. `register_measure(m)`
  refuses a name already registered. `list_measures()` returns the sorted names. `measures_for(kind)` and `PRIMARY`
  are unchanged.
- Row field `higher_is_better` (G5) is `(role == "signal") == measure.higher_is_better`. For the four set measures this
  equals today's `role == "signal"`.

### The score table

`SCORE_SCHEMA = "manylatents.benchmarking/score@1"`.
`SCORE_FIELDS = ("task", "split_id", "seed", "fold", "model", "item_id", "group", "stratum", "measure", "level",
"value", "status", "note")`.

- An item measure gives one row per (task, seed, model, scored item, measure). `fold` is the item's test fold. `group`
  and `stratum` come from the task (None when the task has none). `value` is a float when `status = "ok"`, else None.
  `status` is `ok`, `missing` (no prediction or no external value) or `unavailable` (the measure raised), with a reason
  in `note`.
- A set measure gives one row per (task, seed, model, measure) with `item_id`, `fold`, `group`, `stratum` and `value`
  set to None. `status` is `unavailable` when the producer failed (`note` = the error), else `ok`.
- A measure whose `kinds` do not include the task's kind gives no rows.

`@dataclass(frozen=True, eq=False) class ScoreTable`:

| Field | Meaning |
|---|---|
| `rows` | A `pandas.DataFrame` with `SCORE_FIELDS` as columns, `dtype=object`. |
| `tasks` | `dict[str, Task]`. |
| `splits` | `dict[str, SplitPlan]`, one per task. |
| `predictions` | `dict[tuple[str, str], Predictions]`, keyed by (task, model). |
| `producers` | `dict[str, Producer]`; empty after `read`. |
| `measures` | `dict[str, Measure]`. |
| `protocol_id` | `protocol_id(tasks, splits, measures)` (D4). |

- `protocol_id`: `sha12` of the sorted JSON of, per task: name, kind, role, source, the SHA-256 of the item ids, of the
  truth (codes and classes, or floats as `repr`, or `str` of each object), of the groups and of the strata, and the
  split kind, `split_ids` and `training_cutoff`; plus the sorted measure names.
- `score(task, split, predictions, measures) -> ScoreTable`: every `Predictions` has `task == task.name` and
  `split_id == split.split_id`, else `ValueError("predictions were made on another split")`. Model names are unique,
  else `ValueError`. Measures may be names (looked up with `get_measure`) or `Measure` objects.
- `ScoreTable.concat(other)`: the same `protocol_id` is needed for a task in both; the rows are concatenated; the
  mappings are merged; a duplicate (task, model) raises.
- `ScoreTable.write(folder)` writes `scores.csv` (`SCORE_FIELDS`), `predictions.csv` (`task, split_id, seed, fold,
  model, item_id, prediction, missing`; for categorical tasks the label, not the code), `tasks.json` (tasks with their
  truths, split plans with their assignments, measure names, `protocol_id`, `SCORE_SCHEMA`) and `neighbors.npz` (D6:
  per kNN prediction, seed and fold, the test rows and the neighbour rows as int64; keys `"<model>|<seed>|<fold>|test"`
  and `"...|nb"`). It returns the four paths. It writes truths; the docs say so.
- `ScoreTable.read(folder)` rebuilds everything except `producers`. The rebuilt `fold_result` holds the neighbours. It
  checks the schema name and the `protocol_id` (recomputed) and raises on a mismatch.
- Measures with `fn = None` (external) are written by name with `level` and `higher_is_better` in `tasks.json`, and are
  rebuilt as `Measure(fn=None)`.

### `ExternalScores`

- `ExternalMeasure(name, higher_is_better, missing_value=None)` gives `Measure(name, "item", frozenset(TASK_KINDS),
  higher_is_better, fn=None, aggregate="mean", missing_value=missing_value)`.
- `ExternalScores.read(source, *, task, split, measures)`: `source` is a path to a CSV or a DataFrame with columns
  `task, item_id, model, measure, value, status`. `measures` is a sequence of `ExternalMeasure`.
  - Rows of other tasks are ignored. An unknown item id, an unknown measure, or a duplicate (item, model, measure)
    raises `ValueError`.
  - `status = "ok"` needs a finite value, else `ValueError`. Another status needs an empty value; the status is kept
    and the reason goes in `note`.
  - A scored item with no row for a (model, measure) gets `status = "missing"`, `note = "no value in the external
    table"`.
  - It returns a `ScoreTable` with `predictions` empty for these models, and `Predictions` placeholders that record the
    model name and the split id.

### `SuccessRule`

`SuccessRule(name, all_of, missing_value=0.0)`: `all_of` is a tuple of `(measure, op, threshold)` with `op` in
`("<", "<=", ">", ">=")`. `ScoreTable.with_success(rule)` adds item rows for the measure `name`: 1.0 when every
condition holds on the item's `ok` values, 0.0 when one fails, `status = "missing"` when an input is not `ok`. The rule
registers `Measure(name, "item", ..., higher_is_better=True, fn=None, aggregate="mean", missing_value=0.0)` in the
table's `measures`. The design's example is `SuccessRule("success", (("rmsd", "<", 2.0), ("lddt_pli", ">", 0.8)))`.

### `BenchmarkSource` and `TableSource`

```python
class BenchmarkSource(Protocol):
    name: str
    def load(self, path) -> LoadedBenchmark: ...

@dataclass(frozen=True, eq=False)
class LoadedBenchmark:
    tasks: tuple[Task, ...]
    splits: dict[str, SplitPlan]
    producers: tuple[Producer, ...]      # GivenPredictions
    external: ScoreTable | None
    measures: tuple[Measure, ...]
```

`TableSource(kinds, *, scores_path=None, external_measures=(), name="table")`:

- `load(path)` reads one CSV with the columns `task, item_id, truth, model, prediction, group, stratum`. `kinds` maps
  each task name to its kind; a task in the table without a kind raises.
- Per task: the items are the sorted distinct `item_id`. The truth, group and stratum of an item must be the same on
  every row of that item, else `ValueError`. Empty `group` or `stratum` on every row means None.
- Per (task, model): one `GivenPredictions(model, {item_id: prediction})`. A row with an empty `model` gives truth
  only.
- Every split is `external_split(task)`.
- With `scores_path`, `ExternalScores.read(scores_path, ...)` for each task with `external_measures`, concatenated.
- The table may hold paths as truth and prediction for `object` tasks. `TableSource` never opens them.

### Tests

`tests/benchmarking/test_measures.py` (existing, kept) gains:

| Test | Asserts |
|---|---|
| `test_set_measures_keep_their_values` | The four `fn` and `chance` are the same function objects as before; `level == "set"`; `kind` still works. |
| `test_item_measures` | `absolute_error(2.0, 3.5) == 1.5`; `correct(1, 1) == 1.0`; a non-finite input raises `MeasurementUnavailable`. |
| `test_registry` | `get_measure` finds set and item measures; an unknown name raises `KeyError`; registering a known name raises. |
| `test_measure_checks` | An item measure without `aggregate` raises; a set measure with `missing_value` raises. |

`tests/benchmarking/test_scores.py`:

| Test | Asserts |
|---|---|
| `test_item_rows_one_per_item_and_seed` | With 2 seeds and 50 items, `absolute_error` gives 100 rows with `fold`, `group` and `stratum` filled. |
| `test_set_rows_have_no_value` | `balanced_accuracy` gives one row per seed and model, `value` None, `status` ok. |
| `test_failed_producer_rows_are_unavailable` | A `Predictions` with `error` gives `status = "unavailable"` and the error in `note`. |
| `test_score_refuses_another_split` | A `Predictions` with another `split_id` raises. |
| `test_missing_prediction_is_a_status` | A `GivenPredictions` without one item gives `status = "missing"` and `value` None for that item. |
| `test_write_read_round_trip` | After `write` and `read`, rows, truths, predictions, assignments and `protocol_id` are equal, and kNN neighbours are equal. |
| `test_written_files_hold_no_pickle` | `neighbors.npz` loads with `allow_pickle=False`. |
| `test_protocol_id_ignores_producers` | Two tables with the same tasks, splits and measures and different models have the same `protocol_id`; a changed truth changes it. |

`tests/benchmarking/test_sources.py`:

| Test | Asserts |
|---|---|
| `test_external_scores_missing_item_is_a_status` | An object task of 30 items; one item has no row; that item's rows have `status = "missing"` and `value` None. |
| `test_external_scores_refuse_bad_rows` | An unknown item, an unknown measure, a duplicate row, an `ok` row with an empty value: each raises. |
| `test_success_rule` | RMSD and LDDT-PLI per item give 1.0 or 0.0; an item with a missing input is `missing`. |
| `test_table_source_loads_a_synthetic_benchmark` | A synthetic table: one `object` task (paths as truth), two models, strata, groups, an external scores table with one missing item. `load` gives one task, two `GivenPredictions`, an external split, and the missing item as a status. |
| `test_table_source_refuses_inconsistent_truth` | One item with two different truths raises. |
| `test_table_source_needs_kinds` | A task without a kind raises. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_measures.py tests/benchmarking/test_scores.py tests/benchmarking/test_sources.py tests/benchmarking/test_prediction_path.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `score` fills a set row's `value` with the measure on all items | `test_set_rows_have_no_value` |
| A missing external item gets `value = 0.0, status = "ok"` | `test_external_scores_missing_item_is_a_status` |
| `protocol_id` includes the model names | `test_protocol_id_ignores_producers` |
| `with_success` treats a missing input as a pass | `test_success_rule` |
| `read` skips `neighbors.npz` | `test_write_read_round_trip` |

## 7. G5: statistics over a score table

### Goal

`summarize` makes the rows, the comparisons and the manifest from a score table, with every rule of the branch. Strata,
the `fixed_predictions` null and `model_minus_model` are added. Mixed tables are refused.

### Commits

1. `refactor(benchmarking): move the row, null and comparison builders from run.py to stats.py` (cut and paste of
   `_null_fields`, `_row`, `_manifest_target`, `_comparisons`, `_comparison`; `run.py` imports them; no other change).
2. `feat(benchmarking): row fields producer, stratum and null_kind` (D3; `ROW_FIELDS` and `COMPARISON_FIELDS` appended;
   `run.py` fills `producer = f"{rep.name}/{spec.name}"`, `stratum = "all"`, `null_kind = "refit"` on primary rows;
   comparisons fill `producer_a`, `producer_b`, `stratum = "all"`).
3. `feat(benchmarking): summarize over a score table`.
4. `feat(benchmarking): strata`.
5. `feat(benchmarking): the fixed_predictions null`.
6. `feat(benchmarking): model_minus_baseline and model_minus_model`.
7. `feat(benchmarking): merge_scores, and summarize refuses mixed split ids and protocols`.

Commit 2 changes the field lists. Update `test_row_fields_and_order`, `test_constants_and_field_order` and the docs
table of fields in the same commit. In the golden test, the frozen fields stay equal; add asserts that each golden row
has `producer == f"{representation}/{reader}"`, `stratum == "all"`, and `null_kind == "refit"` on primary rows and None
elsewhere.

### Files

- `manylatents/benchmarking/stats.py` (new): `Primary`, `summarize`, `merge_scores`, the moved builders, and
  `build_summary_manifest`.
- `manylatents/benchmarking/result.py`: the appended fields; `BenchmarkResult` gains `scores: ScoreTable | None = None`
  (a dataclass field with a default, so `BenchmarkResult(rows, comparisons, manifest)` still works). `write` writes the
  score table to `folder/"scores"` when `scores` is set.
- `manylatents/benchmarking/run.py`: commits 1 and 2 only.

### `Primary`

`Primary(measure, reader=None, producers=None)`: `measure` is one name, or a mapping from task kind to name. A row is
primary when its stratum is `"all"`, its measure is the primary measure of its task's kind, and either
`reader` is set and the producer is a built-in `ReaderProducer` with that reader, or `producers` is set and contains
the producer's name, or both are None (every producer). `run_benchmark` uses
`Primary({kind: m for kind, (_, m) in PRIMARY.items()}, reader="knn")`, which equals `is_primary` today.

### `summarize(table, *, primary, n_boot=1000, n_permutations=99, alpha=0.05, margin=0.05, by_stratum=True, comparisons=("post_minus_pre", "model_minus_baseline", "model_minus_model"), baseline=None)`

Checks first:

- `n_boot`, `n_permutations`, `alpha`, `margin` as `_arguments` checks them today (move the checks to a shared helper
  in commit 1 if needed; same messages).
- Every `Predictions` of a task has the task's `split_id`, else `ValueError("predictions of <model> were made on
  another split")`.
- The table has one `protocol_id` per task (a merged table carries a set; more than one raises
  `ValueError("score tables of different protocols")`).
- `baseline`, when given, is a model of the table; `model_minus_baseline` without a baseline raises.

Per task (in table order), the shared draws, exactly as `run.py` today:

- `boot = draw_bootstrap(n_scored, design.groups (of the scored items), n_boot, rng_for(seeds[0], task.name, 0))` when
  `n_boot > 0` and the design is available. For fold kinds the scored items are all kept items, so this is the current
  call.
- `plan = plan_permutations(design.y, design.groups, n_permutations, rng_for(seeds[0], task.name, 1))` when
  `n_permutations > 0`, the design is available, and the task is not `object`.

Per (task, model, measure, stratum), one row. The value rules:

| Measure level | Value | Bootstrap statistic on resample rows `idx` |
|---|---|---|
| set | `mean over seeds of fn(y[s], p[s])`, `s` = the stratum's items | the same on `idx ∩ s` (repetitions kept) |
| item | `mean over seeds of the aggregate of item values` (with `missing_value` or exclusion, D7) | the same on `idx ∩ s` |

- `stratum = "all"` uses every scored item. This is today's rule for fold kinds: the value and the bootstrap of a set
  measure are the current code.
- With `by_stratum=True` and task strata, one more row per stratum label (sorted). A stratum with fewer than 10 scored
  items gives `status = "unavailable"`, `note = "fewer than 10 items in the stratum (<n>)"`, and no interval. A
  resample whose stratum is empty fails the interval as `resampled` does today (`interval_note` gets
  `unavailable: ...`).
- Stratum rows are never primary (`decision = "reported"`, no null).
- Chance: `measure.chance(y of the stratum's items)` when the measure has one, else None.
- Row fields: the design fields come from the split's `TargetDesign` as today. The producer fields come from
  `producer.row_fields(task)` when the producer is in the table, else from the `Predictions.meta["row_fields"]` that
  `write` keeps. `producer` is the model name. `cell_id` is `cell_id(representation, target, reader, measure)` for a
  reader producer (today's value) and `cell_id(model, target, "", measure)` otherwise; a stratum row adds the stratum:
  `sha12(base_cell_id + "\x1f" + stratum)`.
- `higher_is_better`: see G4. `descriptive`: `target_seen_by_pipeline` or `source == "derived"`, as today.
- `seconds`: `Predictions.meta["seconds"]` plus the scoring time of the block.
- Notes: the fold counters of reader predictions as today (`single_class_train_folds=`, `convergence_warning_folds=`).
  `items_missing=<k>` for item measures (D7). For a set measure with a missing prediction, `status = "unavailable"`,
  `note = "no prediction for <k> items"`.

The null (primary rows only), in `null_kind`:

| Producer | `null_kind` | Null statistic for permutation j |
|---|---|---|
| reader producer in the table (or a read table with kNN neighbours) | `refit` | `mean over seeds of fn(y_j, refit_values(...)[seed])`: kNN revote, as today |
| reader producer read from files, not kNN | `fixed_predictions` | as the next row |
| any other producer, set measure | `fixed_predictions` | `mean over seeds of fn(y_j[s], p[s])`, with fixed predictions |
| any producer, item measure with `fn` | `fixed_predictions` | the item values recomputed with `fn(y_j[i], p[i])`, then aggregated |
| item measure with `fn = None` | None | none; `null_note = "null unavailable: item values come from an external scorer"` (D8) |

- The plan's unit (`groups`, `within_groups` or `rows`), `exact`, `n_permutations`, `p_value`, `min_attainable_p`,
  `null_summary` and `null_note` are computed exactly as `_null_fields` does today.
- The decision: `decide(...)` with today's arguments. `fit_scope = "external"` with no training cutoff adds the note
  `external model without a training cutoff: it may have seen the evaluated items` to the primary row (after the other
  notes, joined with `"; "`).

Comparisons, in this order, each only when its kind is in `comparisons`:

1. `post_minus_pre`: the current loops (for task, for reader spec, for measure, for post, for pre), on reader producers
   with the same reader. Stratum `"all"` only.
2. `reader_minus_baseline`: the current loops (for representation, for task, for reader not baseline, for measure),
   against `<representation>/baseline`.
3. `model_minus_baseline`: for task, for model not `baseline`, for measure, for stratum: model minus `baseline`.
4. `model_minus_model`: for task, for each pair (a, b) with a before b in model order, for measure, for stratum. Two
   reader producers form a pair only when they use the same reader (D13).

- Every comparison uses `_comparison` as today: a paired interval from the shared draws, the notes, the `pair_id`.
  For stratum rows the statistics vectors are those of the stratum rows.
- `producer_a`, `producer_b`, `stratum` are filled.

The manifest: `build_summary_manifest` returns `schemas` (row, comparison, manifest, score), `benchmark_id`,
`module_version`, `anonymized = False`, `versions`, `arguments` (the summarize options and `primary`), `tasks` (the
current `_manifest_target` fields per task, plus `kind`, `split_kind`, `training_cutoff`), `producers` (name, stage,
fingerprint, meta), `protocol_id`. `benchmark_id = sha12` of the sorted JSON of `module_version`, `arguments`, `tasks`,
`producers` and `protocol_id`.

### `merge_scores(tables: Mapping[str, ScoreTable]) -> ScoreTable` (D4, D5)

- All tables have the same tasks with the same `protocol_id` and the same `split_id`, else `ValueError` that names the
  first label that differs and the field (`protocol_id` or `split_id`).
- A producer with `stage == "post"` is renamed `<label>:<name>` in rows, predictions and row fields
  (`representation` becomes `<label>:<representation>`).
- A producer with another stage that is in several tables: kept once when its predictions are equal in every table
  (values, missing, and neighbours); else `ValueError("<name> differs between <label a> and <label b>")`.
- The result's `producers` is empty (D6).

### Tests

`tests/benchmarking/test_stats.py`:

| Test | Asserts |
|---|---|
| `test_summarize_equals_the_current_rows` | For the `quick_start` and `grouped_exact` golden fixtures, building producers and a score table by hand and calling `summarize(..., comparisons=("post_minus_pre", "reader_minus_baseline"), primary=<the run_benchmark primary>)` gives rows whose frozen fields equal the golden rows. |
| `test_given_predictions_truth_beats_noise` | A categorical task of 300 items; model `truth` predicts the truth, model `noise` predicts random labels. `truth` is `above_null`, `noise` is `not_above_null`; `null_kind == "fixed_predictions"` on both. |
| `test_model_minus_model_has_a_paired_interval` | The `truth` minus `noise` comparison has a positive difference and an interval above 0, and its interval is narrower than the one from unpaired draws. |
| `test_success_rate_per_stratum` | A continuous task of 200 items in 3 strata (120, 72, 8 items); `absolute_error` and a success rule `absolute_error < 0.5`; rows for `all` and each stratum; the success rate equals the mean of the item indicators; the 8-item stratum is `unavailable`. |
| `test_stratum_rows_use_the_task_bootstrap` | A stratum's bootstrap vector equals the statistic on the stratum items of the task's resample rows (rebuild it from `boot.rows(b)`). |
| `test_missing_items_under_an_item_measure` | With `missing_value=None`, the value is the mean of the `ok` items and the note says `items_missing=1`; with `0.0` the missing item counts as 0. |
| `test_set_measure_with_a_missing_prediction_is_unavailable` | One missing prediction makes a `balanced_accuracy` row `unavailable` with `no prediction for 1 items`. |
| `test_external_item_measure_has_no_null` | A primary on an external measure has `null_kind` None, the D8 note, and `decision == "not_decidable"`. |
| `test_fixed_predictions_null_uses_the_group_unit` | With groups constant in truth, `null_unit == "groups"`, and the exact flag follows the arrangement count. |
| `test_external_fit_scope_without_cutoff_is_noted` | A `GivenPredictions` on an external split without a cutoff: the primary row's note has the sentence. With a cutoff, it does not. |
| `test_summarize_refuses_mixed_split_ids` | A `Predictions` with another split id raises. |
| `test_merge_refuses_another_protocol` | Two tables with different folds raise and name `split_id`; different truths raise and name `protocol_id`. |
| `test_merge_renames_post_and_keeps_pre_once` | Two jobs with the same `data/knn` and different `embedding/knn`: the merged table has `data/knn` once and `a:embedding/knn`, `b:embedding/knn`. |
| `test_merge_refuses_a_different_pre` | Two jobs whose `data/knn` predictions differ raise. |
| `test_merged_rows_equal_each_jobs_rows` | For each job, the value, interval, p and decision of its rows in the merged summary equal those of its own summary. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_stats.py tests/benchmarking/test_golden.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| Draw a bootstrap per model instead of per task | `test_model_minus_model_has_a_paired_interval`, `test_summarize_equals_the_current_rows` |
| A stratum's statistic resamples within the stratum | `test_stratum_rows_use_the_task_bootstrap` |
| Stratum minimum 5 instead of 10 | `test_success_rate_per_stratum` |
| `fixed_predictions` permutes the predictions over rows when the unit is groups | `test_fixed_predictions_null_uses_the_group_unit` |
| `merge_scores` skips the `split_id` check | `test_merge_refuses_another_protocol` |
| A missing item counts as 0 when `missing_value` is None | `test_missing_items_under_an_item_measure` |

## 8. G6: compositions

### Goal

`run_benchmark` becomes a composition of the layers and returns the golden rows. A suite is plain data with a digest.
`evaluate()` takes the new inputs of design §5.2.

### Commits

1. `refactor(benchmarking): run_benchmark composes tasks, splits, reader producers, score and summarize` (behaviour
   must not change: the golden test is the check; the commit is a refactor only if the golden and every existing test
   pass without edits).
2. `feat(benchmarking): run_benchmark takes comparisons=` (D13).
3. `feat(benchmarking): Suite, digest and run_suite`.
4. `feat(evaluate): pre only from a numeric matrix or a named pre; fit_scope external; a mapping of layers`.

### `run_benchmark` (commit 1)

Same signature and same checks, in the same order as today: `_arguments`, `resolve_readers`, `check_inputs`, the meta
clash check, the subsample. Then:

1. Tasks: `target.as_task(item_ids)`, where `item_ids` are the original row indices as strings (after a subsample, the
   kept indices).
2. Splits: `make_splits(task, folds=folds, seeds=seeds)`.
3. Producers: for each representation, for each spec, `ReaderProducer(rep, spec)`. A rep and its spec give the model
   name `<rep>/<reader>`.
4. Predictions: `producer.produce(task, split)` for each task and producer.
5. `score(task, split, predictions, measures_for(task.kind))`, concatenated over tasks.
6. `summarize(table, primary=<the run_benchmark primary>, n_boot=..., n_permutations=..., alpha=..., margin=...,
   by_stratum=False, comparisons=comparisons)`.
7. Rows are reordered to today's order: (representation index, target index, reader index, measure index). Comparisons
   keep the loop orders of G5.
8. The manifest is `build_manifest(...)` with today's arguments. `benchmark_id` is unchanged, so rows and comparisons
   get the same `benchmark_id`. Add two manifest keys outside the five defining keys: `suite_digest` and
   `protocol_id`. `scores = table`.

If any golden field differs, stop and report. Do not change the golden file.

### `Suite` (commit 3)

```python
@dataclass(frozen=True, eq=False)
class Suite:
    name: str
    tasks: tuple[Task, ...]
    producers: tuple[Producer, ...]
    measures: tuple[str | Measure, ...]
    primary: Primary
    splits: Mapping[str, Mapping[str, Any]] | Mapping[str, Any] | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
```

- `splits`: None means `{"kind": "kfold", "folds": 5, "seeds": [0]}` for every task. One mapping applies to every
  task; a mapping of task name to mapping applies per task. Keys: `kind` (`kfold` covers the fold kinds as
  `make_splits` chooses them, `holdout`, `external`), `folds`, `seeds`, `test_items`, `training_cutoff`.
- `options`: `n_boot`, `n_permutations`, `alpha`, `margin`, `by_stratum`, `comparisons`, `baseline`. Unknown keys
  raise.
- `__post_init__`: unique task names, unique producer names, every measure known.
- `digest()`: `sha12` of the sorted JSON of `name`, the per-task protocol fields of G4, each producer's name and
  `fingerprint()`, the measure names, `primary`, `splits` and `options`.
- `protocol_digest()`: the `protocol_id` of the table that `run_suite` would build (tasks, split plans, measures).
- `run_suite(suite) -> BenchmarkResult`: make the splits, call each producer on each task, `score`, then `summarize`
  with the options. The manifest gains `suite = {"name": ..., "digest": suite.digest()}`. `scores` holds the table.
  External scores go in through `run_suite(suite, external=table)`, concatenated before `summarize`.

### `evaluate()` (commit 4)

- `_benchmark_options` allows `readers`, `folds`, `seeds`, `n_boot`, `n_permutations`, `alpha`, `margin`, `max_rows`
  (passed to `run_benchmark`) and `pre`, `fit_scope`, `training_cutoff` (used by `evaluate`). The error message lists
  all eleven.
- `pre`: None (default) means the dataset's data, as today, but only when it is a numeric 2-D matrix (a numpy array of
  dtype kind `biuf`, a tensor, or a scipy sparse matrix). Data of strings, objects or sequences give no `pre`, and no
  error. A mapping of name to array gives one `pre` representation per entry, in order, and the dataset's data is not
  used. `False` means no `pre`.
- `fit_scope`: the fit scope of every `post` representation. Default: `"unknown"` (today's value). `"external"` is
  allowed (added to `FIT_SCOPES` in this commit). `training_cutoff` goes in each post representation's `meta` as
  `training_cutoff`; with `fit_scope="external"` and no cutoff, `summarize` adds the note of G5.
- `embeddings` as a `Mapping[str, array]`: allowed only with targets and `metrics=None`, else `ValueError("a mapping
  of layers needs targets and metrics=None")`. Each entry becomes `Representation(name, array, stage="post")`, in
  order. Post-fit sampling is refused with a mapping (`ValueError`). With two or more layers, `comparisons` adds
  `"model_minus_model"`.
- A single array, the default options, and numeric data give the same call as today: the evaluate tests and the
  golden test stay green.

### Tests

`tests/benchmarking/test_golden.py` (from G1) is the main check of commit 1.

`tests/benchmarking/test_run.py` gains:

| Test | Asserts |
|---|---|
| `test_run_benchmark_scores_hold_the_table` | `result.scores` is a `ScoreTable` with one set row per (target, seed, model, measure). |
| `test_comparisons_argument` | `comparisons=("post_minus_pre",)` gives only those; the default gives the golden comparisons; `"model_minus_model"` pairs only producers with the same reader. |
| `test_manifest_keeps_benchmark_id_and_adds_digests` | `benchmark_id` equals the golden one; `suite_digest` and `protocol_id` are 12-hex strings. |

`tests/benchmarking/test_suite.py`:

| Test | Asserts |
|---|---|
| `test_digest_changes_with_each_part[task, producer, measure, primary, split, option]` | Changing one part (a truth value, an array value, a measure, the primary, `folds`, `n_boot`) changes `digest()`. |
| `test_digest_is_stable` | Two suites built the same way, in a new process too (a subprocess with `PYTHONHASHSEED=1` and `=2`), have the same digest. |
| `test_protocol_digest_ignores_producers` | Adding a producer changes `digest()` and not `protocol_digest()`. |
| `test_run_suite_given_predictions` | The truth-versus-noise suite of G5 through `run_suite` gives the same rows as `summarize` on the hand-built table, and the manifest has the digest. |
| `test_run_suite_holdout_spy` | A spy producer records the items it trains on; with a holdout split, no test item is recorded. |
| `test_run_suite_external_scores` | An object task with external scores (one item missing) and a success rule; rows per stratum; the missing item is counted by `missing_value`. |
| `test_suite_refuses_unknown_options` | An unknown option key raises. |

`tests/benchmarking/test_evaluate_layers.py`:

| Test | Asserts |
|---|---|
| `test_sequence_data_gives_post_only` | `dataset.data` is an object array of strings: the benchmark has only `post` rows; no error. |
| `test_named_pre_replaces_the_data` | `benchmark={"pre": {"kmer": K}}`: the `pre` rows are named `kmer`; `data` is not used. |
| `test_pre_false_gives_post_only` | `benchmark={"pre": False}` with numeric data: only `post` rows. |
| `test_fit_scope_external_without_cutoff_is_noted` | The post rows have `fit_scope == "external"`; the primary post row's note has the sentence. |
| `test_fit_scope_external_with_cutoff` | `training_cutoff="2024-01"` is in the rows as a meta column and the note is absent. |
| `test_mapping_of_layers` | Three layers: post rows for each layer; `model_minus_model` comparisons between layers with the same reader; `post_minus_pre` for each layer. |
| `test_mapping_needs_targets_and_no_metrics` | A mapping with metrics or without targets raises. |
| `test_single_array_call_is_unchanged` | For the blobs of `test_evaluate_targets.py`, the rows equal a direct `run_benchmark` call with `embedding` and `data`, as today. |

Update `test_unknown_benchmark_key_names_it_and_the_allowed_keys` for the eleven keys.

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_golden.py tests/benchmarking/test_run.py tests/benchmarking/test_run_outputs.py tests/benchmarking/test_suite.py tests/benchmarking/test_evaluate_layers.py tests/benchmarking/test_evaluate_targets.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking tests/test_evaluate_metrics.py -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `run_benchmark` orders rows task-major | `test_golden_rows_are_unchanged` |
| `Suite.digest` leaves out `options` | `test_digest_changes_with_each_part[option]` |
| `evaluate` builds `pre` from string data | `test_sequence_data_gives_post_only` |
| `model_minus_model` pairs knn with linear | `test_comparisons_argument`, `test_mapping_of_layers` |

## 9. G7: wiring into `main.py`, `api.run` and `run_experiment`

### Goal

A Hydra run and an `api.run` call can run a benchmark the same way that `evaluate(targets=, benchmark=)` does. The
score tables of two jobs merge, and mismatched ones are refused.

### Commits

1. `feat(evaluate): targets accept target specs (from labels, attributes and metadata columns)`.
2. `feat(experiment): run_experiment passes targets and benchmark to evaluate()` (D12).
3. `feat(api): run() takes targets and benchmark`.
4. `feat(configs): the benchmark config group and main._instantiate_benchmark`.
5. `test(benchmarking): two jobs' score tables merge; mismatched ones are refused`.

### Target specs (commit 1)

`evaluate(targets=...)` also accepts a list or tuple of mappings. Each mapping has:

| Key | Meaning |
|---|---|
| `from` | `labels` (`dataset.get_labels()`), `attr:<name>` (`getattr(dataset, name)`), or `metadata.<column>` (`dataset.metadata[column]`; `metadata` must be a `pandas.DataFrame`) |
| `name` | Optional. Default: `labels`, `<name>` or `<column>`. |
| `kind`, `role`, `source` | As for `Target`. `kind` is required. |
| `groups` | Optional. A `from` string of the same forms, read from the dataset. |

- A top-level `groups` key is not part of a spec; the config node passes `groups` per target.
- A missing attribute, column or label raises `ValueError` that names the `from` string.
- Tensors and pandas objects become numpy arrays. Values are read before post-fit sampling, as for `"labels"` today.

### `run_experiment` (commit 2)

- New keyword arguments `targets=None`, `benchmark=None`. They are documented in the docstring.
- `evaluate()` is called when `metrics is not None or targets is not None`. The call passes `targets` and `benchmark`.
- The `"benchmark"` key is popped from the evaluate result and stored as `results["benchmark"]` (D12). With
  `metrics=None`, `results["scores"]` is `{}` and the timing fields are set as today.
- The LightningModule path: the call site is the same block (4h), so `encode()` output is `post` and the evaluated
  dataset's data is `pre`, as design §5.1 says. In `mode == "split"` the dataset is `datamodule.test_dataset`, as today
  for metrics. No other change.

### `api.run` (commit 3)

- New named parameters `targets=None, benchmark=None`, before `**kwargs`. They are never forwarded to the algorithm.
- `_resolve_benchmark(targets, benchmark) -> tuple`: `benchmark` without `targets` raises `ValueError`; `benchmark`
  must be a mapping or None (`TypeError`); a `DictConfig` becomes a plain container. `targets` passes through (the
  checks are in `evaluate`).
- `run_experiment(..., targets=targets, benchmark=benchmark)`.
- Docstring: one paragraph for each new parameter.

### Config group and `main.py` (commit 4)

- `manylatents/configs/benchmark/default.yaml`, as in section 2.3. A comment line says: `# Usage: benchmark=default`.
- `manylatents/configs/config.yaml`: add `- optional benchmark: null` after `- optional sampling: null`.
- `manylatents/configs/config.py`: `benchmark: Optional[Dict[str, Any]] = None`, with a docstring line.
- `main.py`: `_instantiate_benchmark(cfg) -> tuple[list[dict] | None, dict | None]`, beside `_instantiate_sampling`.
  It returns `(None, None)` when `cfg.benchmark` is absent or None. Else it converts the node with
  `OmegaConf.to_container(resolve=True)`, requires `targets` (a non-empty list), takes `options` (default `{}`), and
  refuses other keys. `main` passes `targets=..., benchmark=...` to `run_experiment`.
- `main` writes `result["benchmark"].write(<hydra output dir>/"benchmark")` when the key is present. The output dir is
  `hydra.core.hydra_config.HydraConfig.get().runtime.output_dir`; when Hydra is not initialized (a test that calls
  `main(cfg)` directly), it is skipped.
- `tests/test_config_composition.py`: add `BENCHMARK_CONFIGS = _collect(CONFIGS / "benchmark")` and
  `test_benchmark_config_composes`, in the style of the sampling tests.

### Tests

`tests/benchmarking/test_wiring.py`:

| Test | Asserts |
|---|---|
| `test_target_specs_from_labels_attr_and_metadata` | A dataset with `get_labels()`, an attribute and a `metadata` frame: three specs give three targets with the right names and values. |
| `test_target_spec_errors_name_the_source` | A missing column raises and the message names `metadata.batch`. |
| `test_run_experiment_puts_the_benchmark_beside_the_scores` | `results["benchmark"]` is a `BenchmarkResult`; `results["scores"]` has no `"benchmark"` key; with a fake wandb run, `log` receives no `BenchmarkResult`. |
| `test_run_experiment_with_targets_and_no_metrics` | `metrics=None`, `targets="labels"`: the benchmark runs. |
| `test_api_run_matches_a_direct_call` | `api.run(data="gaussian_blobs", data_kwargs={"n_samples": 300}, algorithm="pca", targets="labels", benchmark={"n_boot": 0, "n_permutations": 9})` gives rows whose frozen fields equal `evaluate(result["embeddings"], dataset=<the same dataset>, targets="labels", benchmark=...)`. |
| `test_api_run_refuses_benchmark_without_targets` | `ValueError`. |
| `test_api_run_does_not_forward_targets_to_the_algorithm` | A spy algorithm class records its kwargs: no `targets`, no `benchmark`. |
| `test_main_with_benchmark_default_matches_api_run` | Compose `config` with `algorithms/latent=pca`, `data=gaussian_blobs`, `data.n_samples=300`, `benchmark=default`, `benchmark.options.n_boot=0`, `benchmark.options.n_permutations=9`, `logger=none`, `seed=0`; call `main(cfg)`; the benchmark rows equal those of `api.run` with the same arguments. Mirror the overrides of `tests/test_input_metric.py` for callbacks and trainer. |
| `test_instantiate_benchmark_refuses_unknown_keys` | A node with `target:` (a typo) raises and names the key. |

`tests/benchmarking/test_multirun.py` (commit 5):

| Test | Asserts |
|---|---|
| `test_two_jobs_merge` | Two `api.run` calls on the same data and targets, with `pca` and with a second latent algorithm that has no optional dependency, each with `result["benchmark"].scores.write(tmp/<label>)`. `merge_scores({"pca": read(...), "<b>": read(...)})` and `summarize` give the post rows of both jobs and the `data` rows once. Each job's values, intervals, p values and decisions equal its own run's. |
| `test_jobs_with_different_folds_are_refused` | The second job with `folds=3`: `merge_scores` raises and names `split_id`. |
| `test_jobs_with_different_targets_are_refused` | The second job with another target: raises and names `protocol_id`. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_wiring.py tests/benchmarking/test_multirun.py tests/test_config_composition.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking tests/test_evaluate_metrics.py tests/test_api_resolution.py tests/test_full_api_integration.py -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `run_experiment` leaves `"benchmark"` in `scores` | `test_run_experiment_puts_the_benchmark_beside_the_scores` |
| `api.run` forwards `targets` in `**kwargs` | `test_api_run_does_not_forward_targets_to_the_algorithm` |
| `run_experiment` calls `evaluate` only when `metrics` is set | `test_run_experiment_with_targets_and_no_metrics` |
| `main` ignores `cfg.benchmark.options` | `test_main_with_benchmark_default_matches_api_run` |
| `merge_scores` skips the `protocol_id` check | `test_jobs_with_different_targets_are_refused` |

## 10. G8: docs

### Goal

The guide describes the layers. The CHANGELOG and the `.plan` record the work.

### Commits

1. `docs(benchmarking): the guide for producers, scores and statistics`.
2. `docs(notes): .plan lines for manylatents.benchmarking`.

### `docs/benchmarking.md`

Keep the structure and the plain style of the current guide. Keep every rule section (folds, readers, measures,
intervals and comparisons, the null and the decision, the result, cost and memory) with its numbers. Change or add:

| Section | Contents |
|---|---|
| What it answers | `manylatents.benchmarking` benchmarks models on tasks. The three acts as a table (measure in `manylatents.metrics`, perform here, judge outside manylatents). `evaluate()` is the front door. |
| A seam, not a host | manylatents ships the machinery, not benchmarks: no datasets, no task lists, no leaderboard. A benchmark plugs in through a `BenchmarkSource`. An adapter for a specific benchmark lives with its user. Runs N' Poses (Škrinjar et al. 2025) as the public example of a structure benchmark whose predictions come from elsewhere. |
| Terms | The terms table of design §3, with `producer`, `score table`, `stratum`, `suite`. |
| Quick start | The current quick start, unchanged (same output), with the new import path. |
| The layers | The diagram of design §4 as text; one paragraph per layer; the public names of each. |
| Tasks and splits | `Task`, `Target` as a row-aligned task, the five split kinds, `split_id`, train and test items. |
| Producers | `ReaderProducer`, `GivenPredictions`, the protocol. |
| Measures | The set measures (unchanged table) and item measures; `missing_value`; success rules. Their home is `manylatents.metrics.prediction`; the code is in `manylatents.benchmarking.measures` so the package loads no torch (D1). |
| The score table | `score@1` fields; CSV files; that `write` writes truths. |
| The reference table format | `TableSource` columns `task, item_id, truth, model, prediction, group, stratum`; the external scores table `task, item_id, model, measure, value, status`; a five-line example of each. |
| Statistics | `summarize`; strata (whole-task bootstrap, fewer than 10 items is unavailable); `null_kind` (`refit`, `fixed_predictions`, none for external scores, D8); the comparisons with `reader_minus_baseline` and `model_minus_baseline` (D2). |
| Suites | `Suite`, `digest()`, `protocol_digest()`, `run_suite`. |
| Trained and pretrained models | The table of design §5.2 (`all_rows`, `train_rows`, `external`), `pre` only from a numeric matrix, a mapping of layers. |
| Saved probes | npz plus json, no pickle, the record fields, `LoadedProbe` and its dimension check; the kNN reference. |
| Wiring | `evaluate(targets=, benchmark=)`; target specs; `api.run(targets=, benchmark=)`; `benchmark=default` on the command line; the multirun pattern: each job writes `benchmark/scores/`, then `merge_scores` and `summarize`; what is refused. |
| The result | The field tables with `producer`, `stratum`, `null_kind`, `producer_a`, `producer_b`; the schema names `manylatents.benchmarking/...`. |
| Not in v0.1 | Engine producer, tool producer, a structure scorer, Parquet, suite config files, ranking measures, a kNN probe loader, folds on object tasks. |

`docs/evaluation.md`: the link stays `benchmarking.md#evaluate-with-targets`.

### `CHANGELOG.md`

Replace the `manylatents.evals` line under `[Unreleased] / Added` (renamed in G1) with one line:

```
- `manylatents.benchmarking` (v0.1): tasks and splits, producers (fitted readers, given predictions, saved linear
  probes), a score table, and statistics with paired bootstrap intervals, a permutation null and one decision on a
  primary named before the run, per stratum when strata are given. `run_benchmark` is one composition of these layers;
  `evaluate()`, `api.run` and the `benchmark` config group run it. It imports no torch. See `docs/benchmarking.md`.
```

Keep the `evaluate()` line above it.

### `docs/notes/plan.md`

Under `2026-11-27`, after the existing lines, add (keep every other line):

```
* manylatents.evals is now manylatents.benchmarking: tasks, splits, producers, score table, statistics.
* run_benchmark is a composition of the layers; its rows equal the golden rows field by field.
* given predictions, item measures, strata and the fixed_predictions null; model_minus_model.
* saved linear probes as npz + json, no pickle; LoadedProbe checks the dimension.
* the benchmark config group; api.run(targets=, benchmark=); two jobs' score tables merge.
* tests/benchmarking: <N> passed.
```

Fill `<N>` with the count of the final run. Add a line with no mark for each decision of section 1 that César has
not confirmed.

### Checks

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_import.py tests/test_docs_coverage.py -q
```

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking tests/test_evaluate_metrics.py tests/test_config_composition.py -q
```

Then run the guide's quick start in a Python session and check that the printed table equals the guide's text.

## 11. Not in this plan

- The engine producer (`api.run` in split mode) and the tool producer. The protocol is ready for them.
- A structure scorer. `ExternalScores` reads its per-item table.
- Parquet, suite configs under `configs/benchmark/suite/`, ranking measures, a kNN probe loader.
- A lazy `manylatents/metrics/__init__.py` (D1).
