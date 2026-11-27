# `manylatents.benchmarking` v0.1: implementation plan

Status: draft, revised after review rounds 1 and 2, 2026-11-27. Branch `feat/evals-layers`. Base: `3ade43e`.
Contract: `docs/plans/2026-11-27-evals-layers-design.md` (the design). Where this plan and the design differ, the design
wins, except for the decisions in section 1. Those are deliberate, and César must confirm them before G1 starts.

Today the branch has `manylatents/evals/` (inputs, folds, readers, measures, resample, null, result, run), 206 tests in
`tests/evals/`, and `evaluate(targets=, benchmark=)`. This plan turns that code into the three layers of the design
without a change to any number that `run_benchmark` returns.

## 0. Order and shared rules

| Group | Builds | Needs |
|---|---|---|
| G1 | Pure refactor: the golden rows (five fixtures), the package rename, the measures' second import path | nothing |
| G2 | `Task`, `Target` as a row-aligned task, `SplitPlan` (`splits.py`) | G1 |
| G3a | `FoldPredictions` rename, the holdout fit in `readers.py`, `Producer`, `Predictions`, `ReaderProducer`, `GivenPredictions` | G2 |
| G3b | Saved linear probes, `LoadedProbe`, the kNN reference | G3a |
| G4a | `Measure` with `level` and `aggregate`, item measures, the registry | G3b |
| G4b1 | `ScoreTable`, `score`, `protocol_id` | G4a |
| G4b2 | `ScoreTable.write` and `ScoreTable.read` (CSV, JSON, npz) | G4b1 |
| G4c | `ExternalScores`, `SuccessRule`, `BenchmarkSource`, `LoadedBenchmark`, `TableSource` | G4b2 |
| G5a | Move the row builders to `stats.py`; the row fields `producer`, `stratum`, `null_kind` | G4c |
| G5b1 | `Primary`; the value, the interval and the row fields from a score table | G5a |
| G5b2 | `summarize`: the refit null, the decision, the legacy comparisons, `build_summary_manifest` | G5b1 |
| G5c1 | The draws of holdout and external splits; `n_groups` and `chance` on the scored items | G5b2 |
| G5c2 | Strata and item measures | G5c1 |
| G5c3 | The `fixed_predictions` null, the external-scorer rule (D8), the note on a missing training cutoff | G5c2 |
| G5d | `model_minus_baseline`, `model_minus_model`, `merge_scores`, the refusals | G5c3 |
| G6a | `run_benchmark` on the layers; `protocol_id` in its manifest; `comparisons=` | G5d |
| G6b | `Suite`, `digest`, `run_suite` | G6a |
| G6c | The new `evaluate()` inputs (pre, fit scope, a mapping of layers) | G6b |
| G7a | Target specs, `run_experiment` and `api.run` take `targets` and `benchmark` | G6c |
| G7b | The `benchmark` config group, `main._instantiate_benchmark`, merged score tables of two jobs | G7a |
| G8 | `docs/benchmarking.md`, the CHANGELOG line, `docs/notes/plan.md` | G7b |

Run the groups one after another, in the order of the table. No two groups run at the same time. They share one
worktree, one branch and one git index. Each brief starts with a pointer to sections 0, 1 and 2 of this plan. The
builder reads them before the first commit, and the shared rules below apply to every commit of every group.

Target size: a coding agent builds each brief, with its mutation checks, in about ten minutes. If a brief grows
clearly past that while it is built, stop at a commit boundary and report.

Shared rules:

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
- **The golden test** (`tests/benchmarking/test_golden.py`, made in G1) must pass after every commit from G1 on. It
  compares the keys that the JSON file records (section 3, step 1). A live row, comparison or manifest may have more
  keys only from the allow-lists of G1. If a change alters any recorded field, stop and report. Do not update the
  golden file, except where a brief says so (G1 step 2 only: the import line of `make_golden.py`; the JSON is
  unchanged).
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
| D3 | Rows need the producer and the stratum, and the null needs `null_kind`. The design convention puts `model` in a representation's `meta`, and a meta key may not be a row field. | Append three row fields at the end of `ROW_FIELDS`: `producer`, `stratum`, `null_kind`. Append `producer_a`, `producer_b`, `stratum` to `COMPARISON_FIELDS`. The score table column keeps the design name `model`. The schemas stay `row@1` and `comparison@1` (nothing is released). **Behaviour change:** the meta clash check of `run_benchmark` then refuses a representation whose `meta` has the key `producer`, `stratum` or `null_kind`. Today it accepts them. The CHANGELOG line says so, and G5a adds a test. | A row field named `model` would refuse `meta={"model": ...}`. Appending keeps every existing column in place. |
| D4 | Design §5.1: `summarize` refuses rows whose suite digest differs. A Hydra multirun changes the algorithm per job, so the producers, and so `Suite.digest()`, differ per job. | Two digests. `Suite.digest()` hashes everything (tasks, splits, producers, measures, primary, options) and goes in the manifest of `run_suite` (`manifest["suite"]`). The score table carries `protocol_id`: the hash of the tasks, the split plans and the measure names, without producers or statistics options. Merging refuses a different `protocol_id` or `split_id`. `run_benchmark` builds no `Suite`, so its manifest gains `protocol_id` only, not a suite digest. | Jobs of one sweep share the protocol and differ in producers. A merge must accept them. |
| D5 | Two jobs of a multirun both name their output `embedding`, and both have the same `pre` producers. | `merge_scores({label: table, ...})` prefixes the producers of `post` representations with `<label>:`. A `pre` producer that is in several tables is kept once if its predictions are equal, and refused if they differ. | Producer names must be unique in one table. The data matrix gives the same `pre` rows in every job. |
| D6 | The refit null needs the fitted reader. A score table read from files has no producer. | `ScoreTable.write` also writes the kNN neighbour indices (`neighbors.npz`, int64, no pickle) and a `producers` section in `tasks.json` (G4b2). A read table can revote kNN, so its `refit` null equals that of a direct run. A non-kNN reader primary read from files gets `null_kind = "fixed_predictions"` (the rule is in G5b2). | The default primary is kNN, so merged multirun rows equal the rows of each job. |
| D7 | Missing predictions. | A set measure needs a prediction for every scored item. Otherwise the row is `unavailable`, with the note `no prediction for <k> items`. An item measure declares `missing_value`. If it is None, the set value uses the items with `status = ok` and the note says `items_missing=<k>`. If it is a number, a missing item counts as that number. Zero `ok` items raise `MeasurementUnavailable("no scored items")`, in the value, in a resample and in a permutation. Success rules have `missing_value = 0.0`. | A model must not win by not predicting the hard items. A failed structure prediction is a failure. |
| D8 | **Gap.** The `fixed_predictions` null permutes the truths and recomputes the measure. An item value from an external scorer (RMSD from a structure tool) cannot be recomputed for a permuted truth. | For a measure with `fn = None` (external), the null is unavailable. `null_kind = None`, `null_note = "null unavailable: item values come from an external scorer"`. A primary row then gets `not_decidable`. `model_minus_model` intervals are still reported. | The rule of the branch (no number without a defined procedure) wins over the design sentence in §5. César may want a different decision for structure benchmarks. |
| D9 | Object tasks and folds. | An `object` task takes only a `holdout` or an `external` split in v0.1. A fold kind raises `ValueError`. An object task has no permutation plan in v0.1 (D16). | No producer in v0.1 trains on object truths. |
| D10 | Design §6 maps `readers.py` to `producers.py` and `resample.py`, `null.py` to `stats.py`. | `folds.py` becomes `splits.py` (a pure rename in G2). `readers.py`, `resample.py` and `null.py` stay as internal modules. The new `producers.py` and `stats.py` import them. `readers.py` gains the holdout fit (G3a, its own commit). | Fewer moves, and each rule keeps its tests in place. |
| D11 | Config group name and `api.run` argument. Design §5.1 says `configs/evals/` and `evals=`. Design §10 says no package is called `evals`. | The config group is `configs/benchmark/`. `api.run(targets=None, benchmark=None)` and `run_experiment(targets=None, benchmark=None)` take the same two arguments as `evaluate()`. `main.py` has `_instantiate_benchmark(cfg)`. Design §8 puts a Hydra config group outside v0.1 and design §5.1 adds one: v0.1 has the group with the one file `default.yaml` (the evaluate options, D17), and the suite configs are later. `api.run` takes no config-group name for `benchmark` in v0.1 (unlike `metrics="<bundle>"`); it takes a mapping. | One name for one thing: the arguments of `evaluate()`. |
| D12 | `run_experiment` puts the `evaluate()` result in `results["scores"]`, and the wandb block calls `float()` on each scalar. A `BenchmarkResult` there raises `TypeError`. | `run_experiment` pops `"benchmark"` from the evaluate result and stores it at `results["benchmark"]`. `results["scores"]` holds metric values only. | The wandb block and every consumer of `scores` stay unchanged. |
| D13 | Layers in `evaluate()` (design §5.2). Paired differences between layers need a comparison of two `post` producers. | `run_benchmark` takes an optional `comparisons=` keyword. Its default is the legacy pair `("post_minus_pre", "reader_minus_baseline")`. `evaluate()` with a mapping of two or more layers adds `"model_minus_model"`. `model_minus_model` pairs two producers only when they have the same `stage`, and two reader producers only when they use the same reader. | The default call gives the golden rows. Comparing kNN on one layer with a linear reader on another layer means nothing. A pre-against-post pair would repeat `post_minus_pre`. |
| D14 | A kNN probe (design §5.3). | `save_knn_reference` writes a JSON record (the training representation's fingerprint and content hash, the split id, the train item ids, `n_neighbors`). There is no loader in v0.1. | The design asks for a reference, not a copy. A loader needs the training representation, which a caller must supply; that is later. |
| D15 | Lower-is-better measures (`absolute_error`, `squared_error`, an external RMSD). `p_value`, `compute_min_attainable_p` and `decide` assume that a higher statistic is better. | `summarize` refuses a primary whose measure has `higher_is_better = False`, for a signal and for a nuisance task: `ValueError("primary measure <name> is lower-is-better; v0.1 decides only on higher-is-better measures (use a success rule)")`. Lower-is-better measures give reported rows and comparisons only. The row field `higher_is_better` is `(role == "signal") == measure.higher_is_better`; it describes the direction for a reader of the row and is not an input to the null or the decision. | A sign-adjusted null changes which stored fields are negated, and nothing on the branch needs it. The success rate (higher is better) is the primary of a structure benchmark. |
| D16 | Holdout and external splits: the reader fit and the index spaces of the draws. | The holdout fit is `fit_predict_holdout` in `readers.py` (G3a). The bootstrap and the `fixed_predictions` permutation plan run over the scored items; their group codes are re-encoded to 0..G-1 with `np.unique(..., return_inverse=True)`. The `refit` plan runs over the kept rows (train and test), and the scored positions are taken out after each refit. Object tasks have no plan in v0.1. For fold kinds the scored items are the kept rows, so every draw is today's draw. | The draws must be in the index space of the predictions, and the refit null must permute the labels that the refit reads. |
| D17 | The shape of the config node (design §5.1 has a top-level `groups:`, a `benchmark:` key and a `metadata.batch` nuisance target). | `configs/benchmark/default.yaml` has `targets` (each target spec has its own optional `groups`) and `options` (instead of `benchmark`). It has no nuisance target, because `gaussian_blobs` has no metadata frame. | One node shape for every target spec; the default runs on the default dataset. |
| D18 | `benchmark_id` and the new `comparisons=` argument. | `run_benchmark` puts `comparisons` in the manifest `arguments` only when it differs from the default. The default call keeps today's `arguments` and `benchmark_id`. | `benchmark_id` is in every golden row. |
| D19 | The argument order of `Measure.fn`. Design §4.3 and §10 give `(prediction, truth)` for an item measure and `(predictions, truths)` for a set measure. | `fn` takes `(truth, prediction)` for an item measure and `(truths, predictions)` for a set measure: the order of the four measures of the branch (`fn(y_true, y_pred)`). This decision overrules design §4.3 and §10. | The four measures, `_null_fields` and every test of the branch call `fn(y_true, y_pred)`. The reverse order breaks `balanced_accuracy` and the other measures. |

## 2. The public API after G8

### 2.1 `manylatents.benchmarking`

`__all__`, in this order (each group appends its names; `test_public_names` checks the list after each group):

```python
["Representation", "Target", "run_benchmark", "BenchmarkResult", "ROW_SCHEMA", "COMPARISON_SCHEMA",
 "MANIFEST_SCHEMA", "ROW_FIELDS", "COMPARISON_FIELDS", "MODULE_VERSION",            # G1 (unchanged)
 "Task", "SplitPlan", "make_splits", "holdout_split", "external_split",            # G2
 "Producer", "Predictions", "SeedPredictions", "ReaderProducer", "GivenPredictions", # G3a
 "LinearProbe", "fit_linear_probe", "LoadedProbe", "save_knn_reference",           # G3b
 "ScoreTable", "score", "SCORE_SCHEMA", "SCORE_FIELDS",                            # G4b1
 "ExternalMeasure", "ExternalScores", "SuccessRule", "BenchmarkSource", "LoadedBenchmark",
 "TableSource",                                                                    # G4c
 "Primary",                                                                        # G5b1
 "summarize",                                                                      # G5b2
 "merge_scores",                                                                   # G5d
 "Suite", "run_suite"]                                                             # G6b
```

Signatures (the briefs give the rules):

```python
# inputs.py (kept)
Representation(name, array, stage, fit_scope="unknown", target_seen_by_pipeline=frozenset(), meta={})
#   FIT_SCOPES gains "external" (G6c).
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
SplitPlan.scored_positions(seed) -> np.ndarray   # int64 positions of the scored items in the kept rows

# readers.py (internal; G3a adds)
fit_predict_holdout(spec, X, y, train, test, *, kind, seed, n_classes=None) -> FoldPredictions
holdout_neighbors(X, train, test) -> FoldNeighbors
holdout_knn_predict(neighbors, y, kind, n_classes=None) -> np.ndarray

# producers.py (G3a)
class Producer(Protocol):
    name: str
    stage: str | None
    refit: bool
    def produce(self, task: Task, split: SplitPlan) -> Predictions: ...
    def fingerprint(self) -> str: ...
    def row_fields(self, task: Task, predictions: Predictions | None = None) -> dict: ...
ReaderProducer(representation: Representation, reader: str | tuple[str, ReaderFactory] | ReaderSpec)
GivenPredictions(name, predictions, *, stage=None, training_cutoff=None, target_seen=False, meta={})

# probes.py (G3b)
fit_linear_probe(representation, task, split, *, seed=None, fold=0) -> LinearProbe
LinearProbe.save(path) -> dict[str, Path]          # <path>.npz and <path>.json
LoadedProbe(path, representation, *, name=None)    # a Producer
save_knn_reference(path, *, representation, split, seed, fold=0, n_neighbors=15) -> Path

# scores.py, sources.py (G4b1, G4b2, G4c)
score(task, split, predictions: Sequence[Predictions], measures: Sequence[str | Measure]) -> ScoreTable
ScoreTable.write(folder) -> dict[str, Path]; ScoreTable.read(folder) -> ScoreTable   # G4b2
ScoreTable.with_success(rule: SuccessRule) -> ScoreTable
ExternalMeasure(name, higher_is_better, missing_value=None)
ExternalScores.read(source, *, task, split, measures) -> ScoreTable
SuccessRule(name, all_of: tuple[tuple[str, str, float], ...], missing_value=0.0)
class BenchmarkSource(Protocol):
    name: str
    def load(self, path) -> LoadedBenchmark: ...
LoadedBenchmark(tasks, splits, producers, external, measures)
TableSource(kinds: Mapping[str, str], *, scores_path=None, external_measures=(), name="table")

# stats.py (G5b1 to G5d)
Primary(measure: str | Mapping[str, str], reader: str | None = None,
        producers: tuple[str, ...] | None = None)
summarize(table, *, primary, n_boot=1000, n_permutations=99, alpha=0.05, margin=0.05,
          by_stratum=True, comparisons=("post_minus_pre", "model_minus_baseline", "model_minus_model"),
          baseline=None) -> BenchmarkResult
#   model_minus_baseline is skipped when baseline is None (G5d).
merge_scores(tables: Mapping[str, ScoreTable]) -> ScoreTable

# run.py, suite.py (G6a, G6b)
run_benchmark(representations, targets, *, readers=("baseline", "knn", "linear"), folds=5, seeds=(0,),
              n_boot=1000, n_permutations=99, alpha=0.05, margin=0.05, max_rows=50_000,
              comparisons=("post_minus_pre", "reader_minus_baseline")) -> BenchmarkResult
Suite(name, tasks, producers, measures, primary, splits=None, options={})
Suite.digest() -> str; Suite.protocol_digest() -> str
run_suite(suite, *, external=None) -> BenchmarkResult          # .scores holds the ScoreTable

# result.py
BenchmarkResult(rows, comparisons, manifest, scores=None)
```

### 2.2 `manylatents.metrics.prediction` (D1)

A re-export of `manylatents.benchmarking.measures`: `Measure`, `MEASURES`, `PRIMARY`, `balanced_accuracy`, `macro_f1`,
`spearman`, `r2`, `chance_one_over_k`, `chance_none`, `chance_zero`, `measures_for`, `is_primary` (G1); `absolute_error`,
`squared_error`, `correct`, `get_measure`, `register_measure`, `list_measures` (G4a).

### 2.3 `evaluate()`, `api.run`, `run_experiment`, the config group

```python
evaluate(embeddings, *, dataset=None, module=None, metrics=None, sampling=None, cache_dir=None, cache=None,
         targets=None, benchmark=None, **kwargs)
#   embeddings: an array, or (with targets and metrics=None) a Mapping[str, array] of layers   (G6c)
#   targets: a Target, a list/tuple of Targets, "labels", or a list of target specs (mappings)  (G7a)
#   benchmark: run_benchmark options plus "pre", "fit_scope", "training_cutoff"                 (G6c)
api.run(..., targets=None, benchmark=None, **kwargs)                                             (G7a)
run_experiment(..., targets=None, benchmark=None)                                                (G7a)
```

```yaml
# manylatents/configs/benchmark/default.yaml   (G7b; node shape D17)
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

Add `tests/evals/golden/make_golden.py`, `tests/evals/golden/run_benchmark.json` and `tests/evals/test_golden.py`.

`make_golden.py` is a script, not collected by pytest (its name does not start with `test_`). `tests/` has no
`__init__.py`, and the script's folder is not the repository root, so the script starts with:

```python
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tests.evals.conftest import make_blobs, make_grouped_classes  # noqa: E402
```

Run it from the repository root:

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python tests/evals/golden/make_golden.py
```

It builds five fixtures and writes their outputs to the JSON file. The JSON key of a fixture is its name in the table.

- `make_golden.py` exposes `build_fixtures() -> dict[str, dict]`. Each value holds the inputs and options of one
  fixture (`representations`, `targets` and the keyword arguments of `run_benchmark`). The script writes the JSON only
  under `if __name__ == "__main__":`; importing it writes nothing.
- `test_golden.py` starts with the same `REPO` and `sys.path` lines and imports `build_fixtures` from
  `tests.evals.golden.make_golden` (after step 2: `tests.benchmarking.golden.make_golden`). It rebuilds the inputs
  with `build_fixtures()` and calls `run_benchmark` on each.

| Fixture | Inputs | Options |
|---|---|---|
| `quick_start` | The quick start of `docs/evals.md` without its `result.write(...)` line (so the script writes no data folder): 600 rows, `data` (pre) and `embedding` (post, `fit_scope="all_rows"`), `cell_type` (signal) and `batch` (nuisance), both with `groups=donor` | defaults |
| `grouped_exact` | `make_grouped_classes(n_groups=6, rows_per_group=40)` from `conftest.py`; `pre` is X, `post` is `X[:, :2]`; one signal target with groups | `seeds=(0, 1)`, `n_boot=200`, `n_permutations=99` |
| `continuous_subsample` | `make_blobs(n=300, n_classes=3, dim=6, seed=3)`; a continuous signal `X[:, 0] + noise`; a categorical nuisance with 12 missing values | `folds=4`, `max_rows=250`, `n_boot=100`, `n_permutations=19` |
| `sparse_custom` | A 200 × 30 CSR matrix (`scipy.sparse.random(density=0.2, random_state=4)` plus a class signal in column 0) as `data` (pre); a dense post `embedding`; the target `Target("y", <the class codes as strings>, kind="categorical", source="derived")`; the post with `target_seen_by_pipeline={"y"}`; readers `{"baseline": None, "knn": None, "ridge": functools.partial(_ridge_factory)}`, where `_ridge_factory(kind, seed)` returns `RidgeClassifier()` for `categorical` and `Ridge()` for `continuous` | `n_boot=50`, `n_permutations=9` |
| `unavailable_paths/main` | 300 rows. `data` (pre): a CSR matrix of 300 × 1,200 (`scipy.sparse.random(density=0.01, random_state=5)` plus a class signal in column 0), so kNN on it raises `MeasurementUnavailable`. `embedding` (post): dense 300 × 4. Readers `{"baseline": None, "knn": None, "linear": None, "one_iter": functools.partial(_one_iter_factory)}`, where `_one_iter_factory(kind, seed)` returns `LogisticRegression(max_iter=1)` for `categorical` and `Ridge()` for `continuous` (a convergence warning on every categorical fit). Targets: `two_groups` (categorical, 2 group ids: the design is unavailable, `fewer than 3 groups (2)`); `cont` (continuous signal: the baseline prediction is constant, so `spearman` is unavailable on the baseline rows); `confined` (categorical, 3 groups, class `b` only in group 2 with at least 3 rows: leave-one-group-out, one fold has a single-class train set, so `single_class_train_folds=1`) | `n_boot=50`, `n_permutations=9` |
| `unavailable_paths/no_boot` | The inputs of `unavailable_paths/main` | `n_boot=0`, `n_permutations=9` (`interval_off`) |
| `unavailable_paths/no_null` | The inputs of `unavailable_paths/main` | `n_boot=50`, `n_permutations=0` (`null_off`) |

- Use `functools.partial` for each custom factory. `factory_name` then records `"functools.partial"`, which does not
  depend on the test module's path. The path changes in step 2, and a path in `reader_params` would change
  `benchmark_id`.
- Before recording, the script asserts the cases that `unavailable_paths` must cover: a row with the note
  `fewer than 3 groups (2)`; a kNN row on `data` with `status = "unavailable"`; a baseline `spearman` row with
  `status = "unavailable"`; a note with `single_class_train_folds=`; a note with `convergence_warning_folds=`;
  `interval_note == "interval_off"` in `no_boot`; `null_note == "null_off"` in `no_null`. If one assert fails, stop
  and report.
- The JSON holds, per fixture: `rows` (every field except `seconds`), `comparisons`, `benchmark_id`, `manifest` (the
  keys `benchmark_id`, `module_version`, `anonymized`, `arguments`, `representations`, `targets`, `subsample`), and
  the versions of numpy, scipy, pandas and scikit-learn at the time of recording.
- Floats are written by `json.dumps` (exact round trip). None stays null.

`test_golden.py` defines three allow-lists. They are fixed in G1 and later groups do not edit them:

```python
ROW_KEYS_ADDED = {"producer", "stratum", "null_kind"}             # G5a
COMPARISON_KEYS_ADDED = {"producer_a", "producer_b", "stratum"}   # G5a
MANIFEST_KEYS_ADDED = {"protocol_id"}                             # G6a
```

| Test | Asserts |
|---|---|
| `test_golden_rows_are_unchanged[fixture]` | For each fixture, the rows have the same count and order. The test iterates over the keys of each JSON row: a key that is absent from the live row fails, and its value must be equal (strings, ints and bools with `==`, floats with `==`, no tolerance). A live key that is not in the JSON row must be `seconds` (present, a float) or in `ROW_KEYS_ADDED`. Skip with a reason when a recorded library version differs from the installed one. |
| `test_golden_comparisons_are_unchanged[fixture]` | The same for comparisons, with `COMPARISON_KEYS_ADDED`. |
| `test_golden_benchmark_id_and_manifest[fixture]` | `benchmark_id` is equal. Each recorded manifest key is equal. A live manifest key that is not recorded must be `versions`, `schemas` or in `MANIFEST_KEYS_ADDED`. |
| `test_golden_schemas` | The manifest `schemas` equal the three constants of `result.py`. |

Run `make_golden.py` once, then the test. Commit the script, the JSON and the test.

### Step 2: the rename

- `git mv manylatents/evals manylatents/benchmarking`. `git mv tests/evals tests/benchmarking`.
  `git mv docs/evals.md docs/benchmarking.md`.
- Replace `manylatents.evals` with `manylatents.benchmarking` in every file under `manylatents/`, `tests/benchmarking/`
  and in `docs/benchmarking.md`, `docs/evaluation.md` (the link to `benchmarking.md#evaluate-with-targets`),
  `docs/notes/unreleased.md` (the name and the link `../benchmarking.md`) and `CHANGELOG.md` (the `[Unreleased]` line:
  the package name and `docs/benchmarking.md`). Do not edit `docs/notes/plan.md` (it is a log) or `docs/plans/`.
- `tests/benchmarking/golden/make_golden.py`: the import line becomes
  `from tests.benchmarking.conftest import make_blobs, make_grouped_classes`. Run the script into a scratch file
  outside the repo and check that its output equals `run_benchmark.json`.
- `result.py`: `ROW_SCHEMA = "manylatents.benchmarking/row@1"`, `COMPARISON_SCHEMA = ".../comparison@1"`,
  `MANIFEST_SCHEMA = ".../manifest@1"`.
- `mkdocs.yml`: `- Benchmarks: benchmarking.md`.
- `tests/benchmarking/test_import.py`: the nav entry `{"Benchmarks": "benchmarking.md"}`, the page path, and the schema
  string.
- `tests/benchmarking/test_result.py`: the three schema strings.
- `tests/benchmarking/test_golden.py`: the import path (`tests.benchmarking.golden.make_golden`) and the path of the
  JSON file. The JSON file is unchanged (it holds no schema name, see step 1).
- `git mv` moves only the tracked files. `manylatents/evals/__pycache__/` and `tests/evals/__pycache__/` are ignored
  (`.gitignore`), so the folders `manylatents/evals/` and `tests/evals/` stay on disk, and a folder that holds only
  `__pycache__` is still found as a namespace package by `importlib.util.find_spec`. After the `git mv` commands, run
  `git status --ignored --short manylatents/evals tests/evals`. If it lists only `__pycache__` paths (marked `!!`),
  remove the two folders:

  ```
  cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && rm -rf manylatents/evals tests/evals
  ```

  If it lists anything else, stop and report.
- Module docstrings: `manylatents.evals` becomes `manylatents.benchmarking`. Nothing else in them changes.
- Add `tests/benchmarking/test_layout.py`:

| Test | Asserts |
|---|---|
| `test_no_evals_package` | `importlib.util.find_spec(OLD)` is None, and `manylatents/evals/` does not exist. The docstring says that a stale local `manylatents/evals/__pycache__/` folder makes this test fail on purpose (remove the folder). |
| `test_nothing_imports_the_old_name` | No `.py` file under `manylatents/` or `tests/benchmarking/` contains `OLD` or `OLD_TESTS` followed by a non-identifier character. |

The module builds the old names by concatenation, so that its own source does not hold them:
`OLD = "manylatents." + "evals"` and `OLD_TESTS = "tests." + "evals"`. Both tests use only these constants.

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
| Change `KNN_NEIGHBORS` to 14 | `test_golden_rows_are_unchanged` (every fixture with a kNN row that is ok) |
| `_null_fields` writes `"null off"` instead of `"null_off"` | `test_golden_rows_are_unchanged[unavailable_paths/no_null]` |
| `out_of_fold` stops counting single-class train folds | `test_golden_rows_are_unchanged[unavailable_paths/main]` |
| A live row gains an extra key `foo` | `test_golden_rows_are_unchanged` (every fixture) |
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
- `scored_positions(seed)`: the int64 positions (in the kept rows) of the scored items, in task order. For fold kinds
  and `external` it is `arange(n_kept)`.
- An assignment with -1 values is never passed to `out_of_fold`, `knn_neighbors` or `knn_size` (they refuse negative
  fold values). G3a gives holdout its own fit.

`prepare_task(task, *, kind, folds, seeds, test_items=None) -> TargetDesign`:

- For `categorical` and `continuous` tasks with a fold kind: build a `Target(task.name, truth, kind, role, source,
  groups)` and call `prepare_target` unchanged. This keeps every rule of the branch.
- For `holdout` and `external` on array tasks: remove the missing rows only. There is no rare-class removal and no
  fold-count rule. Encode as `prepare_target` does, with `fold_scheme = kind`, `n_folds = 1`, and `unreachable_*` from
  the train rows of the holdout (none for `external`). These refusals of `prepare_target` hold, checked on the scored
  items, with the same messages, and they set `design.unavailable`:
  - `no rows left` (no scored item is left);
  - `fewer than 2 classes (<k>)` (categorical);
  - `the target is constant` (continuous);
  - `fewer than 3 groups (<g>)` (`MIN_GROUPS`, when the task has groups).
  For `holdout`, `no train rows left` when every train item is missing. A single-class train set is not refused; the
  reader counts it (G3a). `design.groups` and `design.n_groups` cover the kept items (train and test). The row field
  `n_groups` of a holdout counts the groups of the scored items only (G5c1).
- For `object` tasks: only `holdout` and `external` (D9); `y = None`, `classes = None`, every item kept. The group
  refusal (`fewer than 3 groups`) holds; the class and constant refusals do not apply.

`make_splits(task, *, folds=5, seeds=(0,))`: `prepare_task` with the fold kind, then `kind = design.fold_scheme`,
`assignments = design.fold_vectors`, `split_ids = design.split_ids`. An unavailable design gives a plan with no
assignments and `design.unavailable` set. It does not raise.

`holdout_split(task, test_items, *, seeds=(0,))`: every id in `test_items` is an item, and at least one item is train.
The assignment is 0 for a test item and -1 for a train item, the same for every seed. An unavailable design gives a
plan with no assignments, as for `make_splits`.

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
| `test_holdout_split_items` | `test_items(seed, 0)` is the given list in task order; `train_items` is the rest; `scored_positions` are the positions of the test items; an unknown id raises; all items as test raises. |
| `test_external_split_has_no_train_items` | `train_items` is empty; `test_items` is every kept item; `training_cutoff` is kept. |
| `test_object_task_refuses_folds` | `make_splits` on an `object` task raises `ValueError`; `external_split` works. |
| `test_holdout_keeps_rare_classes` | A class with one row stays in a holdout design, and is removed by a 5-fold design. |
| `test_holdout_and_external_refusals` | On the scored items: one class gives `fewer than 2 classes (1)`; a constant continuous truth gives `the target is constant`; 2 groups give `fewer than 3 groups (2)`; each sets `design.unavailable` and does not raise. |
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
| `prepare_task` skips the group minimum for holdout | `test_holdout_and_external_refusals` |

## 5. G3a: the holdout fit and the producers

### Goal

A producer makes predictions for the test items of a split. The built-in readers become one producer, and they can fit
on a holdout split. A file of predictions becomes another producer.

### Commits

1. `refactor(benchmarking): readers.Predictions becomes FoldPredictions` (rename only; `run.py` and tests follow).
2. `feat(benchmarking): fit_predict_holdout, holdout_neighbors and holdout_knn_predict` (`readers.py`, tests).
3. `feat(benchmarking): Producer, Predictions, ReaderProducer, GivenPredictions`.

### Files

- `manylatents/benchmarking/readers.py`: the rename of commit 1; the three holdout functions of commit 2. No existing
  function changes.
- `manylatents/benchmarking/producers.py` (new): `Producer`, `SeedPredictions`, `Predictions`, `ReaderProducer`,
  `GivenPredictions`, `params_hash(obj) -> str`, `content_hash(array) -> str`.
- `manylatents/benchmarking/__init__.py`: append the G3a names.

### The holdout fit (commit 2)

The fold functions refuse an assignment with -1 (`_validate_fold`). The holdout fit takes the train and test positions
directly:

- `holdout_neighbors(X, train, test) -> FoldNeighbors`: `train` and `test` are disjoint, non-empty int64 position
  vectors into the rows of `X`. The sparse width guard of `_knn_guards` applies (same message).
  `k = min(KNN_NEIGHBORS, len(train) - 1)`; `k < 1` raises `MeasurementUnavailable("too few training rows for knn")`.
  The scaler and the neighbour search are fitted on `X[train]` only, as in `knn_neighbors`. It returns one fold:
  `test_rows = (test,)`, `neighbor_rows = (train[ind],)`, both in the row space of `X`.
- `holdout_knn_predict(neighbors, y, kind, n_classes=None) -> np.ndarray`: `y` has one entry per row of `X` (the kept
  rows). It votes (categorical, the smallest code on a tie) or averages (continuous) `y[neighbor_rows]`, and returns
  one prediction per test row, in the order of `test`. The kind, dtype, sign and `n_classes` checks are those of
  `knn_predict`. The length check of `knn_predict` (one entry per test row) does not apply, because `y` covers every
  kept row. It is replaced by: `y` is 1-D and `len(y) > max(neighbor_rows.max(), test_rows.max())`, else
  `ValueError("y must have one entry per kept row")`.
- `fit_predict_holdout(spec, X, y, train, test, *, kind, seed, n_classes=None) -> FoldPredictions`: `y` has one entry
  per row of `X`. kNN: `holdout_neighbors` and `holdout_knn_predict`. Other readers: the estimator path of
  `out_of_fold` for one fold (the same factory call, the same `ConvergenceWarning` handling, the same single-class
  shortcut and the same output checks). `values` has one entry per test row. `single_class_folds` and
  `convergence_warning_folds` are 0 or 1. Train labels of `y` are read; test labels are never read.

Tests in `tests/benchmarking/test_readers.py` (existing, kept):

| Test | Asserts |
|---|---|
| `test_holdout_matches_the_two_fold_fit` | On `make_blobs(n=300)` with two equal halves (`fold = [0]*150 + [1]*150`), `fit_predict_holdout(train=fold==1, test=fold==0)` equals the fold-0 values of `out_of_fold` for `knn` and `linear` (k is equal because the halves are equal). |
| `test_holdout_knn_predict_equals_a_refit` | For a permuted `y`, `holdout_knn_predict` equals `fit_predict_holdout` refitted on it. |
| `test_holdout_never_reads_test_labels` | Changing `y[test]` does not change the predictions. |
| `test_holdout_counters` | A single-class train set gives `single_class_folds == 1`; a one-iteration logistic factory gives `convergence_warning_folds == 1`. |
| `test_holdout_knn_guards` | A wide sparse X raises `MeasurementUnavailable` with the message of `_knn_guards`; one train row raises `too few training rows for knn`. |

### Data classes (commit 3)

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
    meta: Mapping[str, Any]
```

`Predictions.meta` holds every fact about the producer that the statistics need, so that a table read from files
(G4b2) has them without the producer object. `produce` fills these keys:

| Key | Value |
|---|---|
| `stage` | `pre`, `post` or None. |
| `refit` | bool. |
| `reader` | The reader name for a `ReaderProducer` (`baseline`, `knn`, `linear` or the custom name), else None. |
| `row_fields` | `producer.row_fields(task, predictions)`, computed inside `produce` after the fit (see below). |
| `fingerprint` | `producer.fingerprint()`. |
| `params_hash`, `module_version` | As named. |
| `training_cutoff` | `ReaderProducer` and `LoadedProbe`: `representation.meta.get("training_cutoff")`. `GivenPredictions`: its `training_cutoff` argument. |
| `seconds` | The wall time of `produce`. |

### `Producer` protocol

`name: str`; `stage: str | None` (`pre`, `post` or None); `refit: bool`; `produce(task, split) -> Predictions`;
`fingerprint() -> str`; `row_fields(task, predictions=None) -> dict`.

- `row_fields` returns the row fields that describe the producer: `representation`, `stage`, `reader`, `dim`, `sparse`,
  `fit_scope`, `target_seen_by_pipeline`, `reader_params`, and the `meta` keys. The statistics (G5) copy them into rows.
- `produce` never raises `MeasurementUnavailable`. It returns `Predictions(error=str(exc))`.

### `ReaderProducer(representation, reader)`

- `reader` is a built-in name, a `(name, factory)` pair, or a `ReaderSpec` (used as given; G6a passes the resolved
  specs). A name or a pair becomes a `ReaderSpec` through `resolve_readers`.
- `name = f"{representation.name}/{reader name}"`, `stage = representation.stage`, `refit = True`.
- `produce(task, split)`:
  - The task's kind is `categorical` or `continuous`, else `ValueError`.
  - `representation.n_rows == task.n_items`, else `ValueError` (rows are aligned with items).
  - If `split.design.unavailable` is set, return `Predictions(error=design.unavailable)`.
  - `X = representation.array[design.rows]` and `y = design.y`, both over the kept rows.
  - Fold kinds: for each seed and its assignment, call `out_of_fold(spec, X, y, assignment, kind=..., seed=seed,
    n_classes=design.n_classes)` exactly as `run.py` does today.
  - `holdout`: for each seed, `train = flatnonzero(assignment == -1)`, `test = flatnonzero(assignment == 0)`, and
    `fit_predict_holdout(spec, X, y, train, test, kind=..., seed=seed, n_classes=design.n_classes)`.
  - `external`: raise `ValueError("a reader cannot predict on an external split")`.
- `refit_values(pred, y_permuted) -> list[np.ndarray]`: `y_permuted` has one entry per kept row (the index space of
  the `refit` plan, D16). It returns, per seed, one value per scored item:
  - fold kinds, kNN: `knn_predict(fold_result.neighbors, y_permuted, kind, n_classes)` (the rule of the branch);
  - holdout, kNN: `holdout_knn_predict(fold_result.neighbors, y_permuted, kind, n_classes)`;
  - other readers: `out_of_fold` or `fit_predict_holdout` again with the permuted codes.
- `row_fields(task, predictions=None)`: the values `run.py` writes today: `representation`, `stage`, `reader`, `dim`,
  `sparse`, `fit_scope`, `target_seen_by_pipeline = rep.saw(task.name)`, `reader_params`, and the sorted `meta`.
  `reader_params` is `json.dumps(reader_params(spec, task.kind, sparse=rep.sparse, n_neighbors=k), sort_keys=True)`,
  where `k` is the kNN `k` that was used, as `run.py` computes it today:
  `k = min(sp.fold_result.neighbors.n_neighbors for sp in predictions.per_seed)` when the spec is the built-in `knn`,
  `predictions` is given and `predictions.error` is None; else `k = None` (`reader_params` then records
  `KNN_NEIGHBORS`). `k` depends on the fold sizes (`knn_size`) or on the holdout train size, so `produce` calls
  `row_fields(task, predictions)` after the fit and stores the result in `meta["row_fields"]`. The producer keeps no
  state.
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
- `row_fields(task, predictions=None)` (`predictions` is not used): `representation = None`, `stage`, `reader = None`, `dim = None`, `sparse = None`,
  `fit_scope = "external"`, `target_seen_by_pipeline = target_seen`, `reader_params = None`, and the sorted `meta`.
- `fingerprint()`: `sha12` of the name and the sorted JSON of the predictions.

### Tests (commit 3)

`tests/benchmarking/test_producers.py`:

| Test | Asserts |
|---|---|
| `test_reader_producer_matches_out_of_fold` | On `make_blobs(n=300)`, the `knn` and `linear` producers give the same values and counters as `out_of_fold` on the same design. |
| `test_reader_producer_name_and_stage` | `name == "data/knn"`, `stage == "pre"`, `refit is True`. |
| `test_reader_producer_meta` | `Predictions.meta` has every key of the meta table; `meta["row_fields"]` equals `producer.row_fields(task, pred)`; `meta["training_cutoff"]` equals `representation.meta["training_cutoff"]` when set, else None. |
| `test_reader_params_record_the_k_used` | A holdout split with 10 train items: `reader_params` records `n_neighbors = 9`. A fold design whose smallest train fold has fewer than 16 rows (for example 2 classes of 10 rows and 4 folds: train folds of 15 rows): `reader_params` records `knn_size(fold)` (14), which equals `min` over seeds of `neighbors.n_neighbors`. A failed kNN block (a wide sparse representation) records `KNN_NEIGHBORS`. |
| `test_reader_producer_refuses_misaligned_rows` | A representation with one row fewer than the task raises `ValueError`. |
| `test_reader_producer_reports_unavailable` | A wide sparse representation (> 1,000 columns) with `knn` gives `Predictions.error` and does not raise. |
| `test_knn_refit_values_equal_a_refit` | For a permuted label vector, `refit_values` equals `out_of_fold` refitted on it. |
| `test_holdout_refit_values_equal_a_refit` | On a holdout split, for a permuted kept-row label vector, `refit_values` equals `fit_predict_holdout` refitted on it, for `knn` and `linear`. |
| `test_holdout_producer_never_sees_a_test_item` | A spy factory records the rows it is fitted on. With a holdout split, the recorded rows are the train items only. |
| `test_external_split_refused_by_reader` | `ReaderProducer.produce` on an external split raises. |
| `test_given_predictions_encode_labels` | Known labels get their codes; an unseen label gets code `n_classes`; a missing item is marked. |
| `test_given_predictions_refuse_unknown_items` | An id not in the task raises. |
| `test_given_predictions_from_a_dataframe` | A frame with a `task` column uses only that task's rows. |
| `test_given_predictions_external_split_sees_every_item` | With an external split, every item is scored and `train_items` is empty (a spy on the split). |
| `test_fingerprint_changes_with_content` | Changing one array value changes `ReaderProducer.fingerprint()`; equal arrays give equal fingerprints. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_readers.py tests/benchmarking/test_producers.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `fit_predict_holdout` fits on train and test rows | `test_holdout_never_reads_test_labels`, `test_holdout_producer_never_sees_a_test_item` |
| `holdout_neighbors` uses `k = KNN_NEIGHBORS` without the train-size limit | `test_holdout_knn_guards` |
| `ReaderProducer` fits on all kept rows | `test_holdout_producer_never_sees_a_test_item`, `test_reader_producer_matches_out_of_fold` |
| `refit_values` on a holdout passes the scored labels instead of the kept-row labels | `test_holdout_refit_values_equal_a_refit` |
| `GivenPredictions` maps an unseen label to code 0 | `test_given_predictions_encode_labels` |
| `row_fields` always records `KNN_NEIGHBORS` | `test_reader_params_record_the_k_used` |

## 6. G3b: saved probes

### Goal

A linear probe can be saved without pickle and applied to a new representation. A kNN probe is saved as a reference.

### Commits

1. `feat(benchmarking): save a linear probe as npz and json, LoadedProbe, the kNN reference`.

### Files

- `manylatents/benchmarking/probes.py` (new): `LinearProbe`, `fit_linear_probe`, `LoadedProbe`, `save_knn_reference`.
  It imports `content_hash` from `producers.py`.
- `manylatents/benchmarking/__init__.py`: append the G3b names.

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
- `save(path)`: `np.savez(path.npz, ...)` with the arrays `scale`, `coef`, `intercept`, and `mean` only when it is not
  None (a sparse source has none). It writes no `classes` array and no object array. `path.json` holds the record and
  the fields that are not arrays: `kind`, `with_mean`, and `classes` (a list of strings, or null for a continuous
  task). It returns both paths.
- `LinearProbe.load(path)`: `np.load(..., allow_pickle=False)` and `json.load`. `mean` is None when the npz has no
  `mean`. A wrong `format` raises.

`LoadedProbe(path, representation, *, name=None)` is a producer:

- `name` defaults to `f"probe:{record['model'] or 'probe'}/{record['layer']}"` when not given.
- `refit = False`, `stage = representation.stage`.
- At construction, `representation.dim != record["dim"]` raises `ValueError` that names both dims.
- `produce(task, split)`: `split.kind` must be `external`, else `ValueError`. It predicts every scored item and encodes
  labels as `GivenPredictions` does. It fills the `Predictions.meta` keys of G3a, and
  `meta["training_split_id"] = record["split_id"]`.

`save_knn_reference(path, *, representation, split, seed, fold=0, n_neighbors=15) -> Path` (D14) writes JSON:
`format = "manylatents.benchmarking/knn_reference@1"`, the fingerprint and content hash, `split_id`, `seed`, `fold`, the
train item ids and `n_neighbors`. No array values.

### Tests

`tests/benchmarking/test_probes.py`:

| Test | Asserts |
|---|---|
| `test_saved_probe_gives_the_same_predictions[categorical-2, categorical-3, continuous]` | After `save` and `LoadedProbe`, the predictions on new data equal `pipeline.predict` of the fitted pipeline. |
| `test_probe_files_hold_no_pickle` | For a dense categorical source and a sparse source: `np.load(path.npz, allow_pickle=False)` works; no array has `dtype == object`; the sparse npz has no `mean`; the JSON parses and holds `classes` (null for a continuous probe). |
| `test_probe_record_fields` | The record has the split id, the fingerprint, the dim, `model`, `layer`, `pooling` from meta, the measure names and the module version. |
| `test_dimension_mismatch_is_refused` | A representation with another dim raises `ValueError` that names both dims. |
| `test_loaded_probe_needs_an_external_split` | A holdout split raises. |
| `test_sparse_probe_does_not_center` | A sparse source saves `with_mean = False` and predicts like the pipeline. |
| `test_knn_reference_holds_no_values` | The JSON has the train item ids and the fingerprint, and no array values of the representation. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_probes.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `LinearProbe.predict` leaves out the intercept | `test_saved_probe_gives_the_same_predictions` (all three) |
| `LoadedProbe` skips the dim check | `test_dimension_mismatch_is_refused` |
| `save` writes `mean=None` into the npz (an object array) | `test_probe_files_hold_no_pickle` (with a sparse source) |
| `fit_linear_probe` fits on all kept items | `test_saved_probe_gives_the_same_predictions` (compare with a pipeline fitted on the train items only) |

## 7. G4a: measures and the registry

### Goal

Measures declare their level. Item measures give one value per item. A registry finds set and item measures by name.

### Commits

1. `feat(benchmarking): Measure gains level, kinds, direction, aggregate and missing_value; item measures and the
   registry`.

### Files

- `manylatents/benchmarking/measures.py`: the new `Measure`, item measures, registry.
- `manylatents/metrics/prediction.py`: add the new names of section 2.2 to the re-export.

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
  `(y_true, y_pred)` for a set measure and `(truth, prediction)` for an item measure (D19; this overrules design §4.3
  and §10).
- Property `kind`: the single kind when `kinds` has one element, else `ValueError`. Existing code and tests that read
  `measure.kind` keep working.
- `__post_init__`: a set measure has `aggregate = None` and `missing_value = None`; an item measure has
  `aggregate = "mean"`.
- Item measures: `absolute_error` (continuous, lower is better), `squared_error` (continuous, lower), `correct`
  (categorical, higher; 1.0 when the codes are equal). Each `fn` raises `MeasurementUnavailable` for a non-finite value.
  `absolute_error` and `squared_error` cannot be a primary (D15); they give reported rows.
- Registry: `MEASURES` holds the four set measures (unchanged key order). The item measures are in a separate dict
  `ITEM_MEASURES`. `get_measure(name)` looks in both and raises `KeyError` with the known names. `register_measure(m)`
  refuses a name already registered. `list_measures()` returns the sorted names. `measures_for(kind)` and `PRIMARY`
  are unchanged.
- Row field `higher_is_better` (G5b1) is `(role == "signal") == measure.higher_is_better`. For the four set measures this
  equals today's `role == "signal"`. It describes the row and is not an input to the null or the decision (D15).

### Tests

`tests/benchmarking/test_measures.py` (existing, kept) gains:

| Test | Asserts |
|---|---|
| `test_set_measures_keep_their_values` | The four `fn` and `chance` are the same function objects as before; `level == "set"`; `kind` still works. |
| `test_item_measures` | `absolute_error(2.0, 3.5) == 1.5`; `correct(1, 1) == 1.0`; a non-finite input raises `MeasurementUnavailable`. |
| `test_registry` | `get_measure` finds set and item measures; an unknown name raises `KeyError`; registering a known name raises. |
| `test_measure_checks` | An item measure without `aggregate` raises; a set measure with `missing_value` raises. |

`tests/benchmarking/test_prediction_path.py` (from G1) covers the new names through `__all__`.

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_measures.py tests/benchmarking/test_prediction_path.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `register_measure` overwrites a known name | `test_registry` |
| `correct` returns 1.0 for different codes | `test_item_measures` |
| `Measure.kind` returns the first element of a multi-kind set | `test_set_measures_keep_their_values` or `test_measure_checks` (add the assert to one of them) |

## 8. G4b1: the score table

### Goal

The score table is the contract between the producers and the statistics. This brief builds the table in memory and
its `protocol_id`. G4b2 writes and reads it.

### Commits

1. `feat(benchmarking): the score table and score()`.

### Files

- `manylatents/benchmarking/scores.py` (new): `SCORE_SCHEMA`, `SCORE_FIELDS`, `ScoreTable`, `score`,
  `protocol_id(...)`.
- `manylatents/benchmarking/__init__.py`: append the G4b1 names.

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
| `producers` | `dict[str, Producer]`; empty after `read` (G4b2). |
| `measures` | `dict[str, Measure]`. |
| `protocol_id` | `protocol_id(tasks, splits, measures)` (D4). |

- `protocol_id`: `sha12` of the sorted JSON of, per task: name, kind, role, source, the SHA-256 of the item ids, of the
  truth (codes and classes, or floats as `repr`, or `str` of each object), of the groups and of the strata, and the
  split kind, `split_ids` and `training_cutoff`; plus the sorted measure names. Because it hashes the `split_ids`, a
  change of folds changes both `split_id` and `protocol_id`.
- `score(task, split, predictions, measures) -> ScoreTable`: every `Predictions` has `task == task.name` and
  `split_id == split.split_id`, else `ValueError("predictions were made on another split")`. Model names are unique,
  else `ValueError`. Measures may be names (looked up with `get_measure`) or `Measure` objects.
- `ScoreTable.concat(other)`: the same `protocol_id` is needed for a task in both; the rows are concatenated; the
  mappings are merged; a duplicate (task, model) raises.

### Tests

`tests/benchmarking/test_scores.py`:

| Test | Asserts |
|---|---|
| `test_item_rows_one_per_item_and_seed` | With 2 seeds and 50 items, `absolute_error` gives 100 rows with `fold`, `group` and `stratum` filled. |
| `test_set_rows_have_no_value` | `balanced_accuracy` gives one row per seed and model, `value` None, `status` ok. |
| `test_failed_producer_rows_are_unavailable` | A `Predictions` with `error` gives `status = "unavailable"` and the error in `note`. |
| `test_score_refuses_another_split` | A `Predictions` with another `split_id` raises. |
| `test_missing_prediction_is_a_status` | A `GivenPredictions` without one item gives `status = "missing"` and `value` None for that item. |
| `test_protocol_id_ignores_producers` | Two tables with the same tasks, splits and measures and different models have the same `protocol_id`; a changed truth changes it; a changed fold count changes it. |
| `test_concat_refuses_a_duplicate_model` | `concat` of two tables with the same (task, model) raises. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_scores.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `score` fills a set row's `value` with the measure on all items | `test_set_rows_have_no_value` |
| `protocol_id` includes the model names | `test_protocol_id_ignores_producers` |
| `protocol_id` leaves out the `split_ids` | `test_protocol_id_ignores_producers` |
| `concat` keeps the second of two duplicate models | `test_concat_refuses_a_duplicate_model` |

## 9. G4b2: the files of a score table

### Goal

A score table round-trips through plain files, with every fact that the statistics need (D6).

### Commits

1. `feat(benchmarking): ScoreTable.write and read (CSV, JSON, npz)`.

### Files

- `manylatents/benchmarking/scores.py`: `ScoreTable.write`, `ScoreTable.read`.

### Files of a score table

`ScoreTable.write(folder)` writes four files and returns their paths:

- `scores.csv`: the `SCORE_FIELDS`.
- `predictions.csv`: `task, split_id, seed, fold, model, item_id, prediction, missing`. For categorical tasks the
  prediction is the label, not the code.
- `tasks.json`: `SCORE_SCHEMA`, `protocol_id`, the tasks with their truths, the split plans with their assignments, the
  measures (name, level, kinds, `higher_is_better`, `aggregate`, `missing_value`, and whether `fn` is None), and a
  `producers` section. Per (task, model), the `producers` section holds every key of the `Predictions.meta` table of
  G3a (`stage`, `refit`, `reader`, `row_fields`, `fingerprint`, `params_hash`, `module_version`, `training_cutoff`,
  `seconds`), the `error`, and per seed the fold counters `single_class_folds` and `convergence_warning_folds` and the
  kNN `n_neighbors`. Values are JSON (no pickle).
- `neighbors.npz` (D6): per kNN prediction, seed and fold, the test rows and the neighbour rows as int64, in the kept-row
  space; keys `"<task>|<model>|<seed>|<fold>|test"` and `"...|nb"`.

The docs say that `write` writes truths.

`ScoreTable.read(folder)` rebuilds everything except `producers`:

- It checks the schema name and the `protocol_id` (recomputed from the read tasks, splits and measures), and raises
  `ValueError` on a mismatch.
- `Predictions.meta` gets the stored producer keys back. `SeedPredictions.fold_result` is a `FoldPredictions` with the
  values, the counters and, for kNN, the `FoldNeighbors` rebuilt from `neighbors.npz`.
- A measure is rebuilt with `get_measure(name)` when it is registered and its `fn` is not None. A measure with
  `fn = None` (external) is rebuilt as `Measure(fn=None)` with its stored fields.

### Tests

`tests/benchmarking/test_scores_files.py`:

| Test | Asserts |
|---|---|
| `test_write_read_round_trip` | After `write` and `read`: rows, truths, predictions, assignments and `protocol_id` are equal; kNN neighbours are equal; every stored `Predictions.meta` key (stage, refit, reader, row_fields, fingerprint, seconds, training_cutoff) is equal; the fold counters per seed are equal; an external measure comes back with `fn = None`. |
| `test_written_files_hold_no_pickle` | `neighbors.npz` loads with `allow_pickle=False`; `tasks.json` parses with `json.load`. |
| `test_read_refuses_a_changed_truth` | Edit one truth in `tasks.json`: `read` raises and names `protocol_id`. |
| `test_read_refuses_another_schema` | Edit the schema name in `tasks.json`: `read` raises. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_scores_files.py tests/benchmarking/test_scores.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `read` skips `neighbors.npz` | `test_write_read_round_trip` |
| `write` leaves out the fold counters | `test_write_read_round_trip` |
| `read` takes the stored `protocol_id` without recomputing it | `test_read_refuses_a_changed_truth` |

## 10. G4c: external scores, success rules and sources

### Goal

External per-item scores and a reference table format come in through the same score table.

### Commits

1. `feat(benchmarking): ExternalScores, SuccessRule`.
2. `feat(benchmarking): BenchmarkSource, LoadedBenchmark, TableSource`.

### Files

- `manylatents/benchmarking/scores.py`: `ExternalMeasure`, `ExternalScores`, `SuccessRule`, `ScoreTable.with_success`.
- `manylatents/benchmarking/sources.py` (new): `BenchmarkSource`, `LoadedBenchmark`, `TableSource`.
- `manylatents/benchmarking/__init__.py`: append the G4c names.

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
  - It returns a `ScoreTable` with `Predictions` placeholders for these models: empty `per_seed` values, the model name,
    the split id, and `meta` with `stage = None`, `refit = False`, `reader = None`, and the `row_fields` of a
    `GivenPredictions` with that name.

### `SuccessRule`

`SuccessRule(name, all_of, missing_value=0.0)`: `all_of` is a tuple of `(measure, op, threshold)` with `op` in
`("<", "<=", ">", ">=")`. `ScoreTable.with_success(rule)` adds item rows for the measure `name`: 1.0 when every
condition holds on the item's `ok` values, 0.0 when one fails, `status = "missing"` when an input is not `ok`. The rule
registers `Measure(name, "item", frozenset(TASK_KINDS), higher_is_better=True, fn=None, aggregate="mean",
missing_value=0.0)` in the table's `measures`. The design's example is `SuccessRule("success", (("rmsd", "<", 2.0), ("lddt_pli", ">", 0.8)))`.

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

`tests/benchmarking/test_sources.py`:

| Test | Asserts |
|---|---|
| `test_external_scores_missing_item_is_a_status` | An object task of 30 items; one item has no row; that item's rows have `status = "missing"` and `value` None. |
| `test_external_scores_refuse_bad_rows` | An unknown item, an unknown measure, a duplicate row, an `ok` row with an empty value: each raises. |
| `test_external_scores_placeholders_have_meta` | Each placeholder `Predictions` has `stage`, `refit`, `reader` and `row_fields` in `meta`. |
| `test_success_rule` | RMSD and LDDT-PLI per item give 1.0 or 0.0; an item with a missing input is `missing`. |
| `test_table_source_loads_a_synthetic_benchmark` | A synthetic table: one `object` task (paths as truth), two models, strata, groups, an external scores table with one missing item. `load` gives one task, two `GivenPredictions`, an external split, and the missing item as a status. |
| `test_table_source_refuses_inconsistent_truth` | One item with two different truths raises. |
| `test_table_source_needs_kinds` | A task without a kind raises. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_sources.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| A missing external item gets `value = 0.0, status = "ok"` | `test_external_scores_missing_item_is_a_status` |
| `with_success` treats a missing input as a pass | `test_success_rule` |
| `TableSource` keeps the first truth of an item without the check | `test_table_source_refuses_inconsistent_truth` |

## 11. G5a: move the row builders; the new row fields

### Goal

The builders of rows, nulls and comparisons move to `stats.py` without a change. Then rows and comparisons gain the
fields `producer`, `stratum`, `null_kind`, `producer_a`, `producer_b` (D3).

### Commits

1. `refactor(benchmarking): move the row, null and comparison builders from run.py to stats.py` (cut and paste of
   `_null_fields`, `_row`, `_manifest_target`, `_comparisons`, `_comparison`, and the argument checks of `_arguments`
   into a shared helper with the same messages; `run.py` imports them; no other change).
2. `feat(benchmarking): row fields producer, stratum and null_kind` (D3; `ROW_FIELDS` and `COMPARISON_FIELDS` appended;
   `run.py` fills them as below).

### Files

- `manylatents/benchmarking/stats.py` (new): the moved builders.
- `manylatents/benchmarking/result.py`: the appended fields (commit 2).
- `manylatents/benchmarking/run.py`: imports (commit 1); the new fields (commit 2).

### The new fields (commit 2)

- `producer = f"{rep.name}/{spec.name}"` on every row.
- `stratum = "all"` on every row.
- `null_kind`: the kind of null that the procedure uses for the row. It is set on every primary row, also when there
  are no null values; the reason is in `null_note` as today (`null_off`, `null unavailable: <plan error>`, or a row
  that is unavailable). In `run.py` every primary row has `null_kind = "refit"`. Non-primary rows have
  `null_kind = None`. The kinds of other producers come in G5b2 and G5c3.
- Comparisons fill `producer_a`, `producer_b` and `stratum = "all"`.
- The meta clash check now also refuses the meta keys `producer`, `stratum` and `null_kind` (D3, a behaviour change
  that the CHANGELOG line of G8 names).

Update `test_row_fields_and_order`, `test_constants_and_field_order` and the docs table of fields in commit 2. Do not
edit the allow-lists of `test_golden.py`: they already allow the new keys. Add to `test_golden.py` the assert that
each golden row has `producer == f"{representation}/{reader}"`, `stratum == "all"`, `null_kind == "refit"` on primary
rows and None elsewhere; and that each comparison has `stratum == "all"` and the two producers of its cells.

### Tests

| Test | Asserts |
|---|---|
| `test_golden_new_fields` (in `test_golden.py`) | The asserts of the paragraph above, on every fixture, `unavailable_paths/no_null` included (a primary row with `null_note == "null_off"` has `null_kind == "refit"`). |
| `test_meta_keys_that_are_new_row_fields_are_refused` (in `test_run.py`) | `meta={"producer": "x"}`, `{"stratum": "x"}` and `{"null_kind": "x"}` each raise the clash `ValueError`. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_golden.py tests/benchmarking/test_run.py tests/benchmarking/test_result.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `null_kind` is None on a primary row with `null_off` | `test_golden_new_fields` |
| `stratum` is None on rows | `test_golden_new_fields` |
| The clash check uses the old `ROW_FIELDS` | `test_meta_keys_that_are_new_row_fields_are_refused` |

## 12. G5b1: `Primary`, and the value rows of a score table

### Goal

From a score table, build per (task, model, measure) the value, the bootstrap interval and every row field except the
null fields and the decision. On the tables of the golden fixtures these fields equal the golden rows. This brief has
fold kinds and the stratum `all` only. G5b2 adds the null, the decision, the comparisons and the public `summarize`.

### Commits

1. `feat(benchmarking): Primary and the value rows of a score table`.

### Files

- `manylatents/benchmarking/stats.py`: `Primary`, `_value_rows`.
- `manylatents/benchmarking/__init__.py`: append `Primary`.
- `tests/benchmarking/conftest.py`: the plain function `fixture_table(name) -> tuple[ScoreTable, dict]`. It takes the
  inputs of `build_fixtures()[name]` (G1) and builds the table as G6a steps 1 to 5 do: `target.as_task(item_ids)`,
  `make_splits`, one `ReaderProducer(rep, spec)` per representation and reader (representation-major), `produce`,
  `score` with `measures_for(task.kind)`, concatenated over tasks. It returns the table and the fixture's options. It is
  not used for `continuous_subsample` (no subsample here).

### `Primary`

`Primary(measure, reader=None, producers=None)`: `measure` is one name, or a mapping from task kind to name. A row is
primary when its stratum is `"all"`, its measure is the primary measure of its task's kind, and either `reader` is set
and the producer's `meta["reader"]` equals it, or `producers` is set and contains the producer's name, or both are
None (every producer). Both set raises `ValueError`. `run_benchmark` uses
`Primary({kind: m for kind, (_, m) in PRIMARY.items()}, reader="knn")`, which equals `is_primary` today.

### `_value_rows(table, *, primary, n_boot, alpha, margin) -> list[tuple[dict, np.ndarray | None]]`

Internal. One `(row, stats)` pair per (task, model, measure): task in table order, then model in table order, then
measure in table order. `stats` is the bootstrap vector, or None without an interval.

Producer facts come from `Predictions.meta` only (G3a): the stage, the reader, the row fields, the counters. The
producer object is not read here.

Per task, the shared bootstrap. For fold kinds it is exactly the call of `run.py` today:
`boot = draw_bootstrap(n_kept, design.groups, n_boot, rng_for(seeds[0], task.name, 0))` when `n_boot > 0` and the
design is available.

Per (task, model, measure), the value and the bootstrap statistic:

- Value: `mean over seeds of fn(y, p[seed])`, where `y` is the full kept-row truth vector in its stored order.
- Bootstrap statistic on resample `b`: `idx = boot.rows(b)`, unchanged, and the same mean over seeds on `y[idx]` and
  `p[seed][idx]`. This is the current code.

Row fields:

- The design fields come from the split's `TargetDesign` as today, `chance` included
  (`measure.chance(design.y)` when the design is available).
- The producer fields come from `Predictions.meta["row_fields"]`. `producer` is the model name. `stratum = "all"`.
- `cell_id` is `cell_id(representation, target, reader, measure)` for a reader producer (today's value) and
  `cell_id(model, target, "", measure)` otherwise.
- `higher_is_better`: see G4a. `descriptive`: `target_seen_by_pipeline` or `source == "derived"`, as today.
- `primary`: from `Primary`. `alpha` and `margin` are set on primary rows only, as today.
- `seconds`: `meta["seconds"]` plus the scoring time of the block.
- Notes: the fold counters as today (`single_class_train_folds=`, `convergence_warning_folds=`). For a set measure with
  a missing prediction: `status = "unavailable"`, `note = "no prediction for <k> items"` (D7).
- The null fields (`null_mean`, `null_sd`, `null_quantile`, `null_unit`, `n_permutations`, `exact`, `p_value`,
  `min_attainable_p`, `null_note`), `null_kind` and `decision` are None. G5b2 fills them.

### Tests

`tests/benchmarking/test_stats.py`:

| Test | Asserts |
|---|---|
| `test_value_rows_equal_the_current_rows[quick_start, grouped_exact, unavailable_paths/main]` | `_value_rows(fixture_table(name), primary=<the run_benchmark primary>, ...)` with the fixture's options. Pair each row with its golden row by `cell_id` (the orders differ: G6a reorders). Same count; every recorded field is equal except `benchmark_id` and the keys `NULL_AND_DECISION_KEYS` (the nine null fields and `decision`, a tuple in the test). |
| `test_value_rows_leave_the_null_empty` | On `grouped_exact`, every null field, `null_kind` and `decision` is None. |
| `test_primary_by_reader_and_by_producers` | `Primary("balanced_accuracy", producers=("embedding/linear",))` marks only that producer's rows; `reader="knn"` marks the kNN rows; both set raises. |
| `test_set_measure_with_a_missing_prediction_is_unavailable` | One missing prediction (a `GivenPredictions` without one item) makes a `balanced_accuracy` row `unavailable` with `no prediction for 1 items`. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_stats.py tests/benchmarking/test_golden.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| Draw a bootstrap per model instead of per task | `test_value_rows_equal_the_current_rows` |
| The bootstrap statistic sorts `idx` first | `test_value_rows_equal_the_current_rows` |
| `Primary` ignores `producers` | `test_primary_by_reader_and_by_producers` |
| A set measure scores only the items that have a prediction | `test_set_measure_with_a_missing_prediction_is_unavailable` |

## 13. G5b2: `summarize` over a score table

### Goal

`summarize` makes the rows, the comparisons and the manifest from a score table, with every rule of the branch. On the
tables of the golden fixtures it gives the golden rows and comparisons. This brief has fold kinds, the stratum `all`,
the `refit` null and the legacy comparisons only.

### Commits

1. `feat(benchmarking): summarize with the refit null, the decision, the legacy comparisons and the manifest`.

### Files

- `manylatents/benchmarking/stats.py`: `summarize`, `build_summary_manifest`, `_null_kind`.
- `manylatents/benchmarking/result.py`: `BenchmarkResult` gains `scores: ScoreTable | None = None` (a dataclass field
  with a default, so `BenchmarkResult(rows, comparisons, manifest)` still works). `write` writes the score table to
  `folder/"scores"` when `scores` is set.
- `manylatents/benchmarking/__init__.py`: append `summarize`.

### `summarize(table, *, primary, n_boot=1000, n_permutations=99, alpha=0.05, margin=0.05, by_stratum=True, comparisons=("post_minus_pre", "model_minus_baseline", "model_minus_model"), baseline=None)`

Checks first, in this order:

1. `n_boot`, `n_permutations`, `alpha`, `margin` with the shared helper of G5a (same messages).
2. Per task, `split_id` first: every `Predictions` of the task has the task's `split_id`, else
   `ValueError("predictions of <model> were made on another split: split_id differs")`.
3. Then `protocol_id`: the table has one `protocol_id` per task (a merged table carries a set; more than one raises
   `ValueError("score tables of different protocols: protocol_id differs")`). A change of folds also changes
   `protocol_id` (G4b1), so the `split_id` check must come first; otherwise a fold change is reported as a protocol
   change.
4. A primary measure with `higher_is_better = False` raises the `ValueError` of D15, for any task role.
5. `baseline`, when given, is a model of the table. The comparison rules are in G5d.

Then `_value_rows` (G5b1), and per task the shared permutation plan. For fold kinds it is exactly the call of `run.py`
today: `plan = plan_permutations(design.y, design.groups, n_permutations, rng_for(seeds[0], task.name, 1))` when
`n_permutations > 0` and the design is available. A `MeasurementUnavailable` becomes `plan_error`, as today.

The null kind (`_null_kind`), set on primary rows only (None elsewhere):

- `"refit"` when `meta["refit"]` is true and `meta["reader"] == "knn"`, whether or not the producer failed; or when the
  producer object is in `table.producers` and its `refit` is true.
- Otherwise `"fixed_predictions"`.
- So a failed kNN primary row has `null_kind = "refit"` in its own job and after `write`/`read` or `merge_scores`, and a
  non-kNN reader primary read from files has `"fixed_predictions"` (D6).

The null fields:

- `refit`: the null statistic for permutation `j` is `mean over seeds of fn(y_j, refit(y_j)[seed])`, as `_null_fields`
  does today. `refit` is the producer's `refit_values(pred, y_j)` when the producer is in the table; else (kNN read from
  files) the same votes from the read neighbours: `knn_predict(fold_result.neighbors, y_j, kind, n_classes)` per seed.
- `fixed_predictions`: G5c3 builds it. Until then, `summarize` raises
  `NotImplementedError("the fixed_predictions null comes in G5c3")` only when this null would be computed
  (`n_permutations > 0`, a plan, and `status == "ok"`). No test of this brief reaches it.
- The unit, `exact`, `n_permutations`, `p_value`, `min_attainable_p`, `null_summary` and `null_note` are computed
  exactly as `_null_fields` does today (`null_off`, `null unavailable: <plan error>`).
- The decision: `decide(...)` with today's arguments (`few_groups = interval_note(design.n_groups) is not None`).

Comparisons in this brief: `post_minus_pre` and `reader_minus_baseline`, with the current loops and `_comparison`.
The table has no producer objects to loop over, so the loop orders come from the models:

- The reader order is the order of first appearance of `meta["reader"]` in model order.
- The representation order is the order of first appearance of `row_fields["representation"]` in model order.
- `run_benchmark` builds the models representation-major, then reader (G6a step 3), so these orders equal today's.

G5d adds the other kinds and the skip rules.

The manifest: `build_summary_manifest` returns `schemas` (row, comparison, manifest, score), `benchmark_id`,
`module_version`, `anonymized = False`, `versions`, `arguments` (the summarize options and `primary`), `tasks`,
`producers` (name, stage, fingerprint, meta), `protocol_id`. Each entry of `tasks` is
`_manifest_target(task, design, plan)` (the moved builder of G5a, with the refit plan) plus the keys `split_kind` and
`training_cutoff`. `benchmark_id = sha12` of the sorted JSON of `module_version`, `arguments`, `tasks`, `producers`
and `protocol_id`. `run_benchmark` keeps `build_manifest` and reuses these `tasks` entries without the two added keys
(G6a step 8), so its `benchmark_id` does not change.

### Tests

`tests/benchmarking/test_stats.py` gains:

| Test | Asserts |
|---|---|
| `test_summarize_equals_the_current_rows[quick_start, grouped_exact, unavailable_paths/main]` | `summarize(fixture_table(name), comparisons=("post_minus_pre", "reader_minus_baseline"), by_stratum=False, primary=<the run_benchmark primary>, <the fixture's options>)`. Pair rows with golden rows by `cell_id`, and comparisons by `pair_id`. Every recorded field is equal except `benchmark_id` (it comes from another manifest). |
| `test_lower_is_better_primary_is_refused` | A continuous task with `Primary("absolute_error")` raises the D15 `ValueError`; so does a nuisance task with it. With `Primary("spearman")` the `absolute_error` rows are reported with `decision == "reported"`. |
| `test_summarize_refuses_mixed_split_ids` | A `Predictions` with another split id raises, and the message names `split_id`. |
| `test_read_table_gives_the_same_rows[grouped_exact, unavailable_paths/main]` | `write` and `read` of the table, then `summarize`: the rows equal those of the direct table (the kNN `refit` null from the read neighbours). In `unavailable_paths/main`, the failed kNN primary row on `data` has `null_kind == "refit"` in both. |
| `test_null_kind_follows_meta` | On `grouped_exact` with `Primary(..., reader="linear")` and `n_permutations=0`: the direct table gives `null_kind == "refit"`, the read table gives `"fixed_predictions"`. |
| `test_summary_manifest` | The manifest has the four schemas and `protocol_id`; each `tasks` entry has the keys of `_manifest_target` plus `split_kind` and `training_cutoff`; `benchmark_id` changes when `n_boot` changes and when one truth changes. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_stats.py tests/benchmarking/test_golden.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| The refit null compares the refit votes with the unpermuted truth | `test_summarize_equals_the_current_rows[grouped_exact]` |
| The D15 check is skipped | `test_lower_is_better_primary_is_refused` |
| A read table falls back to `fixed_predictions` for kNN | `test_read_table_gives_the_same_rows`, `test_null_kind_follows_meta` |
| `_null_kind` needs the producer object for `refit` (a failed read kNN row gets `fixed_predictions`) | `test_read_table_gives_the_same_rows[unavailable_paths/main]` |
| `benchmark_id` leaves out `protocol_id` | `test_summary_manifest` |

## 14. G5c1: the draws of holdout and external splits

### Goal

Draws in the index space of the predictions for holdout and external splits (D16), and the row fields that count the
bootstrap units.

### Commits

1. `feat(benchmarking): the draws of holdout and external splits`.

### The draws (D16)

Let `scored = split.scored_positions(seeds[0])` (positions in the kept rows) and
`regroup(g) = np.unique(g, return_inverse=True)[1].astype(np.int64)` (None when `g` is None).

- Bootstrap: `draw_bootstrap(len(scored), regroup(design.groups[scored]), n_boot, rng_for(seeds[0], task.name, 0))`.
  The resample rows index the scored items.
- `refit` plan: `plan_permutations(design.y, design.groups, n_permutations, rng_for(seeds[0], task.name, 1))`, over the
  kept rows (train and test). For permutation `j`, the refit reads `y_j` over the kept rows, and the measure compares
  `y_j[scored]` with the refit predictions of the scored items.
- `fixed_predictions` plan: `plan_permutations(design.y[scored], regroup(design.groups[scored]), n_permutations,
  rng_for(seeds[0], task.name, 1))`, over the scored items only. For a holdout, the truths are permuted among the test
  items. This brief builds the plan; G5c3 uses it.
- For fold kinds and `external`, `scored` is `arange(n_kept)` and `regroup(design.groups)` equals `design.groups`
  (the codes are already 0..G-1, each used), so the bootstrap is today's draw, and the two plans are equal to each
  other and to today's plan.
- Object tasks have no plan (D9).
- The value of every row uses the scored items: `y[scored]`, and the bootstrap statistic uses `y[scored][idx]`.

The counts of the scored items:

- `n_groups` (the row field, and the input to `interval_note` and to `few_groups` of `decide`) is the number of
  distinct groups among the scored items: `len(np.unique(design.groups[scored]))`, which is the count of bootstrap
  units. Without groups it is None, as today.
- `chance` on the `all` row is `measure.chance(design.y[scored])`.
- For fold kinds and `external`, `scored` is every kept row, so both equal today's values. The manifest entry of the
  task keeps `design.n_groups` (the kept items).

### Tests

`tests/benchmarking/test_stats_draws.py`:

| Test | Asserts |
|---|---|
| `test_fold_kinds_draws_are_unchanged` | For `grouped_exact`: `regroup(design.groups)` equals `design.groups`; the bootstrap rows and both plans equal today's draws. |
| `test_grouped_holdout_draws_use_scored_items` | A holdout of 4 of 9 groups: `summarize` does not raise; the bootstrap has 4 group units; the `fixed_predictions` plan has `len(scored)` values. |
| `test_holdout_refit_null_permutes_kept_rows` | On a holdout with a kNN reader producer: the null values equal a manual loop over the `refit` plan (`holdout_knn_predict` on `y_j` over the kept rows, compared with `y_j[scored]`). |
| `test_holdout_with_few_test_groups` | A nuisance task with 30 kept groups and a holdout of 5 test groups, kNN primary: the row has `n_groups == 5`, `interval_note` holds `few_groups`, and `decision == "not_decidable"`. |
| `test_holdout_chance_uses_the_scored_items` | A categorical holdout whose test items hold 2 of the 4 kept classes: `chance == 0.5` on the `all` row. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_stats_draws.py tests/benchmarking/test_stats.py tests/benchmarking/test_golden.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| The bootstrap uses `design.groups[scored]` without `regroup` | `test_grouped_holdout_draws_use_scored_items` |
| The `refit` plan runs over the scored items | `test_holdout_refit_null_permutes_kept_rows` |
| `n_groups` counts the groups of all kept items | `test_holdout_with_few_test_groups` |
| `chance` uses `design.y` over all kept items | `test_holdout_chance_uses_the_scored_items` |

## 15. G5c2: strata and item measures

### Goal

Rows per stratum, on the task's shared bootstrap, and rows of item measures with the missing-item rules (D7).

### Commits

1. `feat(benchmarking): strata and item measures in summarize`.

### Strata

- With `by_stratum=True` and task strata, one more row per stratum label (sorted), after the `all` row of the same
  (task, model, measure).
- Let `s_rows` be the positions (in the scored items) of the stratum's items. The value is the statistic on `s_rows`.
  The bootstrap statistic on resample `b` uses `idx[np.isin(idx, s_rows)]` with `idx = boot.rows(b)`: this keeps the
  order and the repetitions of `boot.rows(b)`. The stratum `all` passes `idx` unchanged.
- A stratum with fewer than 10 scored items gives `status = "unavailable"`, `note = "fewer than 10 items in the stratum
  (<n>)"`, and no interval. A resample whose stratum is empty fails the interval as `resampled` does today
  (`interval_note` gets `unavailable: ...`).
- Stratum rows are never primary (`decision = "reported"`, no null, `null_kind = None`).
- Chance: `measure.chance(y of the stratum's items)` when the measure has one, else None.
- `cell_id` of a stratum row: `sha12(base_cell_id + "\x1f" + stratum)`.

### Item measures (both strata and `all`)

- Alignment: per seed, the item values of the score table are put in an array indexed by the order of
  `split.scored_items(seed)` (by `item_id`, not by the row order of the table), with a bool array of the `ok` entries.
- The value is `mean over seeds of the aggregate of the item values`. With `missing_value = None`, the items with
  `status = "ok"` are used, and the note says `items_missing=<k>`, where `k` is the count of items that are not `ok`,
  summed over seeds. With a number, an item that is not `ok` counts as that number (D7).
- Resample `b` aggregates `values[idx]` (with the repetitions of `idx`) over the entries of `idx` that are `ok`
  (`missing_value = None`), or over all of `idx` with the missing entries set to `missing_value`.
- Zero `ok` items raise `MeasurementUnavailable("no scored items")`: in the value the row is `unavailable`; in a
  resample the interval fails as `resampled` does; in a permutation (G5c3) the null is unavailable with that note.

The tests of this brief use `GivenPredictions`, so their primary rows would need the `fixed_predictions` null (G5c3).
They pass `n_permutations=0`.

### Tests

`tests/benchmarking/test_stats_strata.py`:

| Test | Asserts |
|---|---|
| `test_success_rate_per_stratum` | A continuous task of 200 items in 3 strata (120, 72, 8 items); `absolute_error` and a success rule `absolute_error < 0.5`; `Primary("spearman")`; rows for `all` and each stratum; the success rate equals the mean of the item indicators; the 8-item stratum is `unavailable`. |
| `test_stratum_rows_use_the_task_bootstrap` | A stratum's bootstrap vector equals the statistic on `idx[np.isin(idx, s_rows)]` for each `idx = boot.rows(b)`. |
| `test_stratum_rows_are_reported` | Each stratum row has `decision == "reported"`, `null_kind` None, and `cell_id == sha12(base + "\x1f" + stratum)`. |
| `test_missing_items_under_an_item_measure` | With 2 seeds and one item missing in each: with `missing_value=None` the value is the mean of the `ok` items and the note says `items_missing=2`; with `0.0` the missing items count as 0; with every item missing the row is `unavailable` with `no scored items`. |
| `test_item_values_follow_scored_order` | Shuffling the rows of the score table does not change any value or interval. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_stats_strata.py tests/benchmarking/test_stats.py tests/benchmarking/test_golden.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| A stratum's statistic resamples within the stratum | `test_stratum_rows_use_the_task_bootstrap` |
| A stratum's statistic uses `np.intersect1d(idx, s_rows)` | `test_stratum_rows_use_the_task_bootstrap` |
| Stratum minimum 5 instead of 10 | `test_success_rate_per_stratum` |
| A missing item counts as 0 when `missing_value` is None | `test_missing_items_under_an_item_measure` |
| Item values are aligned by the row order of the table | `test_item_values_follow_scored_order` |

## 16. G5c3: the `fixed_predictions` null

### Goal

A null for producers that cannot refit, the rule for external item values (D8), and the note on an external model
without a training cutoff.

### Commits

1. `feat(benchmarking): the fixed_predictions null`.

### The null

The null applies to primary rows only. `null_kind` comes from `_null_kind` (G5b2), with two more rules for item
measures. The null statistic for permutation `j`:

| Producer and measure | `null_kind` | Null statistic for permutation j |
|---|---|---|
| `_null_kind` gives `refit` | `refit` | as in G5b2, with the `refit` plan |
| `_null_kind` gives `fixed_predictions`, set measure | `fixed_predictions` | `mean over seeds of fn(y_j[s], p[s])`, with fixed predictions and the `fixed_predictions` plan (G5c1) |
| `_null_kind` gives `fixed_predictions`, item measure with `fn` | `fixed_predictions` | the item values recomputed with `fn(y_j[i], p[i])` on every scored item, then aggregated; an item with a missing prediction is then excluded (`missing_value = None`) or counts as `missing_value` |
| Item measure with `fn = None` (external values, success rules) | None | none; `null_note = "null unavailable: item values come from an external scorer"` (D8) |
| Object task, item measure with `fn` | `fixed_predictions` | none; `null_note = "null unavailable: no permutation plan for object truths in v0.1"` |

- Remove the `NotImplementedError` of G5b2.
- The unit, `exact`, `n_permutations`, `p_value`, `min_attainable_p`, `null_summary` and `null_note` are computed as
  `_null_fields` does today, on the plan of the row's `null_kind`.

### The note on a missing training cutoff

- The cutoff of a row is present when `Predictions.meta["training_cutoff"]` (G3a: from the representation's `meta` for
  `ReaderProducer` and `LoadedProbe`, from the argument for `GivenPredictions`) is not None, or when
  `split.training_cutoff` is not None.
- When `row_fields["fit_scope"] == "external"` and both are None, the primary row gets the note `external model without
  a training cutoff: it may have seen the evaluated items` (after the other notes, joined with `"; "`).

### Tests

`tests/benchmarking/test_stats_null.py`:

| Test | Asserts |
|---|---|
| `test_given_predictions_truth_beats_noise` | A categorical task of 300 items; model `truth` predicts the truth, model `noise` predicts random labels. `truth` is `above_null`, `noise` is `not_above_null`; `null_kind == "fixed_predictions"` on both. The default `comparisons` with no `baseline` does not raise. |
| `test_external_item_measure_has_no_null` | A primary on an external higher-is-better measure has `null_kind` None, the D8 note, and `decision == "not_decidable"`. |
| `test_fixed_predictions_null_uses_the_group_unit` | With groups constant in truth, `null_unit == "groups"`, and the exact flag follows the arrangement count. |
| `test_external_fit_scope_without_cutoff_is_noted` | A `GivenPredictions` on an external split without a cutoff: the primary row's note has the sentence. With `training_cutoff="2024-01"` on the producer, it does not; with the cutoff on `external_split` only, it does not. |
| `test_holdout_fixed_predictions_permutes_test_items` | A `GivenPredictions` producer on a holdout split: the null values equal a manual loop over the `fixed_predictions` plan of G5c1 (truths permuted among the test items). |
| `test_object_task_has_no_null` | An object task with an item measure that has `fn`, as the primary: `null_kind == "fixed_predictions"` and the object-truth note. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_stats_null.py tests/benchmarking/test_stats_strata.py tests/benchmarking/test_stats.py tests/benchmarking/test_golden.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `fixed_predictions` permutes the predictions over rows when the unit is groups | `test_fixed_predictions_null_uses_the_group_unit` |
| An external item measure gets a null with its values held fixed | `test_external_item_measure_has_no_null` |
| The note ignores `split.training_cutoff` | `test_external_fit_scope_without_cutoff_is_noted` |
| `fixed_predictions` uses the `refit` plan (over the kept rows) | `test_holdout_fixed_predictions_permutes_test_items` |

## 17. G5d: comparisons, merging and refusals

### Goal

Comparisons of any two producers, and the merge of the score tables of several jobs. Mixed tables are refused.

### Commits

1. `feat(benchmarking): model_minus_baseline and model_minus_model`.
2. `feat(benchmarking): merge_scores, and summarize refuses mixed split ids and protocols`.

### Comparisons (commit 1)

In this order, each only when its kind is in `comparisons`:

1. `post_minus_pre`: the current loops (for task, for reader, for measure, for post, for pre), on reader producers
   with the same reader. Stratum `"all"` only.
2. `reader_minus_baseline`: the current loops (for representation, for task, for reader not baseline, for measure),
   against `<representation>/baseline`. The reader and representation orders are those of G5b2 (first appearance in
   model order). Skipped for a representation when none of its producers has the reader
   `baseline`.
3. `model_minus_baseline`: for task, for model not `baseline`, for measure, for stratum: model minus `baseline`.
   Skipped when `baseline` is None and `comparisons` is the default. When the caller passes `comparisons` with
   `model_minus_baseline` and no `baseline`, `summarize` raises `ValueError("model_minus_baseline needs a baseline")`.
4. `model_minus_model`: for task, for each pair (a, b) with a before b in model order, for measure, for stratum. A pair
   needs the same `stage` (D13). Two reader producers form a pair only when they use the same reader.

- Every comparison uses `_comparison` as today: a paired interval from the shared bootstrap of the task, the notes, the
  `pair_id`. For stratum rows the statistics vectors are those of the stratum rows.
- `producer_a`, `producer_b`, `stratum` are filled.

### `merge_scores(tables: Mapping[str, ScoreTable]) -> ScoreTable` (commit 2, D4, D5)

- The checks run in this order, and the first failure raises `ValueError` that names the first label that differs and
  the field:
  1. the task names (the field `tasks`);
  2. per task, the `split_id` (the field `split_id`);
  3. per task, the `protocol_id` (the field `protocol_id`).
  A change of folds also changes `protocol_id` (G4b1), so the `split_id` check must come before the `protocol_id`
  check. Then a fold change names `split_id`, and a change of truth with the same folds names `protocol_id`.
- A producer with `meta["stage"] == "post"` is renamed `<label>:<name>` in rows, predictions and row fields
  (`representation` becomes `<label>:<representation>`).
- A producer with another stage that is in several tables: kept once when its predictions are equal in every table
  (values, missing, and neighbours); else `ValueError("<name> differs between <label a> and <label b>")`.
- The result's `producers` is empty (D6).

### Tests

`tests/benchmarking/test_stats_compare.py`:

| Test | Asserts |
|---|---|
| `test_model_minus_model_has_a_paired_interval` | A categorical task of 300 items, 3 classes, `rng = default_rng(0)`. Model `good` is the truth with 15% of the labels changed to another class; model `worse` is `good` with a further 10% changed. The `good` minus `worse` comparison has a positive difference and an interval above 0. Its width is strictly smaller than the width of the "unpaired" interval: the percentile interval of `stats_a - stats_b`, where `stats_b` comes from a second `draw_bootstrap` with `rng_for(0, task, 2)` for model `worse` only. |
| `test_model_minus_baseline_rules` | With `baseline="noise"`: one comparison per other model. With the default `comparisons` and no baseline: no `model_minus_baseline` rows and no error. With `comparisons=("model_minus_baseline",)` and no baseline: `ValueError`. |
| `test_model_minus_model_pairs_one_stage_and_one_reader` | Producers `data/knn` (pre), `l1/knn`, `l2/knn`, `l1/linear` (post): the pairs are (`l1/knn`, `l2/knn`) only. |
| `test_reader_minus_baseline_skips_without_a_baseline_reader` | Readers `("knn", "linear")`: no `reader_minus_baseline` rows and no error. |
| `test_merge_refuses_another_protocol` | Two tables with different folds raise and name `split_id`; different truths with the same folds raise and name `protocol_id`; another task name raises and names `tasks`. |
| `test_merge_renames_post_and_keeps_pre_once` | Two jobs with the same `data/knn` and different `embedding/knn`: the merged table has `data/knn` once and `a:embedding/knn`, `b:embedding/knn`. |
| `test_merge_refuses_a_different_pre` | Two jobs whose `data/knn` predictions differ raise. |
| `test_merged_rows_equal_each_jobs_rows` | For each job, the value, interval, p and decision of its rows in the merged summary equal those of its own summary. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_stats_compare.py tests/benchmarking/test_stats.py tests/benchmarking/test_golden.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `model_minus_model` draws a second bootstrap for model b | `test_model_minus_model_has_a_paired_interval` |
| `model_minus_model` pairs knn with linear | `test_model_minus_model_pairs_one_stage_and_one_reader` |
| `model_minus_model` pairs pre with post | `test_model_minus_model_pairs_one_stage_and_one_reader` |
| `model_minus_baseline` raises when `baseline` is None with the default `comparisons` | `test_model_minus_baseline_rules` |
| `merge_scores` skips the `split_id` check | `test_merge_refuses_another_protocol` |
| `merge_scores` checks `protocol_id` before `split_id` | `test_merge_refuses_another_protocol` (the fold case names `protocol_id`) |

## 18. G6a: `run_benchmark` on the layers

### Goal

`run_benchmark` becomes a composition of the layers and returns the golden rows. Then its manifest gains
`protocol_id`, its result holds the score table, and it takes `comparisons=`.

### Commits

1. `refactor(benchmarking): run_benchmark composes tasks, splits, reader producers, score and summarize` (behaviour
   must not change: the golden test is the check; the commit is a refactor only if the golden test and every existing
   test pass without edits).
2. `feat(benchmarking): run_benchmark keeps its score table and puts protocol_id in the manifest`.
3. `feat(benchmarking): run_benchmark takes comparisons=` (D13, D18).

### `run_benchmark` (commit 1)

Same signature and same checks, in the same order as today: `_arguments`, `resolve_readers`, `check_inputs`, the meta
clash check, the subsample. Then:

1. Tasks: `target.as_task(item_ids)`, where `item_ids` are the original row indices as strings (after a subsample, the
   kept indices).
2. Splits: `make_splits(task, folds=folds, seeds=seeds)`.
3. Producers: for each representation, for each spec, `ReaderProducer(rep, spec)` (with the resolved `ReaderSpec`). A rep and its spec give the model
   name `<rep>/<reader>`.
4. Predictions: `producer.produce(task, split)` for each task and producer.
5. `score(task, split, predictions, measures_for(task.kind))`, concatenated over tasks.
6. `summarize(table, primary=<the run_benchmark primary>, n_boot=..., n_permutations=..., alpha=..., margin=...,
   by_stratum=False, comparisons=("post_minus_pre", "reader_minus_baseline"))`.
7. Rows are reordered to today's order: (representation index, target index, reader index, measure index). Comparisons
   keep the loop orders of G5d.
8. The manifest is `build_manifest(...)` with today's arguments, and `benchmark_id` is unchanged. Its `targets` are the
   `tasks` entries of the summarize manifest (G5b2) without the keys `split_kind` and `training_cutoff`, in target
   order. They are `_manifest_target(task, design, plan)` with the refit plan, which for fold kinds is today's plan. The
   manifest keys and the result fields do not change in this commit.

If any golden field differs, stop and report. Do not change the golden file.

### Commit 2

- The manifest gains the key `protocol_id` (the table's `protocol_id`), outside the five defining keys of
  `benchmark_id`. It is in `MANIFEST_KEYS_ADDED` of the golden test. There is no suite digest in the manifest of
  `run_benchmark` (D4).
- `BenchmarkResult.scores` is the table.

### Commit 3

- `comparisons=` keyword, default `("post_minus_pre", "reader_minus_baseline")`. Allowed values: those two,
  `"model_minus_model"`. Another value raises `ValueError` that lists the allowed ones.
- The manifest `arguments` gain `comparisons` only when it differs from the default (D18).

### Tests

`tests/benchmarking/test_golden.py` (from G1) is the main check of commit 1.

`tests/benchmarking/test_run.py` gains:

| Test | Asserts |
|---|---|
| `test_run_benchmark_scores_hold_the_table` | `result.scores` is a `ScoreTable` with one set row per (target, seed, model, measure). |
| `test_manifest_keeps_benchmark_id_and_adds_protocol_id` | `benchmark_id` equals the golden one; `protocol_id` is a 12-hex string and equals `result.scores.protocol_id`; the manifest has no `suite_digest`. |
| `test_comparisons_argument` | `comparisons=("post_minus_pre",)` gives only those; the default gives the golden comparisons and the golden `benchmark_id`; `"model_minus_model"` pairs only producers with the same stage and reader; an unknown value raises; a non-default value is in `arguments`. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_golden.py tests/benchmarking/test_run.py tests/benchmarking/test_run_outputs.py tests/benchmarking/test_evaluate_targets.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking tests/test_evaluate_metrics.py -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `run_benchmark` orders rows task-major | `test_golden_rows_are_unchanged` |
| `run_benchmark` always puts `comparisons` in `arguments` | `test_golden_benchmark_id_and_manifest`, `test_comparisons_argument` |
| The manifest gains `suite_digest` | `test_golden_benchmark_id_and_manifest` |

## 19. G6b: suites

### Goal

A suite is plain data with a digest. `run_suite` runs it.

### Commits

1. `feat(benchmarking): Suite, digest and run_suite`.

### Files

- `manylatents/benchmarking/suite.py` (new): `Suite`, `run_suite`.
- `manylatents/benchmarking/__init__.py`: append `Suite`, `run_suite`.

### `Suite`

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
- `__post_init__`: unique task names, unique producer names, every measure known. A lower-is-better primary measure
  raises the D15 `ValueError`.
- `digest()`: `sha12` of the sorted JSON of `name`, the per-task protocol fields of G4b1, each producer's name and
  `fingerprint()`, the measure names, `primary`, `splits` and `options`.
- `protocol_digest()`: the `protocol_id` of the table that `run_suite` would build (tasks, split plans, measures).
- `run_suite(suite, *, external=None) -> BenchmarkResult`: make the splits, call each producer on each task, `score`,
  concatenate `external` (a `ScoreTable`, for example from `ExternalScores.read`) when given, then `summarize` with the
  options. The manifest gains `suite = {"name": ..., "digest": suite.digest()}`. `scores` holds the table.

### Tests

`tests/benchmarking/test_suite.py`:

| Test | Asserts |
|---|---|
| `test_digest_changes_with_each_part[task, producer, measure, primary, split, option]` | Changing one part (a truth value, an array value, a measure, the primary, `folds`, `n_boot`) changes `digest()`. |
| `test_digest_is_stable` | Two suites built the same way, in a new process too (a subprocess with `PYTHONHASHSEED=1` and `=2`), have the same digest. |
| `test_protocol_digest_ignores_producers` | Adding a producer changes `digest()` and not `protocol_digest()`. |
| `test_run_suite_given_predictions` | The truth-versus-noise suite of G5c3 through `run_suite` gives the same rows as `summarize` on the hand-built table, and the manifest has the digest. |
| `test_run_suite_holdout_spy` | A spy producer records the items it trains on; with a holdout split, no test item is recorded. |
| `test_run_suite_external_scores` | An object task with external scores (one item missing) and a success rule as the primary; rows per stratum; the missing item is counted by `missing_value`. |
| `test_suite_refuses_unknown_options` | An unknown option key raises. |
| `test_suite_refuses_a_lower_is_better_primary` | `Primary("absolute_error")` raises the D15 `ValueError` at construction. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_suite.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `Suite.digest` leaves out `options` | `test_digest_changes_with_each_part[option]` |
| `Suite.digest` hashes `id(producer)` | `test_digest_is_stable` |
| `protocol_digest` includes producer names | `test_protocol_digest_ignores_producers` |

## 20. G6c: the new `evaluate()` inputs

### Goal

`evaluate()` takes the new inputs of design §5.2: `pre` only from a numeric matrix or a named `pre`, `fit_scope`
`external`, a mapping of layers.

### Commits

1. `feat(evaluate): pre only from a numeric matrix or a named pre; fit_scope external; a mapping of layers`.

### `evaluate()`

- `_benchmark_options` allows `readers`, `folds`, `seeds`, `n_boot`, `n_permutations`, `alpha`, `margin`, `max_rows`
  (passed to `run_benchmark`) and `pre`, `fit_scope`, `training_cutoff` (used by `evaluate`). The error message lists
  all eleven.
- `pre`: None (default) means the dataset's data, as today, but only when it is a numeric 2-D matrix (a numpy array of
  dtype kind `biuf`, a tensor, or a scipy sparse matrix). Data of strings, objects or sequences give no `pre`, and no
  error. A mapping of name to array gives one `pre` representation per entry, in order, and the dataset's data is not
  used. `False` means no `pre`.
- `fit_scope`: the fit scope of every `post` representation. Default: `"unknown"` (today's value). `"external"` is
  allowed (added to `FIT_SCOPES` in this commit). `training_cutoff` goes in each post representation's `meta` as
  `training_cutoff`. `ReaderProducer` copies it to `Predictions.meta["training_cutoff"]` (G3a), and the row gets it as
  a meta column. With `fit_scope="external"` and no cutoff, `summarize` adds the note of G5c3.
- `embeddings` as a `Mapping[str, array]`: allowed only with targets and `metrics=None`, else `ValueError("a mapping
  of layers needs targets and metrics=None")`. Each entry becomes `Representation(name, array, stage="post")`, in
  order. Post-fit sampling is refused with a mapping (`ValueError`). With two or more layers, `comparisons` adds
  `"model_minus_model"`, which pairs the post producers only (D13).
- A single array, the default options, and numeric data give the same call as today: the evaluate tests and the
  golden test stay green.

### Tests

`tests/benchmarking/test_evaluate_layers.py`:

| Test | Asserts |
|---|---|
| `test_sequence_data_gives_post_only` | `dataset.data` is an object array of strings: the benchmark has only `post` rows; no error. |
| `test_named_pre_replaces_the_data` | `benchmark={"pre": {"kmer": K}}`: the `pre` rows are named `kmer`; `data` is not used. |
| `test_pre_false_gives_post_only` | `benchmark={"pre": False}` with numeric data: only `post` rows. |
| `test_fit_scope_external_without_cutoff_is_noted` | The post rows have `fit_scope == "external"`; the primary post row's note has the sentence. |
| `test_fit_scope_external_with_cutoff` | `training_cutoff="2024-01"` is in the rows as a meta column and the note is absent. |
| `test_mapping_of_layers` | Three layers: post rows for each layer; `model_minus_model` comparisons between layers with the same reader and none with `data`; `post_minus_pre` for each layer. |
| `test_mapping_needs_targets_and_no_metrics` | A mapping with metrics or without targets raises. |
| `test_single_array_call_is_unchanged` | For the blobs of `test_evaluate_targets.py`, the rows equal a direct `run_benchmark` call with `embedding` and `data`, as today. |

Update `test_unknown_benchmark_key_names_it_and_the_allowed_keys` for the eleven keys.

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_evaluate_layers.py tests/benchmarking/test_evaluate_targets.py tests/benchmarking/test_golden.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking tests/test_evaluate_metrics.py -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `evaluate` builds `pre` from string data | `test_sequence_data_gives_post_only` |
| `evaluate` uses `data` beside a named `pre` | `test_named_pre_replaces_the_data` |
| `evaluate` leaves out `model_minus_model` for a mapping | `test_mapping_of_layers` |

## 21. G7a: target specs, `run_experiment` and `api.run`

### Goal

An `api.run` call can run a benchmark the same way that `evaluate(targets=, benchmark=)` does.

### Commits

1. `feat(evaluate): targets accept target specs (from labels, attributes and metadata columns)`.
2. `feat(experiment): run_experiment passes targets and benchmark to evaluate()` (D12).
3. `feat(api): run() takes targets and benchmark`.

### Target specs (commit 1)

`evaluate(targets=...)` also accepts a list or tuple of mappings. Each mapping has:

| Key | Meaning |
|---|---|
| `from` | `labels` (`dataset.get_labels()`), `attr:<name>` (`getattr(dataset, name)`), or `metadata.<column>` (`dataset.metadata[column]`; `metadata` must be a `pandas.DataFrame`) |
| `name` | Optional. Default: `labels`, `<name>` or `<column>`. |
| `kind`, `role`, `source` | As for `Target`. `kind` is required. |
| `groups` | Optional. A `from` string of the same forms, read from the dataset. |

- A top-level `groups` key is not part of a spec; the config node passes `groups` per target (D17).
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

### Tests

`tests/benchmarking/test_wiring.py`:

| Test | Asserts |
|---|---|
| `test_target_specs_from_labels_attr_and_metadata` | A dataset with `get_labels()`, an attribute and a `metadata` frame: three specs give three targets with the right names and values. |
| `test_target_spec_errors_name_the_source` | A missing column raises and the message names `metadata.batch`. |
| `test_run_experiment_puts_the_benchmark_beside_the_scores` | `results["benchmark"]` is a `BenchmarkResult`; `results["scores"]` has no `"benchmark"` key; with a fake wandb run, `log` receives no `BenchmarkResult`. |
| `test_run_experiment_with_targets_and_no_metrics` | `metrics=None`, `targets="labels"`: the benchmark runs. |
| `test_api_run_matches_a_direct_call` | `api.run(data="gaussian_blobs", data_kwargs={"n_samples": 300}, algorithm="pca", targets="labels", benchmark={"n_boot": 0, "n_permutations": 9})` gives rows whose recorded fields equal `evaluate(result["embeddings"], dataset=<the same dataset>, targets="labels", benchmark=...)`. |
| `test_api_run_refuses_benchmark_without_targets` | `ValueError`. |
| `test_api_run_does_not_forward_targets_to_the_algorithm` | A spy algorithm class records its kwargs: no `targets`, no `benchmark`. |

### Test command

```
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking/test_wiring.py -q
cd /Users/cmvcordova/code/lrw/manylatents-evals-layers && .venv/bin/python -m pytest tests/benchmarking tests/test_evaluate_metrics.py tests/test_api_resolution.py tests/test_full_api_integration.py -q
```

### Mutations

| Mutation | Tests that must fail |
|---|---|
| `run_experiment` leaves `"benchmark"` in `scores` | `test_run_experiment_puts_the_benchmark_beside_the_scores` |
| `api.run` forwards `targets` in `**kwargs` | `test_api_run_does_not_forward_targets_to_the_algorithm` |
| `run_experiment` calls `evaluate` only when `metrics` is set | `test_run_experiment_with_targets_and_no_metrics` |

## 22. G7b: the config group, `main.py` and merged jobs

### Goal

A Hydra run can run a benchmark. The score tables of two jobs merge, and mismatched ones are refused.

### Commits

1. `feat(configs): the benchmark config group and main._instantiate_benchmark`.
2. `test(benchmarking): two jobs' score tables merge; mismatched ones are refused`.

### Config group and `main.py` (commit 1)

- `manylatents/configs/benchmark/default.yaml`, as in section 2.3 (D17). A comment line says:
  `# Usage: benchmark=default`.
- `manylatents/configs/config.yaml`: add `- optional benchmark: null` after `- optional sampling: null`.
- `manylatents/configs/config.py`: `benchmark: Optional[Dict[str, Any]] = None`, with a docstring line.
- `main.py`: `_instantiate_benchmark(cfg) -> tuple[list[dict] | None, dict | None]`, beside `_instantiate_sampling`.
  It returns `(None, None)` when `cfg.benchmark` is absent or None. Else it converts the node with
  `OmegaConf.to_container(resolve=True)`, requires `targets` (a non-empty list), takes `options` (default `{}`), and
  refuses other keys. `main` passes `targets=..., benchmark=...` to `run_experiment`.
- `main` writes `result["benchmark"].write(<hydra output dir>/"benchmark")` when the key is present. The output dir is
  `hydra.core.hydra_config.HydraConfig.get().runtime.output_dir`; when Hydra is not initialized (a test that calls
  `main(cfg)` directly), it is skipped.
- `tests/test_config_composition.py`: add `test_benchmark_default_composes`. It does not use `_collect` (which skips
  the stem `default`, the only file of the group). It composes `["benchmark=default"]` with `_compose`, and asserts
  that `cfg.benchmark.targets[0]["from"] == "labels"` and that `set(cfg.benchmark.options) == {"folds",
  "n_permutations"}`.

### Merged jobs (commit 2)

The second latent algorithm is `noop` (`manylatents/configs/algorithms/latent/noop.yaml`, `NoOpModule`, no optional
dependency). Before writing the test, time one `api.run(data="gaussian_blobs", data_kwargs={"n_samples": 300},
algorithm="noop", ...)` call. If it takes more than 5 s, use `mds` and say so in the commit body.

### Tests

`tests/benchmarking/test_wiring.py` gains:

| Test | Asserts |
|---|---|
| `test_main_with_benchmark_default_matches_api_run` | Compose `config` with `algorithms/latent=pca`, `data=gaussian_blobs`, `data.n_samples=300`, `benchmark=default`, `+benchmark.options.n_boot=0` (a new key under a struct node needs the `+`; `default.yaml` has only `folds` and `n_permutations`), `benchmark.options.n_permutations=9`, `logger=none`, `seed=0`. With these overrides `cfg.callbacks` and `cfg.trainer` compose to `{}`, so no other override is needed. Call `main(cfg)`. The benchmark rows equal those of `api.run(data="gaussian_blobs", data_kwargs={"n_samples": 300}, algorithm="pca", targets=<the default targets>, benchmark={"folds": 5, "n_boot": 0, "n_permutations": 9}, seed=0)`. `seed=0` is needed: `gaussian_blobs.yaml` has `random_state: ${seed}`, and `api.run` uses `seed=42` by default, which gives other data. |
| `test_instantiate_benchmark_refuses_unknown_keys` | A node with `target:` (a typo) raises and names the key. |

`tests/benchmarking/test_multirun.py` (commit 2):

| Test | Asserts |
|---|---|
| `test_two_jobs_merge` | Two `api.run` calls on the same data and targets, with `pca` and with `noop`, each with `result["benchmark"].scores.write(tmp/<label>)`. `merge_scores({"pca": read(...), "noop": read(...)})` and `summarize` give the post rows of both jobs and the `data` rows once. Each job's values, intervals, p values and decisions equal its own run's. |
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
| `main` ignores `cfg.benchmark.options` | `test_main_with_benchmark_default_matches_api_run` |
| Remove `benchmark` from `Config` | `test_benchmark_default_composes` |
| `merge_scores` skips the `protocol_id` check | `test_jobs_with_different_targets_are_refused` |

## 23. G8: docs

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
| Tasks and splits | `Task`, `Target` as a row-aligned task, the five split kinds, `split_id`, train and test items, the refusals of holdout and external designs. |
| Producers | `ReaderProducer` (with the holdout fit), `GivenPredictions`, the protocol, `Predictions.meta`. |
| Measures | The set measures (unchanged table) and item measures; `missing_value`; success rules; a lower-is-better measure is never a primary (D15). Their home is `manylatents.metrics.prediction`; the code is in `manylatents.benchmarking.measures` so the package loads no torch (D1). |
| The score table | `score@1` fields; the four files; that `write` writes truths. |
| The reference table format | `TableSource` columns `task, item_id, truth, model, prediction, group, stratum`; the external scores table `task, item_id, model, measure, value, status`; a five-line example of each. |
| Statistics | `summarize`; strata (whole-task bootstrap, fewer than 10 items is unavailable); `null_kind` (`refit`, `fixed_predictions`, none for external scores, D8); the index spaces of holdout draws (D16); the comparisons with `reader_minus_baseline` and `model_minus_baseline` (D2) and their skip rules. |
| Suites | `Suite`, `digest()`, `protocol_digest()`, `run_suite`. |
| Trained and pretrained models | The table of design §5.2 (`all_rows`, `train_rows`, `external`), `pre` only from a numeric matrix, a mapping of layers. |
| Saved probes | npz plus json, no pickle, the record fields, `LoadedProbe` and its dimension check; the kNN reference. |
| Wiring | `evaluate(targets=, benchmark=)`; target specs; `api.run(targets=, benchmark=)`; `benchmark=default` on the command line and the node shape (D17); the multirun pattern: each job writes `benchmark/scores/`, then `merge_scores` and `summarize`; what is refused. |
| The result | The field tables with `producer`, `stratum`, `null_kind`, `producer_a`, `producer_b`; the schema names `manylatents.benchmarking/...`; the manifest key `protocol_id`. |
| Not in v0.1 | Engine producer, tool producer, a structure scorer, Parquet, suite config files, ranking measures, a kNN probe loader, folds on object tasks, a permutation null on object truths, a decision on a lower-is-better primary. |

`docs/evaluation.md`: the link stays `benchmarking.md#evaluate-with-targets`.

### `CHANGELOG.md`

Replace the `manylatents.evals` line under `[Unreleased] / Added` (renamed in G1) with one line:

```
- `manylatents.benchmarking` (v0.1): tasks and splits, producers (fitted readers, given predictions, saved linear
  probes), a score table, and statistics with paired bootstrap intervals, a permutation null and one decision on a
  primary named before the run, per stratum when strata are given. `run_benchmark` is one composition of these layers;
  `evaluate()`, `api.run` and the `benchmark` config group run it. It imports no torch. A representation's `meta` may
  no longer use the keys `producer`, `stratum` or `null_kind`, which are now row fields. See `docs/benchmarking.md`.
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

## 24. Not in this plan

- The engine producer (`api.run` in split mode) and the tool producer. The protocol is ready for them.
- A structure scorer. `ExternalScores` reads its per-item table.
- Parquet, suite configs under `configs/benchmark/suite/`, ranking measures, a kNN probe loader.
- A lazy `manylatents/metrics/__init__.py` (D1).
- A permutation null on object truths, and a decision on a lower-is-better primary (D15, D16).

## 25. Review findings not taken

### Round 1

Review round 1 had 22 findings. Each important one is applied. These parts were not taken, or were taken in another
form:

| Finding | Part not taken | Reason |
|---|---|---|
| Golden fixtures (a fifth fixture) | A target that has only one arrangement (`plan_error`). | It cannot be reached through `run_benchmark`. `plan_permutations` raises it only when every permutation unit is constant. With unit `rows` that is a constant target; with unit `groups` the groups are constant within and equal across, so the target is constant; with unit `within_groups` at least one group varies, so there are at least two arrangements. `prepare_target` refuses a constant target first (`fewer than 2 classes` or `the target is constant`). The path keeps its unit test in `test_null.py`. |
| Golden key sets (two findings) | "Extra keys in a row are allowed" with no limit. | The other finding asks for an allow-list, which is stricter and catches an accidental key. The plan uses fixed allow-lists in G1. |
| Golden manifest and `suite_digest` | Define `suite_digest` for `run_benchmark` from a synthetic `Suite`. | The finding gives "drop the key" as the other option. `run_benchmark` builds no `Suite`, and a digest of a suite that nobody built is a second identifier beside `benchmark_id`. The manifest of `run_benchmark` gains `protocol_id` only (D4). |
| Lower-is-better measures | A sign-adjusted null and decision. | The finding gives the refusal as the other option. The refusal changes no stored field and nothing on the branch needs a lower-is-better primary (D15). |
| Holdout fit | Map the assignment to a two-fold vector and call `out_of_fold`. | `out_of_fold` would also fit on the test rows (fold 1), and `knn_size` would take the smaller of the two train sizes as k. The plan adds `fit_predict_holdout` in `readers.py` in its own commit (G3a). |
| Brief size | A build time per brief. | Superseded in round 2: section 0 now states the target of ten minutes per brief, and G4b, G5b and G5c are split further. |

### Round 2

Review round 2 had 21 findings (9 important, 12 nits). Every important finding and every nit is applied. Three
findings repeat another one, and three are taken in another form:

| Finding | How it is taken | Reason |
|---|---|---|
| The order of the `merge_scores` checks (an important finding and a nit) | One change in G5d: task names, then `split_id`, then `protocol_id`; the same order in the `summarize` checks of G5b2. | The two findings ask for the same order. |
| Where the training cutoff is read (an important finding and a nit) | One rule in G3a (the meta table) and G5c3. `LoadedProbe` reads the cutoff from its representation's `meta`, as `ReaderProducer` does, not from "its own argument". | `LoadedProbe` has no `training_cutoff` argument, and it predicts from a representation, as `ReaderProducer` does. Adding an argument would change its signature for no reader. |
| How `run_benchmark` gets the permutation plan for `build_manifest` (two nits) | `summarize` returns the `_manifest_target` entries in its manifest `tasks`, and `run_benchmark` reuses them without the two added keys (G5b2, G6a step 8). The other option, to rebuild the plan in `run_benchmark`, is not taken. | One plan is made in one place, so the manifest cannot hold a plan that differs from the one that the rows used. |
| Split G5b at the commit boundary | G5b1 builds `Primary` and an internal `_value_rows`; G5b2 builds the public `summarize`. The legacy comparisons are in G5b2. | The finding does not place the comparisons. They need the full rows and the model orders, which `summarize` has. Without a public `summarize` in G5b1, no half-built public function is on the branch between the two briefs. |
| Split G5c at the commit boundaries | G5c1, G5c2, G5c3 as asked. The tests of G5c2 use `n_permutations=0`, and G5b2 raises `NotImplementedError` for a `fixed_predictions` null until G5c3. | Strata and item measures on `GivenPredictions` would otherwise need the null of the next brief. |
| The brief-size target | Section 0 states the target of ten minutes per brief. | G3a (3 commits, 20 tests) is now the largest brief. The finding names G4b, G5b and G5c only, so G3a is not split; its commits are independent, and a builder that passes the target stops at a commit boundary and reports. |
