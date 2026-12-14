# `manylatents.evals`: a benchmark of representations against targets (design, v0.1)

Status: draft, 2026-11-26. Base: `main` c594bc4 (0.1.10). It continues manylatents#132
("could evaluate a dedicated evaluation module later") and the scoring needs of manylatents#315,
#316 and #344.

## 1. Intent

`evaluate()` scores one output with the registered geometry metrics. It cannot answer the basic
benchmark question:

> For a set of (input, target) pairs, how well does each of a set of models predict the target
> from the input, by a set of quantitative measures?

`manylatents.evals` answers it for representations of the same rows: a data matrix, a reduced
matrix, an embedding, or a model's output. It is the full form of what `evaluate.py` started.

## 2. Terms (one name for one thing)

| Term | Meaning |
|---|---|
| representation | A named array of n rows × d features. All representations in one benchmark have the same rows in the same order. |
| stage | `pre` or `post`. `pre` is a representation before the embedding (the data, or the input to the embedding step). `post` is an embedding. |
| target | A named vector of n values to predict: `categorical` or `continuous`. |
| role | `signal`: the representation should let a reader predict the target (a cell type, a condition, a time). `nuisance`: it should not (a batch). |
| groups | An optional vector of n group ids (a sample, a donor). Rows of one group are never split between train and test. |
| reader | A predictor fitted on the train rows of a representation: `baseline`, `knn`, `linear`. |
| measure | A function of (true values, predicted values) → a number. |
| cell | One (representation, target, reader, measure). One result row per cell. |
| chance | The analytic value of the measure for a reader whose output does not depend on the truth. |
| null | The measured distribution of the measure when the target is permuted. |
| primary | The one (reader, measure) per target kind that a decision is made on. The rest is reported only. |

## 3. Goals, non-goals, anti-goals

Goals:
- One call: `run_benchmark(representations, targets, ...)` → a result with long rows, paired
  comparisons and a manifest.
- The same folds and the same bootstrap indices for every representation and reader of a target,
  so differences are paired.
- Every number carries its chance level, its interval and its status. A measurement that cannot be
  made is a status with a reason, never a number (manylatents#308, #345).
- No torch import. `import manylatents.evals` loads numpy, scipy, pandas and scikit-learn only.

Non-goals (v0.1):
- Hydra configs, a CLI, GPU readers, LLM tasks, retrieval or ranking measures.
- Domain splits (for example by chromosome). An extension can add a split scheme later.
- Geometry metrics in the same table. The registry metrics stay in `evaluate()`.

Anti-goals (a failure even if it works):
- A held-out score where rows of one group are in train and test, when groups are given.
- A decision made on a measure that was not named primary before the run.
- A `nuisance` target that passes because the data set is small.
- Densifying a sparse matrix.

## 4. The design

### 4.1 Inputs

```python
from manylatents.evals import Representation, Target, run_benchmark

result = run_benchmark(
    representations=[
        Representation("pca50", X_pca, stage="pre"),
        Representation("phate", emb, stage="post",
                       fit_scope="all_rows", target_seen_by_pipeline=False),
    ],
    targets=[
        Target("cell_type", y, kind="categorical", role="signal", source="provided", groups=donor),
        Target("batch", b, kind="categorical", role="nuisance", source="provided", groups=donor),
    ],
    readers=("baseline", "knn", "linear"),   # default
    folds=5, seeds=(0,), n_boot=1000, n_permutations=99, alpha=0.05,
    max_rows=50_000,
)
result.rows          # list[dict], schema manylatents.evals/row@1
result.comparisons   # list[dict], schema manylatents.evals/comparison@1
result.manifest      # dict
result.write(folder, anonymize=False)   # results.csv, comparisons.csv, manifest.json
```

- `Representation.array`: a dense array or a scipy sparse matrix, n × d. Optional fields:
  `fit_scope` (`all_rows` | `train_rows` | `unknown`, default `unknown`),
  `target_seen_by_pipeline` (a set of target names, or `True` for all, default empty),
  `meta` (a dict copied into the rows: algorithm, parameter hash, upstream run id).
- `Target.values`: n values. A missing value (None, NaN, empty string) removes that row from this
  target only; the count is recorded. `source`: `provided` (the user's annotation) or `derived`
  (computed from the same data, for example cluster labels).
- The row count of every representation, target and groups vector must be equal, or the call
  raises `ValueError`.

### 4.2 Folds

- One fold assignment per (target, seed), made once, from the rows that the target keeps. The
  observed value and every permutation use it. All representations and readers use it.
- With groups: `GroupKFold` on the group ids, with the group order shuffled by the seed. It does
  not read the labels. If there are fewer groups than `folds`, the fold count is the group count
  (leave one group out). Fewer than 3 groups: every cell of that target is `unavailable`.
- Without groups: `StratifiedKFold` for a categorical target, `KFold` for a continuous one,
  shuffled by the seed.
- A categorical class with fewer rows than the fold count is removed from the target; the removed
  classes and rows are recorded.
- `split_id` = the first 12 hex digits of the sha256 of the fold vector.
- `unreachable_classes`: with groups, the classes that occur in one group only. A reader cannot
  predict them when that group is held out, so the ceiling is below 1. Recorded per target.

### 4.3 Readers

| Reader | Categorical | Continuous |
|---|---|---|
| `baseline` | most frequent class | mean |
| `knn` | `KNeighborsClassifier(n_neighbors=15)` | `KNeighborsRegressor(n_neighbors=15)` |
| `linear` | `LogisticRegression(max_iter=1000)` | `Ridge(alpha=1.0)` |

- Scaling is fitted inside each fold: a pipeline of `StandardScaler` and the model
  (`with_mean=False` for sparse input).
- `n_neighbors` is capped at the train-fold size minus 1.
- `knn` on a sparse representation with more than 1,000 features is `unavailable`
  ("use a reduced representation"). `linear` accepts sparse input.
- A reader can also be any object with `fit(X, y)` and `predict(X)`, passed as `{name: factory}`
  where `factory(kind, seed)` returns a new estimator.

### 4.4 Measures

| Measure | Kind | Chance | Primary |
|---|---|---|---|
| `balanced_accuracy` | categorical | 1/K, K = classes in the scored rows | yes, with `knn` |
| `macro_f1` | categorical | none | no |
| `spearman` | continuous | 0 | yes, with `knn` |
| `r2` | continuous | 0 (it can be negative; not clipped) | no |

- Each measure is computed once on the pooled out-of-fold predictions of a seed, not as a mean
  over folds: a grouped test fold can lack classes, and 1/K holds over the scored rows only.
- With several seeds the value is the mean over seeds.
- Why `knn` is primary: it reads the neighbourhoods of a representation, which is what a person
  sees in a map. Why `balanced_accuracy`: its chance level does not depend on the reader.
  Why `spearman`: a time can have any scale, and its chance level is 0.

### 4.5 Intervals and comparisons

- One bootstrap index matrix per target (`n_boot` × rows), drawn once from the seed. All cells of
  the target use it, so a difference between two cells is a paired difference.
- With groups, the bootstrap draws groups with replacement and takes all their rows.
- The interval is the 2.5th and 97.5th percentile of the resampled measure; `se` is the standard
  deviation of the resamples.
- The interval holds the fitted readers fixed. It leaves out the training variance. Below 10
  groups the row is flagged: `interval_note = "few_groups"`.
- Comparisons, each with a paired interval:
  - `post_minus_pre`: each `post` representation minus each `pre` representation, per target,
    reader and measure. It reads as "what a kNN (or linear) reader can still get from the
    embedding, compared with the data". It is not "what the embedding kept".
  - `reader_minus_baseline`: each reader minus `baseline`, per representation, target and measure.
  - `pair_id` links the two rows of a comparison.

### 4.6 The null and the decision (primary cells only)

- The null is measured for the primary (reader, measure) of each representation and target, with
  `n_permutations` permutations of the target (default 99; 0 turns it off).
- The unit of the permutation:
  - With groups, and the target constant within every group: the group labels are permuted over
    the groups. With unequal group sizes this changes the class counts by rows; that is acceptable
    for `balanced_accuracy` and is recorded (`null_note = "group_sizes_unequal"`).
  - With groups, and the target not constant within groups: the values are permuted within each
    group.
  - Without groups: the values are permuted over the rows.
- When the count of distinct arrangements is at most `n_permutations`, every arrangement is
  enumerated once (exact test).
- p = (b + 1) / (m + 1), where b counts permutations at least as good as the observed value, and
  m is the count of permutations. The test is one-sided. `min_attainable_p` = 1 / (m + 1), or the
  exact minimum for an enumeration.
- The decision of a primary row:

  | Role | Decision |
  |---|---|
  | `signal` | `above_null` if p ≤ `alpha`; else `not_above_null` |
  | `nuisance` | `below_margin` if the upper bound of the interval of (value − null_mean) is below `margin`; else `not_below_margin` |
  | both | `not_decidable` if `min_attainable_p` > `alpha`, or the null or the interval is unavailable |
  | both | `descriptive` if the target was seen by the pipeline of the representation, or `source` is `derived` |

- Public defaults: `alpha = 0.05` (one-sided, the usual level), `margin = 0.05` (in the units of
  the measure: a batch reader may be at most 5 points of balanced accuracy above its no-signal
  level). Both are arguments and are recorded.
- Rows that are not primary have `decision = "reported"`.

### 4.7 The result row (`manylatents.evals/row@1`)

| Group | Fields |
|---|---|
| Identity | `benchmark_id`, `representation`, `stage`, `target`, `target_kind`, `target_role`, `target_source`, `reader`, `measure`, `primary` |
| Value | `value`, `ci_low`, `ci_high`, `se`, `chance`, `higher_is_better` (false for a `nuisance` target), `status` (`ok` \| `unavailable`), `note` |
| Null | `null_mean`, `null_sd`, `null_quantile` (the 95th for `signal`), `null_unit` (`groups` \| `within_groups` \| `rows`), `n_permutations`, `exact`, `p_value`, `min_attainable_p`, `alpha`, `margin`, `decision`, `null_note` |
| Design | `n_rows`, `n_rows_removed`, `n_groups`, `n_classes`, `min_class_count`, `groups_per_class_min`, `unreachable_classes`, `fold_scheme`, `folds`, `seeds`, `split_id`, `interval_note` |
| Representation | `dim`, `sparse`, `fit_scope`, `target_seen_by_pipeline`, and the keys of `meta` |
| Reader | `reader_params` |
| Run | `module_version`, `seconds` |

- `write(folder, anonymize=True)` replaces each target name by the first 12 hex digits of its
  sha256 and drops `meta`. Target values never enter a row.
- The manifest: the schema names, `module_version`, scikit-learn and numpy versions, all
  arguments, the seeds, the `split_id` per target and seed, and the sha256 of each
  representation's shape and dtype.

### 4.8 Cost and memory

- Fits = representations × targets × readers × folds × seeds, plus the null:
  primary cells × `n_permutations` × folds. At 5,000 rows × 50 dimensions, 2 representations,
  2 targets and 99 permutations, this is under a minute on one core.
- `max_rows` (default 50,000) subsamples the rows once, with the first seed, stratified by the first
  categorical target. The subsample is recorded. Sparse inputs stay sparse.

### 4.9 Code layout

```
manylatents/evals/
  __init__.py      Representation, Target, run_benchmark, BenchmarkResult (no torch)
  inputs.py        the two dataclasses and their checks
  folds.py         fold assignment, split_id, unreachable classes
  readers.py       the reader registry and the size guards
  measures.py      the measure registry with chance levels and the primary table
  resample.py      the bootstrap index matrix, intervals, paired differences
  null.py          permutation units, exact enumeration, p, the decision
  run.py           run_benchmark: the loop, the rows, the comparisons
  result.py        BenchmarkResult, write, anonymize, the manifest
tests/evals/       one test file per module, plus an end-to-end test on synthetic data
docs/evals.md      the user guide; mkdocs nav entry
```

`MeasurementUnavailable` (`manylatents/utils/exceptions.py`) is the exception for an unavailable
cell. It becomes `status = "unavailable"` with its message as `note`.

## 5. Tests (all on synthetic data, n ≤ 3,000, no network)

- A representation with a planted class signal: `knn` balanced accuracy is above chance and the
  decision is `above_null`. A noise representation: the interval contains 1/K and the decision
  is `not_above_null`.
- Groups: no group is in train and test; fewer than 3 groups give `unavailable`; a class in one
  group is in `unreachable_classes`.
- Six groups in two classes of three: the permutation is exact (20 arrangements),
  `min_attainable_p` = 0.05, and the decision is `not_decidable`.
- `nuisance`: a planted batch gives `not_below_margin`; a mixed batch gives `below_margin`.
- `post_minus_pre`: a post that drops the signal gives a negative difference whose interval is
  below 0.
- The same inputs and seeds give identical rows. A sparse input is never densified.
- `import manylatents.evals` in a new interpreter does not import torch.
- `descriptive` when `target_seen_by_pipeline` names the target, or `source="derived"`.
- `anonymize=True` leaves no target name in the files.
- For each new test, the code is broken once on purpose and the test fails.

## 6. Later (not v0.1)

- The engine's `Split` (manylatents#344 phase 0) can produce the folds of `evals`.
- A Hydra config group `evals`, so an experiment can run a benchmark after the fit.
- Ranking measures (hits in the top K against a list of positives), with their own baselines.
- Geometry metrics from the registry as `post` versus `pre` cells in the same table.
