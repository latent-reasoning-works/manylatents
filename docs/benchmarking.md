# Benchmarks

## What it answers

`manylatents.benchmarking` benchmarks models on tasks. It answers this question:

> For a set of (input, target) pairs, how well does each of a set of models predict the target from the input,
> by a set of quantitative measures?

| Act | Work | Home |
|---|---|---|
| Measure | Compare an artifact with a reference and return a number. | `manylatents.metrics` |
| Perform | Run models on tasks and report scores, intervals, a null and a decision on a primary named in advance. | `manylatents.benchmarking` |
| Judge | Judge a claim about a system from its records and a bar fixed in advance. | Outside manylatents. |

`evaluate()` is the front door. Without targets it computes the requested geometry metrics. With targets it also runs
a benchmark. See [Evaluation](evaluation.md). `import manylatents.benchmarking`
loads numpy, scipy, pandas and scikit-learn only. It imports no torch, lightning or hydra.

```python
from manylatents.benchmarking import Representation, Target, run_benchmark
```

## A seam, not a host

manylatents ships the machinery, not benchmarks: no datasets, no curated task lists and no leaderboard in this package.
A benchmark plugs in through `BenchmarkSource`, a protocol for loading tasks and their inputs:

```python
from os import PathLike
from typing import Protocol
from manylatents.benchmarking import LoadedBenchmark

class BenchmarkSource(Protocol):
    name: str

    def load(self, path: str | PathLike[str]) -> LoadedBenchmark: ...
```

`LoadedBenchmark` contains `tasks`, `splits`, `producers`, `external` and `measures`.
`external` is a `ScoreTable` or None. `TableSource` implements the reference format described below.
An adapter for a specific benchmark lives with its user. manylatents never redistributes a benchmark's data.
Runs N' Poses (Škrinjar et al. 2025) is a public example of a structure benchmark whose predictions come from elsewhere.
This package supplies neither its adapter nor its data.

## Terms

| Term | Meaning |
|---|---|
| item | One unit that is predicted and scored, identified by an item id. |
| task | Truth associated with items, with a kind, role and optional groups and strata. |
| split | A shared assignment of items to training and testing. |
| producer | A component that returns predictions for a task and split. |
| prediction | A model's output for one item, such as a label, number or reference to an object. |
| scorer | A component that compares prediction with truth and owns any alignment between them. |
| score table | The table between scoring and statistics, with values, statuses and retained predictions. |
| stratum | An item label used to report a subset of a task separately. |
| suite | Tasks, producers, measures, splits and statistics options fixed before a run. |
| representation | A named array of n rows × d features. All representations have the same rows in the same order. |
| stage | `pre` is a representation before the embedding, such as the data or the input to the embedding step. `post` is an embedding. |
| target | A named vector of n values to predict, either `categorical` or `continuous`. |
| role | `signal` means the representation should let a reader predict the target, such as a cell type, condition or time. `nuisance` means it should not, such as a batch. |
| groups | An optional vector of n group ids, such as a sample or donor. Grouped folds keep a group on one side. |
| reader | A predictor fitted on the train rows of a representation, such as `baseline`, `knn` or `linear`. |
| measure | An item or set function that compares truth with prediction and declares its direction and optional chance level. |
| cell | One combination of producer, task, measure and stratum; for a reader, the producer identifies its representation and reader. |
| chance | The analytic value of the measure for a reader whose output does not depend on the truth. |
| null | The measured distribution of the measure when the target is permuted. |
| primary | The measure and reader or producers selected before the run for decisions on all items. Stratum rows are reported only. |

## Quick start

Run this example in a Python session:

```python
import numpy as np
import pandas as pd

from manylatents.benchmarking import Representation, Target, run_benchmark

rng = np.random.default_rng(0)
n_donors, per_donor = 20, 30                      # 600 rows
n = n_donors * per_donor
donor = np.repeat([f"donor{i:02d}" for i in range(n_donors)], per_donor)
batch = np.repeat(np.arange(n_donors) % 2, per_donor)   # constant within each donor
cell_type = rng.integers(0, 3, size=n)                  # varies within each donor

centers = rng.normal(scale=3.0, size=(3, 20))
X = centers[cell_type] + rng.normal(size=(n, 20))
X[:, :5] += 2.0 * batch[:, None]                  # a batch shift in five features
embedding = X[:, 5:] @ rng.normal(size=(15, 2))   # a 2-D map without the shifted features

result = run_benchmark(
    representations=[
        Representation("data", X, stage="pre"),
        Representation("embedding", embedding, stage="post", fit_scope="all_rows"),
    ],
    targets=[
        Target("cell_type", np.array(["T", "B", "NK"])[cell_type], kind="categorical",
               role="signal", groups=donor),
        Target("batch", np.array(["run1", "run2"])[batch], kind="categorical",
               role="nuisance", groups=donor),
    ],
)

rows = pd.DataFrame(result.rows)
primary = rows[rows["primary"]]
print(primary[["representation", "target", "value", "ci_low", "ci_high", "null_mean",
               "p_value", "decision"]].round(3).to_string(index=False))

paths = result.write("benchmark_out")   # results.csv, comparisons.csv, manifest.json
```

Output with numpy 2.2 and scikit-learn 1.8 follows. Other versions can differ slightly.

```text
representation    target  value  ci_low  ci_high  null_mean  p_value         decision
          data cell_type  1.000   1.000    1.000      0.328     0.01       above_null
          data     batch  0.948   0.921    0.971      0.442     0.01 not_below_margin
     embedding cell_type  0.820   0.790    0.851      0.331     0.01       above_null
     embedding     batch  0.475   0.408    0.536      0.424     0.21 not_below_margin
```

- The run gives 24 rows: 2 representations × 2 targets × 3 readers × 2 measures.
  It gives 28 comparisons: 12 `post_minus_pre` and 16 `reader_minus_baseline`.
- Only primary rows carry a decision. The others have `decision = "reported"`.
- Both representations let the `knn` reader predict `cell_type` well above its null: `above_null`.
- The `data` row of `batch` is `not_below_margin`: a reader predicts the batch with value 0.948.
- The `embedding` row of `batch` is near chance, but it is also `not_below_margin`.
  With 20 donors, the upper bound 0.536 exceeds the no-signal level 0.424 by more than `margin = 0.05`.
  The no-signal level is `min(null_mean, chance)`.
  The rule is strict so a nuisance target cannot pass because the data set is small.
  With 40 donors of 50 rows, the same construction gives `below_margin` for the embedding.
  That construction has 2,000 rows.
- `result.write(folder)` makes the folder and writes three files.

## The layers

```text
tasks + splits ──► producers ──► predictions ──► scorers ──► score table ──► statistics ──► rows, comparisons, manifest
                    (readers,                     (array      (the contract)  (pooling, bootstrap,
                     given files,                  measures,                   null, strata, decisions)
                     engine, tools)                tools)
```

The diagram includes future producers and scorers. The engine producer, tool producer and structure scorer are not
implemented in v0.1.

Tasks and splits define truth and the shared assignment. Their public names are `Task`, `Target`, `SplitPlan`,
`make_splits`, `holdout_split` and `external_split`. `BenchmarkSource`, `LoadedBenchmark` and `TableSource` load inputs.

Producers make predictions on those splits. Their public names are `Representation`, `Producer`, `Predictions`,
`SeedPredictions`, `ReaderProducer`, `GivenPredictions`, `LinearProbe`, `fit_linear_probe`, `LoadedProbe` and
`save_knn_reference`.

Scorers and measures turn predictions into values. Prediction measures live at `manylatents.metrics.prediction`.
The benchmarking package exports `ExternalMeasure`, `ExternalScores` and `SuccessRule` for values computed elsewhere.

The score table keeps the inputs needed for statistics. Its public names are `ScoreTable`, `score`, `SCORE_SCHEMA`
and `SCORE_FIELDS`.

Statistics use shared draws to compute intervals, the null and comparisons. Their public names are `Primary`,
`summarize` and `merge_scores`. `Suite` and `run_suite` compose these layers; `run_benchmark` composes the reader case.
`BenchmarkResult`, `ROW_SCHEMA`, `COMPARISON_SCHEMA`, `MANIFEST_SCHEMA`, `ROW_FIELDS`, `COMPARISON_FIELDS` and
`MODULE_VERSION` describe the outputs.

## Tasks and splits

`Task(name, item_ids, truth, kind, role="signal", source="provided", groups=None, strata=None)` defines a task.

| Field | Rule |
|---|---|
| `name` | Non-empty string. |
| `item_ids` | Non-empty iterable, converted to unique strings in item order. |
| `truth` | One value per item, or a mapping keyed by item id. Unknown mapping keys are refused. |
| `kind` | `categorical`, `continuous` or `object`. |
| `role`, `source` | `signal` or `nuisance`; `provided` or `derived`. |
| `groups` | Optional group ids in item order, with no missing ids. |
| `strata` | Optional labels in item order, with no missing labels; `all` is reserved. |

Categorical and continuous tasks normalize truth as `Target` does. Missing truth is removed by the split.
Object truth is a sequence of objects or a mapping with every item present; None is refused.
`Target.as_task(item_ids=None)` makes a row-aligned task. Without ids it uses string row numbers from `"0"`.

| Constructor | Split kind | Scored items |
|---|---|---|
| `make_splits(task, folds=5, seeds=(0,))` | `kfold`, `group_kfold` or `leave_one_group_out` | All kept items. |
| `holdout_split(task, test_items, seeds=(0,))` | `holdout` | The named test items that remain after missing truth is removed. |
| `group_holdout_split(task, test_groups, labels=None, seeds=(0,))` | `holdout` | The items of the named groups that remain after missing truth is removed. |
| `external_split(task, training_cutoff=None)` | `external` | All kept items, with seed 0 and no train items. |

`folds`, `seeds`, `labels`, `disjoint_groups` and `training_cutoff` are keyword-only.
`SplitPlan.train_items(seed, fold)` and `test_items(seed, fold)` return ids in task order.
`scored_items(seed)` returns all test ids in task order. For holdout, train assignments are -1 and test assignments are 0.
For external, all assignments are 0. `split_id` joins the per-seed assignment hashes with `|`.
An unavailable design has no assignments; asking it for items raises `ValueError`.

A holdout requires non-empty test ids, known to the task, and at least one train item before removing missing truth.
Holdout and external designs do not remove rare classes. They are unavailable with fewer than 3 scored groups when
groups are supplied, or with no scored rows. A non-object holdout is unavailable if no train rows remain.
Categorical scored truth must have at least 2 classes; continuous scored truth must not be constant.
The notes are `fewer than 3 groups (N)`, `no rows left`, `no train rows left`, `fewer than 2 classes (N)` and
`the target is constant`, with N replaced by the count.

An object task takes only holdout or external splits. For a task named `pose`, a fold request raises `ValueError`:

```text
task 'pose': an object task takes only a holdout or an external split
```
The caller still selects holdout test ids. `holdout_split(..., disjoint_groups=True)` refuses an
available holdout with groups on both sides and requires `task.groups`.
`group_holdout_split` holds out whole groups. `group_leakage(task, plan, labels=None)` reports the
sorted labels on both sides across every seed and test fold of any plan. It ignores dropped items
and returns `()` for external or unavailable plans. Import `group_holdout_split` and `group_leakage`
from `manylatents.benchmarking.splits`.

Both functions accept `labels=` as one label per task item in task order and default to `task.groups`.
Labels are converted to strings; absent labels, wrong lengths, None, NaN and empty strings are refused.
The rule of fewer than 3 scored groups still counts `task.groups`, not `labels`.
To hold out one label, pass its label vector through `labels=` on a task whose `groups` is None or
whose held-out items contain at least 3 scored task groups. Holding out one group from `task.groups`
alone remains unavailable with `fewer than 3 groups (1)`.

## Producers

`Producer` is the interface for making predictions:

```python
from typing import Protocol
from manylatents.benchmarking import Task, SplitPlan, Predictions

class Producer(Protocol):
    name: str
    stage: str | None
    refit: bool

    def produce(self, task: Task, split: SplitPlan) -> Predictions: ...
    def fingerprint(self) -> str: ...
    def row_fields(self, task: Task, predictions: Predictions | None = None) -> dict: ...
```

`Predictions` has `model`, `task`, `split_id`, `per_seed`, `error` and `meta`.
Each `SeedPredictions` has `seed`, `item_ids`, `folds`, `values`, `missing` and `fold_result`.
Values follow scored item order; `missing` is a boolean mask. Only `MeasurementUnavailable` becomes an error value.
Other exceptions propagate.

The built-in producers put `stage`, `refit`, `reader`, `row_fields`, `fingerprint`, `params_hash`, `module_version`,
`training_cutoff` and `seconds` in `Predictions.meta`. A loaded probe also records `training_split_id`.
A fingerprint identifies producer inputs; `params_hash` identifies parameters.

`ReaderProducer(representation, reader)` names its model `<representation>/<reader>` and can refit.
The reader is a built-in name, a `(name, factory)` pair or a resolved `ReaderSpec` from the internal reader module.
It uses out-of-fold predictions for folds. For holdout, `fit_predict_holdout` fits only on train items and predicts
only test items. A reader requires categorical or continuous truth and refuses an external split.

```python
GivenPredictions(name, predictions, *, stage=None, training_cutoff=None, target_seen=False, meta=None)
```

`GivenPredictions` cannot refit. It accepts an item-to-value mapping or a DataFrame with `item_id` and `prediction`.
An optional `task` column makes the frame task-specific. Duplicate predictions and unknown item ids are refused.
An absent item, None, NaN or an empty string marks a missing prediction. Non-finite continuous predictions are missing;
a continuous value that cannot convert to float raises. A categorical prediction outside the known classes is encoded
as an unseen class, not as missing. `target_seen` records whether the pipeline saw the target; `meta` adds row fields.

## Inputs

The constructors are `Representation(name, array, stage, fit_scope="unknown", target_seen_by_pipeline=frozenset(), meta={})`
and `Target(name, values, kind, role="signal", source="provided", groups=None)`. CSR means compressed sparse row storage.

| Representation field | Allowed values and default |
|---|---|
| `name` | Required non-empty string, unique among representations. |
| `array` | Required dense array-like or scipy sparse matrix of shape `(n, d)`, with at least one row and column. Real numeric or bool. float32 and float64 are kept. Every other numeric type (float16, integer and bool) becomes float64. Sparse input becomes CSR and stays sparse. Non-finite values raise `ValueError`. |
| `stage` | Required: `"pre"` or `"post"`. |
| `fit_scope` | `"all_rows"`, `"train_rows"`, `"external"` or `"unknown"`. Default `"unknown"`. Recorded only. |
| `target_seen_by_pipeline` | `True` means every target; a target name or a set of target names identifies specific targets. Default: none. An unknown target name raises `ValueError`. Primary rows for a target the pipeline saw are `descriptive`. |
| `meta` | Mapping of non-empty string keys to scalar bool, int, float, str or None values. Default empty. A NaN value becomes None. An infinite value raises `ValueError`. Keys become extra columns in each row of the representation. A key that is also a row field raises `ValueError`. |

| Target field | Allowed values and default |
|---|---|
| `name` | Required non-empty string, unique among targets. |
| `values` | Required vector of n values. |
| `kind` | Required: `"categorical"` or `"continuous"`. |
| `role` | `"signal"`, the default, or `"nuisance"`. |
| `source` | `"provided"`, the default, means the user's annotation. `"derived"` means computed from the same data, such as cluster labels. Primary rows for a derived target are `descriptive`. |
| `groups` | None, the default, or n group ids, such as donors or samples. |

- A missing value, such as None, NaN or an empty string, removes that row from that target only.
  Other targets keep the row. Counts appear in `n_rows_removed` and the manifest's `n_missing`.
- A missing group id raises `ValueError`.
- Every representation, target and groups vector must have the same row count and row order.
  A count mismatch raises `ValueError`. The caller must ensure the order matches.
- Categorical labels are compared as strings: `1` and `"1"` are one class.
  Group ids are also compared as strings.
- A non-numeric or infinite value in a continuous target raises `ValueError`.
- Integer arguments accept integer types, including numpy integers, but not bool.
  This applies to `folds`, each entry of `seeds`, `n_boot`, `n_permutations` and `max_rows`.

| `run_benchmark` argument | Default | Rule |
|---|---|---|
| `readers` | `("baseline", "knn", "linear")` | Non-empty sequence of built-in names, or mapping of names to factories. |
| `folds` | `5` | At least 2. |
| `seeds` | `(0,)` | Non-empty sequence of distinct integers from 0 to `2**32 - 1`. |
| `n_boot` | `1000` | 0 turns the interval off. Values 1 to 9 raise `ValueError`. Values 10 to 199 give `few_resamples`. |
| `n_permutations` | `99` | At least 0. 0 turns the null off. |
| `alpha` | `0.05` | Strictly between 0 and 1. |
| `margin` | `0.05` | Finite and at least 0. |
| `max_rows` | `50_000` | Positive integer, or None to keep every row. |
| `comparisons` | `("post_minus_pre", "reader_minus_baseline")` | Also accepts `model_minus_model`; duplicate names are used once. |

## Folds

These rules describe the fold splits used by `run_benchmark`.

A fold assignment specifies which rows are held out together while the reader trains on the rest. One assignment is made per
target and seed, from the rows that the target keeps. Every representation, reader and permutation of the null uses it. No
fold assignment reads the labels.

| Groups | Fold assignment |
|---|---|
| Given | Whole groups go to folds. The rule follows scikit-learn `GroupKFold`: largest group first, into the fold with the fewest rows. The seed breaks ties between groups of equal size. |
| None | `KFold(n_splits=folds, shuffle=True, random_state=seed)` for both target kinds. `fold_scheme = "kfold"`. It is not stratified. |

Rows of one group are never split between train and test. If there are fewer groups than requested folds, the fold count
becomes the group count. When the fold count equals the group count, `fold_scheme = "leave_one_group_out"`. Otherwise grouped
folds have `fold_scheme = "group_kfold"`. Fewer than 3 groups makes every cell of that target `unavailable`, with note `fewer
than 3 groups (N)`. Here N is the group count.

Label-free folds are needed because the null re-votes the `knn` reader on the same folds. Folds stratified on observed labels
are not stratified for a permuted target. The null would then measure another statistic, and the test would reject too often.
The pooled measure already handles a test fold that lacks a class, as described under Measures.

A categorical class with fewer rows than the fold count is removed, with or without groups. The manifest lists
`removed_classes` and `n_rows_rare`. Those rows count in `n_rows_removed`. Other unavailable cases are fewer than 2 classes
left, a constant continuous target, or fewer rows than folds without groups.

`split_id` is the first 12 hex digits of the SHA-256 of the fold vector (as int64). A row joins the split ids of its seeds
with `|`. The manifest records them per seed in `split_ids`.

An unreachable row is a categorical row whose class has no row in its training fold. All rows of that class are in the same
test fold, so no reader can predict that class for that row. `n_rows_unreachable` is the largest count over the seeds.
`unreachable_classes` is a JSON list of the classes with an unreachable row in some seed. Two examples: a class that occurs
in one group only, and a class whose groups all fall in one fold. A nuisance row with unreachable rows is `not_decidable`.
For a continuous target, `n_rows_unreachable` is None.

## Readers

These rules describe readers in `run_benchmark`.

The `knn` reader predicts from the k nearest neighbours in a representation.

| Reader | Categorical | Continuous |
|---|---|---|
| `baseline` | Most frequent class | Mean |
| `knn` | `KNeighborsClassifier(n_neighbors=15)` | `KNeighborsRegressor(n_neighbors=15)` |
| `linear` | `LogisticRegression(max_iter=1000)` | `Ridge(alpha=1.0)` |

The `knn` and `linear` readers use `StandardScaler` followed by the model. Both are fitted on the train rows of each fold.
For sparse input the scaler does not center: `with_mean=False`. The `baseline` reader has no scaler.

For each seed, k is `min(15, smallest train-fold size - 1)`, shared by every fold. The row records k in `reader_params`; with
several seeds it records the smallest k used. If k is below 1, the `knn` cells are `unavailable`. Sparse representations with
more than 1,000 features make `knn` unavailable: the note says to "use a reduced representation". The `linear` reader accepts
sparse input. No built-in reader densifies a sparse matrix.

If a training fold has one class, every reader predicts that class for the fold. Other readers skip the fit; `knn` still
computes neighbours for reuse by the null. The note counts these folds as `single_class_train_folds=N`. A linear fit that
does not converge is counted as `convergence_warning_folds=N`. The `knn` reader computes neighbours with scikit-learn
`NearestNeighbors` and votes. The vote equals `KNeighborsClassifier`; ties give the first class in sorted order.
`reader_params` is a JSON object with sorted keys.

Choose built-in readers with a sequence such as `readers=("knn",)`. To add a custom reader, use a mapping from names to
factories; None selects a built-in. A factory is `factory(kind, seed)` and returns a new object with `fit(X, y)` and
`predict(X)`. The kind is `"categorical"` or `"continuous"`; categorical readers receive integer class codes as y. A custom
reader cannot use a built-in name, gets no scaler from the module, and is never primary. Its `reader_params` is `{"factory":
"module.qualname"}`. For example, in the Python session from Quick start:

```python
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

def forest(kind, seed):
    if kind == "categorical":
        return RandomForestClassifier(n_estimators=100, random_state=seed)
    return RandomForestRegressor(n_estimators=100, random_state=seed)

forest_result = run_benchmark(
    representations=[Representation("data", X, stage="pre")],
    targets=[Target("cell_type", cell_type, kind="categorical", groups=donor)],
    readers={"baseline": None, "knn": None, "forest": forest},
)
```

## Measures

The documented home is `manylatents.metrics.prediction`. It re-exports the code from
`manylatents.benchmarking.measures` so that importing the benchmarking package loads no torch.
`Measure` declares `name`, `level`, `kinds`, `higher_is_better`, `fn`, `chance`, `aggregate` and `missing_value`.
The argument order is `(truth, prediction)` for an item and `(truths, predictions)` for a set.
`chance`, when present, takes the truths.

These four set measures are used by `run_benchmark`:

| Measure | Meaning | Kind | Chance | Primary |
|---|---|---|---|---|
| `balanced_accuracy` | Mean recall over classes present in the truth. | categorical | 1/K; K is the class count after rare-class removal. | Yes, with `knn`. |
| `macro_f1` | Mean class F1 over classes present in the truth; class F1 is twice true positives divided by the sum of true and predicted counts. | categorical | None. | No. |
| `spearman` | Correlation of ranks. | continuous | 0. | Yes, with `knn`. |
| `r2` | Coefficient of determination. | continuous | 0; values can be negative and are not clipped. | No. |

Each measure scores the pooled out-of-fold predictions once per seed. These predictions contain one prediction per row, from
the reader of the fold that held it out. The measure scores all rows together. It is not a mean over folds, because a
grouped test fold can lack classes. With several seeds, `value` is the mean over the seeds. A measure that cannot be computed
gives `status = "unavailable"` and a reason in `note`, never a number. For example, `spearman` is undefined when the truth
or the prediction is constant.

The primary pair is fixed before the run for each target kind, and only the primary row gets a decision. Why `knn`: it reads
the neighbourhoods of a representation, which is what a person sees in a map. Why `balanced_accuracy`: its chance level does
not depend on the reader. Why `spearman`: a time can have any scale, and its chance level is 0. For a nuisance target,
`higher_is_better` is false.

The registry also supplies item measures:

| Measure | Kind | Value | Direction |
|---|---|---|---|
| `absolute_error` | continuous | Absolute difference between truth and prediction. | Lower is better. |
| `squared_error` | continuous | Squared difference between truth and prediction. | Lower is better. |
| `correct` | categorical | 1.0 for equal codes, otherwise 0.0. | Higher is better. |

**Added set measures**

Import these functions and `EXTENDED_MEASURES` from `manylatents.benchmarking.measures`.
Resolve their registered names with `get_measure`. `EXTENDED_MEASURES` contains the five fixed
names below at import time. Call `top_k_concordance_measure(k)` to register `top_<k>_concordance`.
Repeated calls with the same `k` return the same `Measure` object. `MEASURES` stays the four
measures of `run_benchmark`; its defaults and primary pairs do not change.

| Name | Kind | Truth / prediction | Chance | Direction | Unavailable |
|---|---|---|---|---|---|
| `pearson` | continuous | floats / floats | 0 | Higher | Either constant |
| `auroc` | continuous | binary / score | 0.5 | Higher | Invalid binary truth |
| `average_precision` | continuous | binary / score | Positive rate | Higher | Invalid binary truth |
| `adjusted_rand_index` | categorical | codes / codes | 0 | Higher | One truth class |
| `normalized_mutual_information` | categorical | codes / codes | None | Higher | One truth class |
| `top_<k>_concordance` | continuous | evidence / evidence | (2K + 1) / (3n) | Higher | n < 2 |

`pearson` is the linear correlation, clipped to [-1, 1]. `auroc` is the area under the receiver
operating characteristic curve, computed from average ranks. `average_precision` is precision
weighted by increases in recall at distinct score thresholds. Binary truth uses 0.0 and 1.0;
larger prediction scores mean more positive. The positive rate is the share of truths equal to
1.0. Invalid binary truth means a value outside {0, 1} or only one class. Both cases raise
`MeasurementUnavailable`, so a suite can report an unavailable row and continue.

`adjusted_rand_index` measures agreement between two partitions with a correction for chance.
`normalized_mutual_information` divides mutual information by the arithmetic mean of the two
partition entropies. Codes are nonnegative integers. Their names are arbitrary; a predicted
cluster need not have the name of a truth class.

A bootstrap resample repeats items. A repeated item always shares both labels with its
copy. For `adjusted_rand_index` and `normalized_mutual_information`, this shifts the interval
above the value when agreement is near zero; the value can lie below `ci_low`.
Read a difference between two producers from the paired interval of a comparison, where
the shift mostly cancels.

For `average_precision` on a `nuisance` task, the chance level is the positive rate of the
scored items. That rate changes between resamples, so `ci_high` for a constant prediction
lies above the chance level. With few positives, a prediction without information can
therefore be `not_below_margin`.

`top_k_concordance` sums the intersections of the two top-j sets for j = 1 through K, then
divides by K(K + 1)/2. Here n is the item count, k is an integer of at least 1, and K = min(k, n).
Evidence means one numeric score per item, with larger scores ranked first. Truth ties follow
item order. Prediction ties are averaged over a uniformly random order within each tied
block. A constant prediction scores the chance level in the table. Equal top-K rankings
without prediction ties give 1.0. Under a random ranking the expected intersection at j is
j²/n, which gives the same chance level. Invalid k raises
`ValueError`. All six measures require nonempty vectors of equal length; continuous inputs
must be finite.

The existing statistics apply to these set measures:

- **Value:** score all scored items together once per seed, then average across seeds.
- **Interval:** use the task's paired bootstrap over rows or whole groups. Every resample must
  succeed. A resample with one truth class makes the interval unavailable for `auroc` and
  `average_precision`. The row keeps its value; `ci_low` and `ci_high` are `None`, and
  `interval_note` holds the reason.
- **Null:** only primary rows get a null. `GivenPredictions` uses `fixed_predictions`, which
  permutes truths and keeps predictions fixed. A live `ReaderProducer` uses `refit`.
- **Decision:** use the existing decision table. All six measures can be selected with
  `Primary` because all six are higher-is-better. A non-primary row is `reported`.

A ranking measure has kind `continuous` because a `categorical` task codes predictions as
classes. Store binary truth as 0.0 and 1.0 in a `continuous` task. A reader on that task is a
regressor, so its prediction is a score.

For `level="set"`, `aggregate` and `missing_value` must be None. For `level="item"`, `aggregate` must be `"mean"`.
`get_measure(name)` returns a registered measure; `register_measure(measure)` adds a new name and refuses an existing
name; `list_measures()` lists the names in sorted order. These names are available from the prediction-measures module.

A set measure needs predictions for every scored item. Missing predictions give `status="unavailable"` and
`note="no prediction for <k> items"`, with the count inserted. An item measure with `missing_value=None` uses only
items whose status is `ok`; its note includes `items_missing=<k>`, counted over seeds. A numeric `missing_value`
replaces non-ok item values during aggregation. Zero ok items give `MeasurementUnavailable("no scored items")`,
even with a numeric replacement. This applies to the value, each resample and each permutation.

`SuccessRule(name, all_of, missing_value=0.0)` defines success from `(measure, operator, threshold)` triples.
Operators are `<`, `<=`, `>` and `>=`; thresholds must be finite. `ScoreTable.with_success(rule)` returns a new table
with a higher-is-better item measure. All conditions must hold for 1.0; otherwise the value is 0.0.
A missing or non-ok input makes the item missing. The default `missing_value = 0.0` counts it as failure in the mean,
subject to the zero-ok-items rule. The resulting measure has `fn=None`, so its null follows the external-scorer rule.

A lower-is-better measure is never a primary. `summarize` raises `ValueError` with this text, replacing `<name>`:

```text
primary measure <name> is lower-is-better; v0.1 decides only on higher-is-better measures (use a success rule)
```

### Measures within groups

`Measure.within` selects the task keys passed to a set measure's function.
Its default, `None`, calls `fn(truths, predictions)` as before. With `"groups"` or `"strata"`,
the call is `fn(truths, predictions, keys)`. The keys are a one-dimensional object array
aligned with the scored items, drawn from `Task.groups` or `Task.strata`.
Only a set measure with a function can use this setting.

`per_group(base, by="groups", name=None)` computes a base set measure within each distinct
key, then averages the values weighted by the number of rows for each key.
Equal sizes give the plain mean over keys. The base can be a registered name or a `Measure`;
it must have a function and `within=None`. Import `per_group` from
`manylatents.benchmarking.measures`:

```python
from manylatents.benchmarking.measures import per_group

# Each group contains the responses to one perturbation.
perturbation_correlation = per_group("pearson")

# In a crossed design, each item is a cell-feature pair.
# Task.groups identifies cells; Task.strata identifies features.
feature_correlation = per_group("pearson", by="strata")
```

The first example computes Pearson correlation within each perturbation and averages those
values by perturbation size. A crossed design has items that belong to both a group and a
stratum. The second example computes Pearson correlation across cells within each feature.
It averages the feature values by feature size. The same construction with
`per_group("r2", by="strata")` computes the coefficient of determination within each stratum.

The default names are `pearson_per_group` and `pearson_per_stratum` in these examples.
The factory registers each measure in `EXTENDED_MEASURES`. Repeating the same base name,
`by`, and name returns the same object; a name with another definition raises `ValueError`.
Direction and kinds come from the base. A continuous base retains its chance function,
evaluated on the pooled truth; other kinds have no chance level.
Default factory names resolve on demand when `ScoreTable.read` restores a stored measure.
A custom `name=` of `per_group` still needs the factory call in the reading process.
Stored descriptions add `within` only for measures that use it.

The interval uses the task's bootstrap, which samples whole groups when groups are present.
For `by="groups"`, drawing a group twice repeats its rows, preserves its value, and doubles
its weight. For unequal group sizes, the weight includes both group size and draw count.
For `by="strata"` in a crossed design, each stratum's measure is computed again on the rows
of the drawn groups. Without task groups, the bootstrap samples rows.

The null is the distribution of values after permuting the truths. For a primary measure
with `by="strata"`, each truth stays in its stratum. A complete crossing has exactly one row
for every pair of a group and a stratum over the rows of the plan.

| Task | `null_unit` | What is permuted |
|---|---|---|
| Strata without groups | `within_strata` | Truths independently within each stratum. |
| Strata and groups in a complete crossing | `groups_within_strata` | Whole groups, with one shared permutation of the groups across all strata. |
| Strata and groups without a complete crossing | None | No null; `null_note` is `null unavailable: groups and strata are not completely crossed`, and the decision is `not_decidable`. |

This null tests the association between prediction and truth across the items inside a
stratum; with crossed groups, it tests that association across the groups. Moving whole
groups together preserves what the strata of one group share. A holdout uses the scored
rows for fixed predictions and all kept rows for a refit. Missing truths can break the
complete crossing and make the null unavailable while the row keeps its value.

Without task groups, the `within_strata` null treats the items of different strata as
independent. When items of different strata share a unit, such as one cell measured on several
features, give that unit as the task groups. Otherwise the null is too narrow, and a
prediction without information is called `above_null` too often.

The null of a `by="groups"` measure is unchanged. When truth varies within a task group,
it permutes truths inside each group and tests the association inside a group. If truth is
constant within every group, it permutes whole groups; without groups, it permutes rows.
Group and stratum keys stay fixed.

A constant prediction inside a group makes correlation undefined there. The whole measure
is then unavailable, with the number of affected groups and the first reason in the note.
A baseline that predicts one constant per group has no value under such a correlation
measure. Missing task groups or strata also give an unavailable row with a note naming the
required keys.

With `by_stratum=True`, `summarize` also computes one row per stratum. For `within="strata"`,
each such row equals the base measure on that stratum, subject to the usual minimum size.
Pass `by_stratum=False` when there are many strata. `run_benchmark` does not use these measures.

## The score table

`score(task, split, predictions, measures)` returns a `ScoreTable`. `predictions` is a sequence of `Predictions`;
`measures` contains registered names or `Measure` objects. Task and split identities must match.
Model and measure names must be unique. Measures that do not support the task kind are skipped.

`SCORE_SCHEMA` is `manylatents.benchmarking/score@1`. `SCORE_FIELDS` has these fields in order:

| Fields | Contents |
|---|---|
| `task`, `split_id`, `seed`, `fold` | Task and assignment identity. |
| `model` | Producer name. |
| `item_id`, `group`, `stratum` | Item identity and optional labels. |
| `measure`, `level` | Measure name and `item` or `set`. |
| `value`, `status`, `note` | Value, availability and reason. |

Item measures have one row per scored item and seed. Set measures have one placeholder per seed, with no item,
fold or value; statistics compute the value from predictions and truths. A successful placeholder has status `ok`.
The table also keeps `tasks`, `splits`, `predictions`, `producers`, `measures` and `protocol_id`.
`score()` leaves `producers` empty; `run_suite` attaches its live producers for refitting.

`protocol_id` is a 12-character hash of task identities, item ids, truths, groups, strata, split kinds, assignment
hashes, training cutoffs and requested measure names. It excludes producers and statistics options.

`ScoreTable.write(folder)` makes the folder and writes four files:

| File | Contents |
|---|---|
| `scores.csv` | The score rows in `SCORE_FIELDS` order. |
| `predictions.csv` | Predictions, missing flags and assignment fields. |
| `tasks.json` | Schema, protocol, tasks with truths, splits, measure definitions and producer metadata. |
| `neighbors.npz` | Integer neighbour arrays needed to re-vote saved kNN predictions, without pickle. |

A written score table holds target values. Object truths and predictions are stored as strings.
`ScoreTable.read(folder)` checks the schema, protocol and assignment hashes and restores predictions and neighbours.
It returns no live producers. Default factory names resolve on demand with matching definitions.
Other non-external measures must be registered before reading; a custom `name=` of `per_group`
still needs its factory call in the reading process.
Unlike the three summary files from `result.write`, the score files contain truths. When a result has an attached
score table, `result.write` also writes these files under `scores/`.

## The reference table format

`TableSource(kinds, scores_path=None, external_measures=(), name="table")` reads one CSV.
Arguments after `kinds` are keyword-only. `kinds` maps every task name in the file to `categorical`, `continuous`
or `object`; kinds are not inferred. All seven columns below are required:

```csv
task,item_id,truth,model,prediction,group,stratum
task1,item01,A,model1,A,,
task1,item02,B,model1,A,,
task1,item03,A,model1,A,,
task1,item04,B,model1,B,,
```

Task names and item ids must be non-empty. Repeated items must have identical truth, group and stratum values.
An empty model adds truth without a prediction. An empty prediction is missing. A `(task, item_id, model)` prediction
must be unique. Group and stratum columns may be entirely empty per task; if any item has a label, every item must.
Rows load in sorted task, item and model order. Object truth and prediction can be paths; no structure file is opened.
The source creates external splits and one `GivenPredictions` producer per model. A model that is in several
tasks is one producer, and its predictions stay with their task. For a task without that model, every
prediction is missing.

The optional external scores CSV has these six required columns:

```csv
task,item_id,model,measure,value,status
task1,item01,model1,quality,0.9,ok
task1,item02,model1,quality,0.4,ok
task1,item03,model1,quality,,failed
task1,item04,model1,quality,0.8,ok
```

`ExternalMeasure("quality", higher_is_better=True, missing_value=None)` declares an external item measure.
It has `fn=None`, supports all task kinds and aggregates by mean.
`ExternalScores.read(source, task=task, split=split, measures=measures)` accepts a CSV path or DataFrame.
It ignores rows for other tasks. Unknown item ids, unknown measures and duplicate item/model/measure rows are refused.
Model and status must be non-empty. Status `ok` requires a finite value; any other status requires an empty value.
An optional `note` is retained for non-ok rows; otherwise the note is `external status <status>`.
Missing entries become `status="missing"` with `note="no value in the external table"`.

To load both files, pass `scores_path` and non-empty `external_measures` together to `TableSource`.
Its `load(path)` returns `LoadedBenchmark`; the external table is in `external`.

## Statistics

See [Measures within groups](#measures-within-groups) for values computed within task keys.

`summarize` turns a score table into a `BenchmarkResult`:

```python
summarize(table, *, primary, n_boot=1000, n_permutations=99, alpha=0.05, margin=0.05,
          by_stratum=True,
          comparisons=("post_minus_pre", "model_minus_baseline", "model_minus_model"),
          baseline=None)
```

`Primary(measure, reader=None, producers=None)` selects the primary. `measure` is a name or a mapping from task kind
to name. Select a reader or a tuple of producer names, never both. With neither, every producer is selected.
Only `stratum="all"` can be primary. `by_stratum=True` also reports each supplied stratum in sorted label order.
A stratum with fewer than 10 scored items is unavailable, with note `fewer than 10 items in the stratum (N)`.

The bootstrap resamples the whole task's scored items. Each stratum uses only its items from that same draw, retaining
repetitions. It does not get a separate bootstrap. An empty stratum in any draw makes its interval unavailable.
For holdout and external splits, bootstrap indices refer to scored items, not the full task.
Group codes are re-encoded to 0 through G-1 in that space. `n_groups` and chance use the scored items.
The refit permutation plan uses all kept rows, including holdout train rows, then selects the scored positions.
The fixed-predictions permutation plan uses scored items only. Object truths have no permutation plan in v0.1.

| `null_kind` | Procedure |
|---|---|
| `refit` | Refit a live producer on permuted truths, or re-vote saved kNN neighbours. |
| `fixed_predictions` | Keep predictions fixed, permute truths and recompute the measure. |
| None | Non-primary rows, or item measures with `fn=None`. |

Given predictions and loaded probes use `fixed_predictions`. A saved table retains the kNN refit null.
Without a live producer, a non-kNN reader uses `fixed_predictions`.
External item values cannot be recomputed on permuted truths. With permutations enabled, their note is
`null unavailable: item values come from an external scorer`. Their primary is `not_decidable` unless the descriptive
rule applies first. Their comparisons still report paired intervals. With permutations off, the note is `null_off`.

| Comparison | Pairing and skip rule |
|---|---|
| `post_minus_pre` | Each post reader cell minus each pre cell with the same task, reader and measure; skip absent cells. |
| `reader_minus_baseline` | Other readers minus `baseline` on the same representation, task and measure; skip if absent. |
| `model_minus_baseline` | Producers minus the producer named by `baseline`, for matching task, measure and stratum. |
| `model_minus_model` | Each pair in producer order, for matching task, measure and stratum; stages must match. |

Two reader producers in `model_minus_model` must also have the same reader. Missing partner rows are skipped.
Unavailable partner rows produce an unavailable comparison. The two reader comparison kinds use `stratum="all"`;
the two model comparison kinds also pair matching strata.
`summarize` skips `model_minus_baseline` with `baseline=None` only for its exact default comparison tuple.
An explicit nondefault request containing it raises `ValueError("model_minus_baseline needs a baseline")`.
An unknown baseline name is refused. `run_benchmark` defaults to `post_minus_pre` and `reader_minus_baseline`;
it accepts `model_minus_model` too, but not `model_minus_baseline`.

`merge_scores({label: table, ...})` merges jobs in mapping order. It checks task names first, then `split_id`, then
`protocol_id`, and refuses differences. It prefixes post producer and representation names with `<label>:`.
Other producers, including shared pre producers, are kept once only if predictions and saved neighbours agree.
Different shared predictions and name collisions are refused. The merged table has no live producers.
`summarize` also refuses prediction split ids that differ from their task's split and multiple protocol ids.

## Suites

`Suite` fixes the run definition:

| Field | Contents |
|---|---|
| `name` | Suite name. |
| `tasks` | Tasks with unique names. |
| `producers` | Producers with unique names, in execution order. |
| `measures` | Registered names or `Measure` objects, with unique names. |
| `primary` | A `Primary` selection. |
| `splits` | None, one shared specification, or specifications keyed by task name. |
| `options` | Statistics options, default empty. |

Split specifications use `kind="kfold"`, `"holdout"` or `"external"`.
The default is kfold with 5 folds and seed 0. Holdout needs `test_items`; external accepts `training_cutoff`.
Grouped fold kinds are chosen by `make_splits`, not supplied as suite specification kinds.
Options are `n_boot`, `n_permutations`, `alpha`, `margin`, `by_stratum`, `comparisons` and `baseline`.
Unknown options and lower-is-better primaries are refused.

`digest()` hashes the name, tasks, producer names and fingerprints, measure names, primary, split specifications and
options. It is a 12-character digest of the full suite definition. Measure callables themselves are not hashed.
`protocol_digest()` hashes tasks, generated splits and measure names, excluding producers and statistics options.

`run_suite(suite, external=None)` produces predictions, scores them and calls `summarize`; `external` is keyword-only.
It can add an external score table, or use one without producers. External task names and split ids must match the suite;
combining tables also applies the protocol and duplicate checks of `ScoreTable.concat`.
The result retains its score table and adds `manifest["suite"] = {"name": suite.name, "digest": suite.digest()}`.

## Trained and pretrained models

`fit_scope` records where the representation was fitted. The caller supplies it; it does not change training.

| Case | `post` | `pre` | Declared `fit_scope` |
|---|---|---|---|
| A `LatentModule` fitted on all rows | Its output. | Numeric `dataset.data`. | `all_rows` |
| A Lightning model trained on the train split | `encode()` of test rows. | Numeric data of those same rows. | `train_rows` |
| A pretrained encoder | Its embeddings, with one representation per layer. | A named numeric baseline, or none. | `external` |

`evaluate()` defaults to `fit_scope="unknown"`; it does not infer the values in the table.
Automatic pre data must be a two-dimensional NumPy array of bool, integer or real floating values, or a sparse matrix.
Tensors are converted first. Sequences or strings give post only. A named pre mapping replaces automatic pre data.
A mapping of layer names to arrays as `embeddings` creates one post representation per layer.

Set `benchmark={"fit_scope": "external", "training_cutoff": "2024-01"}` to record a cutoff on post representations.
For a primary with external fit scope and no cutoff in either prediction metadata or the split, the note is:

```text
external model without a training cutoff: it may have seen the evaluated items
```

## Saved probes

`fit_linear_probe(representation, task, split, seed=None, fold=0)` fits on the selected train items only.
`seed` and `fold` are keyword-only; None selects the first split seed. External splits and object tasks are refused.
The result is a `LinearProbe`. `LinearProbe.save(path)` writes `<path>.npz` and `<path>.json`, with no pickle.
The archive contains `scale`, `coef`, `intercept` and, when centering, `mean`.

| JSON fields | Contents |
|---|---|
| `format`, `module_version` | `manylatents.benchmarking/probe@1` and the module version. |
| `task`, `split_id`, `seed`, `fold` | Training task and assignment. |
| `fingerprint`, `content_hash`, `dim` | Representation structure hash, content hash and feature count. |
| `model`, `layer`, `pooling` | Values from representation metadata, or None. |
| `measures` | The built-in set-measure names for the task kind. |
| `kind`, `with_mean`, `classes` | Prediction kind, centering flag and class labels, or None for continuous truth. |

`LinearProbe.load(path)` reads the archive with `allow_pickle=False`.
`LoadedProbe(path, representation, name=None)` applies it as a producer; `name` is keyword-only.
It requires an external split, aligned rows and the saved task kind. Its null is `fixed_predictions`.
The constructor checks dimension. For a representation named `new` with 4 columns and a probe fitted on 5, it raises:

```text
representation 'new' has dim 4; the probe was fitted on dim 5
```

`save_knn_reference(path, representation=representation, split=split, seed=0, fold=0, n_neighbors=15)` writes one
JSON file at exactly `path`. `seed` is required; all arguments after `path` are keyword-only.
Its fields are `format`, `task`, `fingerprint`, `content_hash`, `dim`, `split_id`, `seed`, `fold`, `train_items` and
`n_neighbors`. The format is `manylatents.benchmarking/knn_reference@1`. It stores no feature or target values.
There is no kNN probe loader in v0.1.

## Intervals and comparisons

These rules describe the reader composition in `run_benchmark`.

A bootstrap estimates an interval by repeatedly sampling the observed units with replacement. One bootstrap per target draws
`n_boot` resamples from the first seed and the target name. Every cell of the target uses these resamples, so differences
between cells are paired. With groups, a resample draws whole groups and takes all their rows. Without groups, it draws rows.

For each resample, the measure scores the resampled rows of the pooled out-of-fold predictions. The statistic is the mean of
these measures over seeds. Readers are not refitted, so the interval holds them fixed and leaves out training variance.
`ci_low` and `ci_high` are the 2.5th and 97.5th percentiles of the resamples. `se` is their standard deviation with `ddof=1`,
which uses the sample count minus one as divisor.

`interval_note` joins applicable notes with `; ` in this order:

| Note | Condition |
|---|---|
| `few_groups` | Fewer than 10 groups. |
| `few_resamples` | `0 < n_boot < 200`. |
| `interval_off` | `n_boot = 0`. |
| `unavailable: <reason>` | A resample cannot be measured. |

Every resample must succeed. If one fails, `ci_low`, `ci_high` and `se` are None. For example, a continuous target constant
within each group usually has no interval with 5 groups or fewer. A resample that draws the same group every time has
constant truth. The note then includes "spearman is undefined when the truth or the prediction is constant". The primary row
is `not_decidable`, even if the null can be computed. Four groups with distinct target values have 24 arrangements, giving an
exact null with 23 scored permutations.

Each comparison has `difference = value_a - value_b`. Its paired interval uses percentiles of resample a minus resample b.

| Comparison | Rows compared | Requirement |
|---|---|---|
| `post_minus_pre` | Each `post` minus each `pre`, per target, reader and measure. | At least one representation of each stage. |
| `reader_minus_baseline` | Each other reader minus `baseline`, per representation, target and measure. | `baseline` among the readers. |

Read `post_minus_pre` as what a `knn` or `linear` reader can still get from the embedding compared with the data. It does not
measure "what the embedding kept". For a nuisance target, a negative difference is the good direction: `higher_is_better` is
false. In Quick start, `knn` with `balanced_accuracy` for `cell_type` gives −0.180 and interval [−0.210, −0.149].

`reader_minus_baseline` is biased in favour of the reader. In v0.1 the `baseline` reader is fitted on the train rows of
each fold, as the other readers are. Its prediction is the most frequent class or the mean of those train rows. When a test
fold holds more rows of a class or higher values, its train rows hold fewer, so the prediction moves opposite to the
held-out truth. On data without signal, `baseline` is therefore below chance: `spearman` below 0 and `balanced_accuracy`
below 1/K. A reader then shows a gain over `baseline` on pure noise. The bias is largest with groups and a target that is
constant within groups. For example, with 12 groups in two classes and noise data, the `baseline` balanced accuracy is about
0.3, not 0.5. With 400 rows, a continuous target and no groups, the `baseline` spearman is about −0.09. Do not read
`reader_minus_baseline` as a test against no signal. The decision of a primary row uses the null, not `baseline`, so the
bias does not change it.

`cell_id` is the first 12 hex digits of the SHA-256 of the representation, target, reader and measure names. A comparison identifies
its rows with `cell_id_a` and `cell_id_b`. Its `pair_id` hashes the comparison kind and those two cell ids. `descriptive_a`
and `descriptive_b` flag rows whose pipeline saw the target or whose target is derived. A difference against a descriptive
row is not a fair difference, such as a supervised embedding against the data. A comparison is `ok` only when both rows are
`ok`. Otherwise `note` says which side is unavailable and why. In the Python session from Quick start, read the primary
comparisons with:

```python
comparisons = pd.DataFrame(result.comparisons)
print(comparisons[
    (comparisons["comparison"] == "post_minus_pre") & comparisons["primary"]
])
```

### Scores scaled between a baseline and a ceiling

`scaled_scores` expresses each producer's value relative to two named producers in a score table.
The baseline producer defines 0. The ceiling producer defines 1 and must have a strictly better
value in the direction of the measure. For each task and stratum, the formula is:

```text
scaled = (value - baseline_value) / (ceiling_value - baseline_value)
```

The scaled score is always higher-is-better, including for a distance or loss where lower values
are better. Values are not clipped to the range from 0 to 1. For example, mean distances of 10 for
`control`, 2 for `replicate`, and 6 for `model` give a scaled score of 0.5 for `model`.
For a table containing the external measure `wasserstein_distance`, use:

```python
from manylatents.benchmarking.scaled import scaled_scores

scaled = scaled_scores(
    table, measure="wasserstein_distance", baseline="control", ceiling="replicate",
    n_boot=1000,
)
```

The function accepts set measures, item measures, and external measures. It returns one dict per
producer and task, including the baseline and ceiling. Set `by_stratum=True` to also return each
stratum with its own baseline and ceiling values.

The interval uses the same paired bootstrap draws as `summarize`. Each draw applies the formula
to the three resampled values. The interval endpoints are the 2.5th and 97.5th percentiles;
`se` is the sample standard deviation. Available intervals for the baseline and ceiling have
zero width. With `n_boot=0`, the interval fields are `None` and the note is `interval_off`.
Otherwise, `n_boot` must be at least 10.

A scaled score has `status="unavailable"` and `scaled=None` in three cases:

- The task or stratum has no row for the baseline or ceiling. The note names the missing row.
- The producer, baseline, or ceiling row is unavailable. The note names the role and its reason.
- The ceiling is not strictly better than the baseline. The note is
  `the ceiling is not better than the baseline`.

A missing bootstrap vector leaves the scaled score available but the interval fields `None`.
If any resampled denominator is zero or has the opposite sign to the observed denominator,
the interval fields are also `None`. The note reports
`interval unavailable: the denominator changes sign or is zero in <k> of <n> resamples`.
The scaled score stays available.

This function gives an interval and no null and no decision. When an interval is available,
`ci_low > 0` places the producer above the baseline on the scaled score. Each returned dict is
separate from the result table; it is not a row of that table. Unknown measure or producer names,
equal baseline and ceiling names, and invalid bootstrap counts raise `ValueError`.

## The null and the decision

The reader procedure below is the default used by `run_benchmark`.

The null is measured only for the primary row of each representation and target. It uses `n_permutations` permutations, with
default 99; 0 gives `null_note = "null_off"`. The `knn` neighbours of each fold do not depend on labels. Each permutation
re-votes fixed neighbours with permuted labels and scores against those labels. This equals a refit and costs one vote, not
one fit per fold. One permutation plan is drawn per target from the first seed and the target name. Every representation
shares it.

| Case | `null_unit` | What is permuted |
|---|---|---|
| No groups | `rows` | Values over the rows. |
| Groups, target constant within every group | `groups` | Group values over the groups. |
| Groups, target not constant within some group | `within_groups` | Values within each group. |
| Strata without groups; only for a primary measure within strata | `within_strata` | Values independently within each stratum. |
| Completely crossed groups and strata; only for a primary measure within strata | `groups_within_strata` | Whole groups with one shared permutation across all strata. |

The two units for a primary measure within strata override the task's usual unit in
`summarize`. Without a complete crossing, groups and strata give no null for that measure;
the row keeps its value and gets `not_decidable`. Other primary measures keep the units above.

With the `groups` unit and unequal group sizes, a permutation changes the class counts by rows. This is acceptable for `balanced_accuracy`
and gives `null_note = "group_sizes_unequal"`. A `within_groups` null tests only the association inside each group. It keeps
the link between group and target, so `null_mean` can rise toward `value`. The nuisance rule below accounts for this. A
signal target mostly constant within groups can give `not_above_null` even with strong signal. That direction is
conservative.

When the distinct arrangement count is at most `n_permutations`, the plan is exact: `exact = true`. Every arrangement other
than the observed one is scored once. The row's `n_permutations` is the arrangement count minus 1. Otherwise the plan draws
`n_permutations` random arrangements and records `exact = false`. One arrangement gives no null: `null_note = "null
unavailable: the target has only one arrangement"`.
For `groups_within_strata`, exact enumeration requires the factorial of the group count to
be at most `n_permutations`; duplicates and the observed vector are omitted. Otherwise it
draws `n_permutations` random permutations of the groups. Equal groups give only one
arrangement and no null.

The one-sided p-value is `p = (b + 1) / (m + 1)`. Here m is the number of scored permutations; b counts statistics at least
as large as the observed value. Ties within `1e-12` count. `null_mean` is the null mean; `null_sd` is its standard deviation
with `ddof=1`. For one scored permutation, `null_sd` is None. `null_quantile` is the 95th percentile for both roles.

`min_attainable_p` is `1 / (m + 1)` for a random plan. For an exact plan, it is the share of all arrangements that tie the
best statistic within `1e-12`. This includes the observed arrangement and can exceed `1 / (m + 1)`. For example, six groups
in two classes of three have 20 arrangements. Balanced accuracy does not change when class labels are swapped, so the best
arrangement ties its swap. Thus `min_attainable_p = 2/20 = 0.1`, giving `not_decidable` at `alpha = 0.05`.

The first applicable rule determines the decision:

| Order | Rule | Decision |
|---|---|---|
| 1 | Row is not primary. | `reported` |
| 2 | The pipeline of the representation saw the target, or the target is `derived`. | `descriptive` |
| 3 | Row is unavailable, or lacks `p_value`, `min_attainable_p`, `ci_high` or `null_mean`. This includes an off or unavailable null or interval. | `not_decidable` |
| 4 | `min_attainable_p > alpha`. | `not_decidable` |
| 5 | Nuisance and `n_rows_unreachable > 0`. | `not_decidable` |
| 6 | Nuisance and either `few_groups` or `few_resamples`. | `not_decidable` |
| 7 | Signal. | `above_null` if p ≤ `alpha`, otherwise `not_above_null`. |
| 8 | Nuisance. | `below_margin` if `ci_high - min(null_mean, chance) < margin`, otherwise `not_below_margin`. |

A signal row keeps rule 7 with unreachable rows, few groups or few resamples. Its decision uses the p-value and only loses
power with unreachable rows. It still needs an interval under rule 3.

The nuisance bound is always `ci_high`, the 97.5th percentile: a one-sided 97.5% upper bound. Changing `alpha` affects a
nuisance decision only through rule 4. The no-signal level is `min(null_mean, chance)`, or `null_mean` if chance is None. The
lower value is the stricter reference. Chance holds the reference down when a `within_groups` null raises `null_mean` toward
`value`. A grouped null below chance is used as it is.

Rules 5 and 6 prevent a nuisance target from passing because the data set is small. An unreachable class cannot be predicted
in the observed value or any group permutation. Then value and `null_mean` fall together, which could make the margin pass by
construction. With fewer than 10 groups or 200 resamples, the upper bound is too low too often.

`alpha`, default 0.05, is the one-sided level of the signal test. `margin`, default 0.05, is in the units of the measure: a
batch reader may be at most 5 points of balanced accuracy above its no-signal level. The nuisance rule requires `ci_high`
to be less than `margin` above the no-signal level (a strict inequality). Every primary row records both arguments.

## Wiring

### evaluate() with targets

Continue the Quick start session:

```python
from types import SimpleNamespace
from manylatents.evaluate import evaluate
from manylatents.benchmarking import Target
dataset = SimpleNamespace(data=X)
target = Target("cell_type", cell_type, kind="categorical", groups=donor)
scores = evaluate(
    embedding, dataset=dataset, metrics=None, targets=target,
    benchmark={"folds": 5, "n_boot": 100, "n_permutations": 19},
)
result = scores["benchmark"]
```

- The benchmark receives the embedding first as `"embedding"` with stage `"post"`.
  If `dataset.data` is a numeric matrix, it follows as `"data"` with stage `"pre"`.
- `targets` accepts one `Target`, a list or tuple of `Target` objects in order,
  or a list or tuple that also contains target specifications as mappings, or exactly `"labels"`.
  The latter reads `dataset.get_labels()` and creates a
  categorical signal target named `"labels"`. Missing labels raise `ValueError`.
  Tensor labels and data are detached and converted to NumPy.
- `benchmark` accepts `None` or a mapping with only `readers`, `folds`, `seeds`,
  `n_boot`, `n_permutations`, `alpha`, `margin`, `max_rows`, `pre`, `fit_scope` and `training_cutoff`. Only supplied
  run options are passed to `run_benchmark`; omitted keys use its defaults.
  The last three keys control representations. Unknown keys
  raise `ValueError`. A benchmark mapping, even an empty one, requires targets.
- The metric dictionary gains only `"benchmark"`, containing the `BenchmarkResult`.
  With `metrics=None` or `[]`, this is the only key. Neither parameter reaches metrics.
  Without either parameter, metric behavior and return values are unchanged.
- Sampling after fitting aligns embeddings and data. Labels come from the original
  dataset; full-length target values and groups use the same sampled indices.
  This also applies with `metrics=None`. Invalid target types or row counts raise
  before `run_benchmark` is called.

A target specification has these keys:

| Key | Rule |
|---|---|
| `from` | Required: `labels`, `attr:<name>` or `metadata.<column>`. |
| `name` | Optional; defaults to `labels`, the attribute name or the column name. |
| `kind` | Required, as for `Target`. |
| `role`, `source` | As for `Target`, default `signal` and `provided`. |
| `groups` | Optional source string in the same forms as `from`. |

`labels` calls `dataset.get_labels()`. `attr:<name>` reads an attribute.
`metadata.<column>` requires `dataset.metadata` to be a pandas DataFrame. Missing sources raise `ValueError` naming the
source. Tensors and pandas objects become NumPy arrays. Values are read before sampling.
Unknown specification keys are refused. A specification must be inside a list or tuple, not passed alone.

`pre=None` uses numeric dataset data, `pre=False` omits it, and a mapping supplies named pre arrays instead.
`fit_scope` sets every post representation's fit scope. `training_cutoff` goes in their metadata.
A non-empty mapping as `embeddings` requires targets and `metrics=None`.
When `pre=None` takes the dataset data, the layer name `"data"` is reserved and raises `ValueError`.
A mapping refuses `metrics=[]` and any non-None `sampling`, including an empty mapping.
With two or more layers, `evaluate()` adds `model_minus_model` to the two reader comparison kinds.
`comparisons` is not an accepted `benchmark` mapping key.

### Python and command-line runs

`api.run(targets=..., benchmark=...)` forwards both arguments to `run_experiment`, never to the algorithm.
`benchmark` is a mapping, not a config-group name. A `DictConfig` becomes a plain container.
`run_experiment` removes the benchmark from metric scores and stores it at `results["benchmark"]`.
With no metrics, `results["scores"]` remains empty. In split mode, evaluation uses the test dataset.

On the laptop, from the repository root, select the config group with:

```sh
.venv/bin/python -m manylatents.main benchmark=default
```

`manylatents/configs/benchmark/default.yaml` has this node shape:

```yaml
targets:
  - {from: labels, kind: categorical, role: signal}
options: {folds: 5, n_permutations: 99}
```

`_instantiate_benchmark` requires a non-empty `targets` list and a dictionary for `options`.
Missing or None options become an empty dictionary. Only `targets` and `options` are accepted at this level.
Groups belong in each target specification. With no benchmark node, both arguments are None.
A benchmark mapping without targets is refused, even if the mapping is empty.

### Multiple jobs

The score-table pattern is to write each job's table under `benchmark/scores/`, read the tables, call `merge_scores`,
and then call `summarize` with the same primary and statistics options. For example, in a Python session on the laptop,
with score tables already written by two jobs:

```python
from manylatents.benchmarking import ScoreTable, Primary, merge_scores, summarize

table = merge_scores({
    "job1": ScoreTable.read("job1/benchmark/scores"),
    "job2": ScoreTable.read("job2/benchmark/scores"),
})
merged = summarize(
    table, primary=Primary({"categorical": "balanced_accuracy", "continuous": "spearman"}, reader="knn"),
    comparisons=("post_minus_pre", "reader_minus_baseline"),
)
```

`main` calls `result["benchmark"].write(<Hydra output directory>/"benchmark")` when Hydra has a runtime output
directory. Without initialized Hydra, it skips writing. `BenchmarkResult.write` writes `scores/` only when `scores`
is attached. `summarize` and `run_suite` attach it; the current `run_benchmark` return leaves `scores=None`.
Thus `evaluate`, `api.run` and `main` currently return the summary without a score table, and `main` writes only the
three summary files. For mergeable jobs, compose the layers or use `run_suite`, then call
`result.scores.write(job_folder / "benchmark" / "scores")` or `result.write(job_folder / "benchmark")`.
The automatic score-table handoff from `run_benchmark` is not implemented on this branch.

Different task names, split ids, protocols, conflicting shared predictions and renamed model collisions are refused
by `merge_scores`, in the order described under Statistics. A producer difference alone is allowed.

## The result

`run_benchmark` returns a `BenchmarkResult` containing rows, comparisons and a manifest. A schema names the versioned
structure of one of these outputs.

| Attribute | Type | Schema |
|---|---|---|
| `rows` | List of dicts | `manylatents.benchmarking/row@1` |
| `comparisons` | List of dicts | `manylatents.benchmarking/comparison@1` |
| `manifest` | Dict | `manylatents.benchmarking/manifest@1` |
| `scores` | `ScoreTable` or None | `manylatents.benchmarking/score@1` |

The module exports `ROW_SCHEMA`, `COMPARISON_SCHEMA`, `MANIFEST_SCHEMA`, `ROW_FIELDS`, `COMPARISON_FIELDS` and
`MODULE_VERSION`, which is `"0.1.0"`. The subpackage has no `__version__`; the package version is `manylatents.__version__`.
`run_benchmark` has one row per cell, ordered by representation, target, reader and measure.
`summarize` orders by task, producer, measure and stratum. Every field is scalar. `seeds` and
`split_id` join values with `|`. `unreachable_classes` and `reader_params` use JSON.

| Row field group | Fields |
|---|---|
| Identity | `benchmark_id`, `cell_id`, `representation`, `stage`, `target`, `target_kind`, `target_role`, `target_source`, `reader`, `measure`, `primary` |
| Value | `value`, `ci_low`, `ci_high`, `se`, `chance`, `higher_is_better`, `status`, `note` |
| Null | `null_mean`, `null_sd`, `null_quantile`, `null_unit`, `n_permutations`, `exact`, `p_value`, `min_attainable_p`, `alpha`, `margin`, `decision`, `null_note` |
| Design | `n_rows`, `n_rows_removed`, `n_groups`, `n_classes`, `min_class_count`, `groups_per_class_min`, `unreachable_classes`, `n_rows_unreachable`, `fold_scheme`, `folds`, `seeds`, `split_id`, `interval_note` |
| Representation | `dim`, `sparse`, `fit_scope`, `target_seen_by_pipeline`, plus sorted `meta` keys as extra columns |
| Reader | `reader_params` |
| Run | `module_version`, `seconds` |
| Producer and stratum | `producer`, `stratum`, `null_kind` |

Null fields, `alpha` and `margin` are None outside primary rows; `decision` is `reported`. `seconds` is the wall time of the
representation, target and reader block. `status` is `ok` or `unavailable`; an unavailable row has `value = None` and a
reason in `note`. Built-in notes from `run_benchmark` do not hold a target name or class label.
External or custom notes are supplied by their scorer or producer. Extra `meta` columns follow `ROW_FIELDS` in the written
file.

For `run_benchmark`, `producer` is `<representation>/<reader>` and `stratum` is `all`.
For general summaries, `producer` is the producer name and `stratum` can be a task stratum label.
`null_kind` names the null that the procedure uses, as described under Statistics.
For `run_benchmark`, it is `refit` on every primary row, also when `null_note` explains missing null values,
and None on other rows. A representation's `meta` may not use a row field name as a key, so the keys `producer`, `stratum` and
`null_kind` are refused.

| Comparison field group | Fields |
|---|---|
| Identity | `benchmark_id`, `pair_id`, `comparison`, `cell_id_a`, `cell_id_b`, `target`, `target_kind`, `target_role`, `target_source`, `measure`, `primary` |
| Sides | `representation_a`, `stage_a`, `reader_a`, `descriptive_a`, `representation_b`, `stage_b`, `reader_b`, `descriptive_b` |
| Value | `value_a`, `value_b`, `difference`, `ci_low`, `ci_high`, `se`, `higher_is_better`, `status`, `note` |
| Design and run | `n_boot`, `interval_note`, `split_id`, `module_version` |
| Producers and stratum | `producer_a`, `producer_b`, `stratum` |

A comparison takes `target`, `measure`, `primary`, `higher_is_better` and `split_id` from row a. So `primary` is true when
row a is primary.

| Manifest key | Contents |
|---|---|
| `schemas` | Three summary schemas for `run_benchmark`; `summarize` also includes the score schema. |
| `benchmark_id`, `module_version`, `anonymized` | Run identifier, module version and anonymization flag. |
| `versions` | manylatents, python, numpy, scipy, pandas and scikit-learn versions. |
| `arguments` | Readers with `name`, `builtin` and `factory`, plus every numerical argument. |
| `representations` | Name, stage, shape, dtype, sparse, fingerprint, fit_scope, target_seen_by_pipeline and meta. |
| `targets` | Counts, removed classes, fold scheme, split ids per seed, unreachable classes, null unit and permutation plan details. |
| `subsample` | None, or the subsample for `max_rows`. |
| `protocol_id` | Shared task, split and measure identifier. |

This manifest table describes `run_benchmark`. `summarize` records `tasks` and `producers` instead of `targets` and
`representations`, and has no `subsample`. Its `arguments` record the primary and statistics options.
`run_suite` adds `suite` with `name` and `digest`.
`BenchmarkResult.scores` is attached by `summarize` and `run_suite`; it is None from `run_benchmark`.

For `run_benchmark`, `benchmark_id` is the first 12 hex digits of the SHA-256 of the definition.
The definition includes module version,
arguments, representations, targets and subsample. Library versions are not included. A representation's `fingerprint` hashes
its shape, dtype and storage, CSR or dense, but not values. Thus different data of the same shape can share a `benchmark_id`.
The same inputs and seeds give identical rows and comparisons except `seconds`.

`result.write(folder, anonymize=False)` makes the folder and its parents. It writes or overwrites `results.csv`,
`comparisons.csv` and `manifest.json`. Without an attached score table it returns
`{"results": path, "comparisons": path, "manifest": path}`. With a score table it also writes the four score files under
`scores/` and adds `"scores": folder / "scores"` to the paths. Read
`results.csv` with `pd.read_csv(path, dtype=str)` or a dtype per column, because a 12-digit hex id can otherwise parse as a
number.

For `run_benchmark`, the values of a continuous target and per-row labels of a categorical target never enter the
summary rows, comparisons or manifest. Class labels appear only in `unreachable_classes` and `removed_classes`.
An attached score table does write target values.

For a `run_benchmark` result with `anonymize=True`, each target name and each class label becomes the first 12 hex
digits of its SHA-256. This covers the
`target` fields, `unreachable_classes`, `removed_classes`, the `target_seen_by_pipeline` lists and `stratified_by`. The
writer also drops the `meta` columns and the manifest `meta`, and sets `anonymized = true`. The `benchmark_id` stays the
same. Representation names are kept.
The anonymizer expects the `targets` and `representations` keys of a `run_benchmark` manifest.
It cannot anonymize a `summarize` or `run_suite` manifest, which instead has `tasks` and `producers`.
An attached score table is written without anonymization.

## Cost and memory

These costs and the row cap describe `run_benchmark`.

Fits scale as representations × targets × readers × folds × seeds. The `knn` reader fits one scaler and one neighbour
search per fold and seed. The null costs primary cells × `n_permutations` votes of fixed neighbours per seed, without
refits. For the bootstrap, each row scores `n_boot` resamples with the measure, without refits.

If the input exceeds `max_rows`, default 50,000, rows are subsampled once before other work. The subsample uses the first
seed and is stratified by the first categorical target. A missing value is its own stratum, with proportional allocation.
Without a categorical target, sampling is uniform. The manifest records input and used row counts, seed, stratifying target
and SHA-256 of row indices. Its `representations` still describe the inputs.

The run holds this memory from start to end. "At the defaults" means 50,000 rows (the `max_rows` cap), `n_boot=1000` and
`n_permutations=99`.

| What | Size | At the defaults |
|---|---|---|
| Bootstrap indices without groups | targets × `n_boot` × n_rows × 4 bytes | 200 MB per target |
| Bootstrap indices with groups | targets × `n_boot` × n_groups × 4 bytes | small |
| Categorical permutation plan | targets × `n_permutations` × n_rows × 4 bytes | 20 MB per target; 2 GB with `n_permutations=9999` |
| Continuous permutation plan | targets × `n_permutations` × n_rows × 8 bytes | 40 MB per target; 4 GB with `n_permutations=9999` |

On a laptop, lower `n_boot`, `n_permutations` or `max_rows` to reduce cost. Keep `n_boot` at 200 or more for a nuisance
decision; below 200 a nuisance row is `not_decidable`. Sparse input stays sparse: rows are selected from the CSR matrix, and
no built-in step densifies it.

## Not in v0.1

| Not included | Scope |
|---|---|
| Engine producer | No producer that trains the engine on a `SplitPlan`. |
| Tool producer | No producer that invokes an external prediction tool. |
| Structure scorer | Read external item values; do not run a structure tool. |
| Parquet | Score tables use CSV, JSON and NumPy archives. |
| Suite config files | No files under `configs/benchmark/suite/`; construct a `Suite` in Python. |
| Ranking of a list per item | `auroc`, `average_precision` and `top_<k>_concordance` score one ranking over the items of a task; a ranked list inside one item has no measure. |
| kNN probe loader | Only `save_knn_reference` is provided. |
| Folds on object tasks | Use holdout or external splits. |
| Permutation null on object truths | No permutation plan in v0.1. |
| Decision on a lower-is-better primary | Use reported rows or a higher-is-better success rule. |
| Decision on a scaled score | `scaled_scores` gives an interval; the result rows and comparisons hold no scaled score. |
| GPU readers | The built-in readers run on the CPU. |
| Geometry metrics in this table | The registry metrics stay in `evaluate()`. See [Metrics](metrics.md). |
