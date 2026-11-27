# Benchmarks

## What it answers

`manylatents.benchmarking` benchmarks representations of the same rows against targets. It answers this question:

> For a set of (input, target) pairs, how well does each of a set of models predict the target from the input, by a set of quantitative measures?

A representation can be a data matrix, a reduced matrix, an embedding, or a model's output. This complements `evaluate()`,
which scores one output with the registered geometry metrics. See [Evaluation](evaluation.md). `import manylatents.benchmarking`
loads numpy, scipy, pandas and scikit-learn only. It imports no torch, lightning or hydra.

```python
from manylatents.benchmarking import Representation, Target, run_benchmark
```

## Terms

| Term | Meaning |
|---|---|
| representation | A named array of n rows × d features. All representations have the same rows in the same order. |
| stage | `pre` is a representation before the embedding, such as the data or the input to the embedding step. `post` is an embedding. |
| target | A named vector of n values to predict, either `categorical` or `continuous`. |
| role | `signal` means the representation should let a reader predict the target, such as a cell type, condition or time. `nuisance` means it should not, such as a batch. |
| groups | An optional vector of n group ids, such as a sample or donor. Rows of one group are never split between train and test. |
| reader | A predictor fitted on the train rows of a representation, such as `baseline`, `knn` or `linear`. |
| measure | A function that maps true values and predicted values to a number. |
| cell | One combination of representation, target, reader and measure. Each cell gives one result row. |
| chance | The analytic value of the measure for a reader whose output does not depend on the truth. |
| null | The measured distribution of the measure when the target is permuted. |
| primary | The one pair of reader and measure per target kind on which a decision is made. The rest is reported only. |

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

## evaluate() with targets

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
  If `dataset.data` is available, it follows as `"data"` with stage `"pre"`.
- `targets` accepts one `Target`, a list or tuple of `Target` objects in order,
  or exactly `"labels"`. The latter reads `dataset.get_labels()` and creates a
  categorical signal target named `"labels"`. Missing labels raise `ValueError`.
  Tensor labels and data are detached and converted to NumPy.
- `benchmark` accepts `None` or a mapping with only `readers`, `folds`, `seeds`,
  `n_boot`, `n_permutations`, `alpha`, `margin`, and `max_rows`. Only supplied
  keys are passed to `run_benchmark`; omitted keys use its defaults. Unknown keys
  raise `ValueError`. A benchmark mapping, even an empty one, requires targets.
- The metric dictionary gains only `"benchmark"`, containing the `BenchmarkResult`.
  With `metrics=None` or `[]`, this is the only key. Neither parameter reaches metrics.
  Without either parameter, metric behavior and return values are unchanged.
- Sampling after fitting aligns embeddings and data. Labels come from the original
  dataset; full-length target values and groups use the same sampled indices.
  This also applies with `metrics=None`. Invalid target types or row counts raise
  before `run_benchmark` is called.

## Inputs

The constructors are `Representation(name, array, stage, fit_scope="unknown", target_seen_by_pipeline=frozenset(), meta={})`
and `Target(name, values, kind, role="signal", source="provided", groups=None)`. CSR means compressed sparse row storage.

| Representation field | Allowed values and default |
|---|---|
| `name` | Required non-empty string, unique among representations. |
| `array` | Required dense array-like or scipy sparse matrix of shape `(n, d)`, with at least one row and column. Real numeric or bool. float32 and float64 are kept. Every other numeric type (float16, integer and bool) becomes float64. Sparse input becomes CSR and stays sparse. Non-finite values raise `ValueError`. |
| `stage` | Required: `"pre"` or `"post"`. |
| `fit_scope` | `"all_rows"`, `"train_rows"` or `"unknown"`. Default `"unknown"`. Recorded only. |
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

## Folds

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

## Intervals and comparisons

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

## The null and the decision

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

With the `groups` unit and unequal group sizes, a permutation changes the class counts by rows. This is acceptable for `balanced_accuracy`
and gives `null_note = "group_sizes_unequal"`. A `within_groups` null tests only the association inside each group. It keeps
the link between group and target, so `null_mean` can rise toward `value`. The nuisance rule below accounts for this. A
signal target mostly constant within groups can give `not_above_null` even with strong signal. That direction is
conservative.

When the distinct arrangement count is at most `n_permutations`, the plan is exact: `exact = true`. Every arrangement other
than the observed one is scored once. The row's `n_permutations` is the arrangement count minus 1. Otherwise the plan draws
`n_permutations` random arrangements and records `exact = false`. One arrangement gives no null: `null_note = "null
unavailable: the target has only one arrangement"`.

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

## The result

`run_benchmark` returns a `BenchmarkResult` containing rows, comparisons and a manifest. A schema names the versioned
structure of one of these outputs.

| Attribute | Type | Schema |
|---|---|---|
| `rows` | List of dicts | `manylatents.benchmarking/row@1` |
| `comparisons` | List of dicts | `manylatents.benchmarking/comparison@1` |
| `manifest` | Dict | `manylatents.benchmarking/manifest@1` |

The module exports `ROW_SCHEMA`, `COMPARISON_SCHEMA`, `MANIFEST_SCHEMA`, `ROW_FIELDS`, `COMPARISON_FIELDS` and
`MODULE_VERSION`, which is `"0.1.0"`. The subpackage has no `__version__`; the package version is `manylatents.__version__`.
There is one row per cell, ordered by representation, target, reader and measure. Every field is scalar. `seeds` and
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
reason in `note`. Notes never hold a target name or class label. Extra `meta` columns follow `ROW_FIELDS` in the written
file.

`producer` is `<representation>/<reader>`. `stratum` is `all`. `null_kind` names the null that the procedure uses:
`refit` on every primary row of `run_benchmark`, also when `null_note` says why the row has no null values, and None on
other rows. A representation's `meta` may not use a row field name as a key, so the keys `producer`, `stratum` and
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
| `schemas` | Names of the three schemas. |
| `benchmark_id`, `module_version`, `anonymized` | Run identifier, module version and anonymization flag. |
| `versions` | manylatents, python, numpy, scipy, pandas and scikit-learn versions. |
| `arguments` | Readers with `name`, `builtin` and `factory`, plus every numerical argument. |
| `representations` | Name, stage, shape, dtype, sparse, fingerprint, fit_scope, target_seen_by_pipeline and meta. |
| `targets` | Counts, removed classes, fold scheme, split ids per seed, unreachable classes, null unit and permutation plan details. |
| `subsample` | None, or the subsample for `max_rows`. |

`benchmark_id` is the first 12 hex digits of the SHA-256 of the definition. The definition includes module version,
arguments, representations, targets and subsample. Library versions are not included. A representation's `fingerprint` hashes
its shape, dtype and storage, CSR or dense, but not values. Thus different data of the same shape can share a `benchmark_id`.
The same inputs and seeds give identical rows and comparisons except `seconds`.

`result.write(folder, anonymize=False)` makes the folder and its parents. It writes or overwrites `results.csv`,
`comparisons.csv` and `manifest.json`. It returns `{"results": path, "comparisons": path, "manifest": path}`. Read
`results.csv` with `pd.read_csv(path, dtype=str)` or a dtype per column, because a 12-digit hex id can otherwise parse as a
number.

The values of a continuous target, and the per-row labels of a categorical target, never enter the rows, the comparisons or
the manifest. Class labels appear only in `unreachable_classes` and `removed_classes`.

With `anonymize=True`, each target name and each class label becomes the first 12 hex digits of its SHA-256. This covers the
`target` fields, `unreachable_classes`, `removed_classes`, the `target_seen_by_pipeline` lists and `stratified_by`. The
writer also drops the `meta` columns and the manifest `meta`, and sets `anonymized = true`. The `benchmark_id` stays the
same. Representation names are kept.

## Cost and memory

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
| Hydra configs | No config group for benchmarks. Call `run_benchmark` from Python. |
| A CLI | No command-line entry point. |
| GPU readers | The built-in readers run on the CPU. |
| LLM tasks | No language-model tasks. |
| Retrieval or ranking measures | No measures of ranked results. |
| Domain splits | No split by a domain, for example by chromosome. |
| Geometry metrics in this table | The registry metrics stay in `evaluate()`. See [Metrics](metrics.md). |
