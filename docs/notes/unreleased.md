# A benchmark module, deferred since #132

*Draft for the next release, 2026-11-27. César Miguel Valdez Córdova.*

On 2025-10-29 I closed #132 with "could evaluate a dedicated evaluation module later". This release is the later.
`manylatents.evals` asks the basic benchmark question of representations of the same rows: for a set of (input, target)
pairs, how well does each of a set of models predict the target from the input, by a set of quantitative measures?

## What changed

- **`manylatents.evals`**, new. `run_benchmark` scores representations (a data matrix, a reduced matrix, an embedding, a
  model's output) against targets, with `baseline`, `knn` and `linear` readers, on fixed folds, with paired bootstrap
  intervals, a permutation null, and one decision per representation and target. The guide is [Benchmarks](../evals.md).
- **Reeb graphs fit in far less memory.** At 5,000 points in three separated blobs, the peak of `ReebGraphModule.fit` is about
  0.68 GB instead of about 8.5 GB. The graph and the membership matrix do not change.
- **A permissive Leiden.** `LeidenModule(implementation="sknetwork")` imports neither leidenalg nor python-igraph, which are
  GPL. The default does not change.
- Smaller items are in the [changelog](https://github.com/latent-reasoning-works/manylatents/blob/main/CHANGELOG.md).

## Why a second entry point

`evaluate()` scores one output with the registered geometry metrics: how an embedding sits against its own data. It cannot
say whether a reader can still predict a cell type from the embedding, because the metric protocol has no slot for a target,
a held-out fold or a second model. #315 and #316 had already worked around that slot. A benchmark needed its own loop.

`evaluate()` does not change. The two answer different questions, and a later release can put geometry metrics into the
benchmark table as `post` against `pre` cells.

## The decisions, and why

**The measure is computed once, on the pooled out-of-fold predictions.** A test fold held out by group often lacks a class.
A mean over folds then mixes folds with different class sets, and its chance level is not 1/K.

**The primary categorical measure is balanced accuracy, read by `knn`.** If a reader's guesses do not depend on the truth,
its expected balanced accuracy is 1/K, whatever the reader. That makes chance a property of the measure, not of the reader.
`knn` is the primary reader because it reads neighbourhoods, which is what a person looks at in a map. For a continuous
target the primary measure is Spearman: a time can have any scale, and its chance level is 0.

**Folds do not read the labels.** The first design stratified folds on the target. Review showed the flaw: the null
permutes the target, and folds stratified on the observed labels are not stratified for a permuted one. The null then
measures a different statistic and the test rejects too often. So every fold assignment is label-free (`KFold`, or whole
groups with a seeded tie-break), and the observed value and every permutation use the same folds.

**The null permutes what is exchangeable.** When a target is constant within each group (a condition per donor), the group
labels are permuted over the groups, not the rows. When the count of arrangements is small, every arrangement is
enumerated. That has a hard consequence: with 6 groups in two classes of 3 there are 20 arrangements, each one ties with its
swap, so the smallest p-value is 2/20 = 0.1. No data can pass a test at 0.05. The module says `not_decidable` instead of
`not_above_null`, because "we cannot tell" and "there is nothing" are different findings.

**A nuisance target must show it is near chance.** For a batch, "not above the null" is the wrong test: a small data set
passes it for free. The rule is that the upper bound of the interval must be within `margin` (default 0.05) of the
no-signal level. The guide's quick start shows the cost: an embedding whose batch reading is near chance is still
`not_below_margin` with 20 donors, and `below_margin` with 40. The rule is strict on purpose.

**Some rows can only describe.** If a target was computed from the same data (cluster labels), or the pipeline that made
the embedding read it, a good score is expected and proves little. Those rows are `descriptive`.

**`post_minus_pre` is what a reader can still get.** It is not "what the embedding kept": a reader of another kind could
get more. The interval also holds the fitted readers fixed, so it leaves out the variance of training. Below 10 groups the
interval is flagged `few_groups`.

## Numbers

- On synthetic data with 5,000 rows, a 50-dimension `pre`, a 3-dimension `post`, a categorical target in 12 groups and a
  nuisance target, with the default readers, 1,000 bootstrap draws and 99 permutations: 1.5 s in `run_benchmark` and about
  200 MB of resident memory, on a laptop.
- `tests/evals`: 166 tests. The tests were checked by breaking the code they cover, one change at a time.
- `import manylatents.evals` loads numpy, scipy, pandas and scikit-learn, and no torch.

## Not in this release

- Scoring predictions that were made elsewhere, with no reader fitted. A benchmark of structure predictors needs it.
- Reporting every measure per stratum, for example per bin of similarity to the training set.
- A Hydra config group, so an experiment can run a benchmark after its fit.
- The engine's `Split` from #344, which can produce these folds.
- Ranking measures, such as hits in the top K.

## Next

The first two items above come first: they turn this from a benchmark of representations into a benchmark of any model's
predictions.
