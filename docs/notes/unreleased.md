# A benchmark module, deferred since #132 (next release, draft)

**2026-11-27**

So, a year ago (2025-10-29, #132) I closed an issue about saving split indices with "may still be finicky; could evaluate a
dedicated evaluation module later." This is later.

The thing I kept running into: `evaluate()` tells you how an embedding sits against its own data. It can't tell you whether
you can still read a cell type off that embedding, because the metric protocol has no slot for a target, a held-out fold or
a second model. #315 and #316 were already working around that. So instead of bending the protocol again, `manylatents.benchmarking`
is its own loop. The question is the boring one, on purpose: a set of (input, target) pairs, a set of models, a set of
measures. How well does each one predict?

What is in it:

- **evals**: representations × targets × readers × measures, on fixed folds, with paired bootstrap intervals, a
  permutation null, and one decision per representation and target.
- **Reeb graphs**: about 0.68 GB at the peak instead of about 8.5 GB, at 5,000 points in three blobs. Same graph.
- **Leiden without the GPL packages**: `implementation="sknetwork"`. The default is unchanged.

Some decisions, and the one I got wrong first.

The measure is computed once, on the pooled out-of-fold predictions, not averaged over folds. When you hold out whole donors,
a test fold is often missing a class, and then a per-fold mean has no clean chance level.

Balanced accuracy is the number we decide on, read by kNN. Here's why: if a reader's guesses don't depend on the truth, its
expected balanced accuracy is 1/K, whatever the reader is. So chance belongs to the measure, not to the model. kNN because it
reads neighbourhoods, which is what you actually look at in a map. For a time it's Spearman, since a time has whatever scale
someone gave it.

I had the folds stratified on the target at first. That was wrong. The null permutes the target, and folds stratified on the
real labels aren't stratified for a permuted one, so the null ends up measuring a different thing and the test rejects too
often. Review caught it. Folds don't look at labels now, and the observed value and every permutation share them.

When a target is constant within a group, like a condition per donor, you permute donors, not cells. With few donors every
arrangement is enumerated, and that bites: 6 donors, 3 against 3, gives 20 arrangements, each tied with its swap, so the
smallest p you can ever get is 0.1. Nothing passes at 0.05. The module says `not_decidable` there instead of
`not_above_null`, because "we can't tell" and "there's nothing there" are different findings, and a lot of real data is
3 against 3.

Batch is the opposite problem. "Not above the null" is a free pass for a small dataset, so a nuisance target has to show
it's close to chance: the top of the interval within 0.05 of the no-signal level. It's strict. In the quick start of the
[guide](../benchmarking.md), an embedding whose batch reading is basically chance still fails with 20 donors and passes with 40.
I'd rather it fail honestly.

If the target came out of the same data (cluster labels), or the pipeline that made the embedding read it, a good score
proves little. Those rows only describe.

And `post_minus_pre` is "what a reader can still get from the embedding", not "what the embedding kept". A different reader
might get more. The intervals also hold the fitted readers fixed, so they're a bit narrow. Below 10 groups they say so.

Numbers: 5,000 rows, a 50-d pre, a 3-d post, two targets, 1,000 bootstraps and 99 permutations run in 1.5 s and about
200 MB on a laptop. 166 tests, checked by breaking the code they cover. No torch on import.

Still very much a work in progress. Not in yet:

- predictions made somewhere else, with no reader fitted. Structure benchmarks need it.
- every measure per stratum, for example per bin of similarity to the training set.
- a Hydra config group, so an experiment can run a benchmark after its fit.
- the engine's `Split` from #344, to make these folds.
- ranking measures, like hits in the top K.

The first two are next. They turn this from a benchmark of representations into a benchmark of anyone's predictions.

— césar miguel
