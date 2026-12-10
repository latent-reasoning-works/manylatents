"""The prediction module re-exports the benchmarking measures without copies."""
from __future__ import annotations


def test_prediction_module_reexports_the_measures():
    import manylatents.benchmarking.measures as measures
    import manylatents.metrics.prediction as prediction

    assert prediction.__all__ == [
        "Measure", "MEASURES", "PRIMARY", "balanced_accuracy", "macro_f1", "spearman", "r2",
        "chance_one_over_k", "chance_none", "chance_zero", "measures_for", "is_primary",
        "absolute_error", "squared_error", "correct", "get_measure", "register_measure",
        "list_measures",
    ]
    for name in prediction.__all__:
        assert getattr(prediction, name) is getattr(measures, name)
