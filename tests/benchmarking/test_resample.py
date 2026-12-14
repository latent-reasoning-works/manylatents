"""Tests of manylatents.benchmarking.resample: row and group bootstraps, intervals, paired
differences."""
import numpy as np
import pytest

from manylatents.benchmarking.resample import (
    FEW_GROUPS,
    FEW_RESAMPLES,
    Bootstrap,
    draw_bootstrap,
    interval_note,
    paired_interval,
    percentile_interval,
    resample_note,
    resampled,
)
from manylatents.utils.exceptions import MeasurementUnavailable


def test_row_bootstrap_shape_and_seed():
    boot = draw_bootstrap(50, None, 30, np.random.default_rng(0))
    assert isinstance(boot, Bootstrap)
    assert boot.unit == "rows"
    assert boot.unit_rows is None
    assert boot.n_boot == 30
    assert boot.draws.shape == (30, 50)
    assert boot.draws.dtype == np.int32
    assert boot.draws.min() >= 0 and boot.draws.max() < 50
    again = draw_bootstrap(50, None, 30, np.random.default_rng(0))
    np.testing.assert_array_equal(boot.draws, again.draws)
    rows = boot.rows(3)
    assert rows.shape == (50,)
    assert rows.dtype == np.int64
    np.testing.assert_array_equal(rows, boot.draws[3])


def test_group_bootstrap_takes_whole_groups():
    sizes = np.array([3, 5, 7, 2, 4])
    codes = np.random.default_rng(1).permutation(np.repeat(np.arange(5), sizes))
    boot = draw_bootstrap(codes.size, codes, 40, np.random.default_rng(0))
    assert boot.unit == "groups"
    assert boot.draws.shape == (40, 5)
    assert len(boot.unit_rows) == 5
    for g in range(5):
        np.testing.assert_array_equal(boot.unit_rows[g], np.flatnonzero(codes == g))
    for b in range(boot.n_boot):
        rows = boot.rows(b)
        counts = np.bincount(codes[rows], minlength=5)
        assert (counts % sizes == 0).all()
        np.testing.assert_array_equal(counts, np.bincount(boot.draws[b], minlength=5) * sizes)


def test_n_boot_must_be_at_least_ten():
    with pytest.raises(ValueError):
        draw_bootstrap(20, None, 5, np.random.default_rng(0))
    assert draw_bootstrap(20, None, 10, np.random.default_rng(0)).n_boot == 10


def test_percentile_and_paired_intervals():
    rng = np.random.default_rng(0)
    stats = rng.normal(size=500)
    low, high, se = percentile_interval(stats)
    assert all(type(v) is float for v in (low, high, se))
    expected_low, expected_high = np.percentile(stats, [2.5, 97.5])
    assert low == pytest.approx(expected_low)
    assert high == pytest.approx(expected_high)
    assert se == pytest.approx(np.std(stats, ddof=1))

    a, b = rng.normal(size=300), rng.normal(size=300)
    assert paired_interval(a, b) == pytest.approx(percentile_interval(a - b))
    assert paired_interval(a, a) == (0.0, 0.0, 0.0)

    with pytest.raises(ValueError):
        percentile_interval(np.array([1.0]))
    with pytest.raises(ValueError):
        paired_interval(a, b[:10])


def test_paired_difference_is_tighter_with_shared_resamples():
    rng = np.random.default_rng(0)
    v = rng.normal(size=200)
    w = 0.05 * rng.normal(size=200)
    boot = draw_bootstrap(200, None, 300, np.random.default_rng(1))
    stats_a = resampled(lambda idx: float(v[idx].mean()), boot)
    stats_b = resampled(lambda idx: float((v[idx] + w[idx]).mean()) + 0.01, boot)
    low_a, high_a, _ = percentile_interval(stats_a)
    low_b, high_b, _ = percentile_interval(stats_b)
    low_d, high_d, _ = paired_interval(stats_a, stats_b)
    assert high_d - low_d < high_a - low_a
    assert high_d - low_d < high_b - low_b


def test_failing_resample_is_unavailable():
    boot = draw_bootstrap(30, None, 12, np.random.default_rng(0))
    calls = [0]

    def raises_on_the_fourth(idx):
        calls[0] += 1
        if calls[0] == 4:
            raise MeasurementUnavailable("boom")
        return float(idx.mean())

    with pytest.raises(MeasurementUnavailable,
                       match="bootstrap resample 3 is unavailable: boom"):
        resampled(raises_on_the_fourth, boot)

    calls[0] = 0

    def nan_on_the_second(idx):
        calls[0] += 1
        return float("nan") if calls[0] == 2 else float(idx.mean())

    with pytest.raises(MeasurementUnavailable,
                       match="bootstrap resample 1 gave a non-finite value"):
        resampled(nan_on_the_second, boot)

    stats = resampled(lambda idx: float(idx.mean()), boot)
    assert stats.dtype == np.float64
    assert stats.shape == (12,)


def test_few_groups_and_few_resamples_notes():
    assert FEW_GROUPS == 10
    assert FEW_RESAMPLES == 200
    assert interval_note(9) == "few_groups"
    assert interval_note(10) is None
    assert interval_note(None) is None
    assert resample_note(199) == "few_resamples"
    assert resample_note(10) == "few_resamples"
    assert resample_note(200) is None
    assert resample_note(0) is None
