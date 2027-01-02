"""Unit tests for the benchmark seed statistics (VALIDATION_ROADMAP section 2.3)."""

import math

import pytest
from scientific_benchmarks.seed_statistics import (
    BENCHMARK_SEEDS,
    MIN_ONE_SIDED_P,
    summarize_improvements,
)


def test_seed_list_is_fixed_and_starts_at_42() -> None:
    # The published single-seed figures all used 42, so keeping it first lets a
    # reader compare its row against the older tables.
    assert BENCHMARK_SEEDS[0] == 42
    assert len(BENCHMARK_SEEDS) == 5
    assert len(set(BENCHMARK_SEEDS)) == len(BENCHMARK_SEEDS)


def test_p_floor_matches_the_seed_count() -> None:
    # An exact one-sided signed-rank test over n seeds cannot report a p-value
    # below 2**-n, so with five seeds 0.05 is only just reachable.
    assert MIN_ONE_SIDED_P == pytest.approx(0.03125)
    assert MIN_ONE_SIDED_P < 0.05


def test_uniform_improvement() -> None:
    summary = summarize_improvements(1.0, [0.5, 0.5, 0.5, 0.5, 0.5])
    assert summary.n_seeds == 5
    assert summary.n_improved == 5
    assert summary.all_improved
    assert summary.mean_improvement == pytest.approx(0.5)
    assert summary.sd_improvement == pytest.approx(0.0)
    assert summary.mean_relative == pytest.approx(0.5)
    assert summary.mean_final == pytest.approx(0.5)
    # Every improvement has the same sign, so the exact test hits its floor.
    assert summary.wilcoxon_p == pytest.approx(MIN_ONE_SIDED_P)


def test_every_seed_improving_is_the_same_event_as_the_p_floor() -> None:
    # This is why the benchmarks assert on the sign count rather than on p: at
    # n=5 the two statements are identical, and the sign count says more.
    all_better = summarize_improvements(1.0, [0.9, 0.8, 0.7, 0.6, 0.5])
    assert all_better.all_improved
    assert all_better.wilcoxon_p == pytest.approx(MIN_ONE_SIDED_P)

    one_worse = summarize_improvements(1.0, [0.9, 0.8, 0.7, 0.6, 1.5])
    assert not one_worse.all_improved
    assert one_worse.wilcoxon_p > MIN_ONE_SIDED_P


def test_regression_is_reported_as_a_negative_improvement() -> None:
    summary = summarize_improvements(1.0, [1.2, 1.4])
    assert summary.n_improved == 0
    assert summary.mean_improvement == pytest.approx(-0.3)
    assert summary.mean_relative == pytest.approx(-0.3)
    assert summary.wilcoxon_p > 0.5


def test_mixed_signs_are_not_hidden_by_the_mean() -> None:
    # A large win on one seed and a small loss on another still averages to a
    # win; the sign count is what exposes the inconsistency.
    summary = summarize_improvements(1.0, [0.2, 1.05])
    assert summary.mean_improvement > 0
    assert summary.n_improved == 1
    assert not summary.all_improved


def test_single_seed_has_no_spread_or_t_test() -> None:
    summary = summarize_improvements(1.0, [0.5])
    assert summary.n_seeds == 1
    assert math.isnan(summary.sd_improvement)
    assert math.isnan(summary.sd_relative)
    assert math.isnan(summary.ttest_p)


def test_identical_results_leave_the_tests_undefined() -> None:
    # No seed moved the structure at all: there is nothing to rank and no
    # variance to divide by, so both p-values are undefined rather than 1.0.
    summary = summarize_improvements(1.0, [1.0, 1.0, 1.0])
    assert summary.n_improved == 0
    assert summary.mean_improvement == pytest.approx(0.0)
    assert math.isnan(summary.wilcoxon_p)
    assert math.isnan(summary.ttest_p)


def test_report_names_every_figure_it_quotes() -> None:
    summary = summarize_improvements(0.4265, [0.2232, 0.2301, 0.2190, 0.2402, 0.2255])
    text = summary.report("2KHD CSRMSD")
    assert "2KHD CSRMSD: 5 seeds" in text
    assert "0.4265 ppm" in text
    assert "seeds improved      : 5/5" in text
    assert "n/a" not in text


def test_report_marks_undefined_p_values() -> None:
    text = summarize_improvements(1.0, [1.0, 1.0, 1.0]).report("flat")
    assert "n/a" in text


def test_rejects_empty_and_non_finite_input() -> None:
    with pytest.raises(ValueError, match="at least one seed"):
        summarize_improvements(1.0, [])
    with pytest.raises(ValueError, match="not finite for some seed"):
        summarize_improvements(1.0, [0.5, math.nan])
    with pytest.raises(ValueError, match="baseline CSRMSD is not finite"):
        summarize_improvements(math.inf, [0.5])
