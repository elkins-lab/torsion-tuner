"""Statistics over repeated benchmark runs (VALIDATION_ROADMAP section 2.3).

A single training run can get lucky: the GNN's weights are randomly initialised,
so every published CSRMSD figure is one draw from a distribution. This module
repeats a benchmark across a fixed set of seeds and summarises the result.

Note on what is being tested. The baseline CSRMSD is the starting structure's,
which does not depend on the seed, so the usual *paired* signed-rank test
degenerates into a one-sample test: the question is whether the improvements
`baseline - final` are positive, not whether two seed-matched conditions differ.
The functions here are named accordingly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

# Fixed so that the published figures are reproducible. 42 is kept and listed
# first because every figure published before seed averaging used it alone, so
# its row in the report can be compared against the older tables directly.
BENCHMARK_SEEDS: tuple[int, ...] = (42, 0, 1, 2, 3)

# With five seeds an exact one-sided signed-rank test bottoms out at
# 1/2**5 = 0.03125, reached only when every seed improves. There is therefore no
# point asserting "p < 0.05" rather than "every seed improved": they are the same
# event. The p-values are reported because the roadmap asks for them, not because
# they carry information beyond the sign count at this sample size.
MIN_ONE_SIDED_P = 2.0 ** -len(BENCHMARK_SEEDS)


@dataclass(frozen=True)
class SeedSummary:
    """Summary of one benchmark's CSRMSD across seeds.

    All figures are in ppm unless named `relative`, which are fractions of the
    baseline (0.48 meaning a 48% reduction).
    """

    baseline: float
    finals: tuple[float, ...]
    improvements: tuple[float, ...]
    mean_improvement: float
    sd_improvement: float
    mean_relative: float
    sd_relative: float
    n_improved: int
    wilcoxon_p: float
    ttest_p: float

    @property
    def n_seeds(self) -> int:
        return len(self.finals)

    @property
    def all_improved(self) -> bool:
        return self.n_improved == self.n_seeds

    @property
    def mean_final(self) -> float:
        return float(np.mean(self.finals))

    def report(self, label: str) -> str:
        """A human-readable block for the benchmark's stdout."""
        lines = [
            f"{label}: {self.n_seeds} seeds",
            f"  baseline            : {self.baseline:.4f} ppm",
            f"  final               : {self.mean_final:.4f} +/- {np.std(self.finals, ddof=1):.4f} ppm",
            f"  improvement         : {self.mean_improvement:.4f} +/- {self.sd_improvement:.4f} ppm",
            f"  relative            : {100 * self.mean_relative:.1f}% +/- "
            f"{100 * self.sd_relative:.1f}%",
            f"  seeds improved      : {self.n_improved}/{self.n_seeds}",
            f"  one-sided signed-rank p: {self._fmt_p(self.wilcoxon_p)}"
            f" (floor {MIN_ONE_SIDED_P:.5f} at n={self.n_seeds})",
            f"  one-sided t-test p     : {self._fmt_p(self.ttest_p)}",
        ]
        return "\n".join(lines)

    @staticmethod
    def _fmt_p(p: float) -> str:
        return "n/a" if math.isnan(p) else f"{p:.5f}"


def summarize_improvements(baseline: float, finals: list[float] | tuple[float, ...]) -> SeedSummary:
    """Summarise per-seed final CSRMSD against a seed-independent baseline.

    Args:
        baseline: CSRMSD of the unrefined starting structure, in ppm.
        finals: One refined CSRMSD per seed, in ppm.

    Returns:
        A `SeedSummary`. `sd_improvement` is the sample standard deviation
        (ddof=1) and is NaN for a single seed. The p-values are NaN when a test
        cannot be computed -- for the signed-rank test, when every improvement is
        exactly zero, since it drops zeros and is then left with nothing to rank.

    Raises:
        ValueError: If `finals` is empty, or `baseline` is not finite.
    """
    if len(finals) == 0:
        raise ValueError("need at least one seed's final CSRMSD")
    if not math.isfinite(baseline):
        raise ValueError(f"baseline CSRMSD is not finite: {baseline}")

    finals_arr = np.asarray(finals, dtype=float)
    if not np.isfinite(finals_arr).all():
        raise ValueError(f"final CSRMSD is not finite for some seed: {finals}")

    improvements = baseline - finals_arr
    n = len(finals_arr)

    sd = float(np.std(improvements, ddof=1)) if n > 1 else math.nan
    relative = improvements / baseline
    sd_relative = float(np.std(relative, ddof=1)) if n > 1 else math.nan

    wilcoxon_p = math.nan
    if np.any(improvements != 0.0):
        wilcoxon_p = float(stats.wilcoxon(improvements, alternative="greater").pvalue)

    ttest_p = math.nan
    if n > 1 and sd > 0.0:
        ttest_p = float(stats.ttest_1samp(improvements, 0.0, alternative="greater").pvalue)

    return SeedSummary(
        baseline=float(baseline),
        finals=tuple(float(f) for f in finals_arr),
        improvements=tuple(float(i) for i in improvements),
        mean_improvement=float(np.mean(improvements)),
        sd_improvement=sd,
        mean_relative=float(np.mean(relative)),
        sd_relative=sd_relative,
        n_improved=int(np.sum(improvements > 0.0)),
        wilcoxon_p=wilcoxon_p,
        ttest_p=ttest_p,
    )
