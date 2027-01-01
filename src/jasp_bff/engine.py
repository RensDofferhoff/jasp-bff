"""Exact closed-form and numerically stable Bayes Factor Functions (BFF) API.

Implements the non-local normal-moment and gamma prior Bayes factor functions
from:
  - Johnson, V. E., Pramanik, S., & Shudde, R. (2023). Bayes factor functions
    for reporting outcomes of hypothesis tests. PNAS, 120(8), e2217331120.
  - Datta, S., Guha, R., Shudde, R., & Johnson, V. E. (2025). Bayes factors
    functions based on test statistics and non-local moment prior densities.
    Statistics & Probability Letters, 219, 110330.

Numerical evaluation dispatches to the pure-Rust log-space `jaspBayesCore`
kernel (`jaspbayes_rs`) via `jasp_bayes`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy import special, stats

import jasp_bayes as jbayes

Alternative = Literal["two.sided", "greater", "less"]
TestKind = Literal["OSZT", "ISZT", "OSTT", "ISTT", "ANOVA", "Chi2"]

# Default grid matching BFF::*_test_BFF (`seq(0.01, 3, by = 0.01)`).
DEFAULT_OMEGA_SEQUENCE: np.ndarray = np.round(np.arange(0.01, 3.0001, 0.01), 2)


@dataclass(frozen=True)
class BFFResult:
    """Result of evaluating a Bayes Factor Function over an omega grid or scalar."""

    omega: list[float]
    log_bf10: list[float]
    log_bf_h1: float
    omega_h1: float
    r: float
    test_kind: TestKind
    alternative: Alternative
    effect_size_name: str
    tau2: list[float]


def effect_size_name(test_kind: TestKind) -> str:
    if test_kind in ("OSZT", "ISZT", "OSTT", "ISTT"):
        return "Cohen's d"
    if test_kind == "ANOVA":
        return "Cohen's f"
    if test_kind == "Chi2":
        return "Cohen's w"
    raise ValueError(f"Unsupported test kind: {test_kind!r}")


def _validate_r(r: float) -> float:
    rv = float(r)
    if not math.isfinite(rv) or rv < 1.0:
        raise ValueError("Prior dispersion r must be finite and at least 1.")
    return rv


def _validate_omega_array(omega: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(omega, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("At least one prior mode omega value is required.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("Prior mode omega values must be finite and strictly positive.")
    return arr


def dnlnm(x: float | np.ndarray, tau2: float, r: float = 1.0, log: bool = False) -> float | np.ndarray:
    """Density of the non-local normal-moment distribution J(tau^2, r).

    p(x | tau^2, r) = |x|^(2r) / ((2*tau^2)^(r + 1/2) * Gamma(r + 1/2)) * exp(-x^2 / (2*tau^2))
    """
    t2 = float(tau2)
    rv = float(r)
    if not math.isfinite(t2) or t2 <= 0.0:
        raise ValueError("tau2 must be finite and strictly positive.")
    if not math.isfinite(rv) or rv < 0.0:
        raise ValueError("r must be finite and non-negative.")

    scalar = np.isscalar(x)
    arr = np.asarray(x, dtype=np.float64)
    log_norm = (rv + 0.5) * math.log(2.0 * t2) + math.lgamma(rv + 0.5)
    out = np.full(arr.shape, -np.inf, dtype=np.float64)
    nz = np.abs(arr) > 0.0
    if np.any(nz):
        ax = np.abs(arr[nz])
        out[nz] = 2.0 * rv * np.log(ax) - log_norm - (ax * ax) / (2.0 * t2)
    if rv == 0.0:
        out[~nz] = -log_norm
    res = out if log else np.exp(out)
    return float(res) if scalar else res


def tau2_from_omega_z_t(omega: float, n_eff: float, r: float) -> float:
    """Normal-moment scale tau^2 placing prior modes at +/- sqrt(n_eff) * omega."""
    return (n_eff * omega * omega) / (2.0 * r)


def tau2_from_omega_gamma(omega: float, n: float, k: float, r: float) -> float:
    """Gamma prior scale tau^2 placing G[k/2 + r, 1/(2*tau^2)] mode at n * omega^2."""
    return (n * omega * omega) / (k + 2.0 * r - 2.0)


def log_bf10_z_single(
    z_stat: float, tau2: float, r: float = 1.0, alternative: Alternative = "two.sided"
) -> float:
    """Exact log BF10 for a z-statistic under a normal-moment prior J(tau^2, r)."""
    return jbayes.bff_z_logbf10(z_stat, tau2, r, alternative)


def log_bf10_chi2_single(chi2_stat: float, df: float, tau2: float, r: float = 1.0) -> float:
    """Exact log BF10 for a chi²-statistic under Gamma(df/2 + r, rate = 1/(2*tau^2))."""
    return jbayes.bff_chi2_logbf10(chi2_stat, df, tau2, r)


def log_bf10_f_single(
    f_stat: float, df1: float, df2: float, tau2: float, r: float = 1.0
) -> float:
    """Exact log BF10 for an F(df1, df2) statistic under Gamma(df1/2 + r, 1/(2*tau^2))."""
    return jbayes.bff_f_logbf10(f_stat, df1, df2, tau2, r)


def log_bf10_t_single(
    t_stat: float, df: float, tau2: float, r: float = 1.0, alternative: Alternative = "two.sided"
) -> float:
    """Exact log BF10 for a t(df) statistic under a normal-moment prior J(tau^2, r)."""
    return jbayes.bff_t_logbf10(t_stat, df, tau2, r, alternative)


def _finalize_result(
    omega_arr: np.ndarray,
    log_bfs: list[float],
    tau2s: list[float],
    r: float,
    test_kind: TestKind,
    alternative: Alternative,
) -> BFFResult:
    best_idx = 0
    best_val = log_bfs[0]
    for i in range(1, len(log_bfs)):
        v = log_bfs[i]
        if math.isfinite(v) and (not math.isfinite(best_val) or v > best_val):
            best_val = v
            best_idx = i
    return BFFResult(
        omega=[float(x) for x in omega_arr.tolist()],
        log_bf10=log_bfs,
        log_bf_h1=float(best_val),
        omega_h1=float(omega_arr[best_idx]),
        r=float(r),
        test_kind=test_kind,
        alternative=alternative,
        effect_size_name=effect_size_name(test_kind),
        tau2=tau2s,
    )


def z_test_bff(
    z_stat: float,
    *,
    one_sample: bool = True,
    n: float | None = None,
    n1: float | None = None,
    n2: float | None = None,
    alternative: Alternative = "two.sided",
    r: float = 1.0,
    omega: float | Sequence[float] | np.ndarray | None = None,
    omega_sequence: Sequence[float] | np.ndarray | None = None,
) -> BFFResult:
    """Compute a one-sample or independent-samples z-test Bayes Factor Function."""
    rv = _validate_r(r)
    z = float(z_stat)
    if not math.isfinite(z):
        raise ValueError("Z-statistic must be finite.")
    if one_sample:
        if n is None or not math.isfinite(float(n)) or float(n) < 1.0:
            raise ValueError("Sample size must be finite and at least 1.")
        n_eff = float(n)
        kind: TestKind = "OSZT"
    else:
        if n1 is None or n2 is None:
            raise ValueError("Both group sample sizes are required for independent-samples z-test.")
        fn1, fn2 = float(n1), float(n2)
        if not (math.isfinite(fn1) and math.isfinite(fn2)) or fn1 < 1.0 or fn2 < 1.0:
            raise ValueError("Group sample sizes must be finite and at least 1.")
        n_eff = (fn1 * fn2) / (fn1 + fn2)
        kind = "ISZT"

    grid = (
        _validate_omega_array([omega] if np.isscalar(omega) else omega)
        if omega is not None
        else _validate_omega_array(DEFAULT_OMEGA_SEQUENCE if omega_sequence is None else omega_sequence)
    )
    tau2s = [tau2_from_omega_z_t(float(w), n_eff, rv) for w in grid]
    log_bfs = jbayes.bff_z_grid(z, tau2s, rv, alternative)
    return _finalize_result(grid, log_bfs, tau2s, rv, kind, alternative)


def t_test_bff(
    t_stat: float,
    *,
    one_sample: bool = True,
    n: float | None = None,
    n1: float | None = None,
    n2: float | None = None,
    alternative: Alternative = "two.sided",
    r: float = 1.0,
    omega: float | Sequence[float] | np.ndarray | None = None,
    omega_sequence: Sequence[float] | np.ndarray | None = None,
) -> BFFResult:
    """Compute a one-sample or independent-samples t-test Bayes Factor Function."""
    rv = _validate_r(r)
    t = float(t_stat)
    if not math.isfinite(t):
        raise ValueError("T-statistic must be finite.")
    if one_sample:
        if n is None or not math.isfinite(float(n)) or float(n) < 2.0:
            raise ValueError("Sample size must be finite and at least 2 for a one-sample t-test.")
        fn = float(n)
        n_eff = fn
        df = fn - 1.0
        kind: TestKind = "OSTT"
    else:
        if n1 is None or n2 is None:
            raise ValueError("Both group sample sizes are required for independent-samples t-test.")
        fn1, fn2 = float(n1), float(n2)
        if not (math.isfinite(fn1) and math.isfinite(fn2)) or fn1 < 1.0 or fn2 < 1.0:
            raise ValueError("Group sample sizes must be finite and at least 1.")
        if fn1 + fn2 <= 2.0:
            raise ValueError("Combined sample size (n1 + n2) must be at least 3 for an independent-samples t-test.")
        n_eff = (fn1 * fn2) / (fn1 + fn2)
        df = fn1 + fn2 - 2.0
        kind = "ISTT"

    grid = (
        _validate_omega_array([omega] if np.isscalar(omega) else omega)
        if omega is not None
        else _validate_omega_array(DEFAULT_OMEGA_SEQUENCE if omega_sequence is None else omega_sequence)
    )
    tau2s = [tau2_from_omega_z_t(float(w), n_eff, rv) for w in grid]
    log_bfs = jbayes.bff_t_grid(t, df, tau2s, rv, alternative)
    return _finalize_result(grid, log_bfs, tau2s, rv, kind, alternative)


def f_test_bff(
    f_stat: float,
    *,
    n: float,
    df1: float,
    df2: float,
    r: float = 1.0,
    omega: float | Sequence[float] | np.ndarray | None = None,
    omega_sequence: Sequence[float] | np.ndarray | None = None,
) -> BFFResult:
    """Compute an F-test (ANOVA) Bayes Factor Function."""
    rv = _validate_r(r)
    f = float(f_stat)
    fn = float(n)
    k = float(df1)
    m = float(df2)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError("F-statistic must be finite and non-negative.")
    if not math.isfinite(fn) or fn < 1.0:
        raise ValueError("Sample size must be finite and at least 1.")
    if not math.isfinite(k) or k < 1.0:
        raise ValueError("Numerator degrees of freedom (df1) must be finite and at least 1.")
    if not math.isfinite(m) or m < 1.0:
        raise ValueError("Denominator degrees of freedom (df2) must be finite and at least 1.")

    grid = (
        _validate_omega_array([omega] if np.isscalar(omega) else omega)
        if omega is not None
        else _validate_omega_array(DEFAULT_OMEGA_SEQUENCE if omega_sequence is None else omega_sequence)
    )
    tau2s = [tau2_from_omega_gamma(float(w), fn, k, rv) for w in grid]
    log_bfs = jbayes.bff_f_grid(f, k, m, tau2s, rv)
    return _finalize_result(grid, log_bfs, tau2s, rv, "ANOVA", "two.sided")


def chi2_test_bff(
    chi2_stat: float,
    *,
    n: float,
    df: float,
    r: float = 1.0,
    omega: float | Sequence[float] | np.ndarray | None = None,
    omega_sequence: Sequence[float] | np.ndarray | None = None,
) -> BFFResult:
    """Compute a Chi²-test Bayes Factor Function."""
    rv = _validate_r(r)
    h = float(chi2_stat)
    fn = float(n)
    k = float(df)
    if not math.isfinite(h) or h < 0.0:
        raise ValueError("Chi² statistic must be finite and non-negative.")
    if not math.isfinite(fn) or fn < 1.0:
        raise ValueError("Sample size must be finite and at least 1.")
    if not math.isfinite(k) or k < 1.0:
        raise ValueError("Degrees of freedom must be finite and at least 1.")

    grid = (
        _validate_omega_array([omega] if np.isscalar(omega) else omega)
        if omega is not None
        else _validate_omega_array(DEFAULT_OMEGA_SEQUENCE if omega_sequence is None else omega_sequence)
    )
    tau2s = [tau2_from_omega_gamma(float(w), fn, k, rv) for w in grid]
    log_bfs = jbayes.bff_chi2_grid(h, k, tau2s, rv)
    return _finalize_result(grid, log_bfs, tau2s, rv, "Chi2", "two.sided")


def support_interval(
    omega: Sequence[float],
    log_bf10: Sequence[float],
    threshold_bf: float = 3.0,
) -> tuple[float | None, float | None]:
    """Return the lowest and highest omega achieving BF10 >= threshold_bf (linear interp)."""
    thr = math.log(float(threshold_bf))
    above = [i for i, y in enumerate(log_bf10) if math.isfinite(y) and y >= thr]
    if not above:
        return (None, None)

    lo_i = above[0]
    hi_i = above[-1]

    if lo_i > 0 and math.isfinite(log_bf10[lo_i - 1]):
        y0, y1 = log_bf10[lo_i - 1], log_bf10[lo_i]
        frac = (thr - y0) / (y1 - y0) if y1 != y0 else 0.0
        lo = omega[lo_i - 1] + frac * (omega[lo_i] - omega[lo_i - 1])
    else:
        lo = omega[lo_i]

    if hi_i + 1 < len(omega) and math.isfinite(log_bf10[hi_i + 1]):
        y0, y1 = log_bf10[hi_i], log_bf10[hi_i + 1]
        frac = (thr - y0) / (y1 - y0) if y1 != y0 else 0.0
        hi = omega[hi_i] + frac * (omega[hi_i + 1] - omega[hi_i])
    else:
        hi = omega[hi_i]

    return (float(lo), float(hi))


def bf_from_log_bf(log_bf10: float, bf_type: str) -> float:
    """Recode natural log(BF10) into BF10, BF01, or LogBF10 safely via `jasp_bayes.recode_bf`."""
    return jbayes.recode_bf(jbayes.safe_exp(log_bf10), bf_type, log_bf10=log_bf10)


def check_scipy_nct_sanity() -> bool:
    """Helper indicating SciPy special/stats availability (used in diagnostics/tests)."""
    return hasattr(stats, "nct") and hasattr(special, "log_ndtr")
