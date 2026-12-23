"""Exact closed-form and numerically stable Bayes Factor Functions (BFF) math engine.

Implements the non-local normal-moment and gamma prior Bayes factor functions
from:
  - Johnson, V. E., Pramanik, S., & Shudde, R. (2023). Bayes factor functions
    for reporting outcomes of hypothesis tests. PNAS, 120(8), e2217331120.
  - Datta, S., Guha, R., Shudde, R., & Johnson, V. E. (2025). Bayes factors
    functions based on test statistics and non-local moment prior densities.
    Statistics & Probability Letters, 219, 110330.

All core computations operate in log space to avoid overflow/underflow and
catastrophic cancellation across extreme test statistics, sample sizes, and
fractional dispersion orders `r >= 1`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy import integrate, optimize, special, stats

Alternative = Literal["two.sided", "greater", "less"]
TestKind = Literal["OSZT", "ISZT", "OSTT", "ISTT", "ANOVA", "Chi2"]

# Default grid matching BFF::*_test_BFF (`seq(0.01, 3, by = 0.01)`).
DEFAULT_OMEGA_SEQUENCE: np.ndarray = np.round(np.arange(0.01, 3.0001, 0.01), 2)

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)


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


def _is_pos_int(x: float) -> bool:
    return x >= 1.0 and abs(x - round(x)) <= 1e-12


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


def _logsumexp_pair(a: float, b: float) -> float:
    if math.isinf(a) and a < 0.0:
        return b
    if math.isinf(b) and b < 0.0:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _log_pochhammer(a: float, j: int) -> float:
    if j == 0:
        return 0.0
    return math.lgamma(a + j) - math.lgamma(a)


def _log_hyp1f1_b_plus_r(b: float, r: float, w: float) -> float:
    """Compute log(1F1(b + r; b; w)) for b > 0, r >= 0, w >= 0 with zero cancellation."""
    if w == 0.0:
        return 0.0
    if r == 0.0:
        return w
    if abs(r - 1.0) <= 1e-12:
        return w + math.log1p(w / b)

    # Exact Kummer finite polynomial for integer r >= 1:
    # 1F1(b + r; b; w) = exp(w) * sum_{j=0}^r C(r, j) * w^j / (b)_j
    if _is_pos_int(r):
        ri = int(round(r))
        log_w = math.log(w)
        log_terms = [
            math.lgamma(ri + 1.0)
            - math.lgamma(j + 1.0)
            - math.lgamma(ri - j + 1.0)
            + j * log_w
            - _log_pochhammer(b, j)
            for j in range(ri + 1)
        ]
        m = max(log_terms)
        return w + m + math.log(math.fsum(math.exp(t - m) for t in log_terms))

    # Strictly positive power series summed outwards from peak index j0 ~ w + r.
    a = b + r
    log_w = math.log(w)
    j0 = max(0, int(round(w + r)))

    def _log_term(j: int) -> float:
        return (
            _log_pochhammer(a, j)
            - _log_pochhammer(b, j)
            + j * log_w
            - math.lgamma(j + 1.0)
        )

    peak = _log_term(j0)
    # One-step polish if peak is slightly shifted for moderate r.
    while j0 > 0:
        cand = peak + math.log(j0) + math.log(b + j0 - 1.0) - log_w - math.log(a + j0 - 1.0)
        if cand > peak:
            j0 -= 1
            peak = cand
        else:
            break
    while True:
        cand = peak + math.log(a + j0) + log_w - math.log(b + j0) - math.log(j0 + 1.0)
        if cand > peak:
            j0 += 1
            peak = cand
        else:
            break

    total = 1.0
    cutoff = -42.0

    # Sum upward from j0.
    cur = peak
    j = j0
    while True:
        cur = cur + math.log(a + j) + log_w - math.log(b + j) - math.log(j + 1.0)
        j += 1
        diff = cur - peak
        if diff < cutoff:
            break
        total += math.exp(diff)

    # Sum downward from j0.
    cur = peak
    j = j0
    while j > 0:
        cur = cur + math.log(j) + math.log(b + j - 1.0) - log_w - math.log(a + j - 1.0)
        j -= 1
        diff = cur - peak
        if diff < cutoff:
            break
        total += math.exp(diff)

    return peak + math.log(total)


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


def _log_int_pos_half_normal_moment(t0: float, r: float) -> float:
    """Compute log( int_0^inf y^(2r) * phi(y - t0) dy ) stably for any t0 in R, r >= 1."""
    # Exact closed form for r == 1 when t0 >= -2 (no cancellation).
    if abs(r - 1.0) <= 1e-12 and t0 >= -2.0:
        phi = math.exp(-0.5 * t0 * t0 - _LOG_SQRT_2PI)
        cdf = float(special.ndtr(t0))
        val = (1.0 + t0 * t0) * cdf + t0 * phi
        if val > 0.0:
            return math.log(val)

    # Shift log integrand g(y) = 2r log(y) - 0.5*(y - t0)^2 - 0.5*log(2*pi) by its unique mode y* > 0.
    disc = math.hypot(t0, math.sqrt(8.0 * r))
    y_star = 0.5 * (t0 + disc) if t0 >= 0.0 else (4.0 * r) / (disc - t0)
    two_r = 2.0 * r

    def _log_g(y: float) -> float:
        return two_r * math.log(y) - 0.5 * (y - t0) * (y - t0) - _LOG_SQRT_2PI

    g_star = _log_g(y_star)
    # Local curvature -g''(y*) = 2r / y*^2 + 1 => width sigma_eff <= 1.0.
    sigma_eff = 1.0 / math.sqrt(two_r / (y_star * y_star) + 1.0)
    lo = max(0.0, y_star - 16.0 * sigma_eff)
    hi = y_star + 16.0 * sigma_eff

    def _integrand(y: float) -> float:
        if y <= 0.0:
            return 0.0
        d = _log_g(y) - g_star
        if d < -700.0:
            return 0.0
        return math.exp(d)

    val, _ = integrate.quad(_integrand, lo, hi, points=[y_star], epsabs=0.0, epsrel=1e-12, limit=200)
    if val <= 0.0:
        return float("-inf")
    return g_star + math.log(val)


def log_bf10_z_single(
    z_stat: float, tau2: float, r: float = 1.0, alternative: Alternative = "two.sided"
) -> float:
    """Exact log BF10 for a z-statistic under a normal-moment prior J(tau^2, r)."""
    a = tau2 / (1.0 + tau2)
    z2 = z_stat * z_stat

    if alternative == "two.sided":
        w = 0.5 * a * z2
        return -(r + 0.5) * math.log1p(tau2) + _log_hyp1f1_b_plus_r(0.5, r, w)

    z_dir = z_stat if alternative == "greater" else -z_stat
    t0 = math.sqrt(a) * z_dir
    log_int = _log_int_pos_half_normal_moment(t0, r)
    # log(BF10_+) = log(2) - (r + 0.5)*log(1+tau^2) - r*log(2) - lgamma(r + 0.5) + 0.5*log(pi) + 0.5*t0^2 + log_int
    # Check constant carefully:
    # 2 * sqrt(2*pi*a) * a^r / ((2*tau^2)^(r + 0.5) * Gamma(r + 0.5)) * int_0^inf y^(2r) phi(y - t0) dy
    # = 2 * sqrt(pi) * (1 + tau^2)^(-(r + 0.5)) / (2^r * Gamma(r + 0.5)) * int
    const = (
        (1.0 - r) * _LOG_2
        + 0.5 * math.log(math.pi)
        - (r + 0.5) * math.log1p(tau2)
        - math.lgamma(r + 0.5)
    )
    return const + 0.5 * t0 * t0 + log_int


def log_bf10_chi2_single(chi2_stat: float, df: float, tau2: float, r: float = 1.0) -> float:
    """Exact log BF10 for a chi²-statistic under Gamma(df/2 + r, rate = 1/(2*tau^2))."""
    k = float(df)
    a = tau2 / (1.0 + tau2)
    w = 0.5 * a * chi2_stat
    return -(0.5 * k + r) * math.log1p(tau2) + _log_hyp1f1_b_plus_r(0.5 * k, r, w)


def _log_int_chi2_mixture(
    df_mix: float,
    log_cond_fn,
    guess_w: float,
) -> float:
    """Compute log E_{W ~ chi2(df_mix)}[ exp(log_cond_fn(W)) ] in u = log(W) coordinates."""
    half_d = 0.5 * df_mix
    log_norm = half_d * _LOG_2 + math.lgamma(half_d)

    def _log_integrand(u: float) -> float:
        if u > 700.0:
            return float("-inf")
        w = math.exp(u)
        if w <= 0.0:
            return float("-inf")
        return half_d * u - 0.5 * w - log_norm + log_cond_fn(w)

    u_guess = math.log(max(guess_w, 1e-6))
    # Bracket the mode around u_guess.
    lo = u_guess - 6.0
    hi = u_guess + 6.0
    step = 4.0
    f_g = _log_integrand(u_guess)
    for _ in range(10):
        if _log_integrand(lo) < f_g:
            break
        u_guess = lo
        f_g = _log_integrand(u_guess)
        lo -= step
        step *= 1.5
    step = 4.0
    for _ in range(10):
        if _log_integrand(hi) < f_g:
            break
        u_guess = hi
        f_g = _log_integrand(u_guess)
        hi += step
        step *= 1.5

    res = optimize.minimize_scalar(lambda u: -_log_integrand(u), bounds=(lo, hi), method="bounded")
    u_star = float(res.x)
    f_star = _log_integrand(u_star)

    # Expand integration bounds until integrand falls below exp(-45) * peak.
    left = u_star
    span = 1.0
    while left > -50.0 and _log_integrand(left) > f_star - 45.0:
        left -= span
        span *= 1.6
    right = u_star
    span = 1.0
    while right < 700.0 and _log_integrand(right) > f_star - 45.0:
        right += span
        span *= 1.6

    def _scaled(u: float) -> float:
        d = _log_integrand(u) - f_star
        if d < -700.0:
            return 0.0
        return math.exp(d)

    val, _ = integrate.quad(_scaled, left, right, points=[u_star], epsabs=0.0, epsrel=1e-11, limit=200)
    if val <= 0.0:
        return float("-inf")
    return f_star + math.log(val)


def log_bf10_f_single(
    f_stat: float, df1: float, df2: float, tau2: float, r: float = 1.0
) -> float:
    """Exact log BF10 for an F(df1, df2) statistic under Gamma(df1/2 + r, 1/(2*tau^2))."""
    k = float(df1)
    m = float(df2)
    if f_stat == 0.0:
        return -(0.5 * k + r) * math.log1p(tau2)

    kf = k * f_stat
    denom_x = kf + m
    x = kf / denom_x
    a = tau2 / (1.0 + tau2)
    q = a * x
    # Cancellation-free 1 - q = (m * (1 + tau2) + k * f) / ((1 + tau2) * (k * f + m)).
    one_minus_q = (m * (1.0 + tau2) + kf) / ((1.0 + tau2) * denom_x)
    log_one_minus_q = math.log(one_minus_q)

    if abs(r - 1.0) <= 1e-12:
        return (
            -(0.5 * k + 1.0) * math.log1p(tau2)
            - (0.5 * (k + m) + 1.0) * log_one_minus_q
            + math.log1p((m / k) * q)
        )

    # Finite strictly non-negative polynomial for integer r <= m / 2.
    if _is_pos_int(r) and r <= 0.5 * m + 1e-12:
        ri = int(round(r))
        half_m = 0.5 * m
        half_k = 0.5 * k
        log_q = math.log(q)
        log_terms = [0.0]
        cur = 0.0
        for j in range(1, ri + 1):
            factor = (half_m - (j - 1)) * (ri - (j - 1)) / ((half_k + (j - 1)) * j)
            if factor <= 0.0:
                break
            cur += math.log(factor) + log_q
            log_terms.append(cur)
        mx = max(log_terms)
        log_poly = mx + math.log(math.fsum(math.exp(t - mx) for t in log_terms))
        return (
            -(0.5 * k + r) * math.log1p(tau2)
            - (0.5 * (k + m) + r) * log_one_minus_q
            + log_poly
        )

    # General fractional r (or integer r > m/2): exact chi2(k+m) mixture over Theorem 3.
    # For W ~ chi2(k + m), BF10(f) = E_W[ BF10_chi2(W * x | k, tau2, r) ].
    # Peak of integrand is around (k + m + 2r) / (1 - q).
    guess_w = (k + m + 2.0 * r) / max(one_minus_q, 1e-12)
    return _log_int_chi2_mixture(
        k + m,
        lambda w: log_bf10_chi2_single(w * x, k, tau2, r),
        guess_w,
    )


def log_bf10_t_single(
    t_stat: float, df: float, tau2: float, r: float = 1.0, alternative: Alternative = "two.sided"
) -> float:
    """Exact log BF10 for a t(df) statistic under a normal-moment prior J(tau^2, r)."""
    nu = float(df)
    if alternative == "two.sided":
        # Two-sided t_nu(lambda) is identical to F_{1, nu}(lambda^2) at f = t^2.
        return log_bf10_f_single(t_stat * t_stat, 1.0, nu, tau2, r)

    # Asymptotic limit for huge df where t -> z within < 1e-7.
    if nu > 1e7:
        return log_bf10_z_single(t_stat, tau2, r, alternative)

    # Exact representation:
    # BF10_+(t | nu, tau2, r) = E_{W ~ chi2(nu + 1)}[ BF10_z_+(t * sqrt(W / (nu + t^2)) | tau2, r) ].
    t2 = t_stat * t_stat
    scale_sq = t2 / (nu + t2)
    a = tau2 / (1.0 + tau2)
    sign = 1.0 if (t_stat >= 0.0) == (alternative == "greater") else -1.0
    # Peak W: if aligned with alternative, W*(1 - a*scale_sq) ~ nu + 1 + 2r; else ~ nu + 1 + 2r.
    denom = max(1.0 - a * scale_sq, 1e-12) if sign > 0.0 else 1.0
    guess_w = (nu + 1.0 + 2.0 * r) / denom

    return _log_int_chi2_mixture(
        nu + 1.0,
        lambda w: log_bf10_z_single(t_stat * math.sqrt(w / (nu + t2)), tau2, r, alternative),
        guess_w,
    )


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
    log_bfs = [log_bf10_z_single(z, t2, rv, alternative) for t2 in tau2s]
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
    log_bfs = [log_bf10_t_single(t, df, t2, rv, alternative) for t2 in tau2s]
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
    log_bfs = [log_bf10_f_single(f, k, m, t2, rv) for t2 in tau2s]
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
    log_bfs = [log_bf10_chi2_single(h, k, t2, rv) for t2 in tau2s]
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
    """Recode natural log(BF10) into BF10, BF01, or LogBF10 safely."""
    if math.isnan(log_bf10):
        return float("nan")
    if bf_type == "LogBF10":
        return float(log_bf10)
    signed = -log_bf10 if bf_type == "BF01" else log_bf10
    if signed > 709.782712893384:
        return float("inf")
    if signed < -745.1332191019412:
        return 0.0
    return float(math.exp(signed))


def check_scipy_nct_sanity() -> bool:
    """Helper indicating SciPy special/stats availability (used in diagnostics/tests)."""
    return hasattr(stats, "nct") and hasattr(special, "log_ndtr")
