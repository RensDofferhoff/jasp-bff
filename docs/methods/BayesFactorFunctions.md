# Methods Card: Bayes Factor Functions (`jaspBFFNeo` — All 6 Analyses)

> **Tier 2 Analysis Specification** — Maps QML options, `jaspBayesCore` Rust engine dispatch, `@jasp.step` caching, tables, Vega-Lite v6 plots, and footnotes across all 6 analyses in `jasp-bff` (`src/jasp_bff/{engine,analyses,plots}.py`). Full mathematical derivations, polar/ray substitution proofs, quadrature tolerances, and 35-digit `mpmath` + `BFF 5.0.0` verification checkpoints live in Tier 1 Chapter 15 ([`15-bff.md`](../../../../tmp/jaspbayes-rs/docs/methods/15-bff.md)).

- **Module ID:** `jaspBFFNeo` (`jasp_bff`)
- **Analyses (6):**
  1. `bffOneSampleZTest` (One-Sample $z$ Test BFF; kind `"OSZT"`)
  2. `bffIndependentSamplesZTest` (Independent-Samples $z$ Test BFF; kind `"ISZT"`)
  3. `bffOneSampleTTest` (One-Sample $t$ Test BFF; kind `"OSTT"`)
  4. `bffIndependentSamplesTTest` (Independent-Samples $t$ Test BFF; kind `"ISTT"`)
  5. `bffANOVA` (ANOVA $F$ Test BFF; kind `"ANOVA"`)
  6. `bffChi2` ($\chi^2$ Test BFF; kind `"Chi2"`)
- **Linked Tier 1 Engine Chapter:** [`jaspBayesCore/docs/methods/15-bff.md`](https://github.com/jasp-stats/jaspBayesCore/blob/main/docs/methods/15-bff.md) (Eqs. `(0.1)`–`(0.2)`, `(1.1)`–`(1.3)`, `(2.1)`, `(3.1)`, `(4.1)`–`(4.3)`, `(5.1)`).
- **Engine Dispatch:** Thin Python API in `src/jasp_bff/engine.py` (`z_test_bff`, `t_test_bff`, `f_test_bff`, `chi2_test_bff`, `log_bf10_*_single`) delegates through `jasp_bayes` (`bff_*_logbf10`, `bff_*_grid`) to the pure-Rust log-space `jaspBayesCore` module (`crates/jaspbayes-core/src/bff/mod.rs`, exposed via `jaspbayes_rs`). Python retains `BFFResult`, `dnlnm`, `tau2_from_omega_*`, `support_interval`, and `bf_from_log_bf`.
- **Reference R Implementation:** `jaspBFF` + CRAN `BFF 5.0.0` (`z_test_BFF`, `t_test_BFF`, `f_test_BFF`, `chi2_test_BFF`).

---

## 1. Statistical Models & Hypotheses

A Bayes Factor Function (BFF) expresses $\mathrm{BF}_{10}(\omega)$ as a continuous function of the standardized prior mode $\omega > 0$ (Cohen's $d$ for $z$ and $t$ tests, Cohen's $f$ for ANOVA, Cohen's $w$ for $\chi^2$ tests) under a family of non-local moment priors parameterized by prior dispersion order $r \ge 1$ (default $r = 1$; integer or fractional $r \ge 1$ supported):

- **$z$ and $t$ tests (`OSZT`, `ISZT`, `OSTT`, `ISTT`):** Normal-moment prior $J(\tau^2, r)$ with $\tau^2(\omega) = n_{\mathrm{eff}} \omega^2 / (2r)$, where $n_{\mathrm{eff}} = n$ (one-sample) or $n_1 n_2 / (n_1 + n_2)$ (independent). See Tier 1 `15-bff.md` Eq. `(0.1)`, Eqs. `(1.1)`–`(1.3)` ($z$ test), and Eqs. `(4.1)`–`(4.3)` ($t$ test, including the exact 1D polar/ray substitution for one-sided hypotheses).
- **ANOVA ($F$) and $\chi^2$ tests (`ANOVA`, `Chi2`):** Non-local Gamma prior $\mathrm{Gamma}(k/2 + r, 1/(2\tau^2))$ with $\tau^2(\omega) = n \omega^2 / (k + 2r - 2)$, where $k = \mathrm{df}_1$ (`ANOVA`) or $k = \mathrm{df}$ (`Chi2`). See Tier 1 `15-bff.md` Eq. `(0.2)`, Eq. `(2.1)` ($\chi^2$ test), and Eq. `(3.1)` ($F$ test).
- **Default grid & summary:** All 6 analyses evaluate the 300-point grid $\omega \in \lbrace 0.01, 0.02, \dots, 3.00 \rbrace$ (`DEFAULT_OMEGA_SEQUENCE`) in a single Rust batch call (`bff_*_grid`, Tier 1 Eq. `(5.1)`), report $\max_\omega \mathrm{BF}_{10}(\omega)$ (or $\min_\omega \mathrm{BF}_{01}(\omega)$) and $\omega_{\mathrm{H1}}$, and compute the linearly interpolated moderate-evidence support interval $[\omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}]$ achieving $\mathrm{BF}_{10}(\omega) \ge 3$ (`support_interval`).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Applies To | Mathematical Role & Engine Dispatch |
|---|---|---|---|---|
| `zStatistic` / `tStatistic` / `fStatistic` / `chi2Statistic` | `z_statistic` / `t_statistic` / `f_statistic` / `chi2_statistic` | `0.0` | Respective test | Observed test statistic (parsed via `jasp.parse_formula_num`; $F \ge 0$, $\chi^2 \ge 0$). |
| `sampleSize` / `sampleSizeGroup1`, `sampleSizeGroup2` | `sample_size` / `sample_size_group_{1,2}` | `0` | One-sample, ANOVA, $\chi^2$ / Independent $z, t$ | Required integer sample size(s): $n \ge 1$ (`OSZT`, `ANOVA`, `Chi2`), $n \ge 2$ (`OSTT`), $n_1, n_2 \ge 1$ (`ISZT`), and $n_1 + n_2 \ge 3$ (`ISTT`). |
| `degreesOfFreedom1`, `degreesOfFreedom2` / `degreesOfFreedom` | `degrees_of_freedom_{1,2}` / `degrees_of_freedom` | `0` | `bffANOVA` / `bffChi2` | Integer degrees of freedom ($k \ge 1$, $m \ge 1$). |
| `alternativeHypothesis` | `alternative_hypothesis` | `"equal"` | `OSZT`, `ISZT`, `OSTT`, `ISTT` | `"equal"` $\to$ `"two.sided"`, `"greater"` $\to$ `"greater"`, `"less"` $\to$ `"less"`. Forced to `"equal"` on ANOVA and $\chi^2$. |
| `priorDispersionR` | `prior_dispersion_r` | `1.0` | All 6 | Non-local moment dispersion order $r \ge 1$ (integer or fractional). Adds dispersion and Datta et al. (2025) footnotes whenever $r \neq 1$. |
| `bayesFactorType` | `bayes_factor_type` | `"BF10"` | All 6 | `"BF10"`, `"BF01"`, or `"LogBF10"` (`bf_from_log_bf`); changes table headers (`max(BF10)`, `min(BF01)`, `Log(max[BF10])`) without recomputing CAS steps. |
| `bayesFactorWithPriorMode`, `bayesFactorWithPriorModeValue` | `bayes_factor_with_prior_mode{,_value}` | `False`, `1.0` | All 6 | Evaluates an additional single-point BFF table (`omegaTable`) and user-prior plot marker at $\omega_{\mathrm{user}} > 0$. |
| `plotBayesFactorFunction`, `plotBayesFactorFunctionAdditionalInfo` | `plot_bayes_factor_function{,_additional_info}` | `True`, `True` | All 6 | Toggles the Vega-Lite v6 BFF curve plot and the `max(BF)` / user-prior legend markers. |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `420`, `340` | All 6 | Clamped to `[200, 1600]` pixels. |

---

## 3. Input Validation, Guardrails & `@jasp.step` Caching

1. **Readiness check:** When sample sizes or degrees of freedom are still at their initial `0` defaults (`ready = False`), the analysis emits empty schema-preserving `summaryTable` (and `omegaTable` if enabled) with no error callout.
2. **Strict parsing & bounds:** Formula strings (including Unicode minus `\u2212`) parse via `jasp.parse_formula_num(..., allow_inf=False)`. Integer inputs reject fractional values (`abs(fv - round(fv)) > 1e-9`). Invalid statistics, $r < 1$, $\omega \le 0$, or insufficient $n$ / df emit a warning callout (`bffParseError`, `bffInputError`, or `bffOmegaError`) instead of crashing.
3. **Granular `@jasp.step(cache="auto")` boundaries:**
   - `_compute_bff_curve_step(test_kind, stat, n_or_n1, n2_or_df1, df2, alternative, r)` caches the full 300-point $\ln \mathrm{BF}_{10}(\omega)$ curve (computed in a single Rust `bff_*_grid` call) independently of `bayesFactorType`, `plotBayesFactorFunction*`, and `bayesFactorWithPriorMode*`.
   - `_compute_bff_omega_step(..., omega_value)` caches single-point user-mode evaluations separately so adjusting `bayesFactorWithPriorModeValue` never invalidates the main BFF curve.

---

## 4. Tables, Plots & Auxiliary Output

- **`summaryTable`:** Reports `max(BF10)` / `min(BF01)` / `Log(max[BF10])` and `Prior Mode` $\omega_{\mathrm{H1}}$, with footnotes naming the effect size (`Cohen's d`, `Cohen's f`, or `Cohen's w`), the $\mathrm{BF}_{10} \ge 3$ support interval $[\omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}]$ when attained, dispersion $r$ (if $r \neq 1$), Johnson, Pramanik, & Shudde (2023), and Datta, Guha, Shudde, & Johnson (2025) (if $r \neq 1$).
- **`omegaTable` (optional):** Single-row Bayes factor evaluated at `bayesFactorWithPriorModeValue`.
- **`bayesFactorFunctionPlot` (theme-free Vega-Lite v6):** Plots $\ln \mathrm{BF}_{10}(\omega)$ (or $\ln \mathrm{BF}_{01}(\omega)$ when `bayesFactorType = "BF01"`, never labeling the plot axis `LogBF10`) on a linear log-BF y-axis with Jeffreys evidence landmark ticks (`1/100` to `100`, switching automatically to clean natural-log ticks when values exceed $\pm \ln(100)$ by $> 1.5$ or span $> 14$ nats), Jeffreys dashed rules and band labels, and optional `BFF` maximum + `User prior` markers (`clip = True` on every mark).

---

## 5. Known Differences vs. `jaspBFF` / CRAN `BFF 5.0.0`

| Area | `jaspBFF` / CRAN `BFF 5.0.0` | NEO `jasp-bff` (`jaspBayesCore` Rust Engine) |
|---|---|---|
| **Large test statistics & extreme BFs** | Evaluates ${}_1F_1$ and Gamma ratios in linear space, risking overflow/underflow to `Inf` or `NaN` on extreme $z$, $t$, $F$, or $\chi^2$. | Operates strictly in log space across all 6 tests (`log_hyp1f1_minus_w`, cancellation-free $1 - q$ and $1 - \kappa$, Stirling-shifted $\chi^2$ mixture, bounded trigonometric ray integral), staying exact and finite across extreme statistics. |
| **Fractional dispersion $r \ge 1$ & one-sided $t$** | Uses general R numerical integration / linear-space hypergeometric calls (`t_test_BFF`). | Pure-Rust deterministic kernels: exact 1D polar/ray substitution with analytical mode & curvature (no nested 2D quadrature), Kummer polynomial for integer $r$, peak-centered series + Kummer asymptotic for fractional $r$. |
| **Support interval reporting** | Displays only the point maximizer $\omega_{\mathrm{H1}}$. | Also computes and displays a linearly interpolated moderate-evidence support interval ($\mathrm{BF}_{10} \ge 3$) in `summaryTable` footnotes whenever attained on $[0.01, 3.00]$. |
| **Plot axis stability** | `jaspGraphs::PlotRobustnessSequential` can fail on extreme BF ranges with log-scale transforms. | Uses a linear $\ln \mathrm{BF}$ coordinate system with custom Vega tick expressions for Jeffreys landmarks (`1/100`–`100`) and smooth fallback to natural-log ticks. |
