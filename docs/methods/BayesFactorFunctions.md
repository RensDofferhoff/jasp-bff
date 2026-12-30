# Methods Card: Bayes Factor Functions (`jaspBFFNeo` — All 6 Analyses)

> **Tier 2 Analysis Specification** — Maps QML options, exact non-local normal-moment and Gamma prior Bayes Factor Function (BFF) derivations, log-space numerical algorithms, `@jasp.step` caching, tables, Vega-Lite v6 plots, and footnotes across all 6 analyses in `jasp-bff` (`src/jasp_bff/{engine,analyses,plots}.py`).

- **Module ID:** `jaspBFFNeo` (`jasp_bff`)
- **Analyses (6):**
  1. `bffOneSampleZTest` (One-Sample $z$ Test BFF; kind `"OSZT"`)
  2. `bffIndependentSamplesZTest` (Independent-Samples $z$ Test BFF; kind `"ISZT"`)
  3. `bffOneSampleTTest` (One-Sample $t$ Test BFF; kind `"OSTT"`)
  4. `bffIndependentSamplesTTest` (Independent-Samples $t$ Test BFF; kind `"ISTT"`)
  5. `bffANOVA` (ANOVA $F$ Test BFF; kind `"ANOVA"`)
  6. `bffChi2` ($\chi^2$ Test BFF; kind `"Chi2"`)
- **Core Math Engine:** Self-contained pure Python + NumPy + SciPy log-space engine in `src/jasp_bff/engine.py` (`z_test_bff`, `t_test_bff`, `f_test_bff`, `chi2_test_bff`, `dnlnm`, `support_interval`), implementing Johnson, Pramanik, & Shudde (2023) and Datta, Guha, Shudde, & Johnson (2025).
- **Reference R Implementation:** `jaspBFF` + CRAN `BFF` (`z_test_BFF`, `t_test_BFF`, `F_test_BFF`, `chi2_test_BFF`).

---

## 1. Statistical Models, Non-Local Moment Priors & Exact BFF Formulas

A Bayes Factor Function (BFF) expresses the Bayes factor $\mathrm{BF}_{10}(\omega)$ as a continuous function of the standardized prior mode $\omega > 0$ (Cohen's $d$ for $z$ and $t$ tests, Cohen's $f$ for ANOVA, Cohen's $w$ for $\chi^2$ tests) under a family of non-local moment priors parameterized by prior dispersion order $r \ge 1$ (default $r = 1$; integer or fractional $r \ge 1$ supported).

### 1.1 Non-Local Normal-Moment & Gamma Prior Families — Eq. `(1)`

- **$z$ and $t$ tests (`OSZT`, `ISZT`, `OSTT`, `ISTT`):** On the noncentrality parameter $\lambda$, the alternative places the non-local normal-moment density $J(\tau^2, r)$ (`dnlnm`), whose symmetric modes sit at $\pm \sqrt{2 r \tau^2} = \pm \sqrt{n_{\mathrm{eff}}} \omega$ (with $n_{\mathrm{eff}} = n$ for one-sample tests and $n_{\mathrm{eff}} = n_1 n_2 / (n_1 + n_2)$ for independent-samples tests):
  ```math
  p(\lambda \mid \tau^2, r) = \frac{\lvert \lambda \rvert^{2r}}{(2\tau^2)^{r + 1/2}\,\Gamma(r + 1/2)} \exp\!\left(-\frac{\lambda^2}{2\tau^2}\right),
  \qquad
  \tau^2(\omega) = \frac{n_{\mathrm{eff}}\,\omega^2}{2r}.
  \tag{1}
  ```
  One-sided alternatives (`greater` / `less`) restrict Eq. `(1)` to $\lambda > 0$ or $\lambda < 0$ with normalizing factor $2$.
- **ANOVA ($F$) and $\chi^2$ tests (`ANOVA`, `Chi2`):** On the noncentrality parameter $\lambda > 0$ with numerator/test degrees of freedom $k$ ($k = \mathrm{df}_1$ for ANOVA; $k = \mathrm{df}$ for $\chi^2$), the alternative places a non-local Gamma prior $\lambda \sim \mathrm{Gamma}\bigl(k/2 + r,\ \text{rate} = 1/(2\tau^2)\bigr)$ whose mode $(k + 2r - 2)\tau^2$ equals $n\omega^2$:
  ```math
  p(\lambda \mid \tau^2, k, r) = \frac{\lambda^{k/2 + r - 1}}{(2\tau^2)^{k/2 + r}\,\Gamma(k/2 + r)} \exp\!\left(-\frac{\lambda}{2\tau^2}\right),
  \qquad
  \tau^2(\omega) = \frac{n\,\omega^2}{k + 2r - 2}.
  \tag{2}
  ```

### 1.2 Exact Log-Space Bayes Factor Functions — Eqs. `(3)`–`(6)`

Let $a = \tau^2 / (1 + \tau^2) \in (0, 1)$. All six analyses evaluate $\ln \mathrm{BF}_{10}(\omega)$ directly in log space (`engine.py`) without overflowing intermediate Gamma/hypergeometric factors:

1. **$z$ test (`log_bf10_z_single`, `z_test_bff`) — Eq. `(3)`:**
   ```math
   \ln \mathrm{BF}_{10}^{(z)}(z;\, \tau^2, r) =
   \begin{cases}
   -\!\left(r + \dfrac{1}{2}\right)\ln(1 + \tau^2) + \ln {}_1F_1\!\left(r + \dfrac{1}{2};\, \dfrac{1}{2};\, \dfrac{1}{2} a z^2\right), & \text{two-sided}, \\[12pt]
   (1 - r)\ln 2 + \dfrac{1}{2}\ln\pi - \!\left(r + \dfrac{1}{2}\right)\ln(1 + \tau^2) - \ln\Gamma\!\left(r + \dfrac{1}{2}\right) + \dfrac{1}{2} t_0^2 + \ln I_r(t_0), & \text{one-sided},
   \end{cases}
   \tag{3}
   ```
   where $t_0 = \sqrt{a} z_{\mathrm{dir}}$ ($z_{\mathrm{dir}} = z$ for `greater`, $-z$ for `less`) and $I_r(t_0) = \int_0^\infty y^{2r} \phi(y - t_0) dy$. For $r = 1$ and $t_0 \ge -2$, `_log_int_pos_half_normal_moment` uses the exact identity $I_1(t_0) = (1 + t_0^2)\Phi(t_0) + t_0 \phi(t_0)$; for $r > 1$ or deep opposing tails $t_0 < -2$, it shifts the log integrand by its unique positive mode $y^{\ast} = \frac{1}{2}\bigl(t_0 + \sqrt{t_0^2 + 8r}\bigr)$ (computed cancellation-free as $4r / (\sqrt{t_0^2 + 8r} - t_0)$ when $t_0 < 0$) and integrates over $[\max(0, y^{\ast} - 16\sigma_{\mathrm{eff}}), y^{\ast} + 16\sigma_{\mathrm{eff}}]$ via `scipy.integrate.quad` (`epsrel = 1e-12`).

2. **$\chi^2$ test (`log_bf10_chi2_single`, `chi2_test_bff`) — Eq. `(4)`:**
   ```math
   \ln \mathrm{BF}_{10}^{(\chi^2)}(h;\, k, \tau^2, r) = -\!\left(\frac{k}{2} + r\right)\ln(1 + \tau^2) + \ln {}_1F_1\!\left(\frac{k}{2} + r;\, \frac{k}{2};\, \frac{1}{2} a h\right).
   \tag{4}
   ```
   Both Eq. `(3)` and Eq. `(4)` evaluate $\ln {}_1F_1(b + r; b; w)$ via `_log_hyp1f1_b_plus_r`: exact $w + \ln(1 + w/b)$ when $r = 1$; Kummer's strictly positive finite polynomial $w + \ln \sum_{j=0}^{r} \binom{r}{j} w^j / (b)_j$ for integer $r \ge 2$; and a peak-centered outward power series (stopping at $-42$ nats below peak) for fractional $r > 1$.

3. **ANOVA $F$ test (`log_bf10_f_single`, `f_test_bff`) — Eq. `(5)`:**
   Let $k = \mathrm{df}_1$, $m = \mathrm{df}_2$, $x = kF / (kF + m)$, $q = a x$, and compute $1 - q = [m(1 + \tau^2) + kF] / [(1 + \tau^2)(kF + m)]$ without cancellation. For $F = 0$, $\ln \mathrm{BF}_{10} = -(k/2 + r)\ln(1 + \tau^2)$. Otherwise:
   ```math
   \ln \mathrm{BF}_{10}^{(F)}(F;\, k, m, \tau^2, r) =
   \begin{cases}
   -\!\left(\dfrac{k}{2} + 1\right)\ln(1 + \tau^2) - \!\left(\dfrac{k + m}{2} + 1\right)\ln(1 - q) + \ln\!\left(1 + \dfrac{m}{k} q\right), & r = 1, \\[12pt]
   -\!\left(\dfrac{k}{2} + r\right)\ln(1 + \tau^2) - \!\left(\dfrac{k + m}{2} + r\right)\ln(1 - q) + \ln \displaystyle\sum_{j=0}^{r} \binom{r}{j}\frac{\prod_{i=0}^{j-1}(m/2 - i)}{(k/2)_j}\, q^j, & r \in \mathbb{Z}_{\ge 1},\ r \le \dfrac{m}{2}, \\[12pt]
   \ln \mathbb{E}_{W \sim \chi^2(k + m)}\!\left[\mathrm{BF}_{10}^{(\chi^2)}(W x;\, k, \tau^2, r)\right], & \text{general } r.
   \end{cases}
   \tag{5}
   ```

4. **$t$ test (`log_bf10_t_single`, `t_test_bff`) — Eq. `(6)`:**
   With $\nu = n - 1$ (`OSTT`) or $\nu = n_1 + n_2 - 2$ (`ISTT`), the two-sided noncentral $t_\nu(\lambda)$ test reduces identically to the $F(1, \nu)$ test at $F = t^2$, while one-sided tests integrate the exact $\chi^2(\nu + 1)$ mixture representation (`_log_int_chi2_mixture` in $u = \ln W$ coordinates, `epsrel = 1e-11`, branching to Eq. `(3)` when $\nu > 10^7$):
   ```math
   \ln \mathrm{BF}_{10}^{(t)}(t;\, \nu, \tau^2, r) =
   \begin{cases}
   \ln \mathrm{BF}_{10}^{(F)}(t^2;\, 1, \nu, \tau^2, r), & \text{two-sided}, \\[8pt]
   \ln \mathbb{E}_{W \sim \chi^2(\nu + 1)}\!\left[\mathrm{BF}_{10,\pm}^{(z)}\!\left(t\sqrt{\dfrac{W}{\nu + t^2}};\, \tau^2, r\right)\right], & \text{one-sided}.
   \end{cases}
   \tag{6}
   ```

### 1.3 Default Grid, Maximum BFF & Support Interval

All 6 analyses evaluate $\ln \mathrm{BF}_{10}(\omega)$ on the default 300-point grid $\omega \in \lbrace 0.01, 0.02, \dots, 3.00 \rbrace$ (`DEFAULT_OMEGA_SEQUENCE`), report $\max_\omega \mathrm{BF}_{10}(\omega)$ (or $\min_\omega \mathrm{BF}_{01}(\omega)$) and its maximizer $\omega_{\mathrm{H1}}$, and compute the linearly interpolated moderate-evidence support interval $[\omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}]$ where $\mathrm{BF}_{10}(\omega) \ge 3$ (`support_interval`).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Applies To | Mathematical Role & Engine Dispatch |
|---|---|---|---|---|
| `zStatistic` / `tStatistic` / `fStatistic` / `chi2Statistic` | `z_statistic` / `t_statistic` / `f_statistic` / `chi2_statistic` | `0.0` | Respective test | Observed test statistic (parsed via `jasp.parse_formula_num`; $F \ge 0$, $\chi^2 \ge 0$). |
| `sampleSize` / `sampleSizeGroup1`, `sampleSizeGroup2` | `sample_size` / `sample_size_group_{1,2}` | `0` | One-sample, ANOVA, $\chi^2$ / Independent $z, t$ | Required integer sample size(s): $n \ge 1$ (`OSZT`, `ANOVA`, `Chi2`), $n \ge 2$ (`OSTT`), $n_1, n_2 \ge 1$ (`ISZT`), and $n_1 + n_2 \ge 3$ (`ISTT`). |
| `degreesOfFreedom1`, `degreesOfFreedom2` / `degreesOfFreedom` | `degrees_of_freedom_{1,2}` / `degrees_of_freedom` | `0` | `bffANOVA` / `bffChi2` | Integer degrees of freedom ($k \ge 1$, $m \ge 1$). |
| `alternativeHypothesis` | `alternative_hypothesis` | `"equal"` | `OSZT`, `ISZT`, `OSTT`, `ISTT` | `"equal"` $\to$ `"two.sided"`, `"greater"` $\to$ `"greater"`, `"less"` $\to$ `"less"`. Forced to `"equal"` on ANOVA and $\chi^2$. |
| `priorDispersionR` | `prior_dispersion_r` | `1.0` | All 6 | Non-local moment dispersion order $r \ge 1$ (integer or fractional). Adds dispersion & Datta et al. (2025) footnotes whenever $r \neq 1$. |
| `bayesFactorType` | `bayes_factor_type` | `"BF10"` | All 6 | `"BF10"`, `"BF01"`, or `"LogBF10"` (`bf_from_log_bf`); changes table headers (`max(BF10)`, `min(BF01)`, `Log(max[BF10])`) without recomputing CAS steps. |
| `bayesFactorWithPriorMode`, `bayesFactorWithPriorModeValue` | `bayes_factor_with_prior_mode{,_value}` | `False`, `1.0` | All 6 | Evaluates an additional single-point BFF table (`omegaTable`) and user-prior plot marker at $\omega_{\mathrm{user}} > 0$. |
| `plotBayesFactorFunction`, `plotBayesFactorFunctionAdditionalInfo` | `plot_bayes_factor_function{,_additional_info}` | `True`, `True` | All 6 | Toggles the Vega-Lite v6 BFF curve plot and the `max(BF)` / user-prior legend markers. |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `420`, `340` | All 6 | Clamped to `[200, 1600]` pixels. |

---

## 3. Input Validation, Guardrails & `@jasp.step` Caching

1. **Readiness check:** When sample sizes or degrees of freedom are still at their initial `0` defaults (`ready = False`), the analysis emits empty schema-preserving `summaryTable` (and `omegaTable` if enabled) with no error callout.
2. **Strict parsing & bounds:** Formula strings (including Unicode minus `\u2212`) parse via `jasp.parse_formula_num(..., allow_inf=False)`. Integer inputs reject fractional values (`abs(fv - round(fv)) > 1e-9`). Invalid statistics, $r < 1$, $\omega \le 0$, or insufficient $n$/df emit a warning callout (`bffParseError`, `bffInputError`, or `bffOmegaError`) instead of crashing.
3. **Granular `@jasp.step(cache="auto")` boundaries:**
   - `_compute_bff_curve_step(test_kind, stat, n_or_n1, n2_or_df1, df2, alternative, r)` caches the full 300-point $\ln \mathrm{BF}_{10}(\omega)$ curve independently of `bayesFactorType`, `plotBayesFactorFunction*`, and `bayesFactorWithPriorMode*`.
   - `_compute_bff_omega_step(..., omega_value)` caches single-point user-mode evaluations separately so adjusting `bayesFactorWithPriorModeValue` never invalidates the main BFF curve.

---

## 4. Tables, Plots & Known Differences vs. `jaspBFF` / CRAN `BFF`

### Emitted Output Nodes
- **`summaryTable`:** Reports `max(BF10)` / `min(BF01)` / `Log(max[BF10])` and its corresponding `Prior Mode` $\omega_{\mathrm{H1}}$, with footnotes identifying the effect size (`Cohen's d`, `Cohen's f`, or `Cohen's w`), the $\mathrm{BF}_{10} \ge 3$ support interval $[\omega_{\mathrm{lo}}, \omega_{\mathrm{hi}}]$ when attained, dispersion $r$ (if $r \neq 1$), Johnson et al. (2023), and Datta et al. (2025) (if $r \neq 1$).
- **`omegaTable` (optional):** Single-row Bayes factor evaluated at `bayesFactorWithPriorModeValue`.
- **`bayesFactorFunctionPlot` (theme-free Vega-Lite v6):** Plots $\ln \mathrm{BF}_{10}(\omega)$ (or $\ln \mathrm{BF}_{01}(\omega)$ when `bayesFactorType = "BF01"`, never labeling the plot axis `LogBF10`) on a linear log-BF y-axis with Jeffreys evidence landmark ticks (`1/100` to `100`, switching automatically to clean natural-log ticks when values exceed $\pm \ln(100)$ by $> 1.5$ or span $> 14$ nats), Jeffreys dashed rules and band labels, and optional `BFF` maximum + `User prior` markers (`clip = True` on every mark).

### Known Differences vs. `jaspBFF` and CRAN `BFF`

| Area | `jaspBFF` / CRAN `BFF` | NEO `jasp-bff` (`src/jasp_bff/engine.py`) |
|---|---|---|
| **Large test statistics & extreme BFs** | `BFF` evaluates ${}_1F_1$ and Gamma ratios directly in linear space (`gsl::hyperg_1F1` / `hypergeo`), overflowing to `Inf` or `NaN` for large $z$, $t$, $F$, or $\chi^2$. | Operates strictly in log space across all 6 tests (`_log_hyp1f1_b_plus_r`, cancellation-free $1 - q$, mode-shifted $\chi^2$ mixture quadrature in $u = \ln W$), remaining exact and finite across extreme statistics. |
| **Fractional dispersion $r \ge 1$** | `BFF` restricts some tests to integer $r$ or relies on linear-space hypergeometric calls. | Supports arbitrary real $r \ge 1$ (integer and fractional) across all 6 tests via Kummer finite polynomials (integer $r$), peak-centered power series (fractional $r$), and exact $\chi^2$ mixture quadrature. |
| **Support interval reporting** | `jaspBFF` displays only the point maximizer $\omega_{\mathrm{H1}}$. | Also computes and displays a linearly interpolated moderate-evidence support interval ($\mathrm{BF}_{10} \ge 3$) in the `summaryTable` footnotes whenever attained on $[0.01, 3.00]$. |
| **Plot axis stability** | `jaspGraphs::PlotRobustnessSequential` can fail on extreme BF ranges with log-scale transforms. | Uses a linear $\ln \mathrm{BF}$ coordinate system with custom Vega tick expressions for Jeffreys landmarks (`1/100`–`100`) and smooth fallback to natural-log ticks, preventing Vega-Lite log-scale domain errors. |
