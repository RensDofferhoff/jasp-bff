"""Pydantic options, CAS-cached steps, and all 6 active JASP BFF analyses."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp
import jasp_graphs as jg

from .engine import (
    Alternative,
    BFFResult,
    TestKind,
    bf_from_log_bf,
    chi2_test_bff,
    effect_size_name,
    f_test_bff,
    support_interval,
    t_test_bff,
    z_test_bff,
)
from .plots import build_bff_curve_plot

AlternativeQML = Literal["equal", "greater", "less"]

CITATION_JOHNSON_2023 = (
    "Johnson, V. E., Pramanik, S., & Shudde, R. (2023). "
    "Bayes factor functions for reporting outcomes of hypothesis tests. "
    "Proceedings of the National Academy of Sciences, 120(8), e2217331120."
)
CITATION_DATTA_2025 = (
    "Datta, S., Guha, R., Shudde, R., & Johnson, V. E. (2025). "
    "Bayes factors functions based on test statistics and non-local moment prior densities. "
    "Statistics & Probability Letters, 219, 110330."
)

_ALT_MAP: dict[AlternativeQML, Alternative] = {
    "equal": "two.sided",
    "greater": "greater",
    "less": "less",
}

_HYP_MAP: dict[AlternativeQML, jg.Hypothesis] = {
    "equal": "two-sided",
    "greater": "greater",
    "less": "less",
}

_SUMMARY_TITLES: dict[TestKind, str] = {
    "OSZT": "One Sample Z-Test Bayes Factor Function Summary Table",
    "ISZT": "Independent Samples Z-Test Bayes Factor Function Summary Table",
    "OSTT": "One Sample T-Test Bayes Factor Function Summary Table",
    "ISTT": "Independent Samples T-Test Bayes Factor Function Summary Table",
    "ANOVA": "ANOVA Bayes Factor Function Summary Table",
    "Chi2": "Chi² Test Bayes Factor Function Summary Table",
}

_OMEGA_TITLES: dict[TestKind, str] = {
    "OSZT": "One Sample Z-Test Bayes Factor",
    "ISZT": "Independent Samples Z-Test Bayes Factor",
    "OSTT": "One Sample T-Test Bayes Factor",
    "ISTT": "Independent Samples T-Test Bayes Factor",
    "ANOVA": "ANOVA Bayes Factor",
    "Chi2": "Chi² Test Bayes Factor",
}

_PLOT_TITLES: dict[TestKind, str] = {
    "OSZT": "One Sample Z-Test Bayes Factor Function",
    "ISZT": "Independent Samples Z-Test Bayes Factor Function",
    "OSTT": "One Sample T-Test Bayes Factor Function",
    "ISTT": "Independent Samples T-Test Bayes Factor Function",
    "ANOVA": "ANOVA Bayes Factor Function",
    "Chi2": "Chi² Test Bayes Factor Function",
}


def _unwrap_qml(val: Any) -> Any:
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return float("inf")
            if tag in ("-inf", "-infinity"):
                return float("-inf")
            if tag == "nan":
                return float("nan")
        if "value" in val and ("types" in val or "optionKey" in val):
            return val["value"]
    return val


def _coerce_scalar(val: Any, default: Any = None) -> Any:
    v = _unwrap_qml(val)
    if isinstance(v, list):
        if not v:
            return default
        v = _unwrap_qml(v[0])
    return default if v is None else v


def _coerce_float(val: Any, default: float, name: str) -> float:
    v = _coerce_scalar(val, default)
    if isinstance(v, bool):
        raise ValueError(f"Option '{name}' must be numeric, got boolean.")
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace("\u2212", "-")
    if not s:
        return float(default)
    sl = s.lower()
    if sl in ("inf", "+inf", "infinity", "+infinity", "∞", "+∞"):
        return float("inf")
    if sl in ("-inf", "-infinity", "-∞"):
        return float("-inf")
    if sl == "nan":
        return float("nan")
    try:
        vals = jasp.eval_formula(s)
        if len(vals) != 1:
            raise ValueError(f"Expected single number for '{name}', got {s!r}.")
        return float(vals[0])
    except Exception:
        return float(jasp.parse_formula_num(s, default, name))


def _coerce_int(val: Any, default: int, name: str) -> int:
    fv = _coerce_float(val, float(default), name)
    if not math.isfinite(fv):
        raise ValueError(f"Option '{name}' must be a finite integer.")
    if abs(fv - round(fv)) > 1e-9:
        raise ValueError(f"Option '{name}' must be an integer, got {fv:g}.")
    return int(round(fv))


def _clamp_plot_dim(val: Any, default: int) -> int:
    try:
        n = _coerce_int(val, default, "plotDim")
    except Exception:
        return default
    return max(200, min(1600, n))


def _bff_bf_title(bf_type: jg.BFType, alternative: AlternativeQML, *, maximum: bool) -> str:
    hyp = _HYP_MAP[alternative]
    if bf_type == "BF10":
        sym = jg.bf_symbol("BF10", hyp)
        return f"max({sym})" if maximum else sym
    if bf_type == "BF01":
        sym = jg.bf_symbol("BF01", hyp)
        return f"min({sym})" if maximum else sym
    # LogBF10
    sym = jg.bf_symbol("BF10", hyp)
    return f"Log(max[{sym}])" if maximum else f"Log({sym})"


def _common_footnotes(test_kind: TestKind, r: float) -> list[jasp.Footnote]:
    es_lbl = effect_size_name(test_kind)
    notes = [jasp.Footnote(id="fn_effect_size", text=f"Prior mode corresponds to {es_lbl}.")]
    if abs(r - 1.0) > 1e-12:
        notes.append(
            jasp.Footnote(
                id="fn_prior_r",
                text=f"The Bayes factor function was estimated with prior dispersion r = {r:.2f}.",
            )
        )
    notes.append(jasp.Footnote(id="fn_cite_johnson", text=CITATION_JOHNSON_2023))
    if abs(r - 1.0) > 1e-12:
        notes.append(jasp.Footnote(id="fn_cite_datta", text=CITATION_DATTA_2025))
    return notes


# ── Pydantic Options Models (exact QML aliases for all 6 active analyses) ─────


class _BFFBaseOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    alternative_hypothesis: AlternativeQML = Field(default="equal", alias="alternativeHypothesis")
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    bayes_factor_with_prior_mode: bool = Field(default=False, alias="bayesFactorWithPriorMode")
    bayes_factor_with_prior_mode_value: Any = Field(
        default=1.0, alias="bayesFactorWithPriorModeValue"
    )
    plot_bayes_factor_function: bool = Field(default=True, alias="plotBayesFactorFunction")
    plot_bayes_factor_function_additional_info: bool = Field(
        default=True, alias="plotBayesFactorFunctionAdditionalInfo"
    )
    prior_dispersion_r: Any = Field(default=1.0, alias="priorDispersionR")
    plot_width: Any = Field(default=420, alias="plotWidth")
    plot_height: Any = Field(default=340, alias="plotHeight")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_envelopes(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out: dict[str, Any] = {}
        for k, v in data.items():
            uv = _unwrap_qml(v)
            if k in (
                "alternativeHypothesis",
                "alternative_hypothesis",
                "bayesFactorType",
                "bayes_factor_type",
            ):
                uv = _coerce_scalar(uv, None)
            elif k in (
                "bayesFactorWithPriorMode",
                "bayes_factor_with_prior_mode",
                "plotBayesFactorFunction",
                "plot_bayes_factor_function",
                "plotBayesFactorFunctionAdditionalInfo",
                "plot_bayes_factor_function_additional_info",
            ):
                uv = bool(_coerce_scalar(uv, False))
            out[k] = uv
        return out


class BFFOneSampleZTestOptions(_BFFBaseOptions):
    z_statistic: Any = Field(default=0.0, alias="zStatistic")
    sample_size: Any = Field(default=0, alias="sampleSize")


class BFFIndependentSamplesZTestOptions(_BFFBaseOptions):
    z_statistic: Any = Field(default=0.0, alias="zStatistic")
    sample_size_group_1: Any = Field(default=0, alias="sampleSizeGroup1")
    sample_size_group_2: Any = Field(default=0, alias="sampleSizeGroup2")


class BFFOneSampleTTestOptions(_BFFBaseOptions):
    t_statistic: Any = Field(default=0.0, alias="tStatistic")
    sample_size: Any = Field(default=0, alias="sampleSize")


class BFFIndependentSamplesTTestOptions(_BFFBaseOptions):
    t_statistic: Any = Field(default=0.0, alias="tStatistic")
    sample_size_group_1: Any = Field(default=0, alias="sampleSizeGroup1")
    sample_size_group_2: Any = Field(default=0, alias="sampleSizeGroup2")


class BFFANOVAOptions(_BFFBaseOptions):
    f_statistic: Any = Field(default=0.0, alias="fStatistic")
    sample_size: Any = Field(default=0, alias="sampleSize")
    degrees_of_freedom_1: Any = Field(default=0, alias="degreesOfFreedom1")
    degrees_of_freedom_2: Any = Field(default=0, alias="degreesOfFreedom2")


class BFFChi2Options(_BFFBaseOptions):
    chi2_statistic: Any = Field(default=0.0, alias="chi2Statistic")
    sample_size: Any = Field(default=0, alias="sampleSize")
    degrees_of_freedom: Any = Field(default=0, alias="degreesOfFreedom")


# ── Granular CAS-Cached Compute Steps (decoupled from BF type & plot flags) ───


def _result_to_dict(res: BFFResult) -> dict[str, Any]:
    return {
        "omega": res.omega,
        "log_bf10": res.log_bf10,
        "log_bf_h1": res.log_bf_h1,
        "omega_h1": res.omega_h1,
        "r": res.r,
        "test_kind": res.test_kind,
        "alternative": res.alternative,
        "effect_size_name": res.effect_size_name,
        "tau2": res.tau2,
    }


@jasp.step(cache="auto")
def _compute_bff_curve_step(
    test_kind: TestKind,
    stat: float,
    n_or_n1: float,
    n2_or_df1: float,
    df2: float,
    alternative: Alternative,
    r: float,
) -> dict[str, Any]:
    """Compute the full BFF curve over the default omega sequence (0.01..3.00)."""
    if test_kind == "OSZT":
        res = z_test_bff(stat, one_sample=True, n=n_or_n1, alternative=alternative, r=r)
    elif test_kind == "ISZT":
        res = z_test_bff(
            stat, one_sample=False, n1=n_or_n1, n2=n2_or_df1, alternative=alternative, r=r
        )
    elif test_kind == "OSTT":
        res = t_test_bff(stat, one_sample=True, n=n_or_n1, alternative=alternative, r=r)
    elif test_kind == "ISTT":
        res = t_test_bff(
            stat, one_sample=False, n1=n_or_n1, n2=n2_or_df1, alternative=alternative, r=r
        )
    elif test_kind == "ANOVA":
        res = f_test_bff(stat, n=n_or_n1, df1=n2_or_df1, df2=df2, r=r)
    elif test_kind == "Chi2":
        res = chi2_test_bff(stat, n=n_or_n1, df=n2_or_df1, r=r)
    else:
        raise ValueError(f"Unsupported test kind: {test_kind!r}")
    return _result_to_dict(res)


@jasp.step(cache="auto")
def _compute_bff_omega_step(
    test_kind: TestKind,
    stat: float,
    n_or_n1: float,
    n2_or_df1: float,
    df2: float,
    alternative: Alternative,
    r: float,
    omega_value: float,
) -> dict[str, Any]:
    """Evaluate the BFF at a single user-specified prior mode `omega_value`."""
    if test_kind == "OSZT":
        res = z_test_bff(
            stat, one_sample=True, n=n_or_n1, alternative=alternative, r=r, omega=omega_value
        )
    elif test_kind == "ISZT":
        res = z_test_bff(
            stat,
            one_sample=False,
            n1=n_or_n1,
            n2=n2_or_df1,
            alternative=alternative,
            r=r,
            omega=omega_value,
        )
    elif test_kind == "OSTT":
        res = t_test_bff(
            stat, one_sample=True, n=n_or_n1, alternative=alternative, r=r, omega=omega_value
        )
    elif test_kind == "ISTT":
        res = t_test_bff(
            stat,
            one_sample=False,
            n1=n_or_n1,
            n2=n2_or_df1,
            alternative=alternative,
            r=r,
            omega=omega_value,
        )
    elif test_kind == "ANOVA":
        res = f_test_bff(stat, n=n_or_n1, df1=n2_or_df1, df2=df2, r=r, omega=omega_value)
    elif test_kind == "Chi2":
        res = chi2_test_bff(stat, n=n_or_n1, df=n2_or_df1, r=r, omega=omega_value)
    else:
        raise ValueError(f"Unsupported test kind: {test_kind!r}")
    return _result_to_dict(res)


# ── Shared Report Builder ─────────────────────────────────────────────────────


def _empty_summary_table(
    report: jasp.Report,
    test_kind: TestKind,
    bf_type: jg.BFType,
    alternative: AlternativeQML,
) -> None:
    report.table(
        "summaryTable",
        _SUMMARY_TITLES[test_kind],
        columns=[
            jasp.TableColumn(
                key="bf", label=_bff_bf_title(bf_type, alternative, maximum=True), type="number"
            ),
            jasp.TableColumn(key="priorMode", label="Prior Mode", type="number"),
        ],
        rows=[],
    )


def _empty_omega_table(
    report: jasp.Report,
    test_kind: TestKind,
    bf_type: jg.BFType,
    alternative: AlternativeQML,
) -> None:
    report.table(
        "omegaTable",
        _OMEGA_TITLES[test_kind],
        columns=[
            jasp.TableColumn(
                key="bf", label=_bff_bf_title(bf_type, alternative, maximum=False), type="number"
            ),
            jasp.TableColumn(key="priorMode", label="Prior Mode", type="number"),
        ],
        rows=[],
    )


def _run_bff_analysis(
    opts: _BFFBaseOptions,
    *,
    test_kind: TestKind,
    ready: bool,
    stat: float,
    n_or_n1: float,
    n2_or_df1: float,
    df2: float,
    directional: bool,
) -> jasp.Report:
    report = jasp.Report()
    alt_qml: AlternativeQML = opts.alternative_hypothesis if directional else "equal"
    alt_r = _ALT_MAP[alt_qml]
    hyp = _HYP_MAP[alt_qml]
    bf_type: jg.BFType = opts.bayes_factor_type

    if not ready:
        _empty_summary_table(report, test_kind, bf_type, alt_qml)
        if opts.bayes_factor_with_prior_mode:
            _empty_omega_table(report, test_kind, bf_type, alt_qml)
        return report

    try:
        r_val = _coerce_float(opts.prior_dispersion_r, 1.0, "priorDispersionR")
        fit = _compute_bff_curve_step(
            test_kind, float(stat), float(n_or_n1), float(n2_or_df1), float(df2), alt_r, r_val
        )
    except Exception as exc:
        _empty_summary_table(report, test_kind, bf_type, alt_qml)
        report.callout("bffInputError", str(exc), level="warning")
        return report

    max_log_bf10 = float(fit["log_bf_h1"])
    max_omega = float(fit["omega_h1"])
    notes = _common_footnotes(test_kind, r_val)

    # Support interval note for moderate evidence (BF10 >= 3) when curve attains >= 3.
    si_lo, si_hi = support_interval(fit["omega"], fit["log_bf10"], threshold_bf=3.0)
    if si_lo is not None and si_hi is not None:
        notes.insert(
            1,
            jasp.Footnote(
                id="fn_support_interval",
                text=(
                    f"Prior modes in [{si_lo:.2f}, {si_hi:.2f}] yield "
                    f"{jg.bf_symbol('BF10', hyp)} ≥ 3."
                ),
            ),
        )

    report.table(
        "summaryTable",
        _SUMMARY_TITLES[test_kind],
        columns=[
            jasp.TableColumn(
                key="bf", label=_bff_bf_title(bf_type, alt_qml, maximum=True), type="number"
            ),
            jasp.TableColumn(key="priorMode", label="Prior Mode", type="number"),
        ],
        rows=[
            {
                "bf": bf_from_log_bf(max_log_bf10, bf_type),
                "priorMode": max_omega,
            }
        ],
        footnotes=notes,
    )

    user_omega: float | None = None
    user_log_bf10: float | None = None
    if opts.bayes_factor_with_prior_mode:
        try:
            u_val = _coerce_float(
                opts.bayes_factor_with_prior_mode_value, 1.0, "bayesFactorWithPriorModeValue"
            )
            fit_omega = _compute_bff_omega_step(
                test_kind,
                float(stat),
                float(n_or_n1),
                float(n2_or_df1),
                float(df2),
                alt_r,
                r_val,
                u_val,
            )
            user_omega = u_val
            user_log_bf10 = float(fit_omega["log_bf_h1"])
            report.table(
                "omegaTable",
                _OMEGA_TITLES[test_kind],
                columns=[
                    jasp.TableColumn(
                        key="bf",
                        label=_bff_bf_title(bf_type, alt_qml, maximum=False),
                        type="number",
                    ),
                    jasp.TableColumn(key="priorMode", label="Prior Mode", type="number"),
                ],
                rows=[
                    {
                        "bf": bf_from_log_bf(user_log_bf10, bf_type),
                        "priorMode": user_omega,
                    }
                ],
                footnotes=_common_footnotes(test_kind, r_val),
            )
        except Exception as exc:
            _empty_omega_table(report, test_kind, bf_type, alt_qml)
            report.callout("bffOmegaError", str(exc), level="warning")

    if opts.plot_bayes_factor_function:
        pw = _clamp_plot_dim(opts.plot_width, 420)
        ph = _clamp_plot_dim(opts.plot_height, 340)
        try:
            if any(math.isinf(y) for y in fit["log_bf10"]):
                raise ValueError("Some Bayes factors were infinite.")
            chart = build_bff_curve_plot(
                fit["omega"],
                fit["log_bf10"],
                effect_size_label=effect_size_name(test_kind),
                hypothesis=hyp,
                bf_type=bf_type,
                max_omega=max_omega,
                max_log_bf10=max_log_bf10,
                user_omega=user_omega,
                user_log_bf10=user_log_bf10,
                additional_info=opts.plot_bayes_factor_function_additional_info,
                width=pw,
                height=ph,
            )
            report.plot("bayesFactorFunctionPlot", _PLOT_TITLES[test_kind], chart)
        except Exception as exc:
            report.callout("bffPlotError", str(exc), level="warning")

    return report


# ── 6 Registered JASP Analyses ────────────────────────────────────────────────


@jasp.analysis("bffOneSampleZTest", options_model=BFFOneSampleZTestOptions)
def bff_one_sample_z_test(opts: BFFOneSampleZTestOptions) -> jasp.Report:
    """One-Sample Z-Test Bayes Factor Function."""
    try:
        z_val = _coerce_float(opts.z_statistic, 0.0, "zStatistic")
        n_val = _coerce_int(opts.sample_size, 0, "sampleSize")
    except Exception as exc:
        report = jasp.Report()
        _empty_summary_table(report, "OSZT", opts.bayes_factor_type, opts.alternative_hypothesis)
        report.callout("bffParseError", str(exc), level="warning")
        return report
    return _run_bff_analysis(
        opts,
        test_kind="OSZT",
        ready=(n_val != 0),
        stat=z_val,
        n_or_n1=float(n_val),
        n2_or_df1=0.0,
        df2=0.0,
        directional=True,
    )


@jasp.analysis("bffIndependentSamplesZTest", options_model=BFFIndependentSamplesZTestOptions)
def bff_independent_samples_z_test(opts: BFFIndependentSamplesZTestOptions) -> jasp.Report:
    """Independent-Samples Z-Test Bayes Factor Function."""
    try:
        z_val = _coerce_float(opts.z_statistic, 0.0, "zStatistic")
        n1_val = _coerce_int(opts.sample_size_group_1, 0, "sampleSizeGroup1")
        n2_val = _coerce_int(opts.sample_size_group_2, 0, "sampleSizeGroup2")
    except Exception as exc:
        report = jasp.Report()
        _empty_summary_table(report, "ISZT", opts.bayes_factor_type, opts.alternative_hypothesis)
        report.callout("bffParseError", str(exc), level="warning")
        return report
    return _run_bff_analysis(
        opts,
        test_kind="ISZT",
        ready=(n1_val != 0 and n2_val != 0),
        stat=z_val,
        n_or_n1=float(n1_val),
        n2_or_df1=float(n2_val),
        df2=0.0,
        directional=True,
    )


@jasp.analysis("bffOneSampleTTest", options_model=BFFOneSampleTTestOptions)
def bff_one_sample_t_test(opts: BFFOneSampleTTestOptions) -> jasp.Report:
    """One-Sample T-Test Bayes Factor Function."""
    try:
        t_val = _coerce_float(opts.t_statistic, 0.0, "tStatistic")
        n_val = _coerce_int(opts.sample_size, 0, "sampleSize")
    except Exception as exc:
        report = jasp.Report()
        _empty_summary_table(report, "OSTT", opts.bayes_factor_type, opts.alternative_hypothesis)
        report.callout("bffParseError", str(exc), level="warning")
        return report
    return _run_bff_analysis(
        opts,
        test_kind="OSTT",
        ready=(n_val != 0),
        stat=t_val,
        n_or_n1=float(n_val),
        n2_or_df1=0.0,
        df2=0.0,
        directional=True,
    )


@jasp.analysis("bffIndependentSamplesTTest", options_model=BFFIndependentSamplesTTestOptions)
def bff_independent_samples_t_test(opts: BFFIndependentSamplesTTestOptions) -> jasp.Report:
    """Independent-Samples T-Test Bayes Factor Function."""
    try:
        t_val = _coerce_float(opts.t_statistic, 0.0, "tStatistic")
        n1_val = _coerce_int(opts.sample_size_group_1, 0, "sampleSizeGroup1")
        n2_val = _coerce_int(opts.sample_size_group_2, 0, "sampleSizeGroup2")
    except Exception as exc:
        report = jasp.Report()
        _empty_summary_table(report, "ISTT", opts.bayes_factor_type, opts.alternative_hypothesis)
        report.callout("bffParseError", str(exc), level="warning")
        return report
    return _run_bff_analysis(
        opts,
        test_kind="ISTT",
        ready=(n1_val != 0 and n2_val != 0),
        stat=t_val,
        n_or_n1=float(n1_val),
        n2_or_df1=float(n2_val),
        df2=0.0,
        directional=True,
    )


@jasp.analysis("bffANOVA", options_model=BFFANOVAOptions)
def bff_anova(opts: BFFANOVAOptions) -> jasp.Report:
    """ANOVA (F-Test) Bayes Factor Function."""
    try:
        f_val = _coerce_float(opts.f_statistic, 0.0, "fStatistic")
        n_val = _coerce_int(opts.sample_size, 0, "sampleSize")
        df1_val = _coerce_int(opts.degrees_of_freedom_1, 0, "degreesOfFreedom1")
        df2_val = _coerce_int(opts.degrees_of_freedom_2, 0, "degreesOfFreedom2")
    except Exception as exc:
        report = jasp.Report()
        _empty_summary_table(report, "ANOVA", opts.bayes_factor_type, "equal")
        report.callout("bffParseError", str(exc), level="warning")
        return report
    return _run_bff_analysis(
        opts,
        test_kind="ANOVA",
        ready=(n_val != 0 and df1_val != 0 and df2_val != 0),
        stat=f_val,
        n_or_n1=float(n_val),
        n2_or_df1=float(df1_val),
        df2=float(df2_val),
        directional=False,
    )


@jasp.analysis("bffChi2", options_model=BFFChi2Options)
def bff_chi2(opts: BFFChi2Options) -> jasp.Report:
    """Chi² Test Bayes Factor Function."""
    try:
        c_val = _coerce_float(opts.chi2_statistic, 0.0, "chi2Statistic")
        n_val = _coerce_int(opts.sample_size, 0, "sampleSize")
        df_val = _coerce_int(opts.degrees_of_freedom, 0, "degreesOfFreedom")
    except Exception as exc:
        report = jasp.Report()
        _empty_summary_table(report, "Chi2", opts.bayes_factor_type, "equal")
        report.callout("bffParseError", str(exc), level="warning")
        return report
    return _run_bff_analysis(
        opts,
        test_kind="Chi2",
        ready=(n_val != 0 and df_val != 0),
        stat=c_val,
        n_or_n1=float(n_val),
        n2_or_df1=float(df_val),
        df2=0.0,
        directional=False,
    )
