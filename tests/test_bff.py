"""Comprehensive 4-layer verification suite for `jasp_bff` (all 6 active analyses)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

import jasp.testing as jt
from jasp.cache import LocalDiskCas
from jasp_bff import (
    MODULE,
    bff_anova,
    bff_chi2,
    bff_independent_samples_t_test,
    bff_independent_samples_z_test,
    bff_one_sample_t_test,
    bff_one_sample_z_test,
    chi2_test_bff,
    dnlnm,
    f_test_bff,
    t_test_bff,
    z_test_bff,
)
from jasp_bff.engine import (
    log_bf10_chi2_single,
    log_bf10_f_single,
    log_bf10_t_single,
    log_bf10_z_single,
    support_interval,
)


def _walk_plots(nodes: list[dict], analysis_name: str) -> list[dict]:
    out: list[dict] = []
    for n in nodes:
        if n.get("type") == "plot" and isinstance(n.get("spec"), dict):
            spec_str = json.dumps(n["spec"])
            assert "jasp_zoom" not in spec_str, f"Forbidden jasp_zoom in {analysis_name}/{n.get('id')}"
            out.append({"analysis": analysis_name, "id": n.get("id", ""), "spec": n["spec"]})
        elif n.get("type") == "section" and isinstance(n.get("children"), list):
            out.extend(_walk_plots(n["children"], analysis_name))
    return out


def _run(fn, opts: dict, **kwargs):
    res = jt.run(fn, None, opts, **kwargs)
    doc_dict = res.document.model_dump(by_alias=True)
    jt.assert_valid_document(res.document)
    jt.assert_no_leaked_tokens(res.document, check_ids=True)
    cap = os.environ.get("JASP_CAPTURE_SPECS_FILE")
    if cap:
        plots = _walk_plots(doc_dict.get("nodes", []), getattr(fn, "__name__", "unknown"))
        if plots:
            with open(cap, "a", encoding="utf-8") as fh:
                for p in plots:
                    fh.write(json.dumps(p) + "\n")
    return res


def _quad_z_bf(z: float, tau2: float, r: float, alt: str) -> float:
    scale = math.sqrt(tau2)
    if alt == "two.sided":
        num, _ = integrate.quad(
            lambda lam: stats.norm.pdf(z - lam) * float(dnlnm(lam, tau2, r)),
            -25.0 * scale,
            25.0 * scale,
            points=[0.0, -math.sqrt(2.0 * r) * scale, math.sqrt(2.0 * r) * scale],
            epsabs=1e-13,
            epsrel=1e-11,
            limit=200,
        )
    elif alt == "greater":
        num, _ = integrate.quad(
            lambda lam: stats.norm.pdf(z - lam) * 2.0 * float(dnlnm(lam, tau2, r)),
            0.0,
            25.0 * scale,
            points=[math.sqrt(2.0 * r) * scale],
            epsabs=1e-13,
            epsrel=1e-11,
            limit=200,
        )
    else:
        num, _ = integrate.quad(
            lambda lam: stats.norm.pdf(z - lam) * 2.0 * float(dnlnm(lam, tau2, r)),
            -25.0 * scale,
            0.0,
            points=[-math.sqrt(2.0 * r) * scale],
            epsabs=1e-13,
            epsrel=1e-11,
            limit=200,
        )
    return num / float(stats.norm.pdf(z))


def _quad_t_bf(t: float, df: float, tau2: float, r: float, alt: str) -> float:
    scale = math.sqrt(tau2)
    if alt == "two.sided":
        num, _ = integrate.quad(
            lambda lam: float(stats.nct.pdf(t, df, lam)) * float(dnlnm(lam, tau2, r)),
            -25.0 * scale,
            25.0 * scale,
            points=[0.0, -math.sqrt(2.0 * r) * scale, math.sqrt(2.0 * r) * scale],
            epsabs=1e-13,
            epsrel=1e-10,
            limit=200,
        )
    elif alt == "greater":
        num, _ = integrate.quad(
            lambda lam: float(stats.nct.pdf(t, df, lam)) * 2.0 * float(dnlnm(lam, tau2, r)),
            0.0,
            25.0 * scale,
            points=[math.sqrt(2.0 * r) * scale],
            epsabs=1e-13,
            epsrel=1e-10,
            limit=200,
        )
    else:
        num, _ = integrate.quad(
            lambda lam: float(stats.nct.pdf(t, df, lam)) * 2.0 * float(dnlnm(lam, tau2, r)),
            -25.0 * scale,
            0.0,
            points=[-math.sqrt(2.0 * r) * scale],
            epsabs=1e-13,
            epsrel=1e-10,
            limit=200,
        )
    return num / float(stats.t.pdf(t, df))


def _quad_chi2_bf(h: float, df: float, tau2: float, r: float) -> float:
    shape = 0.5 * df + r
    scale = 2.0 * tau2
    hi = float(stats.gamma.ppf(1.0 - 1e-12, a=shape, scale=scale))
    mode = max(0.0, (shape - 1.0) * scale)
    num, _ = integrate.quad(
        lambda lam: float(stats.ncx2.pdf(h, df, lam)) * float(stats.gamma.pdf(lam, a=shape, scale=scale)),
        0.0,
        hi,
        points=[mode],
        epsabs=1e-13,
        epsrel=1e-10,
        limit=200,
    )
    return num / float(stats.chi2.pdf(h, df))


def _quad_f_bf(f: float, df1: float, df2: float, tau2: float, r: float) -> float:
    shape = 0.5 * df1 + r
    scale = 2.0 * tau2
    hi = float(stats.gamma.ppf(1.0 - 1e-12, a=shape, scale=scale))
    mode = max(0.0, (shape - 1.0) * scale)
    num, _ = integrate.quad(
        lambda lam: float(stats.ncf.pdf(f, df1, df2, lam)) * float(stats.gamma.pdf(lam, a=shape, scale=scale)),
        0.0,
        hi,
        points=[mode],
        epsabs=1e-13,
        epsrel=1e-10,
        limit=200,
    )
    return num / float(stats.f.pdf(f, df1, df2))


# ── Layer 0: Module Manifest & Strict QML Options Check ──────────────────────


def test_layer0_module_valid_and_zero_qml_warnings():
    warns = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected module/QML warnings: {warns}"
    assert set(MODULE.analyses.keys()) == {
        "bffOneSampleZTest",
        "bffIndependentSamplesZTest",
        "bffOneSampleTTest",
        "bffIndependentSamplesTTest",
        "bffANOVA",
        "bffChi2",
    }


# ── Layer 1: Mathematical Core, Quadrature & Published Benchmarks ────────────


@pytest.mark.parametrize("r", [1.0, 1.5, 2.0, 3.7])
def test_dnlnm_normalization_mode_and_nonlocality(r: float):
    tau2 = 1.8
    assert dnlnm(0.0, tau2, r) == 0.0
    assert math.isinf(dnlnm(0.0, tau2, r, log=True))
    mode = math.sqrt(2.0 * r * tau2)
    assert dnlnm(mode, tau2, r) > dnlnm(0.95 * mode, tau2, r)
    assert dnlnm(mode, tau2, r) > dnlnm(1.05 * mode, tau2, r)
    total, _ = integrate.quad(lambda x: float(dnlnm(x, tau2, r)), -30.0, 30.0, points=[-mode, mode])
    assert math.isclose(total, 1.0, rel_tol=1e-10)


@pytest.mark.parametrize("r", [1.0, 1.5, 2.0, 3.25])
@pytest.mark.parametrize("alt", ["two.sided", "greater", "less"])
@pytest.mark.parametrize("z", [-3.2, -0.5, 0.0, 1.8, 2.5])
def test_z_bf_matches_direct_quadrature(r: float, alt: str, z: float):
    tau2 = 1.7
    got = math.exp(log_bf10_z_single(z, tau2, r, alt))
    expected = _quad_z_bf(z, tau2, r, alt)
    assert math.isclose(got, expected, rel_tol=1e-8, abs_tol=1e-11)


@pytest.mark.parametrize("r", [1.0, 1.5, 2.0, 3.25])
@pytest.mark.parametrize("alt", ["two.sided", "greater", "less"])
@pytest.mark.parametrize("t,df", [(0.0, 10.0), (2.5, 5.0), (-2.1, 20.0), (3.0, 3.0)])
def test_t_bf_matches_direct_quadrature(r: float, alt: str, t: float, df: float):
    tau2 = 1.4
    got = math.exp(log_bf10_t_single(t, df, tau2, r, alt))
    expected = _quad_t_bf(t, df, tau2, r, alt)
    assert math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-10)


@pytest.mark.parametrize("r", [1.0, 1.5, 2.0, 3.5])
@pytest.mark.parametrize("h,df", [(0.0, 1.0), (6.25, 1.0), (12.65, 6.0), (0.8, 4.0), (25.0, 12.0)])
def test_chi2_bf_matches_direct_quadrature(r: float, h: float, df: float):
    tau2 = 0.9
    got = math.exp(log_bf10_chi2_single(h, df, tau2, r))
    if h == 0.0:
        assert math.isclose(got, (1.0 + tau2) ** (-(0.5 * df + r)), rel_tol=1e-12)
    else:
        expected = _quad_chi2_bf(h, df, tau2, r)
        assert math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-10)


@pytest.mark.parametrize("r", [1.0, 1.5, 2.0, 3.5])
@pytest.mark.parametrize("f,df1,df2", [(0.0, 2.0, 20.0), (0.5, 2.0, 48.0), (4.2, 3.0, 12.0), (6.25, 1.0, 1.0), (2.5, 4.0, 2.0)])
def test_f_bf_matches_direct_quadrature(r: float, f: float, df1: float, df2: float):
    tau2 = 1.2
    got = math.exp(log_bf10_f_single(f, df1, df2, tau2, r))
    if f == 0.0:
        assert math.isclose(got, (1.0 + tau2) ** (-(0.5 * df1 + r)), rel_tol=1e-12)
    else:
        expected = _quad_f_bf(f, df1, df2, tau2, r)
        assert math.isclose(got, expected, rel_tol=1e-7, abs_tol=1e-10)


def test_exact_consistency_identities_and_limits():
    for r in (1.0, 1.75, 3.0):
        tau2 = 1.6
        # z^2 == chi2_1
        assert math.isclose(
            log_bf10_z_single(2.4, tau2, r, "two.sided"),
            log_bf10_chi2_single(2.4**2, 1.0, tau2, r),
            rel_tol=1e-11,
            abs_tol=1e-11,
        )
        # t^2 == F_{1, nu}
        assert math.isclose(
            log_bf10_t_single(-2.3, 17.0, tau2, r, "two.sided"),
            log_bf10_f_single(2.3**2, 1.0, 17.0, tau2, r),
            rel_tol=1e-10,
            abs_tol=1e-10,
        )
        # Symmetry and average of one-sided tests == two-sided
        lz_g = log_bf10_z_single(1.9, tau2, r, "greater")
        lz_l = log_bf10_z_single(1.9, tau2, r, "less")
        assert math.isclose(lz_g, log_bf10_z_single(-1.9, tau2, r, "less"), rel_tol=1e-11)
        assert math.isclose(
            0.5 * (math.exp(lz_g) + math.exp(lz_l)),
            math.exp(log_bf10_z_single(1.9, tau2, r, "two.sided")),
            rel_tol=1e-10,
        )
        lt_g = log_bf10_t_single(1.9, 12.0, tau2, r, "greater")
        lt_l = log_bf10_t_single(1.9, 12.0, tau2, r, "less")
        assert math.isclose(lt_g, log_bf10_t_single(-1.9, 12.0, tau2, r, "less"), rel_tol=1e-10)
        assert math.isclose(
            0.5 * (math.exp(lt_g) + math.exp(lt_l)),
            math.exp(log_bf10_t_single(1.9, 12.0, tau2, r, "two.sided")),
            rel_tol=1e-9,
        )
        # Large df limits
        assert math.isclose(
            log_bf10_t_single(2.5, 1e6, tau2, r, "two.sided"),
            log_bf10_z_single(2.5, tau2, r, "two.sided"),
            rel_tol=1e-4,
            abs_tol=1e-4,
        )
        assert math.isclose(
            log_bf10_f_single(12.65 / 6.0, 6.0, 1e6, tau2, r),
            log_bf10_chi2_single(12.65, 6.0, tau2, r),
            rel_tol=1e-4,
            abs_tol=1e-4,
        )


def test_published_johnson_2023_cancer_blood_benchmark():
    # Johnson, Pramanik, & Shudde (2023) PNAS Fig. 2/3: df=6, h~12.6462, n=707
    # Published: max BF10 = 3.07 at RMSES = 0.035, BF10 = 1 at RMSES = 0.068.
    # Cohen's w = sqrt(df) * RMSES.
    n = 707
    df = 6
    h = 12.6462
    res = chi2_test_bff(h, n=n, df=df, r=1.0, omega_sequence=np.linspace(0.01, 0.30, 291))
    assert math.isclose(math.exp(res.log_bf_h1), 3.07, abs_tol=0.005)
    rmses_at_max = res.omega_h1 / math.sqrt(df)
    assert math.isclose(rmses_at_max, 0.035, abs_tol=0.001)
    # Check BF crosses 1 near RMSES = 0.068
    lo, hi = support_interval(res.omega, res.log_bf10, threshold_bf=1.0)
    assert lo is not None and hi is not None
    assert math.isclose(hi / math.sqrt(df), 0.068, abs_tol=0.002)
    # Also check Johnson (2005) scaled chi2_6 limit (r = 0) -> ~2.97
    assert math.isclose(math.exp(log_bf10_chi2_single(h, df, 1.1077, r=0.0)), 2.9633, abs_tol=0.002)


def test_support_interval_helper():
    omega = [0.1, 0.2, 0.3, 0.4]
    log_bf = [0.0, math.log(6.0), math.log(6.0), 0.0]
    lo, hi = support_interval(omega, log_bf, threshold_bf=3.0)
    assert lo is not None and hi is not None
    assert 0.1 < lo < 0.2
    assert 0.3 < hi < 0.4
    assert support_interval(omega, [-1.0, -0.5, -0.2, -1.0], threshold_bf=3.0) == (None, None)


def test_classic_regression_one_sample_z_and_all_6_analyses():
    # Mirrors upstream tests/testthat/test-regression-bffonesampleztest.R
    r_z1 = _run(
        bff_one_sample_z_test,
        {
            "zStatistic": 2.5,
            "sampleSize": 50,
            "alternativeHypothesis": "equal",
            "priorDispersionR": 1.0,
            "bayesFactorType": "BF10",
            "plotBayesFactorFunction": False,
        },
    )
    row = r_z1.table("summaryTable").rows[0]
    expected = z_test_bff(2.5, one_sample=True, n=50, alternative="two.sided", r=1.0)
    assert math.isclose(row["bf"], math.exp(expected.log_bf_h1), rel_tol=1e-12)
    assert math.isclose(row["priorMode"], expected.omega_h1, rel_tol=1e-12)
    assert row["bf"] > 3.0

    # Verify BF10 / BF01 / LogBF10 recoding consistency across all 6 analyses
    specs = [
        (bff_one_sample_z_test, {"zStatistic": 2.5, "sampleSize": 50}, z_test_bff(2.5, one_sample=True, n=50)),
        (bff_independent_samples_z_test, {"zStatistic": 2.5, "sampleSizeGroup1": 50, "sampleSizeGroup2": 50}, z_test_bff(2.5, one_sample=False, n1=50, n2=50)),
        (bff_one_sample_t_test, {"tStatistic": 2.5, "sampleSize": 50}, t_test_bff(2.5, one_sample=True, n=50)),
        (bff_independent_samples_t_test, {"tStatistic": -3.0, "sampleSizeGroup1": 25, "sampleSizeGroup2": 25}, t_test_bff(-3.0, one_sample=False, n1=25, n2=25)),
        (bff_anova, {"fStatistic": 3.8, "sampleSize": 60, "degreesOfFreedom1": 2, "degreesOfFreedom2": 57}, f_test_bff(3.8, n=60, df1=2, df2=57)),
        (bff_chi2, {"chi2Statistic": 10.5, "sampleSize": 80, "degreesOfFreedom": 3}, chi2_test_bff(10.5, n=80, df=3)),
    ]
    for fn, base_opts, exp in specs:
        r10 = _run(fn, {**base_opts, "bayesFactorType": "BF10", "bayesFactorWithPriorMode": True, "bayesFactorWithPriorModeValue": 0.5, "plotBayesFactorFunction": True, "plotBayesFactorFunctionAdditionalInfo": True})
        r01 = _run(fn, {**base_opts, "bayesFactorType": "BF01", "bayesFactorWithPriorMode": True, "bayesFactorWithPriorModeValue": 0.5, "plotBayesFactorFunction": True, "plotBayesFactorFunctionAdditionalInfo": False})
        rlog = _run(fn, {**base_opts, "bayesFactorType": "LogBF10", "bayesFactorWithPriorMode": False, "plotBayesFactorFunction": True, "plotBayesFactorFunctionAdditionalInfo": True})

        b10 = r10.table("summaryTable").rows[0]["bf"]
        b01 = r01.table("summaryTable").rows[0]["bf"]
        blog = rlog.table("summaryTable").rows[0]["bf"]
        assert math.isclose(b10, math.exp(exp.log_bf_h1), rel_tol=1e-11)
        assert math.isclose(b01, 1.0 / b10, rel_tol=1e-11)
        assert math.isclose(blog, exp.log_bf_h1, rel_tol=1e-11)

        o10 = r10.table("omegaTable").rows[0]
        o01 = r01.table("omegaTable").rows[0]
        assert o10["priorMode"] == 0.5
        assert math.isclose(o10["bf"] * o01["bf"], 1.0, rel_tol=1e-11)


def test_directional_and_higher_order_r_analyses():
    for r_val in (1.0, 2.5):
        for alt in ("equal", "greater", "less"):
            res_z = _run(
                bff_one_sample_z_test,
                {
                    "zStatistic": 2.2,
                    "sampleSize": 40,
                    "alternativeHypothesis": alt,
                    "priorDispersionR": r_val,
                    "bayesFactorType": "BF10",
                },
            )
            res_t = _run(
                bff_independent_samples_t_test,
                {
                    "tStatistic": -2.4,
                    "sampleSizeGroup1": 25,
                    "sampleSizeGroup2": 18,
                    "alternativeHypothesis": alt,
                    "priorDispersionR": r_val,
                    "bayesFactorType": "BF01",
                },
            )
            assert math.isfinite(res_z.table("summaryTable").rows[0]["bf"])
            assert math.isfinite(res_t.table("summaryTable").rows[0]["bf"])
            fns = [fn.text for fn in res_z.table("summaryTable").footnotes]
            if r_val != 1.0:
                assert any("r = 2.50" in txt for txt in fns)
            else:
                assert not any("prior dispersion r =" in txt for txt in fns)

    # Also cover fractional r for ANOVA and Chi2
    r_f = _run(
        bff_anova,
        {
            "fStatistic": 0.5,
            "sampleSize": 50,
            "degreesOfFreedom1": 2,
            "degreesOfFreedom2": 48,
            "priorDispersionR": 2.5,
            "bayesFactorType": "BF01",
        },
    )
    r_c = _run(
        bff_chi2,
        {
            "chi2Statistic": 6.25,
            "sampleSize": 30,
            "degreesOfFreedom": 4,
            "priorDispersionR": 2.5,
            "bayesFactorType": "LogBF10",
        },
    )
    assert r_f.table("summaryTable").rows[0]["bf"] > 1.0
    assert math.isfinite(r_c.table("summaryTable").rows[0]["bf"])


# ── Layer 2: CAS Caching Granularity ─────────────────────────────────────────


def test_layer2_cas_cache_hits_on_display_and_plot_toggles(tmp_path: Path):
    cas = LocalDiskCas(tmp_path / "cas")
    base = {
        "zStatistic": 2.5,
        "sampleSize": 50,
        "alternativeHypothesis": "equal",
        "priorDispersionR": 1.0,
        "bayesFactorType": "BF10",
        "bayesFactorWithPriorMode": False,
        "plotBayesFactorFunction": True,
        "plotBayesFactorFunctionAdditionalInfo": True,
    }
    r_cold = _run(bff_one_sample_z_test, base, cache=cas, cas_threshold_ms=0)
    assert r_cold.stats.hits == 0 and r_cold.stats.misses_persisted >= 1

    # Toggle BF type & additional info -> curve compute step must hit CAS (0 misses)
    r_bf01 = _run(
        bff_one_sample_z_test,
        {**base, "bayesFactorType": "BF01", "plotBayesFactorFunctionAdditionalInfo": False},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_bf01.stats.hits >= 1 and r_bf01.stats.misses_persisted == 0

    # Toggle LogBF10 and turn plot off -> still hits CAS (0 misses)
    r_log = _run(
        bff_one_sample_z_test,
        {**base, "bayesFactorType": "LogBF10", "plotBayesFactorFunction": False},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_log.stats.hits >= 1 and r_log.stats.misses_persisted == 0

    # Enable user prior mode -> curve step STILL hits CAS (1 hit); only omega step misses (1 miss)
    r_u1 = _run(
        bff_one_sample_z_test,
        {**base, "bayesFactorWithPriorMode": True, "bayesFactorWithPriorModeValue": 0.4},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_u1.stats.hits == 1 and r_u1.stats.misses_persisted == 1

    # Change user prior mode -> curve hits CAS (1 hit); omega misses (1 miss)
    r_u2 = _run(
        bff_one_sample_z_test,
        {**base, "bayesFactorWithPriorMode": True, "bayesFactorWithPriorModeValue": 0.8},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_u2.stats.hits == 1 and r_u2.stats.misses_persisted == 1

    # Re-run exact same user prior mode with BF01 -> BOTH curve and omega hit CAS (2 hits, 0 misses)
    r_u2_bf01 = _run(
        bff_one_sample_z_test,
        {**base, "bayesFactorType": "BF01", "bayesFactorWithPriorMode": True, "bayesFactorWithPriorModeValue": 0.8},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert r_u2_bf01.stats.hits == 2 and r_u2_bf01.stats.misses_persisted == 0


# ── Layer 3: Live Qt Envelopes, Formulas, Edge Cases & Extreme Statistics ────


def test_layer3_qml_envelopes_and_formulas():
    opts = {
        "zStatistic": {"types": ["formula"], "value": "5/2"},
        "sampleSize": {"optionKey": "sampleSize", "value": "50"},
        "alternativeHypothesis": ["greater"],
        "bayesFactorType": {"value": "BF10", "optionKey": "bayesFactorType"},
        "priorDispersionR": {"value": "sqrt(1)", "types": ["double"]},
        "bayesFactorWithPriorMode": {"value": True, "types": ["bool"]},
        "bayesFactorWithPriorModeValue": "1/2",
        "plotBayesFactorFunction": True,
        "plotBayesFactorFunctionAdditionalInfo": True,
        "plotWidth": 460,
        "plotHeight": 360,
    }
    res = _run(bff_one_sample_z_test, opts)
    exp = z_test_bff(2.5, one_sample=True, n=50, alternative="greater", r=1.0)
    assert math.isclose(res.table("summaryTable").rows[0]["bf"], math.exp(exp.log_bf_h1), rel_tol=1e-11)
    assert math.isclose(res.table("omegaTable").rows[0]["priorMode"], 0.5, rel_tol=1e-12)


def test_layer3_not_ready_and_invalid_inputs():
    # Default sampleSize=0 -> schema-matched empty table, no error
    for fn in (
        bff_one_sample_z_test,
        bff_independent_samples_z_test,
        bff_one_sample_t_test,
        bff_independent_samples_t_test,
        bff_anova,
        bff_chi2,
    ):
        r0 = _run(fn, {"bayesFactorWithPriorMode": True})
        assert r0.table("summaryTable").rows == []
        assert r0.table("omegaTable").rows == []

    # Invalid inputs produce warning callouts cleanly
    bad_cases = [
        (bff_one_sample_z_test, {"zStatistic": {"$jaspFloat": "Inf"}, "sampleSize": 30}),
        (bff_one_sample_z_test, {"zStatistic": {"$jaspFloat": "NaN"}, "sampleSize": 30}),
        (bff_one_sample_z_test, {"zStatistic": 2.0, "sampleSize": 30, "priorDispersionR": 0.5}),
        (bff_one_sample_t_test, {"tStatistic": 2.0, "sampleSize": 1}),
        (bff_independent_samples_t_test, {"tStatistic": 2.0, "sampleSizeGroup1": 1, "sampleSizeGroup2": 1}),
        (bff_anova, {"fStatistic": -1.5, "sampleSize": 40, "degreesOfFreedom1": 2, "degreesOfFreedom2": 37}),
        (bff_chi2, {"chi2Statistic": -2.0, "sampleSize": 40, "degreesOfFreedom": 2}),
    ]
    for fn, bad_opts in bad_cases:
        res = _run(fn, bad_opts)
        doc = res.document.model_dump(by_alias=True)
        assert any(n.get("type") == "callout" for n in doc.get("nodes", [])), f"Expected callout for {bad_opts}"

    # Invalid user prior mode emits omega warning while still rendering summaryTable
    r_bad_u = _run(
        bff_one_sample_z_test,
        {"zStatistic": 2.0, "sampleSize": 30, "bayesFactorWithPriorMode": True, "bayesFactorWithPriorModeValue": 0.0},
    )
    assert len(r_bad_u.table("summaryTable").rows) == 1
    assert any(n.get("type") == "callout" for n in r_bad_u.document.model_dump(by_alias=True).get("nodes", []))


def test_layer3_extreme_statistics_remain_finite_and_plottable():
    # Extreme z, t, F, Chi2 must never crash or produce NaN/Inf log_bf or bad VL6 specs
    r_z_hi = _run(bff_one_sample_z_test, {"zStatistic": 25.0, "sampleSize": 100, "bayesFactorType": "LogBF10"})
    r_z_neg = _run(bff_one_sample_z_test, {"zStatistic": -15.0, "sampleSize": 100, "alternativeHypothesis": "greater", "bayesFactorType": "BF01"})
    r_t_hi = _run(bff_one_sample_t_test, {"tStatistic": 20.0, "sampleSize": 40, "bayesFactorType": "LogBF10"})
    r_f_hi = _run(bff_anova, {"fStatistic": 80.0, "sampleSize": 120, "degreesOfFreedom1": 3, "degreesOfFreedom2": 116, "bayesFactorType": "LogBF10"})
    r_c_hi = _run(bff_chi2, {"chi2Statistic": 200.0, "sampleSize": 500, "degreesOfFreedom": 5, "bayesFactorType": "LogBF10"})
    r_z_zero = _run(bff_one_sample_z_test, {"zStatistic": 0.0, "sampleSize": 100, "bayesFactorType": "BF01"})
    for res in (r_z_hi, r_z_neg, r_t_hi, r_f_hi, r_c_hi, r_z_zero):
        val = res.table("summaryTable").rows[0]["bf"]
        assert math.isfinite(val)


def test_bff_curve_plot_x_range_clean_ticks_and_margin_evidence_labels():
    """BFF curve plots use Classic [0, 1] x-range by default, clean ticks, and right-margin labels."""
    # 1. Chi2 default scenario: exact Johnson (2023) math, x in [0, 1], Jeffreys BF10 ticks, margin labels
    r_c1 = _run(
        bff_chi2,
        {
            "chi2Statistic": 10.5,
            "sampleSize": 80,
            "degreesOfFreedom": 3,
            "priorDispersionR": 1.0,
            "bayesFactorType": "BF10",
            "bayesFactorWithPriorMode": True,
            "bayesFactorWithPriorModeValue": 0.5,
            "plotBayesFactorFunction": True,
            "plotBayesFactorFunctionAdditionalInfo": True,
        },
    )
    assert math.isclose(r_c1.table("summaryTable").rows[0]["bf"], 7.323828364421007, rel_tol=1e-10)
    assert math.isclose(r_c1.table("summaryTable").rows[0]["priorMode"], 0.24, abs_tol=1e-12)
    assert math.isclose(r_c1.table("omegaTable").rows[0]["bf"], 2.3871921684417026, rel_tol=1e-10)
    assert math.isclose(
        r_c1.table("omegaTable").rows[0]["bf"],
        _quad_chi2_bf(10.5, 3.0, 80.0 * 0.5**2 / 3.0, 1.0),
        rel_tol=1e-8,
    )

    spec1 = _walk_plots(r_c1.document.model_dump(by_alias=True)["nodes"], "bff_chi2")[0]["spec"]
    line1 = [ly for ly in spec1["layer"] if ly["mark"]["type"] == "line"][0]
    text1 = [ly for ly in spec1["layer"] if ly["mark"]["type"] == "text"][0]
    assert line1["encoding"]["x"]["scale"]["domain"] == [0.0, 1.0]
    assert line1["encoding"]["y"]["title"] == "BF₁₀"
    assert "labelExpr" in line1["encoding"]["y"]["axis"]
    assert text1["encoding"]["x"] == {"value": "width"}
    assert text1["mark"]["align"] == "left"
    assert text1["mark"]["dx"] > 0
    assert not text1["mark"].get("clip", False)
    pts1 = [ly for ly in spec1["layer"] if ly["mark"]["type"] == "point"][0]
    assert isinstance(pts1["encoding"]["color"]["sort"], list)

    # 2. Extreme-range Chi2 (Johnson 2023 n=707, df=6, r=2.5): x in [0, 1], strictly round integer log(BF) ticks
    r_c2 = _run(
        bff_chi2,
        {
            "chi2Statistic": 12.646,
            "sampleSize": 707,
            "degreesOfFreedom": 6,
            "priorDispersionR": 2.5,
            "bayesFactorType": "LogBF10",
            "bayesFactorWithPriorMode": False,
            "plotBayesFactorFunction": True,
            "plotBayesFactorFunctionAdditionalInfo": True,
        },
    )
    spec2 = _walk_plots(r_c2.document.model_dump(by_alias=True)["nodes"], "bff_chi2")[0]["spec"]
    line2 = [ly for ly in spec2["layer"] if ly["mark"]["type"] == "line"][0]
    assert line2["encoding"]["x"]["scale"]["domain"] == [0.0, 1.0]
    assert line2["encoding"]["y"]["title"] == "log(BF₁₀)"
    ticks2 = line2["encoding"]["y"]["axis"]["values"]
    assert all(abs(t - round(t)) < 1e-9 for t in ticks2), f"Expected round integer ticks, got {ticks2}"
    assert 0.0 in ticks2

    # 3. User prior mode > 1.0 expands x-domain cleanly beyond 1.0 so marker stays visible
    r_wide = _run(
        bff_chi2,
        {
            "chi2Statistic": 10.5,
            "sampleSize": 80,
            "degreesOfFreedom": 3,
            "bayesFactorType": "BF10",
            "bayesFactorWithPriorMode": True,
            "bayesFactorWithPriorModeValue": 1.8,
            "plotBayesFactorFunction": True,
        },
    )
    spec_w = _walk_plots(r_wide.document.model_dump(by_alias=True)["nodes"], "bff_chi2")[0]["spec"]
    line_w = [ly for ly in spec_w["layer"] if ly["mark"]["type"] == "line"][0]
    assert line_w["encoding"]["x"]["scale"]["domain"][0] == 0.0
    assert line_w["encoding"]["x"]["scale"]["domain"][1] >= 1.8
