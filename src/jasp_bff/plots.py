"""Theme-free Vega-Lite v6 Bayes Factor Function plots built with Altair."""

from __future__ import annotations

import math
from typing import Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp_graphs as jg


def format_bf_value_label(log_bf: float) -> str:
    """Format a BF from its natural log without overflowing float64."""
    if not math.isfinite(log_bf):
        return "∞" if log_bf > 0.0 else ("0" if log_bf < 0.0 else "NaN")
    if log_bf > 20.0:
        log10_v = log_bf / math.log(10.0)
        exp_p = int(math.floor(log10_v))
        mant = 10.0 ** (log10_v - exp_p)
        return f"{mant:.2f}e+{exp_p}"
    if log_bf < -20.0:
        log10_v = log_bf / math.log(10.0)
        exp_p = int(math.floor(log10_v))
        mant = 10.0 ** (log10_v - exp_p)
        return f"{mant:.2f}e{exp_p}"
    val = math.exp(log_bf)
    if val >= 100.0:
        return f"{val:.1f}"
    if val >= 1.0:
        return f"{val:.3g}"
    if val >= 0.01:
        return f"{val:.3g}"
    return f"{val:.2e}"


def _nice_int_log_ticks(y_lo: float, y_hi: float) -> tuple[float, float, list[float]]:
    """Return clean round integer log(BF) ticks anchored at 0 bracketing [y_lo, y_hi]."""
    lo = min(float(y_lo), 0.0)
    hi = max(float(y_hi), 0.0)
    span = max(hi - lo, 2.0)
    raw_step = max(span / 5.0, 1.0)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    step = 10.0 * mag
    for mult in (1.0, 2.0, 5.0, 10.0):
        cand = mult * mag
        if cand >= raw_step - 1e-12:
            step = cand
            break
    pad = 0.04 * span
    k_lo = math.floor((lo - pad) / step) if lo < 0.0 else 0
    k_hi = math.ceil((hi + pad) / step) if hi > 0.0 else 0
    if k_lo == 0 and k_hi == 0:
        k_lo, k_hi = -1, 1
    vals = [float(k * step) for k in range(k_lo, k_hi + 1)]
    return vals[0], vals[-1], vals


def _bf_axis_domain_and_ticks(
    raw_y_lo: float, raw_y_hi: float
) -> tuple[float, float, list[float], dict[float, str]]:
    """Select clean domain and Jeffreys BF (or round integer log-BF) axis ticks."""
    candidates: list[tuple[float, str]] = [
        (math.log(1.0 / 100.0), "1/100"),
        (math.log(1.0 / 30.0), "1/30"),
        (math.log(1.0 / 10.0), "1/10"),
        (math.log(1.0 / 3.0), "1/3"),
        (0.0, "1"),
        (math.log(3.0), "3"),
        (math.log(10.0), "10"),
        (math.log(30.0), "30"),
        (math.log(100.0), "100"),
    ]
    lo = min(float(raw_y_lo), 0.0)
    hi = max(float(raw_y_hi), 0.0)

    # Beyond [1/100, 100] (plus small tolerance), use clean round integer natural-log ticks.
    if lo < math.log(1.0 / 100.0) - 0.5 or hi > math.log(100.0) + 0.5:
        dom_lo, dom_hi, vals = _nice_int_log_ticks(lo, hi)
        return dom_lo, dom_hi, vals, {}

    # Bracket cleanly onto Jeffreys landmarks with breathing room around BF = 1 and curve extrema.
    lo_target = lo - 0.12 if lo < -0.02 else math.log(1.0 / 3.0)
    hi_target = hi + 0.12 if hi > 0.02 else math.log(3.0)
    dom_lo = candidates[0][0]
    for pos, _ in candidates:
        if pos <= lo_target + 1e-12:
            dom_lo = pos
        else:
            break
    if lo < dom_lo:
        dom_lo = lo - 0.2
    dom_hi = candidates[-1][0]
    for pos, _ in candidates:
        if pos >= hi_target - 1e-12:
            dom_hi = pos
            break
    if hi > dom_hi:
        dom_hi = hi + 0.2

    vals = [pos for pos, _ in candidates if dom_lo - 1e-12 <= pos <= dom_hi + 1e-12]
    if not any(abs(v) < 1e-12 for v in vals):
        vals.append(0.0)
        vals.sort()
    labels = {round(pos, 6): lbl for pos, lbl in candidates if dom_lo - 1e-12 <= pos <= dom_hi + 1e-12}
    return float(dom_lo), float(dom_hi), vals, labels


def _label_expr_from_map(labels: dict[float, str]) -> str:
    """Build a safe Vega expression mapping numeric log(BF) tick values to BF labels."""
    parts = [
        f"abs(datum.value - {pos:.6f}) < 0.02 ? '{lbl}'"
        for pos, lbl in sorted(labels.items())
    ]
    return " : ".join(parts) + " : format(exp(datum.value), '.2g')"


def _resolve_x_plot_max(
    xs: list[float],
    *,
    max_omega: float,
    user_omega: float | None,
) -> float:
    """Match Classic JASP's default [0, 1] prior-mode window while expanding cleanly if modes exceed 1."""
    x_avail_max = max(xs)
    need = 1.0
    if math.isfinite(max_omega) and max_omega > 1.0:
        need = max(need, max_omega * 1.15)
    if user_omega is not None and math.isfinite(user_omega) and user_omega > 1.0:
        need = max(need, user_omega * 1.10)
    if need <= 1.0:
        return min(1.0, x_avail_max) if x_avail_max < 1.0 else 1.0
    rounded = 0.5 * math.ceil(need / 0.5)
    cap = max(x_avail_max, float(user_omega) if (user_omega is not None and math.isfinite(user_omega)) else 0.0)
    return min(rounded, cap)


def _evidence_band_layers(
    *,
    y_min: float,
    y_max: float,
    plot_bf_type: str,
    hypothesis: jg.Hypothesis,
    y_scale: alt.Scale,
    y_axis: alt.Axis,
    y_title: str,
    height: int = 340,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """Create Jeffreys evidence threshold rules (underlay) and right-margin band labels (overlay)."""
    rules_df, _ = jg.jeffreys_thresholds_df(
        y_min,
        y_max,
        bf_type="LogBF10",
        hypothesis=hypothesis,
    )
    under: list[alt.Chart] = []
    over: list[alt.Chart] = []
    y_enc = alt.Y("y:Q", title=y_title, scale=y_scale, axis=y_axis)

    if rules_df.height > 0:
        if plot_bf_type == "BF01":
            rules_df = rules_df.with_columns((-pl.col("y")).alias("y"))
        rules_df = rules_df.filter((pl.col("y") >= y_min - 1e-12) & (pl.col("y") <= y_max + 1e-12))
        null_df = rules_df.filter(pl.col("is_null"))
        other_df = rules_df.filter(~pl.col("is_null"))
        if other_df.height > 0:
            under.append(
                alt.Chart(other_df)
                .mark_rule(strokeDash=[3, 3], opacity=0.35, strokeWidth=1.0, clip=True)
                .encode(y=y_enc)
            )
        if null_df.height > 0:
            under.append(
                alt.Chart(null_df)
                .mark_rule(opacity=0.65, strokeWidth=1.2, clip=True)
                .encode(y=y_enc)
            )

    lbl_rows: list[dict[str, float | str]] = []
    h1_lbl, h0_lbl = jg.hypothesis_labels(hypothesis)
    y_span = max(y_max - y_min, 1e-9)
    bands = [
        (0.0, math.log(3.0), "Anecdotal"),
        (math.log(3.0), math.log(10.0), "Moderate"),
        (math.log(10.0), math.log(30.0), "Strong"),
        (math.log(30.0), math.log(100.0), "Very strong"),
        (math.log(100.0), max(y_max, math.log(100.0) + 1.0), "Extreme"),
    ]
    for lo_b, hi_b, name in bands:
        vis_lo = max(lo_b, y_min)
        vis_hi = min(hi_b, y_max)
        if vis_hi > vis_lo and ((vis_hi - vis_lo) / y_span) * float(height) >= 13.0:
            mid = 0.5 * (vis_lo + vis_hi)
            ev_dir = h0_lbl if plot_bf_type == "BF01" else h1_lbl
            lbl_rows.append({"y": float(mid), "label": f"{name} ({ev_dir})"})
        neg_lo, neg_hi = -hi_b, -lo_b
        if name == "Extreme":
            neg_lo = min(y_min, -math.log(100.0) - 1.0)
        vis_nlo = max(neg_lo, y_min)
        vis_nhi = min(neg_hi, y_max)
        if vis_nhi > vis_nlo and ((vis_nhi - vis_nlo) / y_span) * float(height) >= 13.0:
            mid = 0.5 * (vis_nlo + vis_nhi)
            ev_dir = h1_lbl if plot_bf_type == "BF01" else h0_lbl
            lbl_rows.append({"y": float(mid), "label": f"{name} ({ev_dir})"})

    if lbl_rows:
        lbl_df = pl.DataFrame(lbl_rows)
        # Anchor evidence labels outside the right edge of the plot frame so they never collide with the curve.
        over.append(
            alt.Chart(lbl_df)
            .mark_text(align="left", dx=8, baseline="middle", fontSize=10, opacity=0.78)
            .encode(x=alt.value("width"), y=y_enc, text="label:N")
        )

    return under, over


def build_bff_curve_plot(
    omega: Sequence[float],
    log_bf10: Sequence[float],
    *,
    effect_size_label: str,
    hypothesis: jg.Hypothesis = "two-sided",
    bf_type: jg.BFType = "BF10",
    max_omega: float,
    max_log_bf10: float,
    user_omega: float | None = None,
    user_log_bf10: float | None = None,
    additional_info: bool = True,
    width: int = 480,
    height: int = 360,
) -> alt.LayerChart:
    """Build a theme-free Vega-Lite v6 Bayes Factor Function curve plot.

    Matches Classic `jaspBFF`'s `PlotRobustnessSequential` semantics:
    - Plots `log(BF₁₀)` (or `log(BF₀₁)` when `bf_type == "BF01"` — never `LogBF10` label on plot axis).
    - Uses Classic's `[0, 1]` prior-mode window by default, expanding cleanly if the peak or user mode > 1.
    - Clean Jeffreys BF landmark ticks (or round integer log-BF ticks for extreme ranges).
    - Right-margin evidence labels anchored outside the plot frame prevent curve-to-label collisions.
    """
    plot_bf_type: jg.BFType = "BF01" if bf_type == "BF01" else "BF10"
    sign = -1.0 if plot_bf_type == "BF01" else 1.0

    xs_raw: list[float] = []
    ys_raw: list[float] = []
    for w, lbf in zip(omega, log_bf10):
        fw = float(w)
        fl = float(lbf)
        if math.isfinite(fw) and math.isfinite(fl):
            xs_raw.append(fw)
            ys_raw.append(sign * fl)

    if len(xs_raw) < 2:
        raise ValueError("Not enough finite Bayes factor values to plot the BFF curve.")

    # Prepend exact null origin (omega = 0, log BF = 0) when grid starts just above 0.
    if 0.0 < xs_raw[0] <= 0.05:
        xs_raw.insert(0, 0.0)
        ys_raw.insert(0, 0.0)

    x_plot_max = _resolve_x_plot_max(
        xs_raw,
        max_omega=float(max_omega),
        user_omega=float(user_omega) if user_omega is not None else None,
    )
    filtered = [(x, y) for x, y in zip(xs_raw, ys_raw) if x <= x_plot_max + 1e-9]
    if len(filtered) >= 2:
        xs = [p[0] for p in filtered]
        ys = [p[1] for p in filtered]
    else:
        xs, ys = xs_raw, ys_raw
    bf_strs = [format_bf_value_label(y) for y in ys]

    y_vals_all = list(ys)
    marker_rows: list[dict[str, float | str]] = []
    if additional_info:
        max_y = sign * float(max_log_bf10)
        if math.isfinite(float(max_omega)) and math.isfinite(max_y):
            max_sym = (
                f"min({jg.bf_symbol('BF01', hypothesis)})"
                if plot_bf_type == "BF01"
                else f"max({jg.bf_symbol('BF10', hypothesis)})"
            )
            max_bf_txt = format_bf_value_label(max_y)
            marker_rows.append(
                {
                    "omega": float(max_omega),
                    "y": max_y,
                    "series": f"BFF: {max_sym} = {max_bf_txt} (at mode {float(max_omega):.2f})",
                    "bf_text": max_bf_txt,
                }
            )
            y_vals_all.append(max_y)

        if (
            user_omega is not None
            and user_log_bf10 is not None
            and math.isfinite(float(user_omega))
            and math.isfinite(float(user_log_bf10))
        ):
            u_y = sign * float(user_log_bf10)
            u_sym = jg.bf_symbol(plot_bf_type, hypothesis)
            u_bf_txt = format_bf_value_label(u_y)
            marker_rows.append(
                {
                    "omega": float(user_omega),
                    "y": u_y,
                    "series": f"User prior: {u_sym} = {u_bf_txt} (at mode {float(user_omega):.2f})",
                    "bf_text": u_bf_txt,
                }
            )
            y_vals_all.append(u_y)

    x_min = 0.0 if min(xs) <= 0.05 else min(xs)
    x_max = max(max(xs), x_plot_max)
    if marker_rows:
        x_min = min(x_min, min(float(r["omega"]) for r in marker_rows))
        x_max = max(x_max, max(float(r["omega"]) for r in marker_rows))

    raw_y_lo = min(min(y_vals_all), 0.0)
    raw_y_hi = max(max(y_vals_all), 0.0)
    y_lo, y_hi, tick_vals, tick_labels = _bf_axis_domain_and_ticks(raw_y_lo, raw_y_hi)

    axis_kwargs: dict[str, object] = {"values": tick_vals}
    if tick_labels:
        axis_kwargs["labelExpr"] = _label_expr_from_map(tick_labels)
        y_title = jg.bf_symbol(plot_bf_type, hypothesis)
    else:
        y_title = f"log({jg.bf_symbol(plot_bf_type, hypothesis)})"

    x_title = f"Prior mode ({effect_size_label})"
    x_scale = alt.Scale(domain=[x_min, x_max], zero=False, nice=False)
    y_scale = alt.Scale(domain=[y_lo, y_hi], zero=False, nice=False)
    y_axis = alt.Axis(**axis_kwargs)

    curve_df = pl.DataFrame({"omega": xs, "y": ys, "bf_text": bf_strs})
    line = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("omega:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title=y_title, scale=y_scale, axis=y_axis),
            tooltip=[
                alt.Tooltip("omega:Q", format=".3f", title=x_title),
                alt.Tooltip("bf_text:N", title=jg.bf_symbol(plot_bf_type, hypothesis)),
                alt.Tooltip("y:Q", format=".3f", title=f"log({jg.bf_symbol(plot_bf_type, hypothesis)})"),
            ],
        )
    )

    under, over = _evidence_band_layers(
        y_min=y_lo,
        y_max=y_hi,
        plot_bf_type=plot_bf_type,
        hypothesis=hypothesis,
        y_scale=y_scale,
        y_axis=y_axis,
        y_title=y_title,
        height=int(height),
    )

    layers: list[alt.Chart] = [*under, line]

    if marker_rows:
        marker_order = [str(r["series"]) for r in marker_rows]
        pts_df = pl.DataFrame(marker_rows)
        pts = (
            alt.Chart(pts_df)
            .mark_point(filled=True, size=95, strokeWidth=1.2, clip=True)
            .encode(
                x=alt.X("omega:Q", title=x_title, scale=x_scale),
                y=alt.Y("y:Q", title=y_title, scale=y_scale, axis=y_axis),
                color=alt.Color(
                    "series:N",
                    title=None,
                    sort=marker_order,
                    legend=alt.Legend(orient="top", direction="vertical", title=None, labelLimit=360),
                ),
                shape=alt.Shape(
                    "series:N",
                    title=None,
                    sort=marker_order,
                    legend=alt.Legend(orient="top", direction="vertical", title=None, labelLimit=360),
                ),
                tooltip=[
                    alt.Tooltip("series:N", title="Marker"),
                    alt.Tooltip("omega:Q", format=".3f", title=x_title),
                    alt.Tooltip("bf_text:N", title=jg.bf_symbol(plot_bf_type, hypothesis)),
                ],
            )
        )
        layers.append(pts)

    layers.extend(over)

    chart = alt.layer(*layers).properties(width=int(width), height=int(height))
    if marker_rows:
        chart = chart.resolve_scale(color="shared", shape="shared").resolve_legend(
            color="shared", shape="shared"
        )
    return chart
