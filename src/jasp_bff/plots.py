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


def _bf_axis_ticks(y_min: float, y_max: float) -> tuple[list[float], dict[float, str]]:
    """Select clean log(BF) axis ticks matching Jeffreys/JASP evidence landmarks."""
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
    lo = min(y_min, 0.0)
    hi = max(y_max, 0.0)
    span = hi - lo

    # If the curve spans far beyond [1/100, 100], use clean natural-log integer ticks.
    if lo < math.log(1.0 / 100.0) - 1.5 or hi > math.log(100.0) + 1.5 or span > 14.0:
        raw = np.linspace(lo, hi, 7)
        vals = sorted({float(round(v, 2)) for v in raw} | {0.0})
        return vals, {}

    vals = [pos for pos, _ in candidates if lo - 0.15 <= pos <= hi + 0.15]
    if 0.0 not in vals:
        vals.append(0.0)
        vals.sort()
    labels = {round(pos, 6): lbl for pos, lbl in candidates}
    return vals, labels


def _label_expr_from_map(labels: dict[float, str]) -> str:
    """Build a safe Vega expression mapping numeric log(BF) tick values to BF labels."""
    parts = [
        f"abs(datum.value - {pos:.6f}) < 0.02 ? '{lbl}'"
        for pos, lbl in sorted(labels.items())
    ]
    return " : ".join(parts) + " : format(exp(datum.value), '.2g')"


def _evidence_band_layers(
    *,
    x_max: float,
    y_min: float,
    y_max: float,
    plot_bf_type: str,
    hypothesis: jg.Hypothesis,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """Create Jeffreys evidence threshold rules (underlay) and band labels (overlay)."""
    rules_df, labels_df = jg.jeffreys_thresholds_df(
        y_min,
        y_max,
        bf_type="LogBF10",
        hypothesis=hypothesis,
    )
    under: list[alt.Chart] = []
    over: list[alt.Chart] = []

    if rules_df.height > 0:
        # When displaying BF01, flip sign of threshold positions (symmetric around 0).
        if plot_bf_type == "BF01":
            rules_df = rules_df.with_columns((-pl.col("y")).alias("y"))
        null_df = rules_df.filter(pl.col("is_null"))
        other_df = rules_df.filter(~pl.col("is_null"))
        if other_df.height > 0:
            under.append(
                alt.Chart(other_df)
                .mark_rule(strokeDash=[3, 3], opacity=0.35, strokeWidth=1.0, clip=True)
                .encode(y="y:Q")
            )
        if null_df.height > 0:
            under.append(
                alt.Chart(null_df)
                .mark_rule(opacity=0.65, strokeWidth=1.2, clip=True)
                .encode(y="y:Q")
            )

    if labels_df.height > 0:
        # Build band labels respecting BF01 vs BF10 direction cleanly.
        lbl_rows: list[dict[str, float | str]] = []
        h1_lbl, h0_lbl = jg.hypothesis_labels(hypothesis)
        bands = [
            (0.0, math.log(3.0), "Anecdotal"),
            (math.log(3.0), math.log(10.0), "Moderate"),
            (math.log(10.0), math.log(30.0), "Strong"),
            (math.log(30.0), math.log(100.0), "Very Strong"),
            (math.log(100.0), max(y_max, math.log(100.0) + 1.0), "Extreme"),
        ]
        for lo_b, hi_b, name in bands:
            if y_max > lo_b + 0.15:
                mid = 0.5 * (max(lo_b, y_min) + min(hi_b, y_max))
                if y_min <= mid <= y_max:
                    ev_dir = h0_lbl if plot_bf_type == "BF01" else h1_lbl
                    lbl_rows.append({"x": float(x_max), "y": float(mid), "label": f"{name} ({ev_dir})"})
            neg_hi, neg_lo = -lo_b, -hi_b
            if y_min < neg_hi - 0.15:
                mid = 0.5 * (max(neg_lo, y_min) + min(neg_hi, y_max))
                if y_min <= mid <= y_max:
                    ev_dir = h1_lbl if plot_bf_type == "BF01" else h0_lbl
                    lbl_rows.append({"x": float(x_max), "y": float(mid), "label": f"{name} ({ev_dir})"})
        if lbl_rows:
            lbl_df = pl.DataFrame(lbl_rows)
            over.append(
                alt.Chart(lbl_df)
                .mark_text(align="right", dx=-4, fontSize=9.5, opacity=0.65, clip=True)
                .encode(x="x:Q", y="y:Q", text="label:N")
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
    - Linear `log(BF)` axis avoids `alt.Scale(type="log")` domain failures for extreme BFs.
    - Every mark sets `clip=True`, zero hardcoded colors/fonts, zero `jasp_zoom`.
    """
    plot_bf_type: jg.BFType = "BF01" if bf_type == "BF01" else "BF10"
    sign = -1.0 if plot_bf_type == "BF01" else 1.0

    xs: list[float] = []
    ys: list[float] = []
    bf_strs: list[str] = []
    for w, lbf in zip(omega, log_bf10):
        fw = float(w)
        fl = float(lbf)
        if math.isfinite(fw) and math.isfinite(fl):
            yv = sign * fl
            xs.append(fw)
            ys.append(yv)
            bf_strs.append(format_bf_value_label(yv))

    if len(xs) < 2:
        raise ValueError("Not enough finite Bayes factor values to plot the BFF curve.")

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

    x_min = min(xs)
    x_max = max(xs)
    if marker_rows:
        x_min = min(x_min, min(float(r["omega"]) for r in marker_rows))
        x_max = max(x_max, max(float(r["omega"]) for r in marker_rows))

    raw_y_lo = min(min(y_vals_all), 0.0)
    raw_y_hi = max(max(y_vals_all), 0.0)
    pad = max(0.35, 0.08 * (raw_y_hi - raw_y_lo))
    y_lo = raw_y_lo - pad
    y_hi = raw_y_hi + pad

    tick_vals, tick_labels = _bf_axis_ticks(y_lo, y_hi)
    axis_kwargs: dict[str, object] = {"values": tick_vals}
    if tick_labels:
        axis_kwargs["labelExpr"] = _label_expr_from_map(tick_labels)
        y_title = jg.bf_symbol(plot_bf_type, hypothesis)
    else:
        y_title = f"log({jg.bf_symbol(plot_bf_type, hypothesis)})"

    x_title = f"Prior mode ({effect_size_label})"
    x_scale = alt.Scale(domain=[x_min, x_max], zero=False)
    y_scale = alt.Scale(domain=[y_lo, y_hi], zero=False)

    curve_df = pl.DataFrame({"omega": xs, "y": ys, "bf_text": bf_strs})
    line = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("omega:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title=y_title, scale=y_scale, axis=alt.Axis(**axis_kwargs)),
            tooltip=[
                alt.Tooltip("omega:Q", format=".3f", title=x_title),
                alt.Tooltip("bf_text:N", title=jg.bf_symbol(plot_bf_type, hypothesis)),
                alt.Tooltip("y:Q", format=".3f", title=f"log({jg.bf_symbol(plot_bf_type, hypothesis)})"),
            ],
        )
    )

    under, over = _evidence_band_layers(
        x_max=x_max,
        y_min=y_lo,
        y_max=y_hi,
        plot_bf_type=plot_bf_type,
        hypothesis=hypothesis,
    )

    layers: list[alt.Chart] = [*under, line]

    if marker_rows:
        pts_df = pl.DataFrame(marker_rows)
        pts = (
            alt.Chart(pts_df)
            .mark_point(filled=True, size=95, strokeWidth=1.2, clip=True)
            .encode(
                x=alt.X("omega:Q", title=x_title, scale=x_scale),
                y=alt.Y("y:Q", title=y_title, scale=y_scale, axis=alt.Axis(**axis_kwargs)),
                color=alt.Color(
                    "series:N",
                    title=None,
                    legend=alt.Legend(orient="top", direction="vertical", title=None, labelLimit=360),
                ),
                shape=alt.Shape(
                    "series:N",
                    title=None,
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
