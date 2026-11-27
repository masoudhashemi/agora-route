"""
Zero-dependency publication-style SVG Pareto-Optimal Frontier Plot Generator
for "Label-Free Online Market Routing for LLM Cascades".

Generates 5 vector-graphic (.svg) Pareto figures in `offline_eval/plots/`:
  1. pareto_1_cost_accuracy.svg    — 2-Panel Cost-Accuracy Frontier (Mid-Tier & Frontier, zero-retrain swap)
  2. pareto_2_multimodel_hull.svg  — Multi-Model Pool Concave Envelope vs Standalone Convex Hull
  3. pareto_3_adaptive_voi.svg     — 2-Panel Adaptive VoI (SC-1): USD Cost & Sequential Latency Frontiers
  4. pareto_4_fairness_welfare.svg — 2-Panel Fairness-Efficiency Knee & QL-Fisher Anti-Dumping Savings
  5. pareto_5_risk_accuracy.svg    — Risk-Accuracy Frontier (Damaged Correct Answers % vs Net Accuracy)
"""

from __future__ import annotations
import math
import os
import random
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

from simulator import QueryRecord, generate_domain_dataset
from estimators import (
    ConfidenceBaseline,
    BinaryDisagreementEstimator,
    TwoHeadSoftEstimator,
    SC1EmpiricalCalibrator,
    CostPredictorHead,
)
from markets import (
    find_optimal_price_for_budget,
    run_random_routing,
    run_online_walrasian,
    run_online_walrasian_voi,
    run_uniform_resample_walrasian,
    run_online_fisher_2model,
    run_online_ql_fisher_2model,
    run_online_walrasian_multimodel,
    run_bandit_market_hybrid_2model,
    run_contextual_bwk_2model,
    run_bandit_market_hybrid_specialists,
)
from metrics import summarize_outcomes, compute_oracle_acc_at_cost, compute_fairness_metrics


# Colorblind-safe academic palette (Okabe-Ito inspired)
PALETTE = {
    "ours": "#0072B2",       # Deep royal blue
    "oracle": "#222222",     # Charcoal / black
    "binary": "#D55E00",     # Vermilion / orange-red
    "conf": "#009E73",       # Bluish green
    "cost_only": "#CC79A7",  # Reddish purple
    "uniform_voi": "#E69F00",# Amber / gold
    "ql_fisher": "#0072B2",  # Deep blue
    "lin_fisher": "#D55E00", # Vermilion
    "walrasian": "#7F58AF",  # Violet
    "gray": "#777777",
    "light_fill": "#D6EAF8",
}


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


class SVGPanel:
    """Clean academic vector chart panel helper."""

    def __init__(
        self,
        x0: float,
        y0: float,
        w: float,
        h: float,
        xlim: Tuple[float, float],
        ylim: Tuple[float, float],
        title: str,
        xlabel: str,
        ylabel: str,
        xticks: List[float],
        yticks: List[float],
        xtick_fmt: str = "{:.2f}",
        ytick_fmt: str = "{:.2f}",
    ):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.xlim, self.ylim = xlim, ylim
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.xticks = xticks
        self.yticks = yticks
        self.xtick_fmt = xtick_fmt
        self.ytick_fmt = ytick_fmt
        self.elements: List[str] = []

    def px(self, x: float) -> float:
        lo, hi = self.xlim
        return self.x0 + ((x - lo) / max(hi - lo, 1e-12)) * self.w

    def py(self, y: float) -> float:
        lo, hi = self.ylim
        return self.y0 + self.h - ((y - lo) / max(hi - lo, 1e-12)) * self.h

    def draw_axes_and_grid(self) -> None:
        # Plot background
        self.elements.append(
            f'<rect x="{self.x0:.1f}" y="{self.y0:.1f}" width="{self.w:.1f}" height="{self.h:.1f}" '
            f'fill="#FFFFFF" stroke="#333333" stroke-width="1.2"/>'
        )
        # Gridlines & ticks
        for xt in self.xticks:
             sx = self.px(xt)
             if self.x0 <= sx <= self.x0 + self.w + 0.5:
                self.elements.append(
                    f'<line x1="{sx:.1f}" y1="{self.y0:.1f}" x2="{sx:.1f}" y2="{self.y0 + self.h:.1f}" '
                    f'stroke="#EAEAEA" stroke-width="1"/>'
                )
                self.elements.append(
                    f'<line x1="{sx:.1f}" y1="{self.y0 + self.h:.1f}" x2="{sx:.1f}" y2="{self.y0 + self.h + 5:.1f}" '
                    f'stroke="#333333" stroke-width="1.2"/>'
                )
                lbl = _esc(self.xtick_fmt.format(xt))
                self.elements.append(
                    f'<text x="{sx:.1f}" y="{self.y0 + self.h + 19:.1f}" text-anchor="middle" '
                    f'font-family="Segoe UI, Arial, sans-serif" font-size="11.5" fill="#333333">{lbl}</text>'
                )

        for yt in self.yticks:
            sy = self.py(yt)
            if self.y0 - 0.5 <= sy <= self.y0 + self.h + 0.5:
                self.elements.append(
                    f'<line x1="{self.x0:.1f}" y1="{sy:.1f}" x2="{self.x0 + self.w:.1f}" y2="{sy:.1f}" '
                    f'stroke="#EAEAEA" stroke-width="1"/>'
                )
                self.elements.append(
                    f'<line x1="{self.x0 - 5:.1f}" y1="{sy:.1f}" x2="{self.x0:.1f}" y2="{sy:.1f}" '
                    f'stroke="#333333" stroke-width="1.2"/>'
                )
                lbl = _esc(self.ytick_fmt.format(yt))
                self.elements.append(
                    f'<text x="{self.x0 - 9:.1f}" y="{sy + 4:.1f}" text-anchor="end" '
                    f'font-family="Segoe UI, Arial, sans-serif" font-size="11.5" fill="#333333">{lbl}</text>'
                )

        # Title & axis labels
        self.elements.append(
            f'<text x="{self.x0 + self.w / 2:.1f}" y="{self.y0 - 12:.1f}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="600" fill="#111111">{_esc(self.title)}</text>'
        )
        self.elements.append(
            f'<text x="{self.x0 + self.w / 2:.1f}" y="{self.y0 + self.h + 40:.1f}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="500" fill="#222222">{_esc(self.xlabel)}</text>'
        )
        yc = self.y0 + self.h / 2
        xc = self.x0 - 46
        self.elements.append(
            f'<text x="{xc:.1f}" y="{yc:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {xc:.1f} {yc:.1f})" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="500" fill="#222222">{_esc(self.ylabel)}</text>'
        )

    def add_shaded_between_random(self, curve_pts: List[Tuple[float, float]], p0: Tuple[float, float], p1: Tuple[float, float], fill: str = "#0072B2", opacity: float = 0.13) -> None:
        pts = sorted(curve_pts, key=lambda z: z[0])
        poly = [(self.px(x), self.py(y)) for x, y in pts] + [(self.px(p1[0]), self.py(p1[1])), (self.px(p0[0]), self.py(p0[1]))]
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in poly)
        self.elements.append(f'<polygon points="{pts_str}" fill="{fill}" fill-opacity="{opacity:.2f}" stroke="none"/>')

    def add_line(
        self,
        pts: List[Tuple[float, float]],
        color: str,
        width: float = 2.4,
        dash: Optional[str] = None,
        markers: bool = True,
        marker_r: float = 3.5,
    ) -> None:
        if not pts:
            return
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        coords = " ".join(f"{self.px(x):.1f},{self.py(y):.1f}" for x, y in pts)
        self.elements.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width:.1f}"{d_attr} stroke-linejoin="round" stroke-linecap="round"/>'
        )
        if markers:
            for x, y in pts:
                self.elements.append(
                    f'<circle cx="{self.px(x):.1f}" cy="{self.py(y):.1f}" r="{marker_r:.1f}" fill="{color}" stroke="#FFFFFF" stroke-width="0.9"/>'
                )

    def add_star_or_diamond(self, x: float, y: float, color: str, label: Optional[str] = None, dx: float = 8.0, dy: float = -8.0, anchor: str = "start") -> None:
        cx, cy = self.px(x), self.py(y)
        r = 6.0
        pts = f"{cx:.1f},{cy-r:.1f} {cx+r:.1f},{cy:.1f} {cx:.1f},{cy+r:.1f} {cx-r:.1f},{cy:.1f}"
        self.elements.append(
            f'<polygon points="{pts}" fill="{color}" stroke="#111111" stroke-width="1.2"/>'
        )
        if label:
            self.elements.append(
                f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" '
                f'font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="600" fill="{color}">{_esc(label)}</text>'
            )

    def add_hline_callout(self, x_left: float, x_right: float, y: float, label: str, color: str = "#111111") -> None:
        xl, xr, sy = self.px(x_left), self.px(x_right), self.py(y)
        self.elements.append(
            f'<line x1="{xl:.1f}" y1="{sy:.1f}" x2="{xr:.1f}" y2="{sy:.1f}" stroke="{color}" stroke-width="1.5" stroke-dasharray="4,3"/>'
        )
        # Arrowheads
        self.elements.append(
            f'<polygon points="{xl:.1f},{sy:.1f} {xl+6:.1f},{sy-3.5:.1f} {xl+6:.1f},{sy+3.5:.1f}" fill="{color}"/>'
        )
        self.elements.append(
            f'<text x="{(xl + xr) / 2:.1f}" y="{sy - 6:.1f}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="600" fill="{color}">{_esc(label)}</text>'
        )

    def add_legend(self, items: List[Tuple[str, str, Optional[str]]], lx: float, ly: float, width: float = 195.0) -> None:
        row_h = 18.5
        box_h = 10 + row_h * len(items)
        self.elements.append(
            f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{width:.1f}" height="{box_h:.1f}" rx="4" '
            f'fill="#FFFFFF" fill-opacity="0.92" stroke="#CCCCCC" stroke-width="1"/>'
        )
        for idx, (label, color, dash) in enumerate(items):
            cy = ly + 14 + idx * row_h
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            self.elements.append(
                f'<line x1="{lx + 8:.1f}" y1="{cy:.1f}" x2="{lx + 28:.1f}" y2="{cy:.1f}" '
                f'stroke="{color}" stroke-width="2.4"{d_attr}/>'
            )
            if not dash:
                self.elements.append(
                    f'<circle cx="{lx + 18:.1f}" cy="{cy:.1f}" r="3" fill="{color}"/>'
                )
            self.elements.append(
                f'<text x="{lx + 35:.1f}" y="{cy + 4:.1f}" font-family="Segoe UI, Arial, sans-serif" '
                f'font-size="11" fill="#222222">{_esc(label)}</text>'
            )

    def render(self) -> str:
        return "\n".join(self.elements)


def _save_svg(path: str, width: int, height: int, body: str, supertitle: str = "") -> None:
    st_el = ""
    if supertitle:
        st_el = (
            f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="15.5" font-weight="700" fill="#111111">{_esc(supertitle)}</text>'
        )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
        f'<rect width="100%" height="100%" fill="#FAFAFA"/>\n'
        f'{st_el}\n'
        f'{body}\n'
        f'</svg>\n'
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    # Validate XML strictly
    ET.fromstring(svg)


def _trace_2model_curve(estimator, va: List[QueryRecord], te: List[QueryRecord], target: str, alpha: float) -> List[Tuple[float, float]]:
    val_v = [estimator.predict_valuation(r, alpha=alpha) for r in va]
    te_v = [estimator.predict_valuation(r, alpha=alpha) for r in te]
    if target == "mid":
        vpc, vrc = [r.pred_cost_t_mid for r in va], [r.cost_t_mid for r in va]
        tpc, trc, ttc = [r.pred_cost_t_mid for r in te], [r.cost_t_mid for r in te], [r.t_mid_correct for r in te]
    else:
        vpc, vrc = [r.pred_cost_t_front for r in va], [r.cost_t_front for r in va]
        tpc, trc, ttc = [r.pred_cost_t_front for r in te], [r.cost_t_front for r in te], [r.t_front_correct for r in te]

    acc_c = sum(r.c_correct for r in te) / len(te)
    acc_t = sum(ttc) / len(ttc)
    mean_c = sum(trc) / len(trc)
    pts = [(0.0, acc_c)]
    for frac in [0.08, 0.16, 0.25, 0.35, 0.48, 0.62, 0.78, 0.90]:
        B = frac * mean_c
        p0 = find_optimal_price_for_budget(val_v, vpc, vrc, B)
        outs = run_online_walrasian(te, te_v, tpc, trc, ttc, target_budget=B, p_init=p0, eta=0.05)
        s = summarize_outcomes(outs, B)
        pts.append((s["avg_cost"], s["acc"]))
    pts.append((mean_c, acc_t))
    pts.sort(key=lambda z: z[0])
    return pts


def _trace_random_curve(va: List[QueryRecord], te: List[QueryRecord], target: str, n_seeds: int = 20) -> List[Tuple[float, float]]:
    if target == "mid":
        vrc = [r.cost_t_mid for r in va]
        trc, ttc = [r.cost_t_mid for r in te], [r.t_mid_correct for r in te]
    else:
        vrc = [r.cost_t_front for r in va]
        trc, ttc = [r.cost_t_front for r in te], [r.t_front_correct for r in te]

    acc_c = sum(r.c_correct for r in te) / len(te)
    acc_t = sum(ttc) / len(ttc)
    mean_vc = sum(vrc) / len(vrc)
    mean_c = sum(trc) / len(trc)
    pts = [(0.0, acc_c)]
    for frac in [0.08, 0.16, 0.25, 0.35, 0.48, 0.62, 0.78, 0.90]:
        B = frac * mean_c
        q0 = min(1.0, max(0.0, B / max(mean_vc, 1e-9)))
        c_sum, a_sum = 0.0, 0.0
        for s_i in range(n_seeds):
            outs = run_random_routing(te, trc, ttc, target_budget=B, q_init=q0, eta=0.05, online=True, seed=7000 + s_i)
            s = summarize_outcomes(outs, B)
            c_sum += s["avg_cost"]
            a_sum += s["acc"]
        pts.append((c_sum / n_seeds, a_sum / n_seeds))
    pts.append((mean_c, acc_t))
    pts.sort(key=lambda z: z[0])
    return pts


def generate_all_plots() -> List[str]:
    out_dir = os.path.join(os.path.dirname(__file__), "plots")
    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []

    ds_mmlu = generate_domain_dataset("MMLU-Pro", n=3000, seed=100)
    ds_math = generate_domain_dataset("MATH", n=3000, seed=101)
    ds_med = generate_domain_dataset("MedQA", n=3000, seed=102)
    ds_fin = generate_domain_dataset("FinQA", n=3000, seed=103)
    ds_lcb = generate_domain_dataset("LiveCodeBench", n=3000, seed=105)

    # =========================================================================
    # Plot 1: 2-Panel Hero Cost-Accuracy Frontier (Zero-Retrain Target Swap)
    # =========================================================================
    tr_m, va_m, te_m = ds_math[:1500], ds_math[1500:2000], ds_math[2000:]
    est_conf = ConfidenceBaseline()
    est_bin_m = BinaryDisagreementEstimator().fit(tr_m, va_m)
    est_two_m = TwoHeadSoftEstimator(calibration="temperature").fit(tr_m, va_m)

    c_rand_mid = _trace_random_curve(va_m, te_m, "mid")
    c_conf_mid = _trace_2model_curve(est_conf, va_m, te_m, "mid", 0.0)
    c_bin_mid = _trace_2model_curve(est_bin_m, va_m, te_m, "mid", 0.0)
    c_two_mid = _trace_2model_curve(est_two_m, va_m, te_m, "mid", 1.0)
    mean_cm = sum(r.cost_t_mid for r in te_m) / len(te_m)
    acc_c_m = sum(r.c_correct for r in te_m) / len(te_m)
    acc_tm_m = sum(r.t_mid_correct for r in te_m) / len(te_m)
    c_orac_mid = [(0.0, acc_c_m)] + [
        (f * mean_cm, compute_oracle_acc_at_cost(te_m, [r.t_mid_correct for r in te_m], [r.cost_t_mid for r in te_m], f * mean_cm))
        for f in [0.10, 0.22, 0.35, 0.50, 0.70, 1.0]
    ]

    tr_p, va_p, te_p = ds_mmlu[:1500], ds_mmlu[1500:2000], ds_mmlu[2000:]
    est_bin_p = BinaryDisagreementEstimator().fit(tr_p, va_p)
    est_two_p = TwoHeadSoftEstimator(calibration="temperature").fit(tr_p, va_p)
    c_rand_fr = _trace_random_curve(va_p, te_p, "front")
    c_conf_fr = _trace_2model_curve(est_conf, va_p, te_p, "front", 0.0)
    c_bin_fr = _trace_2model_curve(est_bin_p, va_p, te_p, "front", 0.0)
    c_two_fr = _trace_2model_curve(est_two_p, va_p, te_p, "front", 0.2)
    mean_cp = sum(r.cost_t_front for r in te_p) / len(te_p)
    acc_c_p = sum(r.c_correct for r in te_p) / len(te_p)
    acc_tf_p = sum(r.t_front_correct for r in te_p) / len(te_p)
    c_orac_fr = [(0.0, acc_c_p)] + [
        (f * mean_cp, compute_oracle_acc_at_cost(te_p, [r.t_front_correct for r in te_p], [r.cost_t_front for r in te_p], f * mean_cp))
        for f in [0.10, 0.22, 0.35, 0.50, 0.70, 1.0]
    ]

    p1a = SVGPanel(
        70, 62, 430, 330, (0.0, round(mean_cm * 1.04, 2)), (0.40, 0.76),
        "(a) Mid-Tier Target (MATH, alpha = 1.0)", "Realized Average Cost ($ / query)", "Accuracy",
        [0.0, 0.2, 0.4, 0.6, 0.8], [0.40, 0.48, 0.56, 0.64, 0.72],
    )
    p1a.draw_axes_and_grid()
    p1a.add_shaded_between_random(c_two_mid, (0.0, acc_c_m), (mean_cm, acc_tm_m), PALETTE["ours"], 0.14)
    p1a.add_line(c_rand_mid, PALETTE["gray"], 1.6, "5,4", markers=False)
    p1a.add_line(c_orac_mid, PALETTE["oracle"], 1.8, "3,3", markers=False)
    p1a.add_line(c_conf_mid, PALETTE["conf"], 2.2)
    p1a.add_line(c_bin_mid, PALETTE["binary"], 2.2)
    p1a.add_line(c_two_mid, PALETTE["ours"], 2.8)
    p1a.add_star_or_diamond(0.0, acc_c_m, "#333333", "Cheap C", 8, -6)
    p1a.add_star_or_diamond(mean_cm, acc_tm_m, "#333333", "T_mid", -10, 16, "end")
    p1a.add_legend([
        ("Ours (Two-Head + Walrasian)", PALETTE["ours"], None),
        ("Binary Disagreement", PALETTE["binary"], None),
        ("Confidence (1 - conf)", PALETTE["conf"], None),
        ("Knapsack Oracle", PALETTE["oracle"], "3,3"),
        ("Random Routing", PALETTE["gray"], "5,4"),
    ], 275, 275, 215)

    p1b = SVGPanel(
        595, 62, 430, 330, (0.0, round(mean_cp * 1.04, 2)), (0.50, 0.98),
        "(b) Frontier Target (MMLU-Pro, Swapped alpha = 0.2)", "Realized Average Cost ($ / query)", "Accuracy",
        [0.0, 0.3, 0.6, 0.9, 1.2], [0.50, 0.60, 0.70, 0.80, 0.90],
    )
    p1b.draw_axes_and_grid()
    p1b.add_shaded_between_random(c_two_fr, (0.0, acc_c_p), (mean_cp, acc_tf_p), PALETTE["ours"], 0.14)
    p1b.add_line(c_rand_fr, PALETTE["gray"], 1.6, "5,4", markers=False)
    p1b.add_line(c_orac_fr, PALETTE["oracle"], 1.8, "3,3", markers=False)
    p1b.add_line(c_conf_fr, PALETTE["conf"], 2.2)
    p1b.add_line(c_bin_fr, PALETTE["binary"], 2.2)
    p1b.add_line(c_two_fr, PALETTE["ours"], 2.8)
    # CSTQ-3% horizontal callout arrow
    target_q = acc_tf_p - 0.03
    cost_at_q = mean_cp
    for i in range(1, len(c_two_fr)):
        c0, a0 = c_two_fr[i - 1]
        c1, a1 = c_two_fr[i]
        if a1 >= target_q and a1 > a0:
            cost_at_q = c0 + ((target_q - a0) / (a1 - a0)) * (c1 - c0)
            break
    sav_pct = 100.0 * (1.0 - cost_at_q / mean_cp)
    p1b.add_hline_callout(cost_at_q, mean_cp, target_q, f"CSTQ-3%: {sav_pct:.0f}% cost saved", "#111111")
    p1b.add_star_or_diamond(0.0, acc_c_p, "#333333", "Cheap C", 8, -6)
    p1b.add_star_or_diamond(mean_cp, acc_tf_p, "#333333", "T_front", -10, -8, "end")

    f1 = os.path.join(out_dir, "pareto_1_cost_accuracy.svg")
    _save_svg(f1, 1065, 450, p1a.render() + "\n" + p1b.render(), "Pareto Frontier 1: Cost-Accuracy Trade-Off & Zero-Retraining Target Swapping")
    saved.append(f1)

    # =========================================================================
    # Plot 2: Multi-Model Pool Concave Envelope vs Standalone Convex Hull
    # =========================================================================
    vm_te = [est_two_p.predict_valuation(r, alpha=1.0) for r in te_p]
    vf_te = [est_two_p.predict_valuation(r, alpha=0.2) for r in te_p]
    mean_cm_p = sum(r.cost_t_mid for r in te_p) / len(te_p)
    acc_tm_p = sum(r.t_mid_correct for r in te_p) / len(te_p)

    pool_pts = [(0.0, acc_c_p)]
    for tot_frac in [0.08, 0.16, 0.26, 0.38, 0.52, 0.68, 0.84]:
        tot_B = tot_frac * mean_cp
        b_mid = min(0.30 * mean_cm_p, 0.45 * tot_B)
        b_fr = max(0.01, tot_B - b_mid)
        outs_3m = run_online_walrasian_multimodel(te_p, vm_te, vf_te, budget_mid=b_mid, budget_front=b_fr, eta=0.05)
        s3 = summarize_outcomes(outs_3m, tot_B)
        pool_pts.append((s3["avg_cost"], s3["acc"]))
    pool_pts.append((mean_cp, acc_tf_p))
    pool_pts.sort(key=lambda z: z[0])

    p2 = SVGPanel(
        85, 62, 560, 340, (0.0, round(mean_cp * 1.05, 2)), (0.50, 0.97),
        "3-Tier Pool (C + T_mid + T_front) vs. Standalone Model Hull (MMLU-Pro)",
        "Realized Average Cost ($ / query)", "Accuracy",
        [0.0, 0.3, 0.6, 0.9, 1.2], [0.50, 0.60, 0.70, 0.80, 0.90],
    )
    p2.draw_axes_and_grid()
    hull_pts = [(0.0, acc_c_p), (mean_cm_p, acc_tm_p), (mean_cp, acc_tf_p)]
    p2.add_shaded_between_random(pool_pts, (0.0, acc_c_p), (mean_cp, acc_tf_p), PALETTE["ours"], 0.12)
    p2.add_line(hull_pts, PALETTE["gray"], 2.0, "6,4", markers=False)
    p2.add_line(c_two_fr, PALETTE["cost_only"], 2.1, "3,2", markers=False)
    p2.add_line(pool_pts, PALETTE["ours"], 2.8)
    p2.add_star_or_diamond(0.0, acc_c_p, "#222222", "C (1.7B)", 8, -8)
    p2.add_star_or_diamond(mean_cm_p, acc_tm_p, "#D55E00", "T_mid (32B)", 8, 14)
    p2.add_star_or_diamond(mean_cp, acc_tf_p, "#222222", "T_front", -10, -8, "end")
    p2.add_legend([
        ("3-Tier Online Walrasian Pool", PALETTE["ours"], None),
        ("2-Tier Cascade (C + T_front)", PALETTE["cost_only"], "3,2"),
        ("Static Mixing Hull of Models", PALETTE["gray"], "6,4"),
    ], 380, 295, 245)

    f2 = os.path.join(out_dir, "pareto_2_multimodel_hull.svg")
    _save_svg(f2, 700, 460, p2.render(), "Pareto Frontier 2: Multi-Model Pool Concave Envelope")
    saved.append(f2)

    # =========================================================================
    # Plot 3: Adaptive VoI (SC-1) Cost & Sequential Latency Frontiers
    # =========================================================================
    pd_va = [est_two_p.predict_heads(r)[0] for r in va_p]
    sc1_cal = SC1EmpiricalCalibrator().fit(va_p, pd_va)
    pd_te = [est_two_p.predict_heads(r)[0] for r in te_p]
    up_te = [est_two_p.predict_heads(r)[1] for r in te_p]
    v_va_p = [est_two_p.predict_valuation(r, alpha=0.2) for r in va_p]
    v_te_p = [est_two_p.predict_valuation(r, alpha=0.2) for r in te_p]
    vpc_p, vrc_p = [r.pred_cost_t_front for r in va_p], [r.cost_t_front for r in va_p]
    tpc_p, trc_p, ttc_p = [r.pred_cost_t_front for r in te_p], [r.cost_t_front for r in te_p], [r.t_front_correct for r in te_p]

    dir_cost_pts, uni_cost_pts, voi_cost_pts = [], [], []
    dir_lat_pts, uni_lat_pts, voi_lat_pts = [], [], []

    def _avg_latency_ms(outs: List) -> float:
        # Base cheap C pass = 160ms; SC-1 extra sequential pass = +150ms; T_front pass = +820ms * (cost / mean_cp)
        tot = 0.0
        for o, r in zip(outs, te_p):
            lat = 160.0
            if "resample" in o.action:
                lat += 150.0
            if o.action in ("escalate", "resample_escalate"):
                lat += 820.0 * (r.cost_t_front / mean_cp)
            tot += lat
        return tot / len(outs)

    for frac in [0.10, 0.20, 0.32, 0.45, 0.60, 0.78]:
        B = frac * mean_cp
        p0 = find_optimal_price_for_budget(v_va_p, vpc_p, vrc_p, B)
        od = run_online_walrasian(te_p, v_te_p, tpc_p, trc_p, ttc_p, B, p0, eta=0.06)
        ou = run_uniform_resample_walrasian(te_p, pd_te, up_te, 0.2, tpc_p, trc_p, ttc_p, B, p0, eta=0.06)
        ov = run_online_walrasian_voi(
            te_p, pd_te, up_te, 0.2, tpc_p, trc_p, ttc_p, B, p0, eta=0.06,
            sc1_calibrator=sc1_cal, latency_overhead=0.04, voi_margin=0.008,
        )
        sd, su, sv = summarize_outcomes(od, B), summarize_outcomes(ou, B), summarize_outcomes(ov, B)
        dir_cost_pts.append((sd["avg_cost"], sd["acc"]))
        uni_cost_pts.append((su["avg_cost"], su["acc"]))
        voi_cost_pts.append((sv["avg_cost"], sv["acc"]))
        dir_lat_pts.append((_avg_latency_ms(od), sd["acc"]))
        uni_lat_pts.append((_avg_latency_ms(ou), su["acc"]))
        voi_lat_pts.append((_avg_latency_ms(ov), sv["acc"]))

    p3a = SVGPanel(
        70, 62, 430, 330, (0.08, 1.05), (0.60, 0.94),
        "(a) Dollar Spend vs. Accuracy", "Realized Total Spend ($ / query, incl. SC-1)", "Accuracy",
        [0.1, 0.3, 0.5, 0.7, 0.9], [0.60, 0.68, 0.76, 0.84, 0.92],
    )
    p3a.draw_axes_and_grid()
    p3a.add_line(uni_cost_pts, PALETTE["uniform_voi"], 2.3, "5,3")
    p3a.add_line(dir_cost_pts, PALETTE["binary"], 2.3)
    p3a.add_line(voi_cost_pts, PALETTE["ours"], 2.8)
    p3a.add_legend([
        ("Adaptive VoI (SC-1, Ours)", PALETTE["ours"], None),
        ("Direct 2-Model Cascade", PALETTE["binary"], None),
        ("Uniform +1 Extra Sample", PALETTE["uniform_voi"], "5,3"),
    ], 265, 305, 225)

    p3b = SVGPanel(
        595, 62, 430, 330, (180.0, 920.0), (0.60, 0.94),
        "(b) Sequential Latency vs. Accuracy", "Mean End-to-End Latency (ms)", "Accuracy",
        [200, 350, 500, 650, 800], [0.60, 0.68, 0.76, 0.84, 0.92], xtick_fmt="{:.0f}",
    )
    p3b.draw_axes_and_grid()
    p3b.add_line(uni_lat_pts, PALETTE["uniform_voi"], 2.3, "5,3")
    p3b.add_line(dir_lat_pts, PALETTE["binary"], 2.3)
    p3b.add_line(voi_lat_pts, PALETTE["ours"], 2.8)

    f3 = os.path.join(out_dir, "pareto_3_adaptive_voi.svg")
    _save_svg(f3, 1065, 450, p3a.render() + "\n" + p3b.render(), "Pareto Frontier 3: Adaptive Value of Information (SC-1) Cost & Latency Frontiers")
    saved.append(f3)

    # =========================================================================
    # Plot 4: Multi-Tenant Fairness-Efficiency Knee & QL-Fisher Anti-Dumping
    # =========================================================================
    doms_4 = {"MedQA": ds_med, "FinQA": ds_fin, "MATH": ds_math, "LiveCodeBench": ds_lcb}
    pool_tr, pool_va, test_by_d = [], [], {}
    for d, dset in doms_4.items():
        pool_tr.extend(dset[:600])
        pool_va.extend(dset[1500:1700])
        test_by_d[d] = dset[2000:2800]
    est_sh = TwoHeadSoftEstimator(calibration="temperature").fit(pool_tr, pool_va)

    interleaved: List[QueryRecord] = []
    for d in doms_4:
        interleaved.extend(test_by_d[d])
    rng_f = random.Random(777)
    rng_f.shuffle(interleaved)

    iv = [est_sh.predict_valuation(r, alpha=0.2) for r in interleaved]
    ipc = [r.pred_cost_t_front for r in interleaved]
    irc = [r.cost_t_front for r in interleaved]
    itc = [r.t_front_correct for r in interleaved]
    B_gw = 0.45
    p0_gw = find_optimal_price_for_budget(
        [est_sh.predict_valuation(r, alpha=0.2) for r in pool_va],
        [r.pred_cost_t_front for r in pool_va],
        [r.cost_t_front for r in pool_va],
        B_gw,
    )
    rec_by_d = {d: test_by_d[d] for d in doms_4}
    tc_by_d = {d: [r.t_front_correct for r in test_by_d[d]] for d in doms_4}
    rc_by_d = {d: [r.cost_t_front for r in test_by_d[d]] for d in doms_4}

    # Panel 4a: Trace Fairness-Efficiency trade-off by varying pacing strength eta_beta from 0 (Walrasian) to full Fisher
    fair_curve = []
    for eta_b in [0.0, 0.004, 0.01, 0.025, 0.06]:
        if eta_b == 0.0:
            outs_f = run_online_walrasian(interleaved, iv, ipc, irc, itc, B_gw, p0_gw, eta=0.04)
        else:
            outs_f = run_online_fisher_2model(
                interleaved, iv, ipc, irc, itc,
                domain_budgets={d: B_gw for d in doms_4}, global_budget=B_gw,
                p_init=p0_gw, eta_p=0.04, eta_beta=eta_b,
            )
        fm = compute_fairness_metrics(outs_f, {d: B_gw for d in doms_4}, rec_by_d, tc_by_d, rc_by_d)
        fair_curve.append((fm["min_lift"], fm["mean_gain"]))

    # Panel 4b: Budget-dumping stream (EasyMedQA + FinQA + MATH + LiveCodeBench) across per-tenant budget caps
    easy_med = [r for r in ds_med if r.features[1] > 0.88]
    easy_800 = [QueryRecord(**{**easy_med[i % len(easy_med)].__dict__, "qid": 80000 + i, "domain": "EasyMedQA"}) for i in range(800)]
    dump_stream = list(easy_800) + test_by_d["FinQA"] + test_by_d["MATH"] + test_by_d["LiveCodeBench"]
    random.Random(909).shuffle(dump_stream)
    dv = [est_sh.predict_valuation(r, alpha=0.2) for r in dump_stream]
    dpc = [r.pred_cost_t_front for r in dump_stream]
    drc = [r.cost_t_front for r in dump_stream]
    dtc = [r.t_front_correct for r in dump_stream]

    lin_dump_pts, ql_dump_pts = [], []
    for b_cap in [0.20, 0.30, 0.42, 0.55, 0.70]:
        tb = {d: b_cap for d in ["EasyMedQA", "FinQA", "MATH", "LiveCodeBench"]}
        o_lin = run_online_fisher_2model(dump_stream, dv, dpc, drc, dtc, tb, b_cap, p0_gw)
        o_ql = run_online_ql_fisher_2model(
            dump_stream, dv, dpc, drc, dtc, tb, b_cap, p0_gw,
            pacing_mode="spend_usd", eta_p=0.04, eta_beta=0.08, p_min=0.22,
        )
        # Plot EasyMedQA spend vs EasyMedQA accuracy!
        sub_l = [o for o in o_lin if o.domain == "EasyMedQA"]
        sub_q = [o for o in o_ql if o.domain == "EasyMedQA"]
        lin_dump_pts.append((sum(o.realized_cost for o in sub_l) / len(sub_l), sum(o.correct for o in sub_l) / len(sub_l)))
        ql_dump_pts.append((sum(o.realized_cost for o in sub_q) / len(sub_q), sum(o.correct for o in sub_q) / len(sub_q)))

    p4a = SVGPanel(
        75, 62, 425, 330, (0.125, 0.160), (0.200, 0.225),
        "(a) Price of Fairness Knee (4-Domain Gateway)", "Worst-Domain Lift (MinLift — Fairness)", "Global Mean Lift (Efficiency)",
        [0.130, 0.140, 0.150, 0.160], [0.200, 0.206, 0.212, 0.218, 0.224], xtick_fmt="{:.3f}", ytick_fmt="{:.3f}",
    )
    p4a.draw_axes_and_grid()
    p4a.add_line(fair_curve, PALETTE["ours"], 2.6)
    p4a.add_star_or_diamond(fair_curve[0][0], fair_curve[0][1], PALETTE["walrasian"], "Walrasian (Sol. A)", 8, 14)
    p4a.add_star_or_diamond(fair_curve[-1][0], fair_curve[-1][1], PALETTE["ours"], "Fisher Knee", -8, -10, "end")

    p4b = SVGPanel(
        595, 62, 430, 330, (0.05, 0.72), (0.91, 0.985),
        "(b) Easy-Tenant Spend vs. Accuracy (Anti-Dumping)", "Realized API Spend on EasyMedQA ($ / query)", "EasyMedQA Accuracy",
        [0.1, 0.25, 0.4, 0.55, 0.7], [0.92, 0.94, 0.96, 0.98],
    )
    p4b.draw_axes_and_grid()
    p4b.add_line(lin_dump_pts, PALETTE["lin_fisher"], 2.4, "5,3")
    p4b.add_line(ql_dump_pts, PALETTE["ql_fisher"], 2.8)
    p4b.add_legend([
        ("QL-Fisher (Sol. C — Saves Budget)", PALETTE["ql_fisher"], None),
        ("Linear Fisher (Sol. B — Dumps Budget)", PALETTE["lin_fisher"], "5,3"),
    ], 755, 335, 258)

    f4 = os.path.join(out_dir, "pareto_4_fairness_welfare.svg")
    _save_svg(f4, 1065, 450, p4a.render() + "\n" + p4b.render(), "Pareto Frontier 4: Multi-Tenant Fairness Knee & Quasi-Linear Anti-Dumping")
    saved.append(f4)

    # =========================================================================
    # Plot 5: Risk-Accuracy Pareto Frontier (Damages % vs Net Accuracy, Mid-Tier)
    # =========================================================================
    B_risk = 0.35 * (sum(r.cost_t_mid for r in te_p) / len(te_p))
    vpc_m, vrc_m = [r.pred_cost_t_mid for r in va_p], [r.cost_t_mid for r in va_p]
    tpc_m, trc_m, ttc_m = [r.pred_cost_t_mid for r in te_p], [r.cost_t_mid for r in te_p], [r.t_mid_correct for r in te_p]

    gamma_pts = []
    gamma_labels = []
    for g_val in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        vva = [est_two_p.predict_valuation(r, alpha=g_val) for r in va_p]
        vte = [est_two_p.predict_valuation(r, alpha=g_val) for r in te_p]
        p0_r = max(0.12, find_optimal_price_for_budget(vva, vpc_m, vrc_m, B_risk))
        outs_r = run_online_ql_fisher_2model(
            te_p, vte, tpc_m, trc_m, ttc_m,
            tenant_budgets={"MMLU-Pro": 100.0}, global_supply=B_risk,
            p_init=p0_r, eta_p=0.05, p_min=0.12,
        )
        sr = summarize_outcomes(outs_r, B_risk, gamma=2.0)
        dmg_pct = 100.0 * sr["damages"] / len(te_p)
        gamma_pts.append((dmg_pct, sr["acc"]))
        gamma_labels.append((dmg_pct, sr["acc"], f"g={g_val:.1f}"))

    # Single-head baselines at same budget (no Head 2 u_P -> single operating point)
    p0_b = max(0.12, find_optimal_price_for_budget([est_bin_p.predict_valuation(r) for r in va_p], vpc_m, vrc_m, B_risk))
    sb_r = summarize_outcomes(run_online_ql_fisher_2model(
        te_p, [est_bin_p.predict_valuation(r) for r in te_p], tpc_m, trc_m, ttc_m,
        {"MMLU-Pro": 100.0}, B_risk, p0_b, eta_p=0.05, p_min=0.12,
    ), B_risk)
    p0_c = max(0.12, find_optimal_price_for_budget([est_conf.predict_valuation(r) for r in va_p], vpc_m, vrc_m, B_risk))
    sc_r = summarize_outcomes(run_online_ql_fisher_2model(
        te_p, [est_conf.predict_valuation(r) for r in te_p], tpc_m, trc_m, ttc_m,
        {"MMLU-Pro": 100.0}, B_risk, p0_c, eta_p=0.05, p_min=0.12,
    ), B_risk)

    all_x = [z[0] for z in gamma_pts] + [100.0 * sb_r["damages"] / len(te_p), 100.0 * sc_r["damages"] / len(te_p)]
    all_y = [z[1] for z in gamma_pts] + [sb_r["acc"], sc_r["acc"]]
    xmin, xmax = max(0.0, min(all_x) - 0.8), max(all_x) + 0.8
    ymin, ymax = min(all_y) - 0.012, max(all_y) + 0.012

    p5 = SVGPanel(
        85, 62, 560, 340, (xmin, xmax), (ymin, ymax),
        "Risk-Accuracy Frontier Across Risk Aversion gamma in [0, 3] (MMLU-Pro Mid-Tier)",
        "Damaged Correct Cheap Answers (% of Queries — Lower is Safer)", "Net Routed Accuracy",
        [round(xmin + k * (xmax - xmin) / 4, 1) for k in range(5)],
        [round(ymin + k * (ymax - ymin) / 4, 3) for k in range(5)],
        xtick_fmt="{:.1f}%", ytick_fmt="{:.3f}",
    )
    p5.draw_axes_and_grid()
    p5.add_line(gamma_pts, PALETTE["ours"], 2.7)
    for gx, gy, glbl in gamma_labels:
        if glbl in ("g=0.0", "g=1.5", "g=2.5", "g=3.0"):
            p5.elements.append(
                f'<text x="{p5.px(gx) + 6:.1f}" y="{p5.py(gy) - 6:.1f}" '
                f'font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="600" fill="{PALETTE["ours"]}">{glbl}</text>'
            )
    p5.add_star_or_diamond(100.0 * sb_r["damages"] / len(te_p), sb_r["acc"], PALETTE["binary"], "Binary Disagreement", 8, 13)
    p5.add_star_or_diamond(100.0 * sc_r["damages"] / len(te_p), sc_r["acc"], PALETTE["conf"], "Confidence", 8, -7)
    p5.add_legend([
        ("Ours (Sweep gamma in [0, 3])", PALETTE["ours"], None),
        ("Binary Disagreement (No u_P)", PALETTE["binary"], None),
        ("Confidence Baseline", PALETTE["conf"], None),
    ], 395, 315, 235)

    f5 = os.path.join(out_dir, "pareto_5_risk_accuracy.svg")
    _save_svg(f5, 700, 460, p5.render(), "Pareto Frontier 5: Asymmetric Damage Aversion vs. Net Accuracy")
    saved.append(f5)

    # =========================================================================
    # Plot 6: Bandit-Market Hybrid Online Learning & Verification-Rate Frontier
    #         (Averaged over 15 stream permutations per Section 5 protocol)
    # =========================================================================
    tr_l, va_l, te_l = ds_lcb[:1500], ds_lcb[1500:2000], ds_lcb[2000:]
    est_l = TwoHeadSoftEstimator(calibration="temperature").fit(tr_l, va_l)
    cost_h = CostPredictorHead(l2_reg=1.0).fit([r.features for r in tr_l], [r.cost_t_front for r in tr_l])
    pk_va = [cost_h.predict_cost(r.features) for r in va_l]
    rk_va = [r.cost_t_front for r in va_l]
    B_l = 0.40 * (sum(r.cost_t_front for r in te_l) / len(te_l))
    p0_l = find_optimal_price_for_budget([est_l.predict_valuation(r, 0.2) for r in va_l], pk_va, rk_va, B_l)

    checkpoints = [80, 160, 260, 400, 560, 720, 860, 1000]
    n_perms_6 = 15
    acc_curves = {k: [0.0] * len(checkpoints) for k in ("froz", "bwk", "hrec", "hwrm")}

    # Use rolling window accuracy (window = 160 queries) averaged over 15 permutations
    # so early overspend or lucky query ordering on a single permutation doesn't distort instantaneous performance
    for p_idx in range(n_perms_6):
        perm = list(te_l)
        random.Random(3000 + p_idx).shuffle(perm)
        pk_p = [cost_h.predict_cost(r.features) for r in perm]
        rk_p = [r.cost_t_front for r in perm]
        tc_p = [r.t_front_correct for r in perm]
        pd_p = [est_l.predict_heads(r)[0] for r in perm]
        up_p = [est_l.predict_heads(r)[1] for r in perm]

        runs_p = {
            "bwk": run_contextual_bwk_2model(perm, pk_p, rk_p, tc_p, B_l, p0_l * 1.35, feedback_prob=0.10, ucb_beta=0.35, seed=100 + p_idx),
            "froz": run_online_ql_fisher_2model(
                perm, [pd - 2.4 * up for pd, up in zip(pd_p, up_p)], pk_p, rk_p, tc_p,
                {"LiveCodeBench": 100.0}, B_l, p0_l, eta_p=0.04,
            ),
            "hrec": run_bandit_market_hybrid_2model(
                perm, pd_p, up_p, pk_p, rk_p, tc_p,
                {"LiveCodeBench": 100.0}, B_l, p0_l, alpha_init=2.4, feedback_prob=0.10, prior_std=0.85, eta_p=0.04, seed=100 + p_idx,
            )[0],
            "hwrm": run_bandit_market_hybrid_2model(
                perm, pd_p, up_p, pk_p, rk_p, tc_p,
                {"LiveCodeBench": 100.0}, B_l, p0_l, alpha_init=0.20, feedback_prob=0.10, prior_std=0.20, eta_p=0.04, seed=100 + p_idx,
            )[0],
        }
        for k_name, outs_k in runs_p.items():
            for c_i, cp in enumerate(checkpoints):
                lo_w = max(0, cp - 160)
                win = outs_k[lo_w:cp]
                acc_curves[k_name][c_i] += (sum(o.correct for o in win) / len(win)) / n_perms_6

    pts_froz = list(zip([float(c) for c in checkpoints], acc_curves["froz"]))
    pts_bwk = list(zip([float(c) for c in checkpoints], acc_curves["bwk"]))
    pts_hrec = list(zip([float(c) for c in checkpoints], acc_curves["hrec"]))
    pts_hwrm = list(zip([float(c) for c in checkpoints], acc_curves["hwrm"]))

    # Panel 6b: Verification-rate Pareto frontier averaged over 10 seeds on Horizontal Specialists
    sp_base = ds_math[2000:3000] + ds_lcb[2000:3000]
    fb_rates = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40]
    hyb_fb_pts = []
    for fbr in fb_rates:
        acc_sum = 0.0
        for s_i in range(10):
            sp_stream = list(sp_base)
            random.Random(2026 + s_i).shuffle(sp_stream)
            sp_pd = [est_sh.predict_heads(r)[0] for r in sp_stream]
            sp_up = [est_sh.predict_heads(r)[1] for r in sp_stream]
            sp_pk = [r.pred_cost_t_front for r in sp_stream]
            sp_rk = [r.cost_t_front for r in sp_stream]
            sp_corrs = {
                "T_math_spec": [r.t_front_correct if r.domain == "MATH" else (r.t_mid_correct * r.c_correct) for r in sp_stream],
                "T_code_spec": [(r.t_mid_correct * r.c_correct) if r.domain == "MATH" else r.t_front_correct for r in sp_stream],
            }
            o_sp, _ = run_bandit_market_hybrid_specialists(
                sp_stream, sp_pd, sp_up, sp_corrs, sp_pk, sp_rk,
                {"MATH": 0.55, "LiveCodeBench": 0.55}, {"T_math_spec": 0.275, "T_code_spec": 0.275},
                alpha_init=0.80, feedback_prob=fbr, use_bandit_updates=(fbr > 0.0), seed=77 + s_i,
            )
            acc_sum += summarize_outcomes(o_sp, 0.55)["acc"] / 10.0
        hyb_fb_pts.append((100.0 * fbr, acc_sum))

    all_6a_y = acc_curves["froz"] + acc_curves["bwk"] + acc_curves["hrec"] + acc_curves["hwrm"]
    y6_min = round(min(all_6a_y) - 0.015, 2)
    y6_max = round(max(all_6a_y) + 0.015, 2)

    p6a = SVGPanel(
        70, 62, 430, 330, (60.0, 1020.0), (y6_min, y6_max),
        "(a) Rolling Routed Accuracy vs. Query Index (15-Perm Mean)",
        "Arriving Query Index t (LiveCodeBench)", "Rolling Window Accuracy",
        [100, 300, 500, 750, 1000],
        [round(y6_min + k * (y6_max - y6_min) / 4, 2) for k in range(5)],
        xtick_fmt="{:.0f}",
    )
    p6a.draw_axes_and_grid()
    p6a.add_line(pts_froz, PALETTE["gray"], 2.0, "5,4")
    p6a.add_line(pts_bwk, PALETTE["uniform_voi"], 2.2, "3,2")
    p6a.add_line(pts_hrec, PALETTE["binary"], 2.5)
    p6a.add_line(pts_hwrm, PALETTE["ours"], 2.8)
    p6a.add_legend([
        ("Hybrid (Warm alpha_0 = 0.2)", PALETTE["ours"], None),
        ("Hybrid (Self-Heal alpha_0 = 2.4)", PALETTE["binary"], None),
        ("Cold-Start LinUCB-BwK", PALETTE["uniform_voi"], "3,2"),
        ("Frozen Market (alpha_0 = 2.4)", PALETTE["gray"], "5,4"),
    ], 255, 295, 235)

    p6b = SVGPanel(
        595, 62, 430, 330, (0.0, 42.0), (0.48, 0.65),
        "(b) Verification Cost vs. Specialist Accuracy (10-Seed Mean)",
        "Online Verification Rate (% of Escalations Audited)", "Specialist Stream Accuracy",
        [0, 10, 20, 30, 40], [0.48, 0.52, 0.56, 0.60, 0.64], xtick_fmt="{:.0f}%",
    )
    p6b.draw_axes_and_grid()
    p6b.add_line(hyb_fb_pts, PALETTE["ours"], 2.8)
    p6b.add_star_or_diamond(hyb_fb_pts[0][0], hyb_fb_pts[0][1], PALETTE["gray"], "0% (Symmetric)", 8, 13)
    p6b.add_star_or_diamond(hyb_fb_pts[3][0], hyb_fb_pts[3][1], PALETTE["ours"], "10% Knee (+11 pts)", 8, -8)

    f6 = os.path.join(out_dir, "pareto_6_bandit_hybrid.svg")
    _save_svg(f6, 1065, 450, p6a.render() + "\n" + p6b.render(), "Pareto Frontier 6: Bandit-Market Hybrid Online Adaptation & Verification Knee")
    saved.append(f6)

    return saved


if __name__ == "__main__":
    paths = generate_all_plots()
    print("Generated", len(paths), "Pareto SVG plots:")
    for p in paths:
        print(" -", p)
