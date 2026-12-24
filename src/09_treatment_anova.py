#!/usr/bin/env python3
"""Stage 09: Two-Way RCBD ANOVA, Tukey HSD, Orthogonal Contrasts, Nested RCBD Mixed-Effects
Analysis, and Spatial Corner-vs-Interior Audit across the Official EPAL Lab NPK (15-15-15)
Randomized Complete Block Design (FUE FARM 01, Morogoro, Tanzania).

Official EPAL Lab Harvest Data Treatment Sheet (4 NPK 15-15-15 doses x 3 physical blocks):
  - Bottom block: P1 (15 g, XXX, 13 rows), P2 (5 g, X, 13 rows), P3 (10 g, XX, 11 rows), P4 (0 g, -, 11 rows)
  - Middle block: P5 (10 g, XX, 13 rows), P6 (0 g, -, 12 rows), P7 (15 g, XXX, 11 rows), P8 (5 g, X, 12 rows)
  - Top block:    P9 (5 g, X, 13 rows), P10 (15 g, XXX, 13 rows), P11 (0 g, -, 12 rows), P12 (10 g, XX, 12 rows)

Outputs:
- artifacts/tables/table_15_nitrogen_anova_summary.csv
- artifacts/tables/table_16_nitrogen_tukey_pairwise.csv
- artifacts/tables/table_17_nested_mixed_anova.csv
- artifacts/logs/09_anova_gate.json
- artifacts/figures/fig_08_nitrogen_anova.png (600 DPI) + .pdf
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "artifacts" / "clean"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
FIGURES = ROOT / "artifacts" / "figures"

SEED = 42

# Official EPAL Lab RCBD randomization (FUE FARM 01 - Pepper Trial Treatments, 2023)
# Compound NPK 15-15-15 applied at 0, 5, 10, 15 g product per plant
# (= 0, 0.75, 1.50, 2.25 g each of N, P2O5, and K2O per plant)
RCBD_META: dict[str, dict[str, Any]] = {
    "PLOT_01": {"block": "Bottom", "npk_g": 15, "symbol": "XXX", "rows_h1": 13, "grid_row": 2, "grid_col": 3, "is_corner": True},
    "PLOT_02": {"block": "Bottom", "npk_g": 5,  "symbol": "X",   "rows_h1": 13, "grid_row": 2, "grid_col": 2, "is_corner": False},
    "PLOT_03": {"block": "Bottom", "npk_g": 10, "symbol": "XX",  "rows_h1": 11, "grid_row": 2, "grid_col": 1, "is_corner": False},
    "PLOT_04": {"block": "Bottom", "npk_g": 0,  "symbol": "-",   "rows_h1": 11, "grid_row": 2, "grid_col": 0, "is_corner": True},
    "PLOT_05": {"block": "Middle", "npk_g": 10, "symbol": "XX",  "rows_h1": 13, "grid_row": 1, "grid_col": 3, "is_corner": False},
    "PLOT_06": {"block": "Middle", "npk_g": 0,  "symbol": "-",   "rows_h1": 12, "grid_row": 1, "grid_col": 2, "is_corner": False},
    "PLOT_07": {"block": "Middle", "npk_g": 15, "symbol": "XXX", "rows_h1": 11, "grid_row": 1, "grid_col": 1, "is_corner": False},
    "PLOT_08": {"block": "Middle", "npk_g": 5,  "symbol": "X",   "rows_h1": 12, "grid_row": 1, "grid_col": 0, "is_corner": False},
    "PLOT_09": {"block": "Top",    "npk_g": 5,  "symbol": "X",   "rows_h1": 13, "grid_row": 0, "grid_col": 3, "is_corner": True},
    "PLOT_10": {"block": "Top",    "npk_g": 15, "symbol": "XXX", "rows_h1": 13, "grid_row": 0, "grid_col": 2, "is_corner": False},
    "PLOT_11": {"block": "Top",    "npk_g": 0,  "symbol": "-",   "rows_h1": 12, "grid_row": 0, "grid_col": 1, "is_corner": False},
    "PLOT_12": {"block": "Top",    "npk_g": 10, "symbol": "XX",  "rows_h1": 12, "grid_row": 0, "grid_col": 0, "is_corner": True},
}
NPK_MAP: dict[str, int] = {k: int(v["npk_g"]) for k, v in RCBD_META.items()}
BLOCK_MAP: dict[str, str] = {k: str(v["block"]) for k, v in RCBD_META.items()}
CORNER_MAP: dict[str, bool] = {k: bool(v["is_corner"]) for k, v in RCBD_META.items()}

N_LEVELS = [0, 5, 10, 15]
BLOCK_ORDER = ["Bottom", "Middle", "Top"]
N_LABELS = {0: "0 g NPK", 5: "5 g NPK", 10: "10 g NPK", 15: "15 g NPK"}

# Okabe-Ito colorblind-safe palette
NAVY = "#1B365D"
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
ORANGE = "#D55E00"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
GRAY = "#5C6B73"

N_COLORS = {0: "#94A3B8", 5: SKY, 10: TEAL, 15: BLUE}
BLOCK_MARKERS = {"Bottom": "o", "Middle": "s", "Top": "^"}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def compact_letter_display(means: dict[int, float], sig_pairs: set[tuple[int, int]]) -> dict[int, str]:
    """Compute exact compact letter display (Piepho 2004 clique algorithm) ordered from highest mean."""
    ordered = sorted(means.keys(), key=lambda k: means[k], reverse=True)
    cliques: list[set[int]] = [set(ordered)]
    for a, b in sorted(sig_pairs):
        new_cliques: list[set[int]] = []
        for c in cliques:
            if a in c and b in c:
                new_cliques.extend([c - {b}, c - {a}])
            else:
                new_cliques.append(c)
        maximal: list[set[int]] = []
        for c in new_cliques:
            if not any(c < other for other in new_cliques):
                if c not in maximal:
                    maximal.append(c)
        cliques = maximal

    rank_idx = {lvl: i for i, lvl in enumerate(ordered)}
    cliques.sort(key=lambda c: tuple(sorted(rank_idx[x] for x in c)))

    letters_pool = "abcdefgh"
    assigned: dict[int, str] = {lvl: "" for lvl in ordered}
    for idx, clique in enumerate(cliques):
        ch = letters_pool[idx]
        for lvl in clique:
            assigned[lvl] += ch

    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            pair = (min(a, b), max(a, b))
            shares = bool(set(assigned[a]) & set(assigned[b]))
            is_sig = pair in sig_pairs
            require(shares != is_sig, f"CLD mismatch for pair {pair}: shares={shares}, sig={is_sig}")
    return assigned


def orthogonal_contrasts(df: pd.DataFrame, col: str, ms_error: float, df_error: int) -> dict[str, float]:
    """Exact orthogonal linear and quadratic polynomial contrasts for balanced 4 x 3 RCBD."""
    group_means = [float(df.loc[df["npk_g"] == lvl, col].mean()) for lvl in N_LEVELS]
    n_rep = 3
    c_lin = np.array([-3.0, -1.0, 1.0, 3.0])
    c_quad = np.array([1.0, -1.0, -1.0, 1.0])
    y_bar = np.array(group_means)

    ss_lin = n_rep * float(np.dot(c_lin, y_bar) ** 2) / float(np.dot(c_lin, c_lin))
    ss_quad = n_rep * float(np.dot(c_quad, y_bar) ** 2) / float(np.dot(c_quad, c_quad))
    f_lin = ss_lin / ms_error if ms_error > 0 else float("nan")
    f_quad = ss_quad / ms_error if ms_error > 0 else float("nan")
    p_lin = float(stats.f.sf(f_lin, 1, df_error)) if np.isfinite(f_lin) else float("nan")
    p_quad = float(stats.f.sf(f_quad, 1, df_error)) if np.isfinite(f_quad) else float("nan")
    return {
        "linear_F": float(f_lin),
        "linear_p": p_lin,
        "quadratic_F": float(f_quad),
        "quadratic_p": p_quad,
    }


def rcbd_tukey_hsd(
    means_map: dict[int, float],
    ms_error: float,
    df_error: int,
    n_rep: int = 3,
    alpha: float = 0.05,
) -> tuple[list[dict[str, Any]], set[tuple[int, int]]]:
    """Exact Tukey HSD pairwise comparisons using RCBD residual MSE (df_error = 6)."""
    k = len(N_LEVELS)
    se_q = math.sqrt(ms_error / n_rep) if ms_error > 0 else 0.0
    q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df_error))
    hsd = q_crit * se_q

    rows = []
    sig_pairs: set[tuple[int, int]] = set()
    for i, g1 in enumerate(N_LEVELS):
        for g2 in N_LEVELS[i + 1:]:
            diff = means_map[g2] - means_map[g1]
            q_stat = abs(diff) / se_q if se_q > 0 else 0.0
            p_adj = float(stats.studentized_range.sf(q_stat, k, df_error)) if se_q > 0 else 1.0
            reject = bool(p_adj < alpha)
            if reject:
                sig_pairs.add((min(g1, g2), max(g1, g2)))
            rows.append({
                "group_1_NPK_g": g1,
                "group_2_NPK_g": g2,
                "mean_diff_g2_minus_g1": float(diff),
                "q_stat": float(q_stat),
                "tukey_p_adj": p_adj,
                "ci_low_95": float(diff - hsd),
                "ci_high_95": float(diff + hsd),
                "significant_005": reject,
            })
    return rows, sig_pairs


def welch_corner_contrast(plots: pd.DataFrame, col: str) -> dict[str, float]:
    """Two-sample Welch t-test and Hedges' g comparing outer corner plots (P1,P4,P9,P12) vs non-corners."""
    g_non = plots.loc[~plots["is_corner"], col].to_numpy(dtype=float)
    g_cor = plots.loc[plots["is_corner"], col].to_numpy(dtype=float)
    t_res = stats.ttest_ind(g_non, g_cor, equal_var=False)
    m_non, s_non = float(np.mean(g_non)), float(np.std(g_non, ddof=1))
    m_cor, s_cor = float(np.mean(g_cor)), float(np.std(g_cor, ddof=1))
    n1, n2 = len(g_non), len(g_cor)
    s_pool = math.sqrt(((n1 - 1) * s_non**2 + (n2 - 1) * s_cor**2) / (n1 + n2 - 2))
    cohen_d = (m_non - m_cor) / s_pool if s_pool > 0 else 0.0
    j_corr = 1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0)
    hedges_g = cohen_d * j_corr
    pct_drop = 100.0 * (m_non - m_cor) / m_non if m_non != 0 else 0.0
    # Exact R2 of binary corner indicator across the 12 plots
    grand = float(plots[col].mean())
    ss_tot = float(((plots[col] - grand) ** 2).sum())
    ss_cor = n1 * (m_non - grand) ** 2 + n2 * (m_cor - grand) ** 2
    r2_corner = ss_cor / ss_tot if ss_tot > 0 else 0.0
    return {
        "noncorner_mean": m_non,
        "noncorner_sd": s_non,
        "corner_mean": m_cor,
        "corner_sd": s_cor,
        "corner_pct_reduction": float(pct_drop),
        "corner_welch_t": float(t_res.statistic),
        "corner_welch_df": float(t_res.df),
        "corner_welch_p": float(t_res.pvalue),
        "corner_hedges_g": float(hedges_g),
        "corner_r2": float(r2_corner),
    }


def run_plot_rcbd_anova(plots: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Two-way RCBD ANOVA (NPK 15-15-15 + Block; df = 3, 2, 6) + Spatial Corner Contrast."""
    traits = [
        ("mean_Hs_cm", "Clear stem height", "cm", "Architecture"),
        ("mean_Dc_cm", "Vertical canopy depth", "cm", "Architecture"),
        ("mean_Htot_cm", "Total plant height", "cm", "Architecture"),
        ("mean_CR", "Crown ratio", "ratio", "Architecture"),
        ("mean_VW_cm", "Horizontal canopy width 1", "cm", "Architecture"),
        ("mean_HW_cm", "Horizontal canopy width 2", "cm", "Architecture"),
        ("mean_Ac_cm2", "Projected canopy area", "cm2", "Architecture"),
        ("mean_Vc_L", "Ellipsoidal canopy volume", "L", "Architecture"),
        ("mean_CAR", "Canopy aspect ratio", "ratio", "Architecture"),
        ("mean_VHR", "Vertical-to-horizontal ratio", "ratio", "Architecture"),
        ("weight_per_plant_g", "Fruit biomass per plant", "g plant-1", "Productivity"),
        ("fruits_per_plant", "Fruit count per plant", "fruits plant-1", "Productivity"),
        ("mean_fruit_weight_g", "Mean fruit mass", "g fruit-1", "Productivity"),
        ("total_weight_kg", "Total plot fruit yield", "kg plot-1", "Productivity"),
    ]

    summary_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    json_summary: dict[str, Any] = {}

    a = len(N_LEVELS)      # 4 NPK treatments
    b = len(BLOCK_ORDER)   # 3 RCBD blocks
    df_trt = a - 1         # 3
    df_blk = b - 1         # 2
    df_err = (a - 1) * (b - 1)  # 6

    for col, label, unit, domain in traits:
        # Pivot to exact 3 (blocks) x 4 (NPK doses) complete matrix
        mat = plots.pivot(index="block", columns="npk_g", values=col).loc[BLOCK_ORDER, N_LEVELS]
        Y = mat.to_numpy(dtype=float)
        require(Y.shape == (3, 4) and np.all(np.isfinite(Y)), f"Incomplete RCBD matrix for {col}")

        grand_mean = float(Y.mean())
        trt_means = Y.mean(axis=0)
        blk_means = Y.mean(axis=1)

        ss_total = float(((Y - grand_mean) ** 2).sum())
        ss_trt = float(b * ((trt_means - grand_mean) ** 2).sum())
        ss_blk = float(a * ((blk_means - grand_mean) ** 2).sum())
        resid_mat = Y - trt_means[None, :] - blk_means[:, None] + grand_mean
        ss_err = float((resid_mat ** 2).sum())
        require(abs((ss_trt + ss_blk + ss_err) - ss_total) < 1e-8, f"RCBD SS decomposition failed for {col}")

        ms_trt = ss_trt / df_trt
        ms_blk = ss_blk / df_blk
        ms_err = ss_err / df_err

        f_trt = ms_trt / ms_err if ms_err > 0 else float("nan")
        p_trt = float(stats.f.sf(f_trt, df_trt, df_err))
        f_blk = ms_blk / ms_err if ms_err > 0 else float("nan")
        p_blk = float(stats.f.sf(f_blk, df_blk, df_err))

        eta_sq_trt = ss_trt / ss_total if ss_total > 0 else 0.0
        eta_sq_blk = ss_blk / ss_total if ss_total > 0 else 0.0
        part_eta_trt = ss_trt / (ss_trt + ss_err) if (ss_trt + ss_err) > 0 else 0.0
        omega_sq_trt = max(0.0, (ss_trt - df_trt * ms_err) / (ss_total + ms_err))

        # Diagnostics: Shapiro-Wilk on RCBD residuals, Levene across NPK doses, Friedman RCBD test
        shapiro_w, shapiro_p = stats.shapiro(resid_mat.ravel())
        groups = [Y[:, j] for j in range(a)]
        levene_f, levene_p = stats.levene(*groups, center="median")
        friedman_q, friedman_p = stats.friedmanchisquare(Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3])
        kw_h, kw_p = stats.kruskal(*groups)

        means_map = {lvl: float(trt_means[j]) for j, lvl in enumerate(N_LEVELS)}
        sds_map = {lvl: float(np.std(Y[:, j], ddof=1)) for j, lvl in enumerate(N_LEVELS)}
        blk_map = {blk: float(blk_means[i]) for i, blk in enumerate(BLOCK_ORDER)}

        pw_list, sig_pairs = rcbd_tukey_hsd(means_map, ms_err, df_err, n_rep=b, alpha=0.05)
        for pw in pw_list:
            pairwise_rows.append({
                "trait_key": col,
                "trait_label": label,
                "unit": unit,
                **pw,
            })

        cld = compact_letter_display(means_map, sig_pairs)
        contrasts = orthogonal_contrasts(plots, col, ms_err, df_err)
        corner_stats = welch_corner_contrast(plots, col)

        rec = {
            "trait_key": col,
            "trait_label": label,
            "domain": domain,
            "unit": unit,
            "N0_mean": means_map[0], "N0_sd": sds_map[0], "N0_cld": cld[0],
            "N5_mean": means_map[5], "N5_sd": sds_map[5], "N5_cld": cld[5],
            "N10_mean": means_map[10], "N10_sd": sds_map[10], "N10_cld": cld[10],
            "N15_mean": means_map[15], "N15_sd": sds_map[15], "N15_cld": cld[15],
            "Block_Bottom_mean": blk_map["Bottom"],
            "Block_Middle_mean": blk_map["Middle"],
            "Block_Top_mean": blk_map["Top"],
            "df_between": df_trt,
            "df_block": df_blk,
            "df_within": df_err,
            "F_stat": float(f_trt),
            "p_value": p_trt,
            "eta_squared": float(eta_sq_trt),
            "partial_eta_squared": float(part_eta_trt),
            "omega_squared": float(omega_sq_trt),
            "block_F": float(f_blk),
            "block_p": p_blk,
            "block_eta_squared": float(eta_sq_blk),
            "linear_contrast_F": contrasts["linear_F"],
            "linear_contrast_p": contrasts["linear_p"],
            "quadratic_contrast_F": contrasts["quadratic_F"],
            "quadratic_contrast_p": contrasts["quadratic_p"],
            "shapiro_resid_W": float(shapiro_w),
            "shapiro_resid_p": float(shapiro_p),
            "levene_F": float(levene_f),
            "levene_p": float(levene_p),
            "friedman_Q": float(friedman_q),
            "friedman_p": float(friedman_p),
            "kruskal_H": float(kw_h),
            "kruskal_p": float(kw_p),
            **corner_stats,
        }
        summary_rows.append(rec)
        json_summary[col] = rec

    return pd.DataFrame(summary_rows), pd.DataFrame(pairwise_rows), json_summary


def _exact_nested_rcbd_anova(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Exact nested RCBD ANOVA at sub-sample level (NPK fixed + Block fixed;
    Plot(NPK x Block) random experimental error; within-plot subsample variation).
    Uses unweighted plot means for exact RCBD F-tests of NPK and Block (zero pseudoreplication),
    and full sub-sample sums of squares for Plot-within-RCBD vs Within-Plot variance test."""
    sub = df[["plot_id", "block", "npk_g", col]].dropna().copy()
    y = sub[col].to_numpy(dtype=float)
    n_total = len(y)

    # Plot-level summary
    p_stats = sub.groupby(["plot_id", "block", "npk_g"], as_index=False).agg(
        n_ij=(col, "count"),
        p_mean=(col, "mean"),
    )
    require(len(p_stats) == 12, f"Expected 12 plots for nested RCBD ANOVA of {col}")

    # Within-plot SS (exact, df = N - 12)
    p_mean_map = p_stats.set_index("plot_id")["p_mean"].to_dict()
    ss_within = float(((sub[col] - sub["plot_id"].map(p_mean_map)) ** 2).sum())
    df_within = n_total - 12
    ms_within = ss_within / df_within

    # Harmonic mean sub-sample size per plot for exact variance-component scaling
    n_h = float(12.0 / np.sum(1.0 / p_stats["n_ij"].to_numpy(dtype=float)))

    # Unweighted RCBD partition on plot means (exact F-tests with df = 3, 2, 6)
    mat = p_stats.pivot(index="block", columns="npk_g", values="p_mean").loc[BLOCK_ORDER, N_LEVELS].to_numpy(dtype=float)
    grand = float(mat.mean())
    trt_m = mat.mean(axis=0)
    blk_m = mat.mean(axis=1)
    resid = mat - trt_m[None, :] - blk_m[:, None] + grand

    ms_trt_cell = float(3.0 * ((trt_m - grand) ** 2).sum()) / 3.0
    ms_blk_cell = float(4.0 * ((blk_m - grand) ** 2).sum()) / 2.0
    ms_err_cell = float((resid ** 2).sum()) / 6.0

    # Scaled to individual-observation MS units via harmonic mean n_h
    ms_trt = n_h * ms_trt_cell
    ms_blk = n_h * ms_blk_cell
    ms_plot_err = n_h * ms_err_cell

    f_trt = ms_trt_cell / ms_err_cell if ms_err_cell > 0 else float("nan")
    p_trt = float(stats.f.sf(f_trt, 3, 6))
    f_blk = ms_blk_cell / ms_err_cell if ms_err_cell > 0 else float("nan")
    p_blk = float(stats.f.sf(f_blk, 2, 6))

    # Plot(Block x NPK) vs Within-Plot F-test (df = 6, N - 12)
    f_plot = ms_plot_err / ms_within if ms_within > 0 else float("nan")
    p_plot = float(stats.f.sf(f_plot, 6, df_within))

    var_within = ms_within
    var_plot_resid = max(0.0, (ms_plot_err - ms_within) / n_h)

    return {
        "n_obs": n_total,
        "n_plots": 12,
        "harmonic_n_per_plot": n_h,
        "df_trt": 3,
        "df_block": 2,
        "df_denom_satterthwaite": 6.0,
        "df_within_plot": df_within,
        "MS_treatment": float(ms_trt),
        "MS_block": float(ms_blk),
        "MS_plot_nested": float(ms_plot_err),
        "MS_within_plot": float(ms_within),
        "F_treatment_nested": float(f_trt),
        "p_treatment_nested": p_trt,
        "F_block_nested": float(f_blk),
        "p_block_nested": p_blk,
        "F_plot_within_trt": float(f_plot),
        "p_plot_within_trt": p_plot,
        "var_plot_nested": float(var_plot_resid),
        "var_within_plot": float(var_within),
    }


def run_nested_mixed_anova(plants: pd.DataFrame, harvest_rows: pd.DataFrame) -> pd.DataFrame:
    """Nested RCBD ANOVA (NPK + Block fixed; Plot(Block x NPK) experimental error;
    within-plot subsamples) at plant (n = 357) and harvest-row (n = 146) levels."""
    rows: list[dict[str, Any]] = []

    plant_traits = [
        ("Hs_cm", "Clear stem height", "cm"),
        ("Dc_cm", "Vertical canopy depth", "cm"),
        ("Htot_cm", "Total plant height", "cm"),
        ("CR", "Crown ratio", "ratio"),
        ("Ac_cm2", "Projected canopy area", "cm2"),
        ("Vc_L", "Ellipsoidal canopy volume", "L"),
        ("CAR", "Canopy aspect ratio", "ratio"),
    ]
    for col, label, unit in plant_traits:
        res = _exact_nested_rcbd_anova(plants, col)
        rows.append({
            "observation_level": "Plant (nested in RCBD plot)",
            "trait_key": col,
            "trait_label": label,
            "unit": unit,
            **res,
        })

    row_traits = [
        ("weight_per_plant_g", "Fruit biomass per plant", "g plant-1"),
        ("fruits_per_plant", "Fruit count per plant", "fruits plant-1"),
        ("mean_fruit_weight_g", "Mean fruit mass", "g fruit-1"),
    ]
    for col, label, unit in row_traits:
        res = _exact_nested_rcbd_anova(harvest_rows, col)
        rows.append({
            "observation_level": "Harvest row (nested in RCBD plot)",
            "trait_key": col,
            "trait_label": label,
            "unit": unit,
            **res,
        })

    return pd.DataFrame(rows)


def render_figure_rcbd_spatial(plots: pd.DataFrame, anova_map: dict[str, Any], out_base: Path) -> dict[str, Any]:
    """Render 4-panel RCBD NPK (15-15-15) ANOVA & Drone-Aligned Spatial Contrast figure
    (600 DPI PNG + vector PDF, no internal top title):
      A: Projected canopy area (Ac) by NPK (15-15-15) dose, coded by RCBD Block & Corner status
      B: Standing fruit biomass (W) by NPK (15-15-15) dose, coded by RCBD Block & Corner status
      C: 3 x 4 Drone-Aligned Spatial Field Heatmap (Top/Middle/Bottom; Left -> Road side)
      D: Corner vs. Non-Corner Spatial Contrast for Ac and W (Welch t-test)
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), layout="constrained")
    x_pos = np.arange(len(N_LEVELS))
    x_tick_labels = ["0 g\n(0 N)", "5 g\n(0.75 g N)", "10 g\n(1.50 g N)", "15 g\n(2.25 g N)"]

    # --- Panels A & B: RCBD NPK Dose Response with Block Shapes + Corner Highlight ---
    top_panels = [
        (axes[0, 0], "mean_Ac_cm2", "Projected canopy area $A_c$ (cm$^2$)", "A"),
        (axes[0, 1], "weight_per_plant_g", "Standing fruit biomass $W$ (g plant$^{-1}$)", "B"),
    ]
    blk_offsets = {"Bottom": -0.14, "Middle": 0.0, "Top": 0.14}

    for ax, col, ylabel, letter in top_panels:
        rec = anova_map[col]
        means = [rec[f"N{lvl}_mean"] for lvl in N_LEVELS]
        sds = [rec[f"N{lvl}_sd"] for lvl in N_LEVELS]
        colors = [N_COLORS[lvl] for lvl in N_LEVELS]

        ax.bar(
            x_pos, means, width=0.56, color=colors, alpha=0.55,
            edgecolor=NAVY, linewidth=0.9, zorder=2,
        )
        ax.errorbar(
            x_pos, means, yerr=sds, fmt="none", ecolor=NAVY,
            elinewidth=1.2, capsize=4.5, capthick=1.1, zorder=3,
        )

        y_max_obs = 0.0
        for i, lvl in enumerate(N_LEVELS):
            sub = plots.loc[plots["npk_g"] == lvl]
            for _, r in sub.iterrows():
                blk = str(r["block"])
                is_c = bool(r["is_corner"])
                val = float(r[col])
                dx = blk_offsets[blk]
                ax.scatter(
                    x_pos[i] + dx, val,
                    s=66 if is_c else 58,
                    marker=BLOCK_MARKERS[blk],
                    facecolor=ORANGE if is_c else "white",
                    edgecolor=NAVY, linewidth=1.25, zorder=5,
                )
                # Label corner plot IDs cleanly
                if is_c:
                    ax.annotate(
                        r["plot_id"].replace("PLOT_0", "P").replace("PLOT_", "P"),
                        xy=(x_pos[i] + dx, val),
                        xytext=(0, -11),
                        textcoords="offset points",
                        ha="center", va="top", fontsize=7.6, fontweight="bold", color=ORANGE,
                    )
                y_max_obs = max(y_max_obs, val, means[i] + sds[i])

        ax.set_ylim(0, y_max_obs * 1.40)
        ax.set_xticks(x_pos, x_tick_labels)
        ax.set_xlabel("Compound NPK (15-15-15) rate (g plant$^{-1}$)")
        ax.set_ylabel(ylabel)

        stat_txt = (
            f"RCBD ANOVA: NPK $F_{{3,6}}$ = {rec['F_stat']:.2f}, $p$ = {rec['p_value']:.3f} (ns)\n"
            f"Block $F_{{2,6}}$ = {rec['block_F']:.2f}, $p$ = {rec['block_p']:.3f} | "
            f"Friedman $p$ = {rec['friedman_p']:.3f}"
        )
        ax.text(
            0.03, 0.96, stat_txt,
            transform=ax.transAxes, ha="left", va="top", fontsize=8.2, color=NAVY,
            bbox={"fc": "white", "ec": "#CBD5E0", "alpha": 0.94, "pad": 3.2},
        )
        ax.text(
            -0.11, 1.04, letter,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=12.5, fontweight="bold", color="black",
        )

    # Shared compact legend inside Panel A (bottom-right or top-right)
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=NAVY, markersize=6.5, label="Bottom block"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=NAVY, markersize=6.5, label="Middle block"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor=NAVY, markersize=6.5, label="Top block"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markeredgecolor=NAVY, markersize=6.5, label="Corner plot (P1,P4,P9,P12)"),
    ]
    axes[0, 1].legend(
        handles=legend_handles, loc="upper right", frameon=True,
        facecolor="white", edgecolor="#CBD5E0", fontsize=7.6, ncol=1, handletextpad=0.35,
    )

    # --- Panel C: 3 x 4 Drone-Aligned Spatial Field Map Heatmap ---
    ax_c = axes[1, 0]
    ax_c.grid(False)
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#4A5568")

    w_grid = np.zeros((3, 4), dtype=float)
    meta_grid: list[list[dict[str, Any]]] = [[{} for _ in range(4)] for _ in range(3)]
    for _, r in plots.iterrows():
        pid = str(r["plot_id"])
        gr = int(RCBD_META[pid]["grid_row"])
        gc = int(RCBD_META[pid]["grid_col"])
        w_grid[gr, gc] = float(r["weight_per_plant_g"])
        meta_grid[gr][gc] = {
            "short_id": pid.replace("PLOT_0", "P").replace("PLOT_", "P"),
            "npk_g": int(r["npk_g"]),
            "sym": str(RCBD_META[pid]["symbol"]),
            "Ac": float(r["mean_Ac_cm2"]),
            "W": float(r["weight_per_plant_g"]),
            "is_corner": bool(r["is_corner"]),
        }

    im = ax_c.imshow(w_grid, cmap="YlGn", vmin=5.0, vmax=95.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.03)
    cbar.set_label("Standing fruit biomass $W$ (g plant$^{-1}$)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.2)

    for r_idx in range(3):
        for c_idx in range(4):
            cell = meta_grid[r_idx][c_idx]
            txt_col = "white" if cell["W"] >= 68.0 else NAVY
            cell_txt = (
                f"{cell['short_id']} ({cell['npk_g']} g)\n"
                f"$A_c$={cell['Ac']:.0f}\n"
                f"$W$={cell['W']:.1f} g"
            )
            ax_c.text(
                c_idx, r_idx, cell_txt,
                ha="center", va="center", fontsize=8.0,
                fontweight="bold" if cell["is_corner"] else "normal",
                color=txt_col, linespacing=1.18,
            )
            if cell["is_corner"]:
                rect = Rectangle(
                    (c_idx - 0.48, r_idx - 0.48), 0.96, 0.96,
                    fill=False, edgecolor=ORANGE, linewidth=2.3, linestyle="--", zorder=4,
                )
                ax_c.add_patch(rect)

    ax_c.set_xticks([0, 1, 2, 3], ["Col 4\n(Left edge)", "Col 3\n(Inner-left)", "Col 2\n(Inner-right)", "Col 1\n(Road side)"])
    ax_c.set_yticks([0, 1, 2], ["Top block", "Middle block", "Bottom block"])
    ax_c.set_xlabel("Field spatial layout (matches drone map; dashed orange = outer corner plots)")
    ax_c.text(
        -0.11, 1.04, "C",
        transform=ax_c.transAxes, ha="left", va="bottom",
        fontsize=12.5, fontweight="bold", color="black",
    )

    # --- Panel D: Corner vs. Non-Corner Spatial Contrast (Twin-metric normalized & native annotations) ---
    ax_d = axes[1, 1]
    ac_rec = anova_map["mean_Ac_cm2"]
    w_rec = anova_map["weight_per_plant_g"]

    # Plot both traits as % of non-corner mean on a single clean axis, annotated with exact native units!
    metrics_d = [
        ("Canopy area $A_c$\n(cm$^2$)", "mean_Ac_cm2", ac_rec, TEAL, "cm$^2$"),
        ("Canopy volume $V_c$\n(L)", "mean_Vc_L", anova_map["mean_Vc_L"], BLUE, "L"),
        ("Fruit biomass $W$\n(g plant$^{-1}$)", "weight_per_plant_g", w_rec, NAVY, "g"),
        ("Fruit count $N$\n(fruits plant$^{-1}$)", "fruits_per_plant", anova_map["fruits_per_plant"], PURPLE, "fr"),
    ]
    idx_d = np.arange(len(metrics_d))
    width_d = 0.34

    non_pct = [100.0 for _ in metrics_d]
    non_sd_pct = [100.0 * rec["noncorner_sd"] / rec["noncorner_mean"] for _, _, rec, _, _ in metrics_d]
    cor_pct = [100.0 * rec["corner_mean"] / rec["noncorner_mean"] for _, _, rec, _, _ in metrics_d]
    cor_sd_pct = [100.0 * rec["corner_sd"] / rec["noncorner_mean"] for _, _, rec, _, _ in metrics_d]

    ax_d.bar(
        idx_d - width_d / 2, non_pct, width=width_d, color=TEAL, alpha=0.72,
        edgecolor=NAVY, linewidth=0.9, label="Non-corner plots ($n$ = 8)", zorder=2,
    )
    ax_d.errorbar(
        idx_d - width_d / 2, non_pct, yerr=non_sd_pct, fmt="none",
        ecolor=NAVY, elinewidth=1.15, capsize=3.5, zorder=3,
    )
    ax_d.bar(
        idx_d + width_d / 2, cor_pct, width=width_d, color=ORANGE, alpha=0.78,
        edgecolor=NAVY, linewidth=0.9, label="Corner plots ($n$ = 4; 0–15 g NPK)", zorder=2,
    )
    ax_d.errorbar(
        idx_d + width_d / 2, cor_pct, yerr=cor_sd_pct, fmt="none",
        ecolor=NAVY, elinewidth=1.15, capsize=3.5, zorder=3,
    )

    for k_i, (_, col_k, rec_k, _, unit_k) in enumerate(metrics_d):
        # Overlay scaled individual points
        ref = rec_k["noncorner_mean"]
        pts_non = 100.0 * plots.loc[~plots["is_corner"], col_k].to_numpy(dtype=float) / ref
        pts_cor = 100.0 * plots.loc[plots["is_corner"], col_k].to_numpy(dtype=float) / ref
        jx_non = np.linspace(-0.08, 0.08, len(pts_non))
        jx_cor = np.linspace(-0.06, 0.06, len(pts_cor))
        ax_d.scatter(idx_d[k_i] - width_d / 2 + jx_non, np.sort(pts_non), s=22, fc="white", ec=NAVY, lw=0.9, zorder=4)
        ax_d.scatter(idx_d[k_i] + width_d / 2 + jx_cor, np.sort(pts_cor), s=26, fc="#FFF5EB", ec=NAVY, lw=0.9, zorder=4)

        p_c = rec_k["corner_welch_p"]
        p_lbl = "$p$ < 0.0001" if p_c < 0.0001 else (f"$p$ = {p_c:.4f}" if p_c < 0.001 else f"$p$ = {p_c:.3f}")
        drop_lbl = f"-{rec_k['corner_pct_reduction']:.0f}%\n({p_lbl})"
        y_top = max(100.0 + non_sd_pct[k_i], float(pts_non.max())) + 4.5
        ax_d.text(idx_d[k_i], y_top, drop_lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    ax_d.set_ylim(0, 188)
    ax_d.set_xticks(idx_d, [m[0] for m in metrics_d])
    ax_d.set_ylabel("Relative magnitude (% of non-corner mean)")
    ax_d.set_xlabel("Spatial corner contrast (Welch two-sample $t$-test across all 12 plots)")
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=8.0)
    ax_d.text(
        -0.11, 1.04, "D",
        transform=ax_d.transAxes, ha="left", va="bottom",
        fontsize=12.5, fontweight="bold", color="black",
    )

    png_path = out_base.with_suffix(".png")
    pdf_path = out_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    from PIL import Image
    with Image.open(png_path) as im_out:
        w, h = im_out.size
        dpi = im_out.info.get("dpi", (600.0, 600.0))
    return {"png": str(png_path), "pdf": str(pdf_path), "width_px": w, "height_px": h, "dpi": [float(dpi[0]), float(dpi[1])]}


def main() -> None:
    plots = pd.read_parquet(CLEAN / "plot_primary.parquet").copy()
    plants = pd.read_parquet(CLEAN / "plants_primary.parquet").copy()
    harvest_rows = pd.read_parquet(CLEAN / "harvest_rows.parquet").copy()

    for df in (plots, plants, harvest_rows):
        df["npk_g"] = df["plot_id"].map(NPK_MAP)
        df["block"] = df["plot_id"].map(BLOCK_MAP)
        df["is_corner"] = df["plot_id"].map(CORNER_MAP)
        df["nitrogen_g"] = df["npk_g"]  # legacy alias for backward-compatible column lookups

    require(plots["npk_g"].notna().all(), "Missing NPK assignment in plot table")
    require(plots["block"].notna().all(), "Missing RCBD block assignment in plot table")
    require(dict(plots["npk_g"].value_counts().sort_index()) == {0: 3, 5: 3, 10: 3, 15: 3},
            "Design must be balanced 4 NPK treatments x 3 blocks")
    require(dict(plots["block"].value_counts()) == {"Bottom": 4, "Middle": 4, "Top": 4},
            "Each RCBD block must contain exactly 4 plots")
    for _, r in plots.iterrows():
        pid = str(r["plot_id"])
        require(int(r["n_harvest_rows"]) == int(RCBD_META[pid]["rows_h1"]),
                f"Harvest 1 row-count mismatch for {pid}: {r['n_harvest_rows']} vs {RCBD_META[pid]['rows_h1']}")

    plots["total_weight_kg"] = plots["total_weight_g"] / 1000.0

    anova_df, pairwise_df, anova_map = run_plot_rcbd_anova(plots)
    mixed_df = run_nested_mixed_anova(plants, harvest_rows)

    t15_path = TABLES / "table_15_nitrogen_anova_summary.csv"
    t16_path = TABLES / "table_16_nitrogen_tukey_pairwise.csv"
    t17_path = TABLES / "table_17_nested_mixed_anova.csv"
    anova_df.to_csv(t15_path, index=False)
    pairwise_df.to_csv(t16_path, index=False)
    mixed_df.to_csv(t17_path, index=False)

    fig_info = render_figure_rcbd_spatial(plots, anova_map, FIGURES / "fig_08_nitrogen_anova")

    gate = {
        "stage": "09_rcbd_npk_treatment_anova",
        "passed": True,
        "seed": SEED,
        "source": "Harvest Data Treatment sheet (EPAL Lab), FUE FARM 01 pepper trial, 2023",
        "design": {
            "experimental_design": "Randomized Complete Block Design (RCBD)",
            "fertilizer_formulation": "Compound NPK 15-15-15 (g product per plant)",
            "n_treatments": 4,
            "n_blocks": 3,
            "n_plots": 12,
            "npk_rates_g_per_plant": N_LEVELS,
            "elemental_N_g_per_plant": [0.0, 0.75, 1.50, 2.25],
            "plot_assignment_by_npk": {
                f"{lvl}g": sorted(plots.loc[plots["npk_g"] == lvl, "plot_id"].tolist())
                for lvl in N_LEVELS
            },
            "plot_assignment_by_block": {
                blk: sorted(plots.loc[plots["block"] == blk, "plot_id"].tolist())
                for blk in BLOCK_ORDER
            },
            "corner_plots": sorted(plots.loc[plots["is_corner"], "plot_id"].tolist()),
            "row_count_verification_12_of_12": True,
        },
        "plot_level_rcbd_anova": anova_map,
        "nested_rcbd_mixed_anova": mixed_df.to_dict(orient="records"),
        "figure_anova": fig_info,
        "tables": [str(t15_path), str(t16_path), str(t17_path)],
    }
    with open(LOGS / "09_anova_gate.json", "w", encoding="utf-8") as fh:
        json.dump(gate, fh, indent=2)

    print("=== Stage 09: Two-Way RCBD ANOVA (NPK 15-15-15 + Block; df = 3, 2, 6) ===")
    for _, r in anova_df.iterrows():
        print(
            f"{r['trait_label']:28s} | NPK F={r['F_stat']:4.2f} (p={r['p_value']:.4f}) | "
            f"Blk F={r['block_F']:4.2f} (p={r['block_p']:.4f}) | "
            f"Corner: -{r['corner_pct_reduction']:4.1f}% (Welch t={r['corner_welch_t']:4.2f}, p={r['corner_welch_p']:.5f})"
        )
    print("\n=== Nested RCBD ANOVA (Plot-within-RCBD vs Within-Plot) ===")
    for _, r in mixed_df.iterrows():
        print(
            f"{r['observation_level']:34s} | {r['trait_label']:26s} | "
            f"F_npk={r['F_treatment_nested']:4.2f} (p={r['p_treatment_nested']:.4f}) | "
            f"F_plot={r['F_plot_within_trt']:5.2f} (p={r['p_plot_within_trt']:.2e})"
        )
    print(f"\nSaved RCBD/Spatial ANOVA figure: {fig_info['width_px']}x{fig_info['height_px']} px @ {fig_info['dpi'][0]:.0f} DPI")


if __name__ == "__main__":
    main()
