#!/usr/bin/env python3
"""Stage 09: Comprehensive ANOVA, Tukey HSD, Orthogonal Contrasts, and Nested Mixed-Effects
Analysis across the Four Nitrogen Fertilization Treatments (0, 5, 10, and 15 g N; 3 replicates each).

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
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "artifacts" / "clean"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
FIGURES = ROOT / "artifacts" / "figures"

SEED = 42

# Experimental nitrogen fertilization assignment (4 rates x 3 replicate plots)
NITROGEN_MAP: dict[str, int] = {
    "PLOT_01": 0, "PLOT_04": 0, "PLOT_09": 0,
    "PLOT_08": 5, "PLOT_10": 5, "PLOT_12": 5,
    "PLOT_03": 10, "PLOT_06": 10, "PLOT_11": 10,
    "PLOT_02": 15, "PLOT_05": 15, "PLOT_07": 15,
}
N_LEVELS = [0, 5, 10, 15]
N_LABELS = {0: "0 g N", 5: "5 g N", 10: "10 g N", 15: "15 g N"}

# Okabe-Ito colorblind-safe palette
NAVY = "#1B365D"
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
ORANGE = "#D55E00"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
GRAY = "#5C6B73"

N_COLORS = {0: ORANGE, 5: AMBER, 10: TEAL, 15: BLUE}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def compact_letter_display(means: dict[int, float], sig_pairs: set[tuple[int, int]]) -> dict[int, str]:
    """Compute exact compact letter display (Piepho 2004 clique algorithm) ordered from highest mean."""
    ordered = sorted(means.keys(), key=lambda k: means[k], reverse=True)
    # Build non-significant maximal cliques (groups sharing a letter)
    # Start with single clique containing all treatments, then iteratively split any clique containing a sig pair
    cliques: list[set[int]] = [set(ordered)]
    for a, b in sorted(sig_pairs):
        new_cliques: list[set[int]] = []
        for c in cliques:
            if a in c and b in c:
                c1 = c - {b}
                c2 = c - {a}
                new_cliques.extend([c1, c2])
            else:
                new_cliques.append(c)
        # Remove strict subsets
        maximal: list[set[int]] = []
        for c in new_cliques:
            if not any(c < other for other in new_cliques):
                if c not in maximal:
                    maximal.append(c)
        cliques = maximal

    # Sort cliques by highest mean member (then second highest, etc.)
    rank_idx = {lvl: i for i, lvl in enumerate(ordered)}
    cliques.sort(key=lambda c: tuple(sorted(rank_idx[x] for x in c)))

    letters_pool = "abcdefgh"
    assigned: dict[int, str] = {lvl: "" for lvl in ordered}
    for idx, clique in enumerate(cliques):
        ch = letters_pool[idx]
        for lvl in clique:
            assigned[lvl] += ch

    # Verify exact bijection with sig_pairs
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            pair = (min(a, b), max(a, b))
            shares = bool(set(assigned[a]) & set(assigned[b]))
            is_sig = pair in sig_pairs
            require(shares != is_sig, f"CLD mismatch for pair {pair}: shares={shares}, sig={is_sig}")
    return assigned


def orthogonal_contrasts(df: pd.DataFrame, col: str, ms_error: float, df_error: int) -> dict[str, float]:
    """Exact orthogonal linear and quadratic polynomial contrasts for balanced 4 x 3 design."""
    group_means = [float(df.loc[df["nitrogen_g"] == lvl, col].mean()) for lvl in N_LEVELS]
    n_rep = 3
    # Equally spaced levels (0, 5, 10, 15): linear [-3, -1, 1, 3], quadratic [1, -1, -1, 1]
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


def run_plot_anova(plots: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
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

    for col, label, unit, domain in traits:
        groups = [plots.loc[plots["nitrogen_g"] == lvl, col].to_numpy(dtype=float) for lvl in N_LEVELS]
        all_vals = plots[col].to_numpy(dtype=float)
        grand_mean = float(np.mean(all_vals))
        ss_total = float(np.sum((all_vals - grand_mean) ** 2))
        ss_between = float(sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups))
        ss_within = float(sum(np.sum((g - np.mean(g)) ** 2) for g in groups))
        require(abs((ss_between + ss_within) - ss_total) < 1e-8, f"SS decomposition failed for {col}")

        df_between = len(N_LEVELS) - 1
        df_within = len(all_vals) - len(N_LEVELS)
        ms_between = ss_between / df_between
        ms_within = ss_within / df_within
        f_stat, p_val = stats.f_oneway(*groups)
        require(abs(float(f_stat) - (ms_between / ms_within)) < 1e-8, f"F mismatch for {col}")

        eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
        omega_sq = max(0.0, (ss_between - df_between * ms_within) / (ss_total + ms_within))

        # ANOVA residuals for assumption checks
        residuals = np.concatenate([g - np.mean(g) for g in groups])
        shapiro_w, shapiro_p = stats.shapiro(residuals)
        levene_f, levene_p = stats.levene(*groups, center="median")
        kw_h, kw_p = stats.kruskal(*groups)

        # Tukey HSD
        tukey = pairwise_tukeyhsd(endog=all_vals, groups=plots["nitrogen_g"].to_numpy(), alpha=0.05)
        sig_pairs: set[tuple[int, int]] = set()
        for row in tukey._results_table.data[1:]:
            g1, g2, meandiff, p_adj, lower, upper, reject = row
            g1_i, g2_i = int(g1), int(g2)
            if bool(reject):
                sig_pairs.add((min(g1_i, g2_i), max(g1_i, g2_i)))
            pairwise_rows.append({
                "trait_key": col,
                "trait_label": label,
                "unit": unit,
                "group_1_N_g": g1_i,
                "group_2_N_g": g2_i,
                "mean_diff_g2_minus_g1": float(meandiff),
                "tukey_p_adj": float(p_adj),
                "ci_low_95": float(lower),
                "ci_high_95": float(upper),
                "significant_005": bool(reject),
            })

        means_map = {lvl: float(np.mean(g)) for lvl, g in zip(N_LEVELS, groups)}
        sds_map = {lvl: float(np.std(g, ddof=1)) for lvl, g in zip(N_LEVELS, groups)}
        cld = compact_letter_display(means_map, sig_pairs)
        contrasts = orthogonal_contrasts(plots, col, ms_within, df_within)

        rec = {
            "trait_key": col,
            "trait_label": label,
            "domain": domain,
            "unit": unit,
            "N0_mean": means_map[0], "N0_sd": sds_map[0], "N0_cld": cld[0],
            "N5_mean": means_map[5], "N5_sd": sds_map[5], "N5_cld": cld[5],
            "N10_mean": means_map[10], "N10_sd": sds_map[10], "N10_cld": cld[10],
            "N15_mean": means_map[15], "N15_sd": sds_map[15], "N15_cld": cld[15],
            "df_between": df_between,
            "df_within": df_within,
            "F_stat": float(f_stat),
            "p_value": float(p_val),
            "eta_squared": float(eta_sq),
            "omega_squared": float(omega_sq),
            "linear_contrast_F": contrasts["linear_F"],
            "linear_contrast_p": contrasts["linear_p"],
            "quadratic_contrast_F": contrasts["quadratic_F"],
            "quadratic_contrast_p": contrasts["quadratic_p"],
            "shapiro_resid_W": float(shapiro_w),
            "shapiro_resid_p": float(shapiro_p),
            "levene_F": float(levene_f),
            "levene_p": float(levene_p),
            "kruskal_H": float(kw_h),
            "kruskal_p": float(kw_p),
        }
        summary_rows.append(rec)
        json_summary[col] = rec

    return pd.DataFrame(summary_rows), pd.DataFrame(pairwise_rows), json_summary


def _exact_nested_anova(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Exact two-stage nested ANOVA (Treatment fixed, Plot nested within Treatment random)
    using Type I/III orthogonal sums of squares and Satterthwaite approximation for unequal
    sub-sample sizes per plot (Sokal & Rohlf; Montgomery)."""
    sub = df[["plot_id", "nitrogen_g", col]].dropna().copy()
    y = sub[col].to_numpy(dtype=float)
    n_total = len(y)
    grand_mean = float(np.mean(y))

    # Treatment SS (df = a - 1 = 3)
    trt_groups = sub.groupby("nitrogen_g")[col]
    a = int(sub["nitrogen_g"].nunique())
    ss_trt = float(sum(len(g) * (float(g.mean()) - grand_mean) ** 2 for _, g in trt_groups))

    # Plot(Treatment) SS (df = b_total - a = 8) and Within-plot SS (df = N - b_total)
    ss_plot_nested = 0.0
    ss_within = 0.0
    b_total = 0
    plot_counts_by_trt: dict[int, list[int]] = {}
    for trt, g_trt in sub.groupby("nitrogen_g"):
        trt_mean = float(g_trt[col].mean())
        counts = []
        for pid, g_plot in g_trt.groupby("plot_id"):
            b_total += 1
            n_ij = len(g_plot)
            counts.append(n_ij)
            p_mean = float(g_plot[col].mean())
            ss_plot_nested += n_ij * (p_mean - trt_mean) ** 2
            ss_within += float(np.sum((g_plot[col].to_numpy(dtype=float) - p_mean) ** 2))
        plot_counts_by_trt[int(trt)] = counts

    ss_total = float(np.sum((y - grand_mean) ** 2))
    require(abs((ss_trt + ss_plot_nested + ss_within) - ss_total) < 1e-6,
            f"Nested SS identity failed for {col}")

    df_trt = a - 1
    df_plot = b_total - a
    df_within = n_total - b_total
    ms_trt = ss_trt / df_trt
    ms_plot = ss_plot_nested / df_plot
    ms_within = ss_within / df_within

    # Satterthwaite coefficients n0 (in MS_plot) and n0_prime (in MS_trt)
    sum_n2_over_ni = 0.0
    sum_n2_over_N = 0.0
    for trt, counts in plot_counts_by_trt.items():
        n_i = sum(counts)
        sum_sq = sum(c * c for c in counts)
        sum_n2_over_ni += sum_sq / n_i
        sum_n2_over_N += sum_sq / n_total

    n0 = (n_total - sum_n2_over_ni) / df_plot
    n0_prime = (sum_n2_over_ni - sum_n2_over_N) / df_trt

    # Synthetic denominator MS for Treatment when plot sample sizes vary slightly:
    # E[MS_trt] = sigma_e^2 + n0_prime * sigma_plot^2 + Q(trt)
    # E[MS_plot] = sigma_e^2 + n0 * sigma_plot^2
    c_plot = n0_prime / n0
    c_within = 1.0 - c_plot
    ms_denom = c_plot * ms_plot + c_within * ms_within
    # Satterthwaite effective denominator df
    denom_var = (c_plot * ms_plot) ** 2 / df_plot + (c_within * ms_within) ** 2 / df_within
    df_denom = float((ms_denom ** 2) / denom_var) if denom_var > 0 else float(df_plot)

    f_trt = ms_trt / ms_denom if ms_denom > 0 else float("nan")
    p_trt = float(stats.f.sf(f_trt, df_trt, df_denom))
    f_plot = ms_plot / ms_within if ms_within > 0 else float("nan")
    p_plot = float(stats.f.sf(f_plot, df_plot, df_within))

    # Variance components (method of moments / ANOVA estimator, non-negative)
    var_within = ms_within
    var_plot = max(0.0, (ms_plot - ms_within) / n0)

    return {
        "n_obs": n_total,
        "n_plots": b_total,
        "df_trt": df_trt,
        "df_denom_satterthwaite": df_denom,
        "MS_treatment": float(ms_trt),
        "MS_plot_nested": float(ms_plot),
        "MS_within_plot": float(ms_within),
        "F_treatment_nested": float(f_trt),
        "p_treatment_nested": p_trt,
        "F_plot_within_trt": float(f_plot),
        "p_plot_within_trt": p_plot,
        "var_plot_nested": float(var_plot),
        "var_within_plot": float(var_within),
    }


def run_nested_mixed_anova(plants: pd.DataFrame, harvest_rows: pd.DataFrame) -> pd.DataFrame:
    """Exact two-stage nested ANOVA (Treatment fixed; Plot nested within Treatment random)
    at plant level (n = 357) and harvest-row level (n = 146) without pseudoreplication."""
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
        res = _exact_nested_anova(plants, col)
        rows.append({
            "observation_level": "Plant (nested in plot)",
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
        res = _exact_nested_anova(harvest_rows, col)
        rows.append({
            "observation_level": "Harvest row (nested in plot)",
            "trait_key": col,
            "trait_label": label,
            "unit": unit,
            **res,
        })

    return pd.DataFrame(rows)


def render_figure_anova(plots: pd.DataFrame, anova_map: dict[str, Any], out_base: Path) -> dict[str, Any]:
    """Render 4-panel Nitrogen Fertilization ANOVA figure (600 DPI PNG + vector PDF, no internal top title)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })

    panels = [
        ("mean_Ac_cm2", "Projected canopy area (cm$^2$)", "A"),
        ("mean_Vc_L", "Ellipsoidal canopy volume (L)", "B"),
        ("weight_per_plant_g", "Fruit biomass per plant (g plant$^{-1}$)", "C"),
        ("fruits_per_plant", "Fruit count per plant (fruits plant$^{-1}$)", "D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), layout="constrained")
    x_pos = np.arange(len(N_LEVELS))
    x_tick_labels = ["0 g N", "5 g N", "10 g N", "15 g N"]

    for ax, (col, ylabel, letter) in zip(axes.flat, panels):
        rec = anova_map[col]
        means = [rec[f"N{lvl}_mean"] for lvl in N_LEVELS]
        sds = [rec[f"N{lvl}_sd"] for lvl in N_LEVELS]
        clds = [rec[f"N{lvl}_cld"] for lvl in N_LEVELS]
        colors = [N_COLORS[lvl] for lvl in N_LEVELS]

        bars = ax.bar(
            x_pos, means, width=0.56, color=colors, alpha=0.80,
            edgecolor=NAVY, linewidth=0.9, zorder=2,
        )
        ax.errorbar(
            x_pos, means, yerr=sds, fmt="none", ecolor=NAVY,
            elinewidth=1.25, capsize=4.5, capthick=1.2, zorder=3,
        )

        # Overlay individual replicate plot points with small deterministic horizontal jitter
        offsets = [-0.12, 0.0, 0.12]
        y_max_obs = 0.0
        for i, lvl in enumerate(N_LEVELS):
            sub_vals = np.sort(plots.loc[plots["nitrogen_g"] == lvl, col].to_numpy(dtype=float))
            for val, dx in zip(sub_vals, offsets):
                ax.scatter(
                    x_pos[i] + dx, val, s=44, facecolor="white",
                    edgecolor=NAVY, linewidth=1.2, zorder=4,
                )
            y_max_obs = max(y_max_obs, float(sub_vals.max()), means[i] + sds[i])

        # Tukey HSD compact letters above error bars / points
        y_pad = y_max_obs * 0.045
        for i, lvl in enumerate(N_LEVELS):
            sub_max = float(plots.loc[plots["nitrogen_g"] == lvl, col].max())
            top_y = max(means[i] + sds[i], sub_max) + y_pad
            ax.text(
                x_pos[i], top_y, clds[i],
                ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=NAVY,
            )

        ax.set_ylim(0, y_max_obs * 1.28)
        ax.set_xticks(x_pos, x_tick_labels)
        ax.set_xlabel("Nitrogen fertilization rate (per plant)")
        ax.set_ylabel(ylabel)

        p_str = f"$p$ = {rec['p_value']:.4f}" if rec["p_value"] >= 0.0001 else "$p$ < 0.0001"
        lin_str = f"$p$ = {rec['linear_contrast_p']:.4f}" if rec["linear_contrast_p"] >= 0.0001 else "$p$ < 0.0001"
        stat_txt = (
            f"ANOVA $F_{{3,8}}$ = {rec['F_stat']:.2f}, {p_str}\n"
            f"$\\eta^2$ = {rec['eta_squared']:.2f} | Linear trend {lin_str}"
        )
        ax.text(
            0.03, 0.96, stat_txt,
            transform=ax.transAxes, ha="left", va="top", fontsize=8.4, color=NAVY,
            bbox={"fc": "white", "ec": "#CBD5E0", "alpha": 0.94, "pad": 3.0},
        )
        ax.text(
            -0.11, 1.04, letter,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=12.5, fontweight="bold", color="black",
        )

    png_path = out_base.with_suffix(".png")
    pdf_path = out_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    from PIL import Image
    with Image.open(png_path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", (600.0, 600.0))
    return {"png": str(png_path), "pdf": str(pdf_path), "width_px": w, "height_px": h, "dpi": [float(dpi[0]), float(dpi[1])]}


def main() -> None:
    plots = pd.read_parquet(CLEAN / "plot_primary.parquet").copy()
    plants = pd.read_parquet(CLEAN / "plants_primary.parquet").copy()
    harvest_rows = pd.read_parquet(CLEAN / "harvest_rows.parquet").copy()

    plots["nitrogen_g"] = plots["plot_id"].map(NITROGEN_MAP)
    plants["nitrogen_g"] = plants["plot_id"].map(NITROGEN_MAP)
    harvest_rows["nitrogen_g"] = harvest_rows["plot_id"].map(NITROGEN_MAP)

    require(plots["nitrogen_g"].notna().all(), "Missing nitrogen assignment in plot table")
    require(dict(plots["nitrogen_g"].value_counts().sort_index()) == {0: 3, 5: 3, 10: 3, 15: 3},
            "Design must be balanced 4 treatments x 3 replicates")
    plots["total_weight_kg"] = plots["total_weight_g"] / 1000.0

    anova_df, pairwise_df, anova_map = run_plot_anova(plots)
    mixed_df = run_nested_mixed_anova(plants, harvest_rows)

    t15_path = TABLES / "table_15_nitrogen_anova_summary.csv"
    t16_path = TABLES / "table_16_nitrogen_tukey_pairwise.csv"
    t17_path = TABLES / "table_17_nested_mixed_anova.csv"
    anova_df.to_csv(t15_path, index=False)
    pairwise_df.to_csv(t16_path, index=False)
    mixed_df.to_csv(t17_path, index=False)

    fig_info = render_figure_anova(plots, anova_map, FIGURES / "fig_08_nitrogen_anova")

    gate = {
        "stage": "09_nitrogen_treatment_anova",
        "passed": True,
        "seed": SEED,
        "design": {
            "n_treatments": 4,
            "n_replicates_per_treatment": 3,
            "n_plots": 12,
            "nitrogen_rates_g": N_LEVELS,
            "plot_assignment": {f"{lvl}g": sorted(plots.loc[plots["nitrogen_g"] == lvl, "plot_id"].tolist()) for lvl in N_LEVELS},
        },
        "plot_level_anova": anova_map,
        "nested_mixed_anova": mixed_df.to_dict(orient="records"),
        "figure_anova": fig_info,
        "tables": [str(t15_path), str(t16_path), str(t17_path)],
    }
    with open(LOGS / "09_anova_gate.json", "w", encoding="utf-8") as fh:
        json.dump(gate, fh, indent=2)

    print("=== Stage 09: Nitrogen Fertilization ANOVA Summary (Plot Level, df = 3, 8) ===")
    for _, r in anova_df.iterrows():
        print(
            f"{r['trait_label']:28s} | 0g={r['N0_mean']:7.2f}({r['N0_cld']}) "
            f"5g={r['N5_mean']:7.2f}({r['N5_cld']}) "
            f"10g={r['N10_mean']:7.2f}({r['N10_cld']}) "
            f"15g={r['N15_mean']:7.2f}({r['N15_cld']}) | "
            f"F={r['F_stat']:5.2f}, p={r['p_value']:.4f}, eta2={r['eta_squared']:.2f}, "
            f"lin_p={r['linear_contrast_p']:.4f}, quad_p={r['quadratic_contrast_p']:.4f}"
        )
    print("\n=== Nested ANOVA Confirmation (Treatment Fixed; Plot Nested Random) ===")
    for _, r in mixed_df.iterrows():
        print(
            f"{r['observation_level']:28s} | {r['trait_label']:26s} | "
            f"F_trt={r['F_treatment_nested']:5.2f} (df=3,{r['df_denom_satterthwaite']:.2f}, p={r['p_treatment_nested']:.4f}) | "
            f"F_plot={r['F_plot_within_trt']:4.2f} (p={r['p_plot_within_trt']:.4f})"
        )
    print(f"\nSaved ANOVA figure: {fig_info['width_px']}x{fig_info['height_px']} px @ {fig_info['dpi'][0]:.0f} DPI")


if __name__ == "__main__":
    main()
