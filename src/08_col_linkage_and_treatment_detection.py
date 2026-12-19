#!/usr/bin/env python3
"""Rectified Col NO linkage audit and balanced 4-treatment x 3-replicate (N 0g, 5g, 10g, 15g) detection.

Generates:
  - ./artifacts/clean/matched_col_no_36.parquet
  - ./artifacts/tables/table_11_col_no_linkage_audit.csv
  - ./artifacts/tables/table_12_treatment_detection_4x3.csv
  - ./artifacts/logs/08_treatment_and_col_audit.json
  - ./artifacts/figures/fig_08_col_linkage_and_treatment_detection.{png,pdf} (600 DPI PNG + vector PDF)
"""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib.patches import Polygon
from PIL import Image
from scipy import stats
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "artifacts" / "clean"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
FIGURES = ROOT / "artifacts" / "figures"
SEED = 42

NAVY = "#12355B"
BLUE = "#0072B2"
TEAL = "#009E73"
ORANGE = "#D55E00"
GOLD = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
GRAY = "#5C6B73"

TIER_COLORS = [BLUE, TEAL, GOLD, ORANGE]
TIER_LABELS = [
    "T1 (Putative 0g N)",
    "T2 (Putative 5g N)",
    "T3 (Putative 10g N)",
    "T4 (Putative 15g N)",
]
TIER_SHORT = ["T1\n(0g N)", "T2\n(5g N)", "T3\n(10g N)", "T4\n(15g N)"]
PUTATIVE_DOSES_G = [0, 5, 10, 15]


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def solve_balanced_4x3(X: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Exact global minimum within-cluster SSE over all 15,400 balanced 4x3 partitions of 12 plots."""
    n = X.shape[0]
    assert n == 12, f"Expected 12 plots, got {n}"
    best_sse = np.inf
    best_part = None
    idx_all = set(range(n))
    for g0_rest in itertools.combinations(range(1, n), 2):
        g0 = (0,) + g0_rest
        rem1 = sorted(idx_all - set(g0))
        x0 = X[list(g0)]
        sse0 = float(((x0 - x0.mean(axis=0)) ** 2).sum())
        if sse0 >= best_sse:
            continue
        for g1_rest in itertools.combinations(rem1[1:], 2):
            g1 = (rem1[0],) + g1_rest
            rem2 = sorted(set(rem1) - set(g1))
            x1 = X[list(g1)]
            sse1 = sse0 + float(((x1 - x1.mean(axis=0)) ** 2).sum())
            if sse1 >= best_sse:
                continue
            for g2_rest in itertools.combinations(rem2[1:], 2):
                g2 = (rem2[0],) + g2_rest
                g3 = tuple(sorted(set(rem2) - set(g2)))
                x2, x3 = X[list(g2)], X[list(g3)]
                sse = (
                    sse1
                    + float(((x2 - x2.mean(axis=0)) ** 2).sum())
                    + float(((x3 - x3.mean(axis=0)) ** 2).sum())
                )
                if sse < best_sse:
                    best_sse = sse
                    best_part = (g0, g1, g2, g3)
    assert best_part is not None
    labels = np.zeros(n, dtype=int)
    for k, grp in enumerate(best_part):
        for i in grp:
            labels[i] = k
    return labels, float(best_sse), float(silhouette_score(X, labels))


def set_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
        "axes.grid": True,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 0,
    })


def panel_letter(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.03) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontweight="bold", fontsize=13.5, color="#111111",
        clip_on=False,
    )


def render_figure_8(
    rep_df: pd.DataFrame,
    plots: pd.DataFrame,
    m36: pd.DataFrame,
    pca: PCA,
    pca_scores: np.ndarray,
    pca_cols: list[str],
    rep_stats: dict[str, Any],
    out_png: Path,
    out_pdf: Path,
) -> dict[str, Any]:
    """Render JAFR-compliant 4-panel Figure 8 (zero internal top titles, zero overlaps)."""
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), layout="constrained")
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- Panel A: Verified Col NO linkage & 3-column random sampling representativeness ---
    lim_a = max(rep_df["w_all"].max(), rep_df["w_sampled"].max()) * 1.08
    ax_a.plot([0, lim_a], [0, lim_a], "--", color=GRAY, lw=1.1, label="1:1 line")
    for k in range(4):
        sub = rep_df[rep_df["tier_idx"] == k]
        ax_a.scatter(
            sub["w_all"], sub["w_sampled"],
            s=62, color=TIER_COLORS[k], edgecolor="white", lw=0.7,
            label=TIER_LABELS[k], zorder=4,
        )
    ann_a = [
        ax_a.text(r["w_all"], r["w_sampled"], r["plot_id"].replace("PLOT_", "P"), fontsize=8.4, color=NAVY)
        for _, r in rep_df.iterrows()
    ]
    np.random.seed(SEED)
    adjust_text(ann_a, ax=ax_a, iter_lim=800, arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.45})
    ax_a.set(
        xlim=(0, lim_a), ylim=(0, lim_a),
        xlabel="Full-census plot yield across all Col NOs (g plant$^{-1}$)",
        ylabel="Mean yield of 3 randomly sampled Col NOs (g plant$^{-1}$)",
    )
    ax_a.text(
        0.03, 0.96,
        f"36/146 Col NOs linked 1-to-1\n"
        f"Plot-level $r$ = {rep_stats['pearson_r']:.3f}; paired $t$ $p$ = {rep_stats['paired_t_p']:.3f}\n"
        f"36-Col ln($A_c$) vs ln($W$): $r$ = {rep_stats['col36_lnAc_lnW_r']:.3f}",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=8.6, color=NAVY,
        bbox={"fc": "white", "ec": "#D2DCDE", "alpha": 0.95},
    )
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)
    panel_letter(ax_a, "A")

    # --- Panel B: PCA biplot with 4 detected balanced treatment tiers (3 plots each) ---
    pc1_pct = pca.explained_variance_ratio_[0] * 100.0
    pc2_pct = pca.explained_variance_ratio_[1] * 100.0
    ax_b.axhline(0, color="#CBD4D8", lw=0.8, zorder=1)
    ax_b.axvline(0, color="#CBD4D8", lw=0.8, zorder=1)
    for k in range(4):
        mask = plots["tier_idx"].to_numpy() == k
        pts = pca_scores[mask, :2]
        if len(pts) >= 3:
            hull = ConvexHull(pts)
            poly = Polygon(pts[hull.vertices], closed=True, fc=TIER_COLORS[k], ec=TIER_COLORS[k], alpha=0.14, lw=1.2, zorder=2)
            ax_b.add_patch(poly)
        ax_b.scatter(
            pts[:, 0], pts[:, 1], s=72, color=TIER_COLORS[k],
            edgecolor="white", lw=0.8, label=TIER_LABELS[k], zorder=5,
        )
    # Loading arrows (scaled for clear visual reading)
    load_names = {
        "mean_Ac_cm2": "$A_c$", "mean_Vc_L": "$V_c$", "mean_Htot_cm": "$H_{tot}$",
        "mean_Dc_cm": "$D_c$", "mean_Hs_cm": "$H_s$", "weight_per_plant_g": "$W$",
        "fruits_per_plant": "$N$", "mean_fruit_weight_g": "$MFW$",
    }
    scale = 2.85
    load_texts = []
    for idx_c, cname in enumerate(pca_cols):
        lx = pca.components_[0, idx_c] * scale
        ly = pca.components_[1, idx_c] * scale
        ax_b.annotate(
            "", xy=(lx, ly), xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": "#455A64", "lw": 1.0, "alpha": 0.68},
            zorder=3,
        )
        load_texts.append(
            ax_b.text(lx * 1.10, ly * 1.10, load_names[cname], fontsize=8.4,
                      color="#263238", fontweight="bold", ha="center", va="center", zorder=6)
        )
    ann_b = [
        ax_b.text(pca_scores[i, 0], pca_scores[i, 1], plots.loc[i, "plot_id"].replace("PLOT_", "P"),
                  fontsize=8.5, color=NAVY, zorder=7)
        for i in range(len(plots))
    ]
    np.random.seed(SEED)
    adjust_text(
        ann_b + load_texts, ax=ax_b, iter_lim=1200,
        expand=(1.25, 1.35),
        arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.4},
    )
    ax_b.set(
        xlabel=f"PC1 ({pc1_pct:.1f}% variance)",
        ylabel=f"PC2 ({pc2_pct:.1f}% variance)",
        xlim=(pca_scores[:, 0].min() - 1.1, pca_scores[:, 0].max() + 1.0),
        ylim=(pca_scores[:, 1].min() - 1.35, pca_scores[:, 1].max() + 0.85),
    )
    ax_b.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)
    panel_letter(ax_b, "B")

    # --- Panel C: Putative N-dose response curves (Biomass W vs Canopy Area Ac, n=3 per tier) ---
    x_pos = np.arange(4)
    w_means = [plots.loc[plots["tier_idx"] == k, "weight_per_plant_g"].mean() for k in range(4)]
    w_ses = [plots.loc[plots["tier_idx"] == k, "weight_per_plant_g"].std(ddof=1) / np.sqrt(3) for k in range(4)]
    ac_means = [plots.loc[plots["tier_idx"] == k, "mean_Ac_cm2"].mean() for k in range(4)]
    ac_ses = [plots.loc[plots["tier_idx"] == k, "mean_Ac_cm2"].std(ddof=1) / np.sqrt(3) for k in range(4)]

    ax_c.errorbar(
        x_pos - 0.06, w_means, yerr=w_ses, fmt="-o", color=ORANGE, lw=2.0, ms=7,
        capsize=4, label="Standing biomass $W$ (mean ± SE)", zorder=5,
    )
    for k in range(4):
        yvals = plots.loc[plots["tier_idx"] == k, "weight_per_plant_g"].to_numpy()
        ax_c.scatter(np.full(len(yvals), k - 0.06), yvals, s=26, color=ORANGE, alpha=0.45, edgecolors="none", zorder=4)
    ax_c.set_xticks(x_pos, TIER_SHORT)
    ax_c.set_ylabel("Standing fruit biomass (g plant$^{-1}$)", color=ORANGE)
    ax_c.tick_params(axis="y", colors=ORANGE)
    ax_c.set_ylim(0, 108)
    ax_c.set_xlabel("Detected balanced treatment tier (3 plot replicates per tier)")

    ax_c2 = ax_c.twinx()
    ax_c2.errorbar(
        x_pos + 0.06, ac_means, yerr=ac_ses, fmt="--s", color=BLUE, lw=2.0, ms=6.5,
        capsize=4, label="Projected canopy area $A_c$ (mean ± SE)", zorder=5,
    )
    for k in range(4):
        yvals = plots.loc[plots["tier_idx"] == k, "mean_Ac_cm2"].to_numpy()
        ax_c2.scatter(np.full(len(yvals), k + 0.06), yvals, s=26, color=BLUE, alpha=0.45, edgecolors="none", zorder=4)
    ax_c2.set_ylabel("Plot mean canopy area $A_c$ (cm$^2$)", color=BLUE)
    ax_c2.tick_params(axis="y", colors=BLUE)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.set_ylim(0, 3550)
    ax_c2.grid(False)

    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)
    panel_letter(ax_c, "C")

    # --- Panel D: Standardized trait profile heatmap across 12 plots grouped into 4x3 tiers ---
    hm_cols = ["weight_per_plant_g", "fruits_per_plant", "mean_Ac_cm2", "mean_Vc_L", "mean_Htot_cm", "mean_Dc_cm", "mean_fruit_weight_g", "mean_Hs_cm"]
    hm_labels = ["$W$", "$N$", "$A_c$", "$V_c$", "$H_{tot}$", "$D_c$", "$MFW$", "$H_s$"]
    ordered = plots.sort_values(["tier_idx", "weight_per_plant_g"]).reset_index(drop=True)
    zmat = pd.DataFrame(
        StandardScaler().fit_transform(ordered[hm_cols]),
        index=[f"{r['plot_id'].replace('PLOT_', 'P')} (T{r['tier_idx']+1})" for _, r in ordered.iterrows()],
        columns=hm_labels,
    )
    sns.heatmap(
        zmat, ax=ax_d, cmap="RdBu_r", center=0, vmin=-2.2, vmax=2.2,
        linewidths=0.6, linecolor="white",
        cbar_kws={"label": "Standardized z-score", "shrink": 0.85},
    )
    ax_d.collections[0].colorbar.solids.set_rasterized(False)
    for sep in (3, 6, 9):
        ax_d.axhline(sep, color=NAVY, lw=2.0)
    ax_d.set_xticklabels(hm_labels, rotation=0)
    ax_d.set_yticklabels(zmat.index, rotation=0, fontsize=8.6)
    ax_d.set(xlabel="Architectural and harvest traits", ylabel="Plot (detected tier)")
    panel_letter(ax_d, "D", x=-0.16, y=1.03)

    # Assert zero internal titles
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title):
            assert not t.get_text().strip(), f"Unexpected internal axis title: {t.get_text()}"

    fig.savefig(out_png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white",
                metadata={"Creator": "Mwendokasi Col NO linkage & 4x3 treatment detection"})
    plt.close(fig)
    with Image.open(out_png) as im:
        w, h = im.size
        dpi = im.info.get("dpi", (0, 0))
    return {"width_px": int(w), "height_px": int(h), "dpi": [round(float(dpi[0]), 1), round(float(dpi[1]), 1)]}


def main() -> None:
    plants = pd.read_parquet(CLEAN / "plants_primary.parquet")
    harvest = pd.read_parquet(CLEAN / "harvest_rows.parquet")
    plots = pd.read_parquet(CLEAN / "plot_primary.parquet").sort_values("plot_id").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1. Verified Col NO 1-to-1 linkage (n = 36 sampled Col NOs vs 146)
    # ------------------------------------------------------------------
    col_arch = plants.groupby(["plot_id", "row_sampled"]).agg(
        n_sampled_plants=("Ac_cm2", "size"),
        mean_Hs_cm=("Hs_cm", "mean"),
        mean_Dc_cm=("Dc_cm", "mean"),
        mean_Htot_cm=("Htot_cm", "mean"),
        mean_CR=("CR", "mean"),
        mean_VW_cm=("VW_cm", "mean"),
        mean_HW_cm=("HW_cm", "mean"),
        mean_Ac_cm2=("Ac_cm2", "mean"),
        mean_Vc_L=("Vc_L", "mean"),
        mean_CAR=("CAR", "mean"),
    ).reset_index().rename(columns={"row_sampled": "col_no"})

    harv_renamed = harvest.rename(columns={"row_no": "col_no"}).copy()
    m36 = col_arch.merge(harv_renamed, on=["plot_id", "col_no"], how="inner")
    assert len(m36) == 36, f"Expected 36 1-to-1 matched Col NOs, got {len(m36)}"
    m36 = m36.sort_values(["plot_id", "col_no"]).reset_index(drop=True)
    m36.to_parquet(CLEAN / "matched_col_no_36.parquet", index=False)

    # Representativeness of the 3 randomly sampled Col NOs per plot vs full plot harvest
    sampled_keys = set(zip(m36["plot_id"], m36["col_no"]))
    harv_renamed["is_sampled_col"] = [((p, c) in sampled_keys) for p, c in zip(harv_renamed["plot_id"], harv_renamed["col_no"])]
    rep_rows = []
    for pid, grp in harv_renamed.groupby("plot_id"):
        s = grp[grp["is_sampled_col"]]
        u = grp[~grp["is_sampled_col"]]
        w_all = float(grp["total_weight_g"].sum() / grp["plant_count"].sum())
        w_s = float(s["total_weight_g"].sum() / s["plant_count"].sum())
        w_u = float(u["total_weight_g"].sum() / u["plant_count"].sum())
        n_all = float(grp["fruit_count"].sum() / grp["plant_count"].sum())
        n_s = float(s["fruit_count"].sum() / s["plant_count"].sum())
        rep_rows.append({
            "plot_id": pid,
            "sampled_col_nos": ", ".join(f"{int(c):02d}" for c in sorted(s["col_no"].tolist())),
            "n_cols_sampled": int(len(s)),
            "n_cols_harvested": int(len(grp)),
            "sampling_fraction_pct": 100.0 * len(s) / len(grp),
            "sampled_plants_harvested": int(s["plant_count"].sum()),
            "total_plants_harvested": int(grp["plant_count"].sum()),
            "w_sampled": w_s,
            "w_all": w_all,
            "w_unsampled": w_u,
            "w_diff_sampled_minus_all": w_s - w_all,
            "n_sampled": n_s,
            "n_all": n_all,
        })
    rep_df = pd.DataFrame(rep_rows).sort_values("plot_id").reset_index(drop=True)
    t_rep, p_rep = stats.ttest_rel(rep_df["w_sampled"], rep_df["w_all"])
    w_stat, p_wilc = stats.wilcoxon(rep_df["w_sampled"] - rep_df["w_all"])
    r_rep, p_r_rep = stats.pearsonr(rep_df["w_sampled"], rep_df["w_all"])

    # Direct 36-column canopy-to-yield correlations
    col36_corrs = {}
    for feat in ("mean_Ac_cm2", "mean_Vc_L", "mean_Htot_cm", "mean_Dc_cm", "mean_Hs_cm"):
        r_w, p_w = stats.pearsonr(m36[feat], m36["weight_per_plant_g"])
        r_lw, p_lw = stats.pearsonr(np.log(m36[feat]), np.log(m36["weight_per_plant_g"]))
        rho_w, prho_w = stats.spearmanr(m36[feat], m36["weight_per_plant_g"])
        r_n, p_n = stats.pearsonr(m36[feat], m36["fruits_per_plant"])
        col36_corrs[feat] = {
            "pearson_r_W": float(r_w), "p_W": float(p_w),
            "pearson_r_ln_W": float(r_lw), "p_ln_W": float(p_lw),
            "spearman_rho_W": float(rho_w), "p_spearman_W": float(prho_w),
            "pearson_r_N": float(r_n), "p_N": float(p_n),
        }

    # ------------------------------------------------------------------
    # 2. Balanced 4-Treatment x 3-Replication Detection (Putative N 0g, 5g, 10g, 15g)
    # ------------------------------------------------------------------
    det_cols = ["mean_Ac_cm2", "mean_Vc_L", "mean_Htot_cm", "weight_per_plant_g", "fruits_per_plant"]
    Xd = StandardScaler().fit_transform(plots[det_cols])
    raw_lbls, opt_sse, opt_sil = solve_balanced_4x3(Xd)
    order = sorted(range(4), key=lambda k: float(plots.loc[raw_lbls == k, "weight_per_plant_g"].mean()))
    remap = {old: new for new, old in enumerate(order)}
    tier_idx = np.array([remap[l] for l in raw_lbls], dtype=int)
    plots["tier_idx"] = tier_idx
    plots["detected_tier"] = [f"T{k+1}" for k in tier_idx]
    plots["putative_N_g"] = [PUTATIVE_DOSES_G[k] for k in tier_idx]
    plots["putative_treatment_label"] = [TIER_LABELS[k] for k in tier_idx]
    rep_df = rep_df.merge(plots[["plot_id", "tier_idx", "detected_tier", "putative_N_g"]], on="plot_id", how="left")

    # Sensitivity balanced 4x3 on Canopy-only and (W, Ac)
    X_wac = StandardScaler().fit_transform(plots[["weight_per_plant_g", "mean_Ac_cm2"]])
    lbl_wac, sse_wac, sil_wac = solve_balanced_4x3(X_wac)
    ord_wac = sorted(range(4), key=lambda k: float(plots.loc[lbl_wac == k, "weight_per_plant_g"].mean()))
    lbl_wac = np.array([{o: n for n, o in enumerate(ord_wac)}[l] for l in lbl_wac], dtype=int)
    wac_identical = bool(np.array_equal(tier_idx, lbl_wac))

    X_can = StandardScaler().fit_transform(plots[["mean_Ac_cm2", "mean_Vc_L", "mean_Htot_cm", "mean_Dc_cm", "mean_Hs_cm"]])
    lbl_can, sse_can, sil_can = solve_balanced_4x3(X_can)
    ord_can = sorted(range(4), key=lambda k: float(plots.loc[lbl_can == k, "mean_Ac_cm2"].mean()))
    lbl_can = np.array([{o: n for n, o in enumerate(ord_can)}[l] for l in lbl_can], dtype=int)
    canopy_match_count = int((lbl_can == tier_idx).sum())

    # LOO cross-validated pre-harvest canopy classifier (predicting detected tier from 2D/3D canopy alone)
    loo = LeaveOneOut()
    y_tier = tier_idx
    canopy_clf_acc = {}
    for cname, feats in [
        ("2D_canopy", ["mean_Ac_cm2", "mean_VW_cm", "mean_HW_cm"]),
        ("3D_canopy", ["mean_Ac_cm2", "mean_Vc_L", "mean_Htot_cm", "mean_Dc_cm"]),
    ]:
        Xc = plots[feats].to_numpy(dtype=float)
        preds = []
        for tr, te in loo.split(Xc):
            pipe = Pipeline([("sc", StandardScaler()), ("lda", LinearDiscriminantAnalysis())])
            pipe.fit(Xc[tr], y_tier[tr])
            preds.append(int(pipe.predict(Xc[te])[0]))
        canopy_clf_acc[cname] = {
            "loo_accuracy": float(accuracy_score(y_tier, preds)),
            "correct_out_of_12": int(np.sum(np.array(preds) == y_tier)),
            "within_1_tier_accuracy": float(np.mean(np.abs(np.array(preds) - y_tier) <= 1)),
        }

    # PCA on joint 8 traits
    pca_cols = [
        "mean_Hs_cm", "mean_Dc_cm", "mean_Htot_cm", "mean_Ac_cm2",
        "mean_Vc_L", "weight_per_plant_g", "fruits_per_plant", "mean_fruit_weight_g",
    ]
    X_pca = StandardScaler().fit_transform(plots[pca_cols])
    pca = PCA(random_state=SEED).fit(X_pca)
    pca_scores = pca.transform(X_pca)
    plots["PC1"] = pca_scores[:, 0]
    plots["PC2"] = pca_scores[:, 1]

    # Cluster-separation statistics (descriptive ANOVA F, eta^2, KW H) at plot (n=12) and 36-col levels
    sep_plot = {}
    for col in pca_cols:
        grps = [plots.loc[plots["tier_idx"] == k, col].to_numpy(dtype=float) for k in range(4)]
        F, p_f = stats.f_oneway(*grps)
        H, p_kw = stats.kruskal(*grps)
        ss_tot = float(((plots[col] - plots[col].mean()) ** 2).sum())
        ss_bet = float(sum(len(g) * (g.mean() - plots[col].mean()) ** 2 for g in grps))
        sep_plot[col] = {
            "F_3_8": float(F), "p_descriptive": float(p_f),
            "eta_squared": float(ss_bet / ss_tot),
            "kruskal_H": float(H), "p_kruskal_descriptive": float(p_kw),
        }

    m36_t = m36.merge(plots[["plot_id", "tier_idx", "detected_tier", "putative_N_g"]], on="plot_id", how="left")
    sep_col36 = {}
    for col in ("weight_per_plant_g", "fruits_per_plant", "mean_fruit_weight_g", "mean_Ac_cm2", "mean_Vc_L", "mean_Htot_cm"):
        grps = [m36_t.loc[m36_t["tier_idx"] == k, col].to_numpy(dtype=float) for k in range(4)]
        F, p_f = stats.f_oneway(*grps)
        sep_col36[col] = {"F_3_32": float(F), "p_descriptive": float(p_f)}

    # Save Table 11 (Col NO linkage & representativeness audit)
    rep_df.to_csv(TABLES / "table_11_col_no_linkage_audit.csv", index=False)

    # Save Table 12 (4x3 treatment detection summary + plot assignments)
    tier_rows = []
    for k in range(4):
        sub = plots[plots["tier_idx"] == k]
        tier_rows.append({
            "record_type": "tier_summary",
            "detected_tier": f"T{k+1}",
            "putative_N_g": PUTATIVE_DOSES_G[k],
            "n_replicates": int(len(sub)),
            "plot_ids": ", ".join(sorted(sub["plot_id"].tolist())),
            "mean_Ac_cm2": float(sub["mean_Ac_cm2"].mean()),
            "sd_Ac_cm2": float(sub["mean_Ac_cm2"].std(ddof=1)),
            "mean_Vc_L": float(sub["mean_Vc_L"].mean()),
            "sd_Vc_L": float(sub["mean_Vc_L"].std(ddof=1)),
            "mean_Htot_cm": float(sub["mean_Htot_cm"].mean()),
            "sd_Htot_cm": float(sub["mean_Htot_cm"].std(ddof=1)),
            "mean_W_g_plant": float(sub["weight_per_plant_g"].mean()),
            "sd_W_g_plant": float(sub["weight_per_plant_g"].std(ddof=1)),
            "mean_N_fruits_plant": float(sub["fruits_per_plant"].mean()),
            "sd_N_fruits_plant": float(sub["fruits_per_plant"].std(ddof=1)),
            "mean_MFW_g": float(sub["mean_fruit_weight_g"].mean()),
            "sd_MFW_g": float(sub["mean_fruit_weight_g"].std(ddof=1)),
        })
    for _, r in plots.sort_values(["tier_idx", "plot_id"]).iterrows():
        tier_rows.append({
            "record_type": "plot_assignment",
            "detected_tier": r["detected_tier"],
            "putative_N_g": int(r["putative_N_g"]),
            "n_replicates": 1,
            "plot_ids": r["plot_id"],
            "mean_Ac_cm2": float(r["mean_Ac_cm2"]),
            "sd_Ac_cm2": np.nan,
            "mean_Vc_L": float(r["mean_Vc_L"]),
            "sd_Vc_L": np.nan,
            "mean_Htot_cm": float(r["mean_Htot_cm"]),
            "sd_Htot_cm": np.nan,
            "mean_W_g_plant": float(r["weight_per_plant_g"]),
            "sd_W_g_plant": np.nan,
            "mean_N_fruits_plant": float(r["fruits_per_plant"]),
            "sd_N_fruits_plant": np.nan,
            "mean_MFW_g": float(r["mean_fruit_weight_g"]),
            "sd_MFW_g": np.nan,
        })
    pd.DataFrame(tier_rows).to_csv(TABLES / "table_12_treatment_detection_4x3.csv", index=False)

    # Render Figure 8 (600 DPI PNG + vector PDF)
    rep_stats = {
        "n_matched_cols": 36,
        "n_total_harvest_cols": int(len(harvest)),
        "sampling_fraction_pct": float(100.0 * 36 / len(harvest)),
        "paired_t_stat": float(t_rep),
        "paired_t_p": float(p_rep),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(p_wilc),
        "pearson_r": float(r_rep),
        "pearson_p": float(p_r_rep),
        "mean_bias_g_plant": float(rep_df["w_diff_sampled_minus_all"].mean()),
        "col36_lnAc_lnW_r": col36_corrs["mean_Ac_cm2"]["pearson_r_ln_W"],
        "col36_lnAc_lnW_p": col36_corrs["mean_Ac_cm2"]["p_ln_W"],
    }
    fig_info = render_figure_8(
        rep_df=rep_df,
        plots=plots,
        m36=m36_t,
        pca=pca,
        pca_scores=pca_scores,
        pca_cols=pca_cols,
        rep_stats=rep_stats,
        out_png=FIGURES / "fig_08_col_linkage_and_treatment_detection.png",
        out_pdf=FIGURES / "fig_08_col_linkage_and_treatment_detection.pdf",
    )

    # Save audit JSON
    audit_payload = {
        "stage": "08_col_linkage_and_treatment_detection",
        "passed": True,
        "seed": SEED,
        "col_no_linkage": {
            "exact_1to1_matched": 36,
            "total_harvested_cols": int(len(harvest)),
            "representativeness": rep_stats,
            "col36_direct_correlations": col36_corrs,
        },
        "treatment_detection_4x3": {
            "method": "Exact global minimum within-cluster SSE across all 15,400 balanced 4x3 partitions",
            "features_used": det_cols,
            "optimal_sse": opt_sse,
            "silhouette_joint": opt_sil,
            "silhouette_w_ac": sil_wac,
            "identical_to_w_ac_partition": wac_identical,
            "canopy_only_agreement_out_of_12": canopy_match_count,
            "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
            "loo_preharvest_canopy_classifier": canopy_clf_acc,
            "tiers": [r for r in tier_rows if r["record_type"] == "tier_summary"],
            "plot_separation_indices": sep_plot,
            "col36_separation_indices": sep_col36,
            "scientific_caveat": (
                "Because nominal N treatment labels (0g, 5g, 10g, 15g) were not stored in the "
                "cleaned workbook headers, T1-T4 represent unsupervised balanced 4x3 phenotypic-yield "
                "response tiers mapped onto putative N doses under a monotonic response assumption; "
                "final dose attribution requires confirmation against the original field randomization map."
            ),
        },
        "figure_08": fig_info,
    }
    atomic_json(LOGS / "08_treatment_and_col_audit.json", audit_payload)

    print("Stage 08 Col NO linkage & 4x3 treatment detection: PASS")
    print(f"  36/146 Col NOs matched 1-to-1 | sampled vs census r={r_rep:.3f}, paired t p={p_rep:.4f}")
    print(f"  36-Col ln(Ac) vs ln(W): r={col36_corrs['mean_Ac_cm2']['pearson_r_ln_W']:.3f} (p={col36_corrs['mean_Ac_cm2']['p_ln_W']:.2e})")
    print(f"  PCA PC1={pca.explained_variance_ratio_[0]*100:.1f}%, PC2={pca.explained_variance_ratio_[1]*100:.1f}%")
    print(f"  4x3 optimal partition identical to (W, Ac) partition: {wac_identical} (sil_wac={sil_wac:.3f})")
    print(f"  LOO pre-harvest 2D canopy tier accuracy: {canopy_clf_acc['2D_canopy']['correct_out_of_12']}/12 "
          f"(within ±1 tier: {canopy_clf_acc['2D_canopy']['within_1_tier_accuracy']*100:.1f}%)")
    print(f"  Figure 8 rendered: {fig_info['width_px']}x{fig_info['height_px']} px @ {fig_info['dpi'][0]} DPI")


if __name__ == "__main__":
    main()
