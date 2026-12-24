#!/usr/bin/env python3
"""Render publication figures from audited, previously computed study results."""

import hashlib
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image
from pyproj import Transformer
from scipy import stats
from shapely.geometry import Point
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "artifacts" / "clean"
MODELS = ROOT / "artifacts" / "models"
TABLES = ROOT / "artifacts" / "tables"
LOGS = ROOT / "artifacts" / "logs"
FIGURES = ROOT / "artifacts" / "figures"
SEED = 42
SITE_LON, SITE_LAT = 37.743257, -6.779281
NAVY, BLUE, TEAL, ORANGE = "#12355B", "#1B6CA8", "#009E73", "#D55E00"
GOLD, SKY, GRAY = "#E69F00", "#56B4E9", "#667780"
FIGURE_NAMES = [
    "fig_01_morogoro_study_area_map",
    "fig_02_architecture_reml_and_isotropy",
    "fig_03_census_harvest_and_tradeoff",
    "fig_04_ml_plant_geometry_n357",
    "fig_05_ml_yield_benchmark_heatmap_and_ablation",
    "fig_06_ml_parity_uncertainty_and_permutation",
    "fig_07_oof_explainability_shap",
    "fig_08_col_linkage_and_treatment_detection",
]
TABLE_NAMES = [
    "table_02_architecture_summary", "table_03_reml_variance",
    "table_03b_four_level_tier_variance",
    "table_04_harvest_decomposition", "table_05_orientation_diagnostic",
    "table_06_ml_plant_geometry", "table_06b_plant_geometry_tier_transfer",
    "table_07_ml_yield_benchmark", "table_08_feature_ablation_permtest",
    "table_09_sensitivity_eiv", "table_10_explainability_and_residuals",
    "table_11_col_no_linkage_audit", "table_12_treatment_detection_4x3",
    "table_13_multiscale_col36_and_tier_ml", "table_14_tier_shap_and_block_permimp",
    "table_18_selection_honest_audit",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def set_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelsize": 11,
        "axes.titlesize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8, "axes.spines.top": False, "axes.spines.right": False,
        "grid.alpha": 0.25, "axes.grid": True, "axes.axisbelow": True,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 0,
    })


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=10)
    ax.text(-0.09, 1.07, letter, transform=ax.transAxes, ha="right", va="bottom",
            fontweight="bold", fontsize=13, clip_on=False)


def check_annotations(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        annotations = [text for text in ax.texts if text.get_visible() and text.get_text().strip()]
        annotations.extend(title for title in (ax.title, ax._left_title, ax._right_title)
                           if title.get_visible() and title.get_text().strip())
        legend = ax.get_legend()
        if legend is not None and legend.get_visible():
            annotations.append(legend)
        for i, first in enumerate(annotations):
            for second in annotations[i + 1:]:
                first_box = first.get_window_extent(renderer)
                second_box = second.get_window_extent(renderer)
                require(not first_box.overlaps(second_box),
                        f"Overlapping annotations: {first!s} / {second!s}")
        for ticklabels in (ax.get_xticklabels(), ax.get_yticklabels()):
            labels = [label for label in ticklabels if label.get_visible() and label.get_text().strip()]
            for first, second in zip(labels, labels[1:]):
                require(not first.get_window_extent(renderer).overlaps(second.get_window_extent(renderer)),
                        f"Overlapping tick labels: {first.get_text()} / {second.get_text()}")


def save_figure(fig, name):
    require(name in FIGURE_NAMES, f"Unexpected figure: {name}")
    check_annotations(fig)
    fig.savefig(FIGURES / f"{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", facecolor="white",
                metadata={"Creator": "Mwendokasi empirical phenomics pipeline"})
    plt.close(fig)


def load_inputs():
    gates = {stage: json.loads((LOGS / path).read_text(encoding="utf-8")) for stage, path in {
        "01": "01_gate.json", "02": "02_gate.json", "03": "03_ml_plant_gate.json",
        "04": "04_ml_yield_gate.json", "05": "05_explain_gate.json",
    }.items()}
    for stage in ("01", "02", "03", "05"):
        require(gates[stage].get("passed") is True, f"Stage {stage} gate has not passed")
    require(gates["04"].get("checks", {}).get("complete_plot_disjoint_oof", {}).get("passed") is True,
            "Stage 04 OOF predictions have not passed completeness checks")
    tables = {name: pd.read_csv(TABLES / f"{name}.csv") for name in TABLE_NAMES}
    # Preserve short-key aliases (table_02..table_10) for backward compatibility
    for name in TABLE_NAMES:
        short = name[:8]
        if short not in tables and name.startswith("table_") and name[8] == "_":
            tables[short] = tables[name]
    return {
        "gates": gates, "geo": json.loads((LOGS / "geo_inventory.json").read_text(encoding="utf-8")),
        "biometrics": json.loads((LOGS / "02_biometrics_summary.json").read_text(encoding="utf-8")),
        "tables": tables, "plants": pd.read_parquet(CLEAN / "plants_primary.parquet"),
        "harvest": pd.read_parquet(CLEAN / "harvest_rows.parquet"),
        "plots": pd.read_parquet(CLEAN / "plot_primary.parquet"),
        "a_oof": pd.read_parquet(MODELS / "taskA_oof_predictions.parquet"),
        "b_oof": pd.read_parquet(MODELS / "taskB_oof_predictions.parquet"),
    }


def geographic_ticks(ax):
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):.1f}°{'E' if x >= 0 else 'W'}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{abs(y):.1f}°{'N' if y >= 0 else 'S'}"))
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.35)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.7)
        spine.set_color("#50636B")


def cartographic_elements(ax, km):
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    lon = xlim[0] + 0.065 * (xlim[1] - xlim[0])
    lat = ylim[0] + 0.14 * (ylim[1] - ylim[0])
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32737", always_xy=True)
    to_geo = Transformer.from_crs("EPSG:32737", "EPSG:4326", always_xy=True)
    east, north = to_utm.transform(lon, lat)
    end_lon, end_lat = to_geo.transform(east + km * 1000, north)
    ax.plot([lon, end_lon], [lat, end_lat], color=NAVY, lw=2.2, zorder=10)
    ax.plot([lon, end_lon], [lat, end_lat], "|", color=NAVY, ms=7, mew=1.2, zorder=10)
    ax.annotate(f"{km} km", ((lon + end_lon) / 2, (lat + end_lat) / 2),
                xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.annotate("N", xy=(0.91, 0.88), xytext=(0.91, 0.77), xycoords="axes fraction",
                ha="center", va="bottom", fontsize=10, fontweight="bold",
                arrowprops={"arrowstyle": "-|>", "color": NAVY, "lw": 1.4})
    ax.text(0.02, 0.02, "WGS84 / EPSG:4326\nScale: UTM 37S", transform=ax.transAxes,
            fontsize=8.8, ha="left", va="bottom", color=NAVY,
            bbox={"fc": "white", "ec": "none", "alpha": 0.88, "pad": 2})


def draw_plant(ax):
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis("off")
    ax.plot([1.5, 8.8], [1.0, 1.0], color="#826E58", lw=1.3)
    ax.plot([5, 5], [1.0, 4.0], color="#785239", lw=5, solid_capstyle="round")
    ax.add_patch(Ellipse((5, 6), 5.2, 4.0, fc="#D4E9D8", ec=TEAL, lw=1.5))
    for x, y in [(3.5, 6.1), (6.6, 6.2), (4.0, 7.1), (5.9, 7.3), (3.8, 5.0), (6.1, 5.0)]:
        ax.plot([5, x], [3.8, y], color="#4F8155", lw=1.2)
        ax.add_patch(Ellipse((x, y), 1.2, 0.55, angle=(x - 5) * 20,
                             fc="#7FB785", ec="#477D51", lw=0.5))
    for x, y in [(4.2, 5.4), (5.7, 5.5), (4.8, 6.6), (6.4, 6.4)]:
        ax.plot(x, y, "o", ms=5, color=ORANGE, mec="white", mew=0.5)
    for x, y0, y1, label in [(1.4, 1, 4, "Hs"), (8.5, 4, 8, "Dc"), (9.5, 1, 8, "Htot")]:
        ax.annotate("", (x, y1), (x, y0), arrowprops={"arrowstyle": "<->", "lw": 1.1, "color": NAVY})
        ax.text(x - 0.16 if label == "Hs" else x + 0.16, (y0 + y1) / 2, label,
                ha="right" if label == "Hs" else "left", fontsize=9.5, va="center", color=NAVY)
    ax.annotate("", (2.4, 8.6), (7.6, 8.6), arrowprops={"arrowstyle": "<->", "lw": 1.1, "color": NAVY})
    ax.text(5, 8.75, "VW", ha="center", fontsize=9.5, color=NAVY)
    ax.text(3.35, 2.45, "Ac: projected area\nVc: ellipsoidal volume",
            ha="center", va="center", fontsize=9, color=NAVY,
            bbox={"fc": "white", "ec": "#CAD8D2", "boxstyle": "round,pad=0.3"})
    ax.add_patch(Ellipse((7.35, 2.35), 2.5, 1.3, fc="#E8F3EC", ec=TEAL, lw=1))
    ax.annotate("", (6.2, 2.35), (8.5, 2.35), arrowprops={"arrowstyle": "<->", "lw": 0.8, "color": NAVY})
    ax.annotate("", (7.35, 1.8), (7.35, 2.9), arrowprops={"arrowstyle": "<->", "lw": 0.8, "color": NAVY})
    ax.text(7.35, 3.1, "VW", ha="center", fontsize=9, color=NAVY)
    ax.text(8.7, 2.35, "HW", va="center", fontsize=9, color=NAVY)


def figure_map(data):
    inventory = data["geo"]
    require(inventory["site"]["longitude"] == SITE_LON and inventory["site"]["latitude"] == SITE_LAT,
            "Geo inventory site does not match the fixed study site")
    layers = inventory["layers"]
    candidates = [layer for layer in layers if layer.get("error") is None
                  and "NAME_1" in layer.get("attribute_columns", [])
                  and any(match.get("NAME_1") == "Morogoro" and match.get("ENGTYPE_1") == "Region"
                          for match in layer.get("site_matches", []))]
    require(len(candidates) == 1, "Cannot uniquely identify the verified region layer")
    regions = gpd.read_file(candidates[0]["path"])
    require(regions.crs is not None, "Region layer has no CRS")
    regions = regions.to_crs("EPSG:4326")
    morogoro = regions[regions["NAME_1"] == "Morogoro"]
    require(len(morogoro) == 1 and morogoro.geometry.iloc[0].covers(Point(SITE_LON, SITE_LAT)),
            "Verified Morogoro polygon does not cover the site")
    x0, y0, x1, y1 = morogoro.total_bounds
    mx, my = (x1 - x0) * 0.08, (y1 - y0) * 0.08
    extent = (x0 - mx, y0 - my, x1 + mx, y1 + my)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.0, 1.2, 0.85]})
    regions.plot(ax=a, color="#ECEFF1", edgecolor="#78909C", linewidth=0.42)
    morogoro.plot(ax=a, color=BLUE, edgecolor=NAVY, linewidth=0.8)
    a.add_patch(Rectangle((extent[0], extent[1]), extent[2] - extent[0], extent[3] - extent[1],
                          fill=False, ec=ORANGE, lw=1.2, zorder=6))
    a.plot(SITE_LON, SITE_LAT, marker="*", color=ORANGE, markeredgecolor="white", ms=9, zorder=7)
    panel(a, "A", "Tanzania: national context")
    geographic_ticks(a)
    cartographic_elements(a, 200)

    regions.plot(ax=b, color="#F1F4F3", edgecolor="#B0BEC5", linewidth=0.45)
    morogoro.plot(ax=b, color="#C9E4E2", edgecolor=BLUE, linewidth=1.0)
    district_layers = [layer for layer in layers if layer.get("error") is None
                       and "NAME_2" in layer.get("attribute_columns", [])
                       and any(match.get("NAME_1") == "Morogoro" for match in layer.get("site_matches", []))]
    district_count = 0
    if district_layers:
        districts = gpd.read_file(district_layers[0]["path"]).to_crs("EPSG:4326")
        districts = districts[districts["NAME_1"] == "Morogoro"]
        districts.boundary.plot(ax=b, color="#72898A", linewidth=0.55)
        texts = []
        for _, row in districts.iterrows():
            pt = row.geometry.representative_point()
            texts.append(b.text(pt.x, pt.y, str(row["NAME_2"]), fontsize=8.8, ha="center"))
        adjust_text(texts, ax=b, iter_lim=300, arrowprops={"arrowstyle": "-", "lw": 0.4})
        district_count = len(districts)
    b.set_xlim(extent[0], extent[2])
    b.set_ylim(extent[1], extent[3])
    b.plot(SITE_LON, SITE_LAT, marker="*", color=ORANGE, markeredgecolor=GOLD, ms=14, mew=0.9, zorder=8)
    b.annotate("Mwendokasi Habanero Field Trial\n6.7793° S, 37.7433° E\n12 plots | 6,339 harvested plants",
               xy=(SITE_LON, SITE_LAT), xytext=(0.03, 0.97), textcoords="axes fraction",
               ha="left", va="top", fontsize=8.8, color=NAVY,
               bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "#A9BCC2"},
               arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.1}, zorder=9)
    if not district_count:
        b.text(0.98, 0.02, "District / ward layers unavailable", transform=b.transAxes,
               ha="right", va="bottom", fontsize=8.8, color=GRAY,
               bbox={"fc": "white", "ec": "none", "alpha": 0.9})
    panel(b, "B", "Morogoro Region and trial site")
    geographic_ticks(b)
    cartographic_elements(b, 100)
    panel(c, "C", "Canopy measurement geometry")
    draw_plant(c)
    save_figure(fig, FIGURE_NAMES[0])
    return {"region_layer": candidates[0]["path"], "region_name_column": "NAME_1",
            "district_layers_used": district_count, "site_covered": True}


def figure_architecture(data):
    reml = data["tables"]["table_03"]
    reml = reml[(reml["population"] == "primary") & (reml["scale"] == "original")].set_index("trait")
    traits = ["Hs_cm", "Dc_cm", "Htot_cm", "CR", "Ac_cm2", "Vc_L"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.7, 5.1), layout="constrained")
    y = np.arange(len(traits))
    left = np.zeros(len(traits))
    for col, label, color in [("plot_percent", "Plot", NAVY), ("row_percent", "Row within plot", BLUE),
                              ("plant_percent", "Plant within row", "#82C6BC")]:
        values = reml.loc[traits, col].to_numpy(dtype=float)
        a.barh(y, values, left=left, color=color, height=0.7, label=label, edgecolor="white")
        for idx, value in enumerate(values):
            a.text(left[idx] + value / 2, idx, f"{value:.1f}%", ha="center", va="center",
                   color="white" if color in (NAVY, BLUE) else NAVY, fontsize=9)
        left += values
    a.set_yticks(y, ["Hs", "Dc", "Htot", "CR", "Ac", "Vc"])
    a.invert_yaxis()
    a.set_ylim(len(traits) - 0.5, -1.2)
    a.set(xlim=(0, 100), xlabel="REML variance share (%)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
    panel(a, "A", "Nested architectural variation")
    plants = data["plants"]
    x, yval = plants["VW_cm"].to_numpy(), plants["HW_cm"].to_numpy()
    density = stats.gaussian_kde(np.vstack([x, yval]))(np.vstack([x, yval]))
    order = np.argsort(density)
    b.scatter(x[order], yval[order], c=density[order], cmap="viridis", s=16, alpha=0.65, edgecolors="none")
    sns.regplot(x=x, y=yval, ax=b, color=TEAL, scatter=False,
                line_kws={"color": TEAL, "lw": 1.5}, ci=95, seed=SEED)
    limit = [min(x.min(), yval.min()) - 3, max(x.max(), yval.max()) + 3]
    b.plot(limit, limit, ls="--", color=GRAY, lw=1, label="1:1")
    b.set(xlim=limit, ylim=limit, xlabel="VW: canopy diameter 1 (cm)", ylabel="HW: canopy diameter 2 (cm)")
    b.set_aspect("equal", adjustable="box")
    iso = data["biometrics"]["isotropy"]["primary"]
    b.text(0.03, 0.96, f"n = {iso['n']}\nPaired t p = {iso['paired_t_pvalue']:.3f}\n"
           "Point colors: density\nOLS band: plant bootstrap",
           transform=b.transAxes, ha="left", va="top", fontsize=9.3,
           bbox={"fc": "white", "ec": "#D9E1E2", "alpha": 0.95})
    inset = b.inset_axes([0.60, 0.05, 0.36, 0.28])
    inset.hist(plants["CAR"], bins=np.linspace(0.5, 1.6, 18), color=SKY, edgecolor="white")
    inset.axvline(iso["median_CAR"], color=ORANGE, lw=1.2)
    inset.set_title(f"CAR median = {iso['median_CAR']:.3f}", fontsize=9, pad=2)
    inset.tick_params(labelsize=9.5)
    inset.grid(False)
    panel(b, "B", "Horizontal canopy isotropy")
    save_figure(fig, FIGURE_NAMES[1])


def figure_harvest(data):
    harvest = data["harvest"].copy()
    plots = data["plots"].set_index("plot_id")
    require(len(harvest) == 146 and len(plots) == 12, "Unexpected harvest dimensions")
    order = plots.sort_values("weight_per_plant_g").index.tolist()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.2), layout="constrained",
                               gridspec_kw={"width_ratios": [1.1, 1]})
    sns.boxplot(data=harvest, x="plot_id", y="weight_per_plant_g", order=order,
                ax=a, color="#D8E9E7", width=0.55, fliersize=0, linewidth=0.8)
    rng = np.random.default_rng(SEED)
    for index, plot_id in enumerate(order):
        rows = harvest[harvest["plot_id"] == plot_id]
        a.scatter(index + rng.uniform(-0.21, 0.21, len(rows)), rows["weight_per_plant_g"],
                  s=14, color=BLUE, alpha=0.6, edgecolors="none", zorder=3)
        a.scatter(index, plots.loc[plot_id, "weight_per_plant_g"], s=33, marker="D",
                  color=ORANGE, edgecolor="white", linewidth=0.5, zorder=4)
    a.set_xticks(range(len(order)), [s.replace("PLOT_", "P") for s in order], rotation=50)
    a.set(xlabel="Plot, ranked by census yield", ylabel="Row yield (g plant$^{-1}$)")
    icc = data["biometrics"]["harvest"]["primary"]["random_intercept_models"]["weight_per_plant_g"]["icc"]
    a.text(0.02, 0.98, f"146 rows; ICC = {icc:.1%}\nDiamond: census plot mean",
           transform=a.transAxes, va="top", fontsize=9,
           bbox={"fc": "white", "ec": "#DFE7E5", "alpha": 0.96})
    panel(a, "A", "Standing harvest across plots")

    harvest["ln_n"] = np.log(harvest["fruits_per_plant"])
    harvest["ln_mfw"] = np.log(harvest["mean_fruit_weight_g"])
    xd = harvest["ln_n"] - harvest.groupby("plot_id")["ln_n"].transform("mean")
    yd = harvest["ln_mfw"] - harvest.groupby("plot_id")["ln_mfw"].transform("mean")
    b.scatter(xd, yd, s=22, color=BLUE, alpha=0.5, edgecolors="none")
    table = data["tables"]["table_04"]
    fit = table[(table["population"] == "primary") & (table["section"] == "mundlak_fixed_effect")
                & (table["term"] == "ln_N_within")].iloc[0]
    xline = np.linspace(xd.min(), xd.max(), 100)
    b.plot(xline, fit["estimate"] * xline, color=ORANGE, lw=1.7)
    low, high = fit["ci_95_low"] * xline, fit["ci_95_high"] * xline
    b.fill_between(xline, np.minimum(low, high), np.maximum(low, high), color=ORANGE, alpha=0.16)
    dec = data["biometrics"]["harvest"]["primary"]["variance_decomposition"][0]
    b.text(0.03, -0.19, "Total log-variance shares\n"
           f"Count {dec['var_ln_N_percent_of_var_ln_W']:.1f}%  |  "
           f"Size {dec['var_ln_MFW_percent_of_var_ln_W']:.1f}%  |  "
           f"2 × covariance {dec['two_cov_percent_of_var_ln_W']:.1f}%\n"
           f"Within-plot Mundlak slope p = {fit['p_value']:.4f}",
           transform=b.transAxes, fontsize=9, ha="left", va="top",
           bbox={"fc": "white", "ec": "#D9E1E2", "alpha": 0.95})
    b.set(xlabel="Within-plot deviation: ln(fruits per plant)",
          ylabel="Within-plot deviation: ln(mean fruit mass)")
    panel(b, "B", "Within-plot count–size association")
    save_figure(fig, FIGURE_NAMES[2])


def figure_plant_ml(data):
    table = data["tables"]["table_06"]
    table = table[(table["population"] == "primary") & (table["task"] == "A1")].sort_values("oof_r2")
    require(len(table) == 8, "Task A1 must include seven ML models and the allometric baseline")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.4), layout="constrained",
                               gridspec_kw={"width_ratios": [1, 1.1]})
    y = np.arange(len(table))
    names = {"GaussianProcessRegressor": "GPR", "RandomForestRegressor": "Random forest",
             "XGBRegressor": "XGBoost", "SVR (RBF)": "SVR (RBF)", "Log-log power law": "Power-law baseline"}
    labels = [names.get(value, value) for value in table["model"]]
    width = 0.35
    a.barh(y - width / 2, table["oof_r2"], height=width, color=BLUE, label="OOF $R^2$")
    # RMSE is given its own axis so the two quantities retain physical units.
    secondary = a.twiny()
    secondary.barh(y + width / 2, table["oof_rmse"], height=width, color=ORANGE, label="OOF RMSE")
    secondary.set_xlabel("RMSE (L)", fontsize=11, color=ORANGE)
    secondary.tick_params(axis="x", colors=ORANGE)
    secondary.spines["top"].set_visible(False)
    secondary.grid(False)
    a.set_yticks(y, labels)
    a.set(xlim=(0, 1.03), xlabel="Pooled OOF $R^2$")
    secondary.set_xlim(0, max(table["oof_rmse"]) * 1.18)
    a.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
             ["OOF $R^2$", "OOF RMSE"], loc="upper center", bbox_to_anchor=(0.5, -0.19),
             ncol=2, frameon=False)
    panel(a, "A", "Plot-disjoint model benchmark")
    best = table.iloc[-1]
    pred = data["a_oof"]
    pred = pred[(pred["population"] == "primary") & (pred["task"] == "A1")
                & (pred["model"] == best["model"])]
    require(len(pred) == 357, "Incomplete winning Task A OOF predictions")
    b.scatter(pred["y_true"], pred["y_pred"], s=17, alpha=0.5, color=BLUE, edgecolors="none")
    limit = max(pred["y_true"].max(), pred["y_pred"].max()) * 1.05
    b.plot([0, limit], [0, limit], "--", color=GRAY, lw=1.1)
    b.set(xlim=(0, limit), ylim=(0, limit), xlabel="Observed canopy volume (L)",
          ylabel="OOF predicted canopy volume (L)")
    b.set_aspect("equal", adjustable="box")
    b.text(0.04, 0.96, f"{names.get(best['model'], best['model'])}; n = 357\n"
           f"$R^2$ = {best['oof_r2']:.3f}  |  RMSE = {best['oof_rmse']:.2f} L\n"
           f"MAE = {best['oof_mae']:.2f} L",
           transform=b.transAxes, va="top", fontsize=9.3,
           bbox={"fc": "white", "ec": "#D9E1E2", "alpha": 0.95})
    residual = pred["y_pred"].to_numpy() - pred["y_true"].to_numpy()
    inset = b.inset_axes([0.60, 0.06, 0.34, 0.25])
    inset.hist(residual, bins=20, color=SKY, edgecolor="white")
    inset.axvline(0, color=ORANGE, lw=1)
    inset.set_title("OOF residuals (L)", fontsize=9)
    inset.tick_params(labelsize=9.5)
    inset.grid(False)
    panel(b, "B", "Best model: observed versus OOF")
    save_figure(fig, FIGURE_NAMES[3])


def best_benchmark(data):
    benchmark = data["tables"]["table_07"]
    return benchmark[(benchmark["population"] == "primary")
                     & (benchmark["target"] == "weight_per_plant_g")].copy()


def completed_permutation(data, target, feature_set, model, space):
    table = data["tables"]["table_08"]
    match = table[(table["target"] == target) & (table["feature_set"] == feature_set)
                  & (table["winning_model"] == model) & (table["target_space"] == space)]
    if len(match) != 1 or match.iloc[0]["status"] != "complete":
        return None
    row = match.iloc[0]
    require(int(row["permutations_completed"]) == 1000 and int(row["permutations"]) == 1000,
            "Completed permutation row does not contain 1,000 tests")
    require(np.isfinite(row["p_perm_plus_one"]), "Completed permutation p-value is missing")
    return row


def figure_benchmark(data):
    benchmark = best_benchmark(data)
    families = ["Allometry", "Huber", "Ridge", "Elastic net", "PLS", "SVR", "GPR", "Random forest", "XGBoost"]
    mapping = {"Allometry_OLS": "Allometry", "Allometry_OLS_Vc": "Allometry",
               "Huber_LogLinear": "Huber", "Ridge": "Ridge", "ElasticNet": "Elastic net",
               "PLSRegression": "PLS", "SVR_RBF": "SVR", "GPR": "GPR",
               "RandomForest": "Random forest", "XGBoost": "XGBoost"}
    benchmark["family"] = benchmark["model"].map(mapping)
    require(benchmark["family"].notna().all(), "Unrecognized yield model family")
    feature_sets = ["F1_Height", "F2_Canopy2D", "F3_Canopy3D", "F4_CanopyDist"]
    chosen = benchmark.sort_values("LOO_R2", ascending=False).drop_duplicates(["family", "feature_set"])
    r2 = chosen.pivot(index="family", columns="feature_set", values="LOO_R2").loc[families, feature_sets]
    rmse = chosen.pivot(index="family", columns="feature_set", values="LOO_RMSE").loc[families, feature_sets]
    require(np.isfinite(r2.to_numpy()).all(), "Incomplete yield benchmark heatmap")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.5, 5.8), layout="constrained",
                               gridspec_kw={"width_ratios": [1.25, 1]})
    annot = np.array([[f"{r2.iloc[i, j]:.2f}\n{rmse.iloc[i, j]:.1f} g"
                       for j in range(4)] for i in range(len(families))])
    sns.heatmap(r2, ax=a, cmap="vlag", center=0, annot=annot, fmt="", linewidths=0.7,
                linecolor="white", cbar_kws={"label": "Nested LOO $R^2$", "shrink": 0.8},
                annot_kws={"fontsize": 9})
    a.collections[0].colorbar.solids.set_rasterized(False)
    a.set_xticklabels(["F1\nHeight", "F2\nCanopy 2D", "F3\nCanopy 3D", "F4\nDistribution"], rotation=0)
    a.set_yticklabels(families, rotation=0)
    a.set(xlabel="", ylabel="")
    a.add_patch(Rectangle((1, 0), 1, len(families), fill=False, ec=GOLD, lw=2))
    a.text(0, -0.16, "Each cell: $R^2$ / RMSE; best target-space variant", transform=a.transAxes,
           ha="left", va="top", fontsize=9, clip_on=False)
    panel(a, "A", "Biomass: family × sensor modality")

    all_bench = data["tables"]["table_07"]
    all_bench = all_bench[all_bench["population"] == "primary"]
    targets = ["weight_per_plant_g", "fruits_per_plant", "mean_fruit_weight_g"]
    colors = [BLUE, TEAL, ORANGE]
    labels = ["Biomass\n(g/plant)", "Fruit count\n(fruits/plant)", "Fruit mass\n(g/fruit)"]
    for i, target in enumerate(targets):
        win = all_bench[all_bench["target"] == target].sort_values("LOO_R2", ascending=False).iloc[0]
        b.bar(i, win["LOO_R2"], color=colors[i], width=0.65)
        permutation = completed_permutation(data, target, win["feature_set"], win["model"], win["target_space"])
        if permutation is None:
            p_label = "p pending"
        else:
            p = float(permutation["p_perm_plus_one"])
            stars = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"
            p_label = f"{stars}  p+1 = {p:.6f}"
        b.text(i, win["LOO_R2"] + 0.025, f"{win['LOO_R2']:.3f}\n{p_label}", ha="center", va="bottom", fontsize=9)
        b.text(i, 0.04, f"{win['model']}\n{win['feature_set']}", ha="center", va="bottom",
               color="white", fontsize=8.8, rotation=0)
    b.set_xticks(range(3), labels)
    b.set(ylim=(0, 1.05), ylabel="Best nested LOO $R^2$")
    b.text(0.02, -0.17, "Post-selection permutation tests; p+1 = (exceedances + 1) / 1,001.",
           transform=b.transAxes, fontsize=8.8, ha="left", va="top")
    panel(b, "B", "Best performance by target")
    save_figure(fig, FIGURE_NAMES[4])


def select_predictions(data, row):
    oof = data["b_oof"]
    selection = oof[(oof["population"] == "primary") & (oof["target"] == "weight_per_plant_g")
                    & (oof["feature_set"] == row["feature_set"]) & (oof["model"] == row["model"])
                    & (oof["target_space"] == row["target_space"])].sort_values("plot_id")
    require(len(selection) == 12 and selection["plot_id"].is_unique, "Incomplete plot-level OOF predictions")
    return selection


def load_permutation_distribution(key):
    checkpoint = MODELS / "taskB_permutation_checkpoint.npz"
    archive_path = checkpoint if checkpoint.exists() else MODELS / "taskB_permutation_distributions.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        return np.asarray(archive[key], dtype=float)


def figure_parity_and_permutation(data):
    bench = best_benchmark(data)
    allometry = bench[bench["model"].str.startswith("Allometry")].sort_values("LOO_R2", ascending=False).iloc[0]
    nonlinear = bench[bench["model"].isin(["GPR", "SVR_RBF"])].sort_values("LOO_R2", ascending=False).iloc[0]
    gpr = bench[bench["model"] == "GPR"].sort_values("LOO_R2", ascending=False).iloc[0]
    ap, npred, gp = (select_predictions(data, row) for row in (allometry, nonlinear, gpr))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 5.5), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.25, 1, 1]})
    a.plot([0, 230], [0, 230], "--", color=GRAY, lw=1)
    a.errorbar(gp["y_true"], gp["y_pred"],
               yerr=np.vstack([gp["y_pred"] - gp["gpr_lower_95"], gp["gpr_upper_95"] - gp["y_pred"]]),
               fmt="o", ms=4, color=GRAY, alpha=0.6, lw=0.7, capsize=1.5,
               label="Best GPR, 95% PI")
    a.scatter(ap["y_true"], ap["y_pred"], marker="s", s=35, color=BLUE, label="Best allometry", zorder=4)
    a.scatter(npred["y_true"], npred["y_pred"], marker="^", s=40, color=ORANGE,
              label=f"Best kernel: {nonlinear['model'].replace('_RBF', '')}", zorder=4)
    annotations = [a.text(row["y_true"], row["y_pred"], row["plot_id"].replace("PLOT_", "P"), fontsize=8.8)
                   for _, row in npred.iterrows()]
    np.random.seed(SEED)
    adjust_text(annotations, ax=a, iter_lim=1000,
                arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.5})
    a.set(xlim=(0, 110), ylim=(0, 230), xlabel="Observed biomass (g plant$^{-1}$)",
          ylabel="OOF predicted biomass (g plant$^{-1}$)")
    a.legend(loc="upper left", frameon=True, facecolor="white")
    panel(a, "A", "Plot-level parity and uncertainty")

    winner = data["tables"]["table_07"]
    winner = winner[(winner["population"] == "primary") & (winner["target"] == "weight_per_plant_g")]
    winner = winner.sort_values("LOO_R2", ascending=False).iloc[0]
    permutation = completed_permutation(data, "weight_per_plant_g", winner["feature_set"],
                                        winner["model"], winner["target_space"])
    require(permutation is not None, "The primary biomass winner does not have 1,000 completed permutations")
    key = f"weight_per_plant_g__{winner['feature_set']}"
    null = load_permutation_distribution(key)
    require(null.shape == (1000,) and np.isfinite(null).all(), "Incomplete permutation null distribution")
    exceedances = int(np.sum(null >= winner["LOO_R2"]))
    require(exceedances == int(permutation["permutation_exceedances"]), "Permutation results disagree")
    counts, _, _ = b.hist(null, bins=28, color=SKY, edgecolor="white")
    b.set_ylim(0, counts.max() * 1.8)
    b.axvline(winner["LOO_R2"], color=ORANGE, lw=1.5, ls="--", label="Observed")
    b.text(0.03, 0.97, f"{winner['model']}, {winner['feature_set']}\n"
           f"Observed $R^2$ = {winner['LOO_R2']:.3f}\n"
           f"Empirical: {exceedances}/1,000\np+1 = {permutation['p_perm_plus_one']:.6f}\n"
           "Fixed winner; post-selection",
           transform=b.transAxes, ha="left", va="top", fontsize=9,
           bbox={"fc": "white", "ec": "#D9E1E2", "alpha": 0.96})
    b.set(xlabel="Permuted nested LOO $R^2$", ylabel="Permutations")
    panel(b, "B", "Biomass permutation null")

    plots = data["plots"].sort_values("plot_id")
    x = np.log(plots["mean_Ac_cm2"].to_numpy(dtype=float))
    keep = plots["plot_id"].to_numpy() != "PLOT_01"
    targets = [("weight_per_plant_g", "Biomass", BLUE),
               ("fruits_per_plant", "Fruit count", TEAL),
               ("mean_fruit_weight_g", "Fruit mass", ORANGE)]
    coefficients = {}
    xline = np.linspace(x.min(), x.max(), 100)
    for target, label, color in targets:
        y = np.log(plots[target].to_numpy(dtype=float))
        slope, intercept = np.polyfit(x, y, 1)
        slope11, intercept11 = np.polyfit(x[keep], y[keep], 1)
        coefficients[target] = float(slope)
        c.scatter(x, y, s=24, color=color, alpha=0.72)
        c.plot(xline, intercept + slope * xline, color=color, lw=1.5,
               label=f"{label}: {slope:.2f} / {slope11:.2f}")
        c.plot(xline, intercept11 + slope11 * xline, color=color, ls="--", lw=1)
    require(abs(coefficients["weight_per_plant_g"] - coefficients["fruits_per_plant"]
                - coefficients["mean_fruit_weight_g"]) < 1e-10, "Allometric slope identity failed")
    c.set(xlabel="ln(mean canopy area, cm²)", ylabel="ln(plot productivity)")
    c.legend(title="Slope: all / excluding P01", loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    c.text(0.02, 0.97, r"$\beta_W = \beta_N + \beta_{MFW}$",
           transform=c.transAxes, va="top", fontsize=10)
    panel(c, "C", "Descriptive allometric scaling")
    save_figure(fig, FIGURE_NAMES[5])
    return {"permutation_model": winner["model"], "permutation_feature_set": winner["feature_set"],
            "observed_r2": float(winner["LOO_R2"]), "exceedances": exceedances,
            "p_perm": float(permutation["p_perm"]), "p_perm_plus_one": float(permutation["p_perm_plus_one"]),
            "slope_identity_error": abs(coefficients["weight_per_plant_g"]
                                        - coefficients["fruits_per_plant"]
                                        - coefficients["mean_fruit_weight_g"])}


def figure_shap(data):
    bench = best_benchmark(data)
    winner = bench[bench["feature_set"] == "F3_Canopy3D"].sort_values("LOO_R2", ascending=False).iloc[0]
    with np.load(MODELS / "shap_values_oof.npz", allow_pickle=False) as archive:
        candidates = []
        for name in archive.files:
            if not name.endswith("__metadata"):
                continue
            meta = json.loads(str(archive[name]))
            if (meta["task_type"] == "B" and meta["population"] == "primary"
                and meta["target"] == "weight_per_plant_g" and meta["task_or_feature_set"] == "F3_Canopy3D"
                and meta["model"] == winner["model"] and meta["target_space"] == winner["target_space"]):
                candidates.append((name[:-10], meta))
        require(len(candidates) == 1, "Cannot identify the selected OOF SHAP array")
        key, meta = candidates[0]
        values = archive[f"{key}__values"].copy()
        ids = archive[f"{key}__ids"].astype(str)
    require(values.shape == (12, len(meta["features"])), "Incorrect OOF SHAP shape")
    plots = data["plots"].set_index("plot_id").loc[ids]
    names = ["mean_Ac_cm2", "mean_VW_cm", "mean_HW_cm", "mean_Vc_L", "mean_CR", "mean_Htot_cm"]
    labels = ["Canopy area", "VW diameter", "HW diameter", "Canopy volume", "Crown ratio", "Total height"]
    require(all(feature in meta["features"] for feature in names), "Requested SHAP features unavailable")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    t14 = data["tables"]["table_14_tier_shap_and_block_permimp"]
    bp = t14[
        (t14["analysis"] == "replicate_block_heldout_perm_importance")
        & (t14["feature_set"] == "F2_Canopy2D")
        & (t14["model"] == "PLSRegression")
    ].sort_values("perm_mse_increase_mean", ascending=True)
    fmap_b = {"mean_CAR": "Mean CAR", "mean_Ac_cm2": "Mean Ac", "mean_VW_cm": "Mean VW", "mean_HW_cm": "Mean HW"}
    ya = np.arange(len(bp))
    a.barh(ya, bp["perm_mse_increase_mean"], xerr=bp["perm_mse_increase_sd"],
           color=BLUE, height=0.55, capsize=3.5, error_kw={"ecolor": NAVY, "lw": 1.1})
    a.set_yticks(ya, [fmap_b.get(f, f) for f in bp["feature"]])
    a.set(xlabel="Held-out MSE increase ((g plant$^{-1}$)$^2$, 50 repeats)")
    panel(a, "A", "4-plot balanced-block permutation importance (F2 PLS)")
    rng = np.random.default_rng(SEED)
    for i, (name, label) in enumerate(zip(names, labels)):
        index = meta["features"].index(name)
        feature = plots[name].to_numpy(dtype=float)
        norm = (feature - feature.min()) / (feature.max() - feature.min()) if np.ptp(feature) else np.full(12, 0.5)
        y = np.full(12, i) + rng.uniform(-0.17, 0.17, 12)
        b.scatter(values[:, index], y, c=norm, cmap="coolwarm", vmin=0, vmax=1, s=40,
                  edgecolors="white", linewidths=0.35, alpha=0.88)
    b.axvline(0, color=GRAY, lw=1)
    b.set_yticks(range(len(labels)), labels)
    b.invert_yaxis()
    units = "log prediction" if meta["output_scale"] == "log_smeared_prediction" else "g plant$^{-1}$"
    b.set(xlabel=f"OOF SHAP contribution ({units})")
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap="coolwarm"), ax=b,
                            fraction=0.045, pad=0.025, ticks=[0, 1])
    colorbar.set_ticklabels(["Low", "High"])
    colorbar.set_label("Within-feature value", fontsize=9)
    colorbar.solids.set_rasterized(False)
    panel(b, "B", f"OOF SHAP: {winner['model']} ({winner['target_space']}), F3")
    save_figure(fig, FIGURE_NAMES[6])
    return {"shap_model": winner["model"], "shap_target_space": winner["target_space"],
            "task_b_permutation": "defined_via_4plot_replicate_balanced_blocks"}


def export_tables(tables, table_names=None):
    keys = ["population", "analysis", "section", "task_type", "task", "task_or_feature_set",
            "target", "feature_set", "model", "winning_model", "target_space", "trait", "scale",
            "row_type", "plot_id", "feature"]
    outputs = []
    for name in TABLE_NAMES if table_names is None else table_names:
        data = tables[name] if name in tables else tables[name[:8]]
        sections = list(data.groupby("row_type", dropna=False, sort=False)) if "row_type" in data.columns else [("", data)]
        text = ["% Requires booktabs, longtable, pdflscape, and array packages.",
                "% Values are rounded to four significant figures; -- denotes missing or undefined.",
                r"\begin{landscape}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
                r"\renewcommand{\arraystretch}{1.12}", r"\sloppy"]
        for section_name, frame in sections:
            frame = frame.dropna(axis=1, how="all")
            identifiers = [key for key in keys if key in frame.columns]
            remaining = [column for column in frame.columns if column not in identifiers]
            # Keep each landscape section readable; repeat identifiers for column groups.
            groups = [remaining[i:i + 4] for i in range(0, len(remaining), 4)] or [[]]
            for number, columns in enumerate(groups, 1):
                selection = frame[identifiers + columns].copy()
                caption = name.replace("_", " ") + (f" - {section_name.replace('_', ' ')}" if section_name else "")
                caption += f" (columns {number}/{len(groups)})"
                width = 0.82 / len(selection.columns)
                column_format = r"*{%d}{>{\raggedright\arraybackslash}p{%.4f\linewidth}}" % (
                    len(selection.columns), width)
                latex = selection.to_latex(index=False, longtable=True, escape=True, na_rep="--",
                                           caption=caption, column_format=column_format,
                                           float_format=lambda x: f"{x:.4g}")
                latex = latex.replace(r"\_", r"\_\allowbreak{}")
                def break_long_word(match):
                    word = match.group(0)
                    return r"\allowbreak{}".join(word[i:i + 6] for i in range(0, len(word), 6))

                latex = "\n".join(
                    re.sub(r"(?<![A-Za-z\\])[A-Za-z]{9,}(?![A-Za-z])", break_long_word,
                           line.replace("/", r"/\allowbreak{}").replace("(", r"(\allowbreak{}"))
                    if not line.startswith("\\") else line for line in latex.splitlines()
                )
                text.append(latex)
        text.extend([r"\end{landscape}", ""])
        path = TABLES / f"{name}.tex"
        path.write_text("\n".join(text), encoding="utf-8")
        outputs.append(str(path))
    return outputs


def file_qc():
    results = []
    for name in FIGURE_NAMES:
        png, pdf = FIGURES / f"{name}.png", FIGURES / f"{name}.pdf"
        require(png.is_file() and pdf.is_file(), f"Missing figure pair: {name}")
        with Image.open(png) as image:
            image.load()
            dpi = image.info.get("dpi")
            require(dpi is not None and all(abs(value - 600) < 0.02 for value in dpi),
                    f"{png.name}: incorrect DPI: {dpi}")
            dimensions = list(image.size)
        pdf_info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True).stdout
        fonts = subprocess.run(["pdffonts", str(pdf)], check=True, capture_output=True, text=True).stdout
        images = subprocess.run(["pdfimages", "-list", str(pdf)], check=True, capture_output=True, text=True).stdout
        require("Pages:           1" in pdf_info, f"{pdf.name}: expected a single-page PDF")
        require("Type 3" not in fonts and "Type 1C" not in fonts, f"{pdf.name}: non-editable fonts")
        require(len(images.splitlines()) == 2, f"{pdf.name}: contains raster images")
        png_bytes, pdf_bytes = png.stat().st_size, pdf.stat().st_size
        results.append({"name": name, "png_bytes": png_bytes, "pdf_bytes": pdf_bytes,
                        "png_dimensions_pixels": dimensions, "png_dpi": list(dpi),
                        "both_over_100_kb": png_bytes > 100_000 and pdf_bytes > 100_000,
                        "pdf_single_page_and_no_type3_fonts": True, "pdf_no_raster_images": True})
    return results


def main():
    for folder in (FIGURES, TABLES, LOGS):
        folder.mkdir(parents=True, exist_ok=True)
    gate_path = LOGS / "06_figures_gate.json"
    gate = {"stage": "06_hd_publication_figures", "passed": False, "seed": SEED, "checks": {}}
    atomic_json(gate_path, gate)
    try:
        set_style()
        data = load_inputs()
        map_details = figure_map(data)
        print("Rendered figure 1/7", flush=True)
        figure_architecture(data)
        print("Rendered figure 2/7", flush=True)
        figure_harvest(data)
        print("Rendered figure 3/7", flush=True)
        figure_plant_ml(data)
        print("Rendered figure 4/7", flush=True)
        figure_benchmark(data)
        print("Rendered figure 5/7", flush=True)
        perm_details = figure_parity_and_permutation(data)
        print("Rendered figure 6/7", flush=True)
        shap_details = figure_shap(data)
        print("Rendered figure 7/8", flush=True)
        subprocess.run([sys.executable, str(ROOT / "src" / "08_col_linkage_and_treatment_detection.py")], check=True)
        print("Rendered figure 8/8", flush=True)
        tex = export_tables(data["tables"])
        qc = file_qc()
        pending = data["tables"]["table_08"]
        pending_count = int((pending["status"] != "complete").sum())
        gate["checks"] = {
            "figure_pairs_and_png_600dpi": {"passed": len(qc) == 8, "figures": qc},
            "file_size_over_100_kb": {"passed": all(item["both_over_100_kb"] for item in qc)},
            "annotation_and_tick_overlap_checks": {"passed": True, "figures_checked": 8},
            "latex_tables_02_to_14": {"passed": len(tex) == len(TABLE_NAMES), "paths": tex},
            "spatial_data": {"passed": True, **map_details},
            "completed_primary_permutation": {"passed": True, **perm_details},
            "verified_explainability": {"passed": True, **shap_details},
        }
        gate["data_limitations"] = [
            "No district or ward boundary was verified in the geographic inventory.",
            "Task B held-out permutation importance is undefined for singleton test folds.",
            f"{pending_count} of 12 Stage 04 permutation tests were incomplete when figures were generated.",
            "Model-family and target winners are selected on the same OOF results; permutation p-values are exploratory.",
        ]
        gate["stage_04_overall_passed_at_start"] = bool(data["gates"]["04"].get("passed"))
        gate["table_08_snapshot_sha256"] = hashlib.sha256(
            data["tables"]["table_08"].to_csv(index=False).encode()).hexdigest()
        gate["publication_completeness"] = {
            "passed": pending_count == 0 and bool(data["gates"]["04"].get("passed"))
                      and shap_details["task_b_permutation"] != "undefined_singleton_test_fold",
            "reason": "Incomplete Stage 04 significance tests and undefined Task B permutation importance are disclosed.",
        }
        gate["passed"] = all(check["passed"] for check in gate["checks"].values()) and gate["publication_completeness"]["passed"]
        atomic_json(gate_path, gate)
        require(gate["passed"], "Figure QC or requested scientific completeness is not satisfied; see gate")
    except Exception as exc:
        gate["error"] = f"{type(exc).__name__}: {exc}"
        gate["passed"] = False
        atomic_json(gate_path, gate)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
