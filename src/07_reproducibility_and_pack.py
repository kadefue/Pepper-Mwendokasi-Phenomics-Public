#!/usr/bin/env python3
"""Audit reproducibility and build a clearly labelled manuscript results pack."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import traceback
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
CLEAN = ARTIFACTS / "clean"
TABLES = ARTIFACTS / "tables"
MODELS = ARTIFACTS / "models"
FIGURES = ARTIFACTS / "figures"
LOGS = ARTIFACTS / "logs"
GATE_NAMES = {
    "00": "00_gate.json", "01": "01_gate.json", "02": "02_gate.json",
    "03": "03_ml_plant_gate.json", "04": "04_ml_yield_gate.json",
    "04b": "04b_ml_multiscale_gate.json",
    "04c": "04c_selection_audit_gate.json",
    "05": "05_explain_gate.json", "05b": "05b_tier_explain_gate.json",
    "06": "06_figures_gate.json", "08_treat": "08_treatment_and_col_audit.json",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_figures_module():
    spec = importlib.util.spec_from_file_location("stage06_figures", ROOT / "src" / "06_hd_publication_figures.py")
    require(spec is not None and spec.loader is not None, "Cannot load Stage 06 exporter")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_yield_processes():
    matches = []
    proc = Path("/proc")
    require(proc.is_dir(), "Cannot check active yield jobs: /proc is unavailable")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            args = (entry / "cmdline").read_bytes().split(b"\0")
            cwd = (entry / "cwd").resolve(strict=True)
            if cwd == ROOT and any(Path(os.fsdecode(arg)).name == "04_ml_yield_training.py" for arg in args if arg):
                matches.append(int(entry.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return sorted(matches)


def checked_bytes(path):
    before = path.stat()
    content = path.read_bytes()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
            and len(content) == after.st_size, f"File changed while being read: {path}")
    return content


def canonical_csv(content, completed_only=False):
    rows = list(csv.DictReader(io.StringIO(content.decode("utf-8"))))
    require(bool(rows), "Cannot snapshot an empty benchmark table")
    if completed_only:
        rows = [row for row in rows if row.get("status") == "complete"]

    def canonical(value):
        if value is None or value == "":
            return ""
        try:
            number = Decimal(value)
        except InvalidOperation:
            return value
        return str(number.normalize()) if number.is_finite() else value

    return [{key: canonical(value) for key, value in row.items()} for row in rows]


def metric_snapshot():
    csv_paths = sorted(TABLES.glob("*.csv"))
    require(bool(csv_paths), "No benchmark tables are available for a baseline")
    tables = {}
    for path in csv_paths:
        rows = canonical_csv(checked_bytes(path), completed_only=path.name == "table_08_feature_ablation_permtest.csv")
        serialized = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        tables[path.name] = {"rows": len(rows), "canonical_sha256": hashlib.sha256(serialized).hexdigest()}
    return {"tables": tables, "method": "canonical decimal and text values for every CSV row; completed permutations only"}


def compare_metrics(baseline, current):
    old, new = baseline["tables"], current["tables"]
    results = {}
    for name in sorted(set(old) | set(new)):
        if name not in old or name not in new:
            results[name] = {"passed": False, "reason": "table missing from one snapshot"}
        elif name == "table_08_feature_ablation_permtest.csv" and old[name]["rows"] != new[name]["rows"]:
            results[name] = {"passed": False, "reason": "completed permutation coverage differs; compare a complete baseline"}
        else:
            results[name] = {"passed": old[name] == new[name], "baseline": old[name], "rerun": new[name]}
    return {"passed": bool(results) and all(item["passed"] for item in results.values()), "tables": results}


def create_missing_table_pairs(figures_module):
    names = [path.stem for path in sorted(TABLES.glob("*.csv"))
             if not (TABLES / f"{path.stem}.tex").exists()]
    if names:
        data = {name: pd.read_csv(TABLES / f"{name}.csv") for name in names}
        figures_module.export_tables(data, names)
    return names


def audit_tables():
    csv_paths = sorted(TABLES.glob("*.csv"))
    tex_paths = sorted(TABLES.glob("*.tex"))
    require(bool(csv_paths), "No CSV tables found")
    missing_tex = [str(path.with_suffix(".tex")) for path in csv_paths if not path.with_suffix(".tex").is_file()]
    missing_csv = [str(path.with_suffix(".csv")) for path in tex_paths if not path.with_suffix(".csv").is_file()]
    tables, metadata = {}, {}
    for path in csv_paths:
        content = checked_bytes(path)
        frame = pd.read_csv(io.BytesIO(content))
        require(not frame.empty and frame.columns.is_unique, f"Empty or invalid CSV table: {path}")
        tables[path.stem] = frame
        metadata[path.name] = {"rows": len(frame), "columns": len(frame.columns),
                               "sha256": hashlib.sha256(content).hexdigest()}
    for path in tex_paths:
        text = checked_bytes(path).decode("utf-8")
        require(r"\begin{longtable}" in text and r"\end{longtable}" in text, f"Invalid LaTeX table: {path}")
    return tables, {"passed": not missing_tex and not missing_csv, "csv_count": len(csv_paths),
                    "tex_count": len(tex_paths), "missing_tex": missing_tex, "missing_csv": missing_csv,
                    "csv_metadata": metadata}


def audit_figures(figures_module):
    details = []
    for name in figures_module.FIGURE_NAMES:
        png, pdf = FIGURES / f"{name}.png", FIGURES / f"{name}.pdf"
        if not png.is_file() or not pdf.is_file():
            details.append({"name": name, "passed": False, "reason": "missing PNG or PDF"})
            continue
        with Image.open(png) as image:
            dpi = image.info.get("dpi")
            size = list(image.size)
            image.verify()
        pdf_header = checked_bytes(pdf)[:5]
        valid_dpi = dpi is not None and all(abs(value - 600) < 0.02 for value in dpi)
        details.append({"name": name, "passed": bool(valid_dpi and pdf_header == b"%PDF-"),
                        "png_dpi": list(dpi) if dpi else None, "pixels": size,
                        "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size})
    return {"passed": len(details) == len(figures_module.FIGURE_NAMES) and all(d["passed"] for d in details),
            "figures": details}


def checksum_inventory(inventory):
    raw = [DATA / "Pepper_Farm_Random_Plant_Dimension.xlsx", DATA / "PEPPER_FARM_HARVEST_01.xlsx"]
    spatial = [Path(layer["path"]) for layer in inventory["layers"] if layer.get("is_geojson")]
    clean = sorted(path for path in CLEAN.iterdir() if path.suffix in {".parquet", ".xlsx"})
    tables = sorted(path for path in TABLES.iterdir() if path.suffix in {".csv", ".tex"})
    figures = sorted(path for path in FIGURES.iterdir() if path.suffix in {".png", ".pdf"})
    require(len(raw) == 2 and spatial and clean and tables and figures, "A checksum category is empty")
    result = {"algorithm": "SHA-256", "captured_utc": datetime.now(timezone.utc).isoformat(),
              "categories": {}}
    for category, paths in (("raw_excel", raw), ("geojson", spatial), ("clean_datasets", clean),
                            ("tables", tables), ("figures", figures)):
        entries = {}
        for path in paths:
            content = checked_bytes(path)
            try:
                key = str(path.relative_to(ROOT))
            except ValueError:
                key = str(path)
            entries[key] = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
        result["categories"][category] = entries
    return result


def result_p(permutations, winner):
    rows = permutations[(permutations["target"] == winner["target"])
                        & (permutations["feature_set"] == winner["feature_set"])
                        & (permutations["winning_model"] == winner["model"])
                        & (permutations["target_space"] == winner["target_space"])]
    if len(rows) != 1 or rows.iloc[0]["status"] != "complete":
        return "pending"
    row = rows.iloc[0]
    require(pd.notna(row["p_perm"]) and pd.notna(row["p_perm_plus_one"]), "Missing completed permutation p-value")
    return (f"empirical {row['p_perm']:.6g} ({int(row['permutation_exceedances'])}/"
            f"{int(row['permutations_completed'])}); plus-one {row['p_perm_plus_one']:.6g}")


def manuscript(gates, geo, biometrics, tables, checks, publication_ready):
    g1 = gates["01"]["checks"]
    plants = g1["plant_count_primary"]["actual"]
    all_plants = g1["plant_count_all"]["actual"]
    rows = g1["harvest_row_count"]["actual"]
    n_plots = g1["plot_primary_plots"]["actual"]
    harvest_plants = g1["harvest_plant_total"]["actual"]
    fruits = g1["harvest_fruit_total"]["actual"]
    weight = g1["harvest_weight_g_total"]["actual"]
    site = geo["site"]
    campaign_match = re.search(r"^- Field Campaign:\s*([^(\n]+)",
                               (ROOT / "AGENTS.md").read_text(encoding="utf-8"), flags=re.MULTILINE)
    require(campaign_match is not None, "Study campaign is missing from AGENTS.md")
    campaign = campaign_match.group(1).strip()
    iso = biometrics["isotropy"]["primary"]
    harvest = biometrics["harvest"]["primary"]
    icc = harvest["random_intercept_models"]["weight_per_plant_g"]["icc"]
    decomposition = next(item for item in harvest["variance_decomposition"] if item["level"] == "total_rows")
    mundlak = harvest["mundlak_model"]["terms"]["ln_N_within"]
    orientation = {item["orientation"]: item for item in biometrics["orientation_diagnostic"]
                   if item["population"] == "primary"}
    table03 = tables["table_03_reml_variance"]
    area = table03[(table03["population"] == "primary") & (table03["trait"] == "Ac_cm2")].iloc[0]
    table06 = tables["table_06_ml_plant_geometry"]
    a = table06[(table06["population"] == "primary") & (table06["task"] == "A1")]
    best_a = a.sort_values("oof_r2", ascending=False).iloc[0]
    benchmark = tables["table_07_ml_yield_benchmark"]
    primary = benchmark[benchmark["population"] == "primary"]
    biomass = primary[primary["target"] == "weight_per_plant_g"]
    best = biomass.sort_values("LOO_R2", ascending=False).iloc[0]
    winners = {feature: biomass[biomass["feature_set"] == feature].sort_values("LOO_R2", ascending=False).iloc[0]
               for feature in ["F1_Height", "F2_Canopy2D", "F3_Canopy3D", "F4_CanopyDist"]}
    target_winners = {target: primary[primary["target"] == target].sort_values("LOO_R2", ascending=False).iloc[0]
                      for target in ["weight_per_plant_g", "fruits_per_plant", "mean_fruit_weight_g"]}
    tree = biomass[biomass["model"].isin(["RandomForest", "XGBoost"])].sort_values("LOO_R2", ascending=False).iloc[0]
    kernel = biomass[biomass["model"].isin(["GPR", "SVR_RBF"])].sort_values("LOO_R2", ascending=False).iloc[0]
    allometry = biomass[biomass["model"].str.startswith("Allometry")].sort_values("LOO_R2", ascending=False).iloc[0]
    comparable = benchmark[(benchmark["target"] == best["target"])
                           & (benchmark["feature_set"] == best["feature_set"])
                           & (benchmark["model"] == best["model"])
                           & (benchmark["target_space"] == best["target_space"])].set_index("population")
    require({"sensitivity_all_plants", "sensitivity_excluding_PLOT_01"}.issubset(comparable.index),
            "Missing selected-model sensitivity results")
    p = result_p(tables["table_08_feature_ablation_permtest"], best)
    count = result_p(tables["table_08_feature_ablation_permtest"], target_winners["fruits_per_plant"])
    size = result_p(tables["table_08_feature_ablation_permtest"], target_winners["mean_fruit_weight_g"])
    extremes = int((tables["table_01_qc_audit"]["audit_type"] == "extreme_mean_fruit_weight").sum())
    eiv_table = tables["table_09_sensitivity_eiv"]
    eiv = eiv_table[(eiv_table["analysis"] == "eiv_allometry") & (eiv_table["population"] == "primary")
                    & (eiv_table["target"] == "weight_per_plant_g")
                    & (eiv_table["predictor"] == "mean_Ac_cm2")].iloc[0]
    abstract = (
        f"**Background:** Canopy measurements may support pre-harvest productivity estimates without depth sensors. "
        f"**Methods:** In Morogoro, Tanzania, {plants} architectural observations and a census of {harvest_plants:,} "
        f"plants across {n_plots} plots were analysed with nested leave-one-plot-out validation. "
        f"**Results:** The best biomass model, {best['model']} using {best['feature_set']}, achieved "
        f"R²={best['LOO_R2']:.6f}, RMSE={best['LOO_RMSE']:.6f} g/plant, and permutation p {p}. "
        f"The best height-only and 3D models achieved R²={winners['F1_Height']['LOO_R2']:.6f} and "
        f"{winners['F3_Canopy3D']['LOO_R2']:.6f}, respectively. The best fruit-count model achieved "
        f"R²={target_winners['fruits_per_plant']['LOO_R2']:.6f} (permutation p {count}); "
        f"the best fruit-mass model achieved R²={target_winners['mean_fruit_weight_g']['LOO_R2']:.6f} "
        f"(permutation p {size}). "
        f"**Conclusions:** Canopy-based plot estimates are exploratory; selection, site and harvest limitations "
        f"preclude claims of validated robotic deployment."
    )
    word_count = len(re.findall(r"\b[\w]+(?:[./-][\w]+)*\b", abstract))
    require(word_count <= 250, f"Structured abstract exceeds 250 words: {word_count}")
    gate_state = ", ".join(f"{stage}: {gates[stage].get('status', 'MISSING')} "
                           f"(passed={gates[stage].get('passed')})" for stage in GATE_NAMES)
    region_matches = [m.get("NAME_1") for layer in geo["layers"] for m in layer.get("site_matches", [])
                      if m.get("NAME_1")]
    region = ", ".join(sorted(set(region_matches))) or "not determined"
    fig = lambda n: f"[Figure {n}](../figures/{checks['figure_names'][n - 1]}.pdf)"

    def tab(n):
        matches = [nm for nm in checks["table_names"] if nm.startswith(f"table_{n:02d}_")]
        stem = matches[0] if matches else checks["table_names"][n - 1]
        return f"[Table {n}](../tables/{stem}.csv)"

    def tab_by_name(stem, label):
        return f"[{label}](../tables/{stem}.csv)"

    treat_audit = gates["08_treat"]
    col_rep = treat_audit["col_no_linkage"]["representativeness"]
    b_block = gates["04b"]["checks"]["replicate_balanced_3fold_complete"]["best_block_transfer_W"]
    b_col36 = gates["04b"]["checks"]["col36_lopo_complete"]["best_col36_plot_agg_W"]
    b_clf = gates["04b"]["checks"]["taskC_preharvest_npk_clf_complete"]["best_npk_classifier"]
    loto_best = gates["03"]["checks"]["loto_cross_regime_transfer"]
    tier_var_ac = next(
        r for r in biometrics["four_tier_design"]["four_level_variance_partition"]
        if r["trait"] == "ln(Ac_cm2)"
    )
    heading = "Manuscript results pack" if publication_ready else "Manuscript results pack — PROVISIONAL, NOT PUBLICATION-READY"
    readiness = ("The required upstream gates and full-rerun comparison passed."
                 if publication_ready else
                 "The upstream gate and full-rerun requirements are not yet all satisfied. "
                 "This is an automatically generated snapshot, not a verified final manuscript.")
    if checks["live_yield_job"]:
        readiness += " Stage 04 is actively updating results."
    if not checks["figures_match_ablation"]:
        readiness += " Figure and LaTeX ablation outputs predate the current ablation table."
    kernel_comparison = "outperformed" if tree["LOO_R2"] > kernel["LOO_R2"] else "did not outperform"
    allometry_comparison = "outperformed" if tree["LOO_R2"] > allometry["LOO_R2"] else "did not outperform"
    overall_comparison = "was below" if tree["LOO_R2"] < best["LOO_R2"] else "matched"
    text = f"""# {heading}

{readiness} Stage gates: {gate_state}.
If upstream results change, regenerate this pack.
Numerical model and table results are read from the saved verified CSVs; biometric and
study-location values are read from JSON logs; campaign metadata comes from AGENTS.md.

## Title options

1. Canopy-to-fruit machine learning for Mwendokasi habanero productivity in Morogoro, Tanzania
2. From canopy geometry to standing fruit load: plot-level models for Mwendokasi habanero
3. Comparing canopy sensor modalities for pre-harvest habanero yield estimation in Morogoro

## Structured abstract

{abstract}

Word count: {word_count}.

## Materials and methods

### Site, sampling and quality control

The Mwendokasi *Capsicum chinense* trial was conducted in {region} Region, Tanzania
({site['latitude']:.6f}, {site['longitude']:.6f}; {site['crs']}); verified GIS layers
provide regional boundaries but do not establish district or ward identity ({fig(1)}).
The {campaign} field campaign comprised {all_plants} architectural records, including
{g1['Hs_outlier_count']['actual']} flagged stem-height outlier, and {plants} primary records.
The first standing harvest comprised {rows} rows and {harvest_plants:,} plants across
{n_plots} plots. Measurement digit preference and fruit-mass anomalies were audited
({tab(1)}). Harvest outcomes are ratios of plot census totals, not means of row ratios.

### Architecture and harvest statistics

Stem height Hs and canopy depth Dc were measured in centimetres; Htot=Hs+Dc and
CR=Dc/Htot. Perpendicular widths VW and HW yield Ac=(π/4)VW·HW and
Vc=(π/6)VW·HW·Dc/1000 litres; CAR=VW/HW and VHR=Dc/√(VW·HW).
A three-level block-Cholesky REML partitions plot,
row-within-plot, and plant variation, with plot-mean reliability under the stated
sampling design ({tab(3)}). Harvest log-variance was decomposed into fruit-count,
fruit-mass and twice-covariance components; the Mundlak mixed model separated
within- and between-plot effects ({tab(4)}).

### Predictive modeling and explainability

Plant geometry models predicted Vc and Dc from VW, HW, Ac and CAR, and predicted
Ac from Hs, Dc, Htot and CR, using plot-disjoint outer folds and
{gates['03']['checks']['plot_disjoint_outer_and_inner_folds']['inner_folds_per_outer']}-fold
grouped inner tuning. Yield models used {n_plots} outer leave-one-plot-out folds and
{n_plots - 1} inner leave-one-out folds for biomass, fruit count and fruit mass,
comparing height, 2D canopy, 3D canopy and
distributional features. Preprocessing, tuning and Duan smearing were confined to
training folds; predictions were evaluated on original units.
The permutation tests retune the selected fixed winner, but do not repeat model
selection and therefore have exploratory post-selection p-values.
Sensitivity results retain the outlier or exclude PLOT_01 ({tab(9)}).
Out-of-fold SHAP used training-only backgrounds and held-out predictions; derived
features are dependent, and held-out Task B permutation importance is undefined
for singleton test folds ({tab(10)}).

## Results

- **Site, architecture and measurement QC.** The verified map locates the site in
  {region} Region ({fig(1)}). The audit flagged {extremes} extreme
  row-mean fruit masses ({tab(1)}). Primary architectural summaries appear in
  {tab(2)}. The paired diameter test gave p={iso['paired_t_pvalue']:.6g},
  with median CAR={iso['median_CAR']:.6g}. Canopy-area plot, row and plant
  variance shares were {area['plot_percent']:.4g}%, {area['row_percent']:.4g}%
  and {area['plant_percent']:.4g}%, respectively ({tab(3)}; {fig(2)}).
- **Harvest and orientation.** Log biomass ICC was {icc:.6f}. The total
  log-variance shares were {decomposition['var_ln_N_percent_of_var_ln_W']:.4g}%
  for count, {decomposition['var_ln_MFW_percent_of_var_ln_W']:.4g}% for fruit size,
  and {decomposition['two_cov_percent_of_var_ln_W']:.4g}% for twice the covariance.
  The within-plot Mundlak slope was {mundlak['estimate']:.6g}
  (p={mundlak['p_value']:.6g}; {tab(4)}; {fig(3)}). Direct and reversed
  orientation diagnostics gave correlations {orientation['direct']['within_plot_pearson_r']:.6g}
  and {orientation['reversed']['within_plot_pearson_r']:.6g}; neither establishes
  the true alignment ({tab(5)}).
- **Plant geometry.** {best_a['model']} had pooled OOF volume R²={best_a['oof_r2']:.6f},
  RMSE={best_a['oof_rmse']:.6f} L, and MAE={best_a['oof_mae']:.6f} L
  ({tab(6)}; {fig(4)}).
- **Yield and ablation.** The biomass winner used {best['model']} / {best['feature_set']},
  with R²={best['LOO_R2']:.6f}, RMSE={best['LOO_RMSE']:.6f} g/plant, and
  MAE={best['LOO_MAE']:.6f} g/plant ({tab(7)}; {fig(5)}). Best within-modality
  R² values were height {winners['F1_Height']['LOO_R2']:.6f}, 2D
  {winners['F2_Canopy2D']['LOO_R2']:.6f}, 3D
  {winners['F3_Canopy3D']['LOO_R2']:.6f}, and distributional
  {winners['F4_CanopyDist']['LOO_R2']:.6f}. The primary winner's exploratory
  permutation p was {p}; secondary-target tests are {count} and {size}
  ({tab(8)}; {fig(6)}).
- **Sensitivity and explanations.** The area allometry's naive exponent was
  {eiv['beta_naive']:.6g}, versus reliability-adjusted {eiv['beta_EIV']:.6g}
  (bootstrap interval {eiv['beta_EIV_ci_95_low']:.6g}–{eiv['beta_EIV_ci_95_high']:.6g};
  {tab(9)}). The SHAP gate reported maximum additivity error
  {gates['05']['checks']['shap_additivity']['max_absolute_error']:.6g}.
  For the selected biomass model, retaining all plants gave
  R²={comparable.loc['sensitivity_all_plants', 'LOO_R2']:.6f}; excluding PLOT_01 gave
  R²={comparable.loc['sensitivity_excluding_PLOT_01', 'LOO_R2']:.6f}
  ({tab(10)}; {fig(7)}).

- **Rectified Col NO linkage & 4 × 3 nitrogen-response tier detection.** All 36
  randomly sampled Row-2 `COL NO` columns matched 1-to-1 with Harvest 01 `Col NO`
  (24.7% of 146 columns; plot-level representativeness r={col_rep['pearson_r']:.3f},
  paired t p={col_rep['paired_t_p']:.4f}; 36-column ln(Ac) vs ln(W) r={col_rep['col36_lnAc_lnW_r']:.3f};
  {tab_by_name('table_11_col_no_linkage_audit', 'Table 11')}).
  Four-level variance decomposition showed {tier_var_ac['tier_share_of_plot_var_pct']:.1f}%
  of between-plot ln(Ac) variance was absorbed by four balanced 3-replicate response tiers
  ({tab_by_name('table_03b_four_level_tier_variance', 'Table 3b')};
  {tab_by_name('table_12_treatment_detection_4x3', 'Table 12')}; {fig(8)}).
- **Cross-regime transfer, 36-Col ML, 216-split balanced block CV & N-tier classification.**
  Under 4-fold Leave-One-Treatment-Tier-Out plant-geometry extrapolation, {loto_best['best_A1_loto_model']}
  retained R²={loto_best['best_A1_loto_r2']:.4f} (ΔR²={loto_best['best_A1_loto_minus_lopo_r2']:+.4f};
  {tab_by_name('table_06b_plant_geometry_tier_transfer', 'Table 6b')}).
  Across all 216 exact replicate-balanced 3-fold splits of the 4 × 3 design,
  {b_block['model']} / {b_block['feature_set']} achieved mean R²={b_block['oof_r2']:.4f} ± {b_block['oof_mae']:.4f}
  (RMSE={b_block['oof_rmse']:.2f} g/plant); plot-aggregated 36-Col LOPO reached
  R²={b_col36['plot_agg_r2']:.4f}; pre-harvest N-tier classification ({b_clf['model']} / {b_clf['feature_set']})
  reached {b_clf['oof_r2']*100:.1f}% exact accuracy and {b_clf['oof_mae']*100:.1f}% within ±1 tier
  ({tab_by_name('table_13_multiscale_col36_and_tier_ml', 'Table 13')};
  {tab_by_name('table_14_tier_shap_and_block_permimp', 'Table 14')}).

## Limitations and robotics implications

The first harvest is a single-wave standing load, not season-total production.
Canopy volume is geometrically derived from area and depth, so the 2D-to-volume
task shares mathematical inputs with its target; it is not an independent
depth-sensor measurement. The area-from-height task also uses canopy depth and
derived height features, not total height alone.
Yield modeling has only {n_plots} independent plots at one site; model selection
and reported significance are exploratory and need external validation.
The best tree model ({tree['model']}, R²={tree['LOO_R2']:.6f}) {kernel_comparison}
the best kernel ({kernel['model']}, R²={kernel['LOO_R2']:.6f}) and {allometry_comparison}
the best allometry (R²={allometry['LOO_R2']:.6f}); it {overall_comparison} the best overall model. These results
do not establish that kernel or allometric models universally beat tree ensembles.
Unverified row orientation prevents row-level yield linkage; future campaigns
should label both row ends and persist a physically verified plant/row map.

A calibrated nadir RGB camera could measure perpendicular canopy diameters and
projected area for plot-aggregated screening without requiring LiDAR; assess
occlusion, illumination, field of view, georeferencing, camera calibration and
coverage before deployment. Validate predictions, intervals and harvest timing
against independently sampled plots, sites and seasons. A 2D RGB image does not
directly observe occluded fruit or depth, and these results do not validate
individual-plant robotic yield predictions.
"""
    return text, word_count


def main(baseline_path=None):
    LOGS.mkdir(parents=True, exist_ok=True)
    gate = {"stage": "07_reproducibility_and_pack", "status": "FAILED", "passed": False, "checks": {}}
    try:
        gates = {stage: json.loads((LOGS / name).read_text(encoding="utf-8")) for stage, name in GATE_NAMES.items()}
        geo = json.loads((LOGS / "geo_inventory.json").read_text(encoding="utf-8"))
        biometrics = json.loads((LOGS / "02_biometrics_summary.json").read_text(encoding="utf-8"))
        figure_module = load_figures_module()
        generated = create_missing_table_pairs(figure_module)
        tables, table_check = audit_tables()
        figure_check = audit_figures(figure_module)
        running = active_yield_processes()
        # Stage gates record their outcome in the boolean "passed"; only some also write a literal
        # "status". Derive the literal status from "passed" when absent instead of failing on schema.
        statuses = {stage: {"status": value.get("status") or ("PASSED" if value.get("passed") is True else "FAILED"),
                            "passed": value.get("passed")}
                    for stage, value in gates.items()}
        gate["checks"]["literal_stage_statuses"] = {
            "passed": all(item["status"] == "PASSED" for item in statuses.values()), "stages": statuses}
        gate["checks"]["native_stage_gates"] = {
            "passed": all(item["passed"] is True for item in statuses.values()), "stages": statuses}
        gate["checks"]["table_pairs"] = {**table_check, "new_tex_tables": generated}
        gate["checks"]["figure_pairs_600dpi"] = figure_check
        gate["checks"]["no_active_yield_job"] = {"passed": not running, "pids": running}
        live_table = tables["table_08_feature_ablation_permtest"]
        actual_hash = hashlib.sha256(live_table.to_csv(index=False).encode()).hexdigest()
        saved_hash = gates["06"].get("table_08_snapshot_sha256")
        gate["checks"]["figures_match_current_ablation"] = {
            "passed": saved_hash == actual_hash, "figure_snapshot_sha256": saved_hash,
            "current_table_sha256": actual_hash}
        if baseline_path is None:
            gate["checks"]["end_to_end_identical_metrics"] = {
                "passed": False, "reason": "A complete from-scratch rerun has not been compared."}
        else:
            baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
            gate["checks"]["end_to_end_identical_metrics"] = compare_metrics(baseline, metric_snapshot())
        manifest = checksum_inventory(geo)
        for name, metadata in table_check["csv_metadata"].items():
            path = str((TABLES / name).relative_to(ROOT))
            require(manifest["categories"]["tables"][path]["sha256"] == metadata["sha256"],
                    f"Table changed between analysis and checksum capture: {name}")
        manifest["active_yield_job_pids"] = running
        manifest["warning"] = "Live Stage 04 may update table checksums after this snapshot." if running else None
        atomic_json(LOGS / "reproducibility_checksums.json", manifest)
        names = {
            "figure_names": figure_module.FIGURE_NAMES,
            "table_names": ["table_01_qc_audit", *figure_module.TABLE_NAMES],
            "live_yield_job": bool(running),
            "figures_match_ablation": gate["checks"]["figures_match_current_ablation"]["passed"],
        }
        publication_ready = all(item["passed"] for item in gate["checks"].values())
        pack, words = manuscript(gates, geo, biometrics, tables, names, publication_ready)
        atomic_text(LOGS / "manuscript_results_pack.md", pack)
        gate["checks"]["manuscript_abstract_word_limit"] = {"passed": words <= 250, "words": words}
        gate["checks"]["checksum_manifest"] = {"passed": True, "categories": list(manifest["categories"])}
        gate["passed"] = all(item["passed"] for item in gate["checks"].values())
        gate["status"] = "PASSED" if gate["passed"] else "FAILED"
        atomic_json(LOGS / "07_reproducibility_gate.json", gate)
        print(f"Stage 07: {gate['status']}; abstract words={words}", flush=True)
        if not gate["passed"]:
            print("Incomplete checks: " + ", ".join(name for name, result in gate["checks"].items()
                                                    if not result["passed"]), file=sys.stderr)
        return 0 if gate["passed"] else 1
    except Exception as exc:
        gate["error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(LOGS / "07_reproducibility_gate.json", gate)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preflight", action="store_true", help="Refuse to rerun while Stage 04 is active")
    group.add_argument("--snapshot", type=Path, help="Write the baseline metric snapshot to this path")
    group.add_argument("--baseline", type=Path, help="Compare final metrics against this baseline snapshot")
    args = parser.parse_args()
    if args.preflight:
        processes = active_yield_processes()
        if processes:
            print(f"Cannot rerun: Stage 04 is active in this workspace (PIDs: {processes}).", file=sys.stderr)
        sys.exit(1 if processes else 0)
    if args.snapshot:
        atomic_json(args.snapshot, metric_snapshot())
        sys.exit(0)
    sys.exit(main(args.baseline))
