# Pepper Mwendokasi Phenomics

Reproducible empirical-analysis repository for a 2023 Mwendokasi *Capsicum chinense* pepper study in Morogoro, Tanzania. The pipeline audits two field Excel workbooks, cleans and validates the measurements, calculates biometric and variance components, benchmarks plot-disjoint machine-learning models, reconstructs held-out explanations, renders publication-quality figures, and performs nitrogen-treatment analyses.

The repository is primarily a research data pipeline rather than an installable software package. It includes both source code and a generated evidence bundle under `artifacts/`.

## Study overview

- **Crop:** Mwendokasi habanero pepper (*Capsicum chinense*)
- **Study location:** Morogoro Region, Tanzania
- **Coordinates:** 37.743257 longitude, -6.779281 latitude (EPSG:4326)
- **Design:** 12 plot sheets, with 4 detected nitrogen-response tiers of 3 replicate plots each
- **Architecture data:** 358 plant records, including 1 stem-height outlier
- **Primary architecture population:** 357 records after excluding the outlier
- **Harvest census:** 146 row records, 6,339 plants, 47,040 fruit, and 374.628 kg total recorded weight
- **Random sampling:** 3 of 146 harvest `COL NO` locations were sampled for each plot in the dimension workbook
- **Reproducibility seed:** 42

The pipeline uses nested or leave-one-group-out cross-validation where the independent group is the plot. It does not treat individual plants or rows as independent hold-out groups.

## Repository structure

```text
.
├── data/
│   ├── PEPPER_FARM_HARVEST_01.xlsx
│   ├── Pepper_Farm_Random_Plant_Dimension.xlsx
│   └── tanzania_maps/
│       └── gadm41_TZA_1.json
├── src/
│   ├── 00_env_audit.py
│   ├── 01_ingest_and_qc.py
│   ├── 02_biometric_foundations.py
│   ├── 03_ml_plant_geometry.py
│   ├── 04_ml_yield_training.py
│   ├── 05_ml_explainability.py
│   ├── 06_hd_publication_figures.py
│   ├── 07_reproducibility_and_pack.py
│   ├── 08_col_linkage_and_treatment_detection.py
│   ├── 09_treatment_anova.py
│   └── biometric_methods.py
├── artifacts/
│   ├── clean/       # Parquet and cleaned Excel datasets
│   ├── models/      # OOF predictions, SHAP values, and permutation outputs
│   ├── tables/      # CSV and LaTeX publication tables
│   ├── figures/     # 600-DPI PNG and vector PDF figures
│   └── logs/        # JSON gates, audits, summaries, and reproducibility records
└── .gitignore
```

`data/` is ignored by `.gitignore`, although the raw workbooks and spatial layer are present in the current workspace. `artifacts/` is the generated, reviewable evidence produced by the stages below.

## Pipeline

Run all stages in numerical order. Each stage validates earlier gates and writes a stage-specific gate JSON to `artifacts/logs/`.

| Stage | Script | Purpose |
| --- | --- | --- |
| 00 | `src/00_env_audit.py` | Audits Python/package availability, workbook structure, sheet headers, numeric values, Col NO linkage, and GIS coverage. |
| 01 | `src/01_ingest_and_qc.py` | Reads the two Excel workbooks, derives geometric traits, identifies the stem-height outlier, audits digit heaping and fruit-mass extremes, and creates the clean datasets. |
| 02 | `src/02_biometric_foundations.py` | Computes descriptive statistics, isotropy diagnostics, nested mixed/REML variance partitions, harvest variance decomposition, Mundlak effects, and four-tier variance summaries. |
| 03 | `src/03_ml_plant_geometry.py` | Benchmarks plant-geometry prediction tasks with plot-disjoint nested cross-validation, including OLS, ridge, SVR, GPR, KNN, random forest, XGBoost, and a log-log power-law model. |
| 04 | `src/04_ml_yield_training.py` | Benchmarks plot-level yield models for fruit biomass, fruit count, and mean fruit mass using leave-one-plot-out validation, feature ablations, bootstrap estimates, and permutation tests. |
| 05 | `src/05_ml_explainability.py` | Reconstructs outer-fold models, verifies SHAP additivity, calculates residual/held-out explanations and sensitivity results, and writes permutation-related explanation artifacts. |
| 06 | `src/06_hd_publication_figures.py` | Re-renders the publication figures from audited tables and model outputs in PNG and PDF formats. |
| 07 | `src/07_reproducibility_and_pack.py` | Audits stage gates, table/figure pairs, SHA-256 checksums, active jobs, and reproducibility snapshots; builds a labelled manuscript results pack. |
| 08 | `src/08_col_linkage_and_treatment_detection.py` | Verifies dimension/harvest Col NO linkage and explores the exact 4-tier x 3-replicate partition, PCA, classification, and 36-column linkage analyses. |
| 09 | `src/09_treatment_anova.py` | Runs plot-level one-way ANOVA, Tukey HSD, orthogonal contrasts, and nested mixed-effects summaries for the 0, 5, 10, and 15 g nitrogen treatments. |

`biometric_methods.py` is a shared library used by Stage 02 and contains validated REML/nested-ANOVA implementations and summary helpers.

### Derived variables

For a plant:

- `Hs_cm`: stem height
- `Dc_cm`: vertical canopy depth
- `Htot_cm = Hs_cm + Dc_cm`
- `CR = Dc_cm / Htot_cm`
- `VW_cm`, `HW_cm`: perpendicular canopy widths
- `Ac_cm2 = (pi / 4) * VW_cm * HW_cm`
- `Ac_m2 = Ac_cm2 / 10000`
- `Vc_L = (pi / 6) * VW_cm * HW_cm * Dc_cm / 1000`
- `CAR = VW_cm / HW_cm`
- `VHR = Dc_cm / sqrt(VW_cm * HW_cm)`

For harvest rows:

- `fruits_per_plant = fruit_count / plant_count`
- `weight_per_plant_g = total_weight_g / plant_count`
- `mean_fruit_weight_g = total_weight_g / fruit_count`

The census totals, not mean row ratios, are used to calculate plot-level harvest outcomes.

## Setup

The workspace was audited with Python 3.12. Use a virtual environment and install the scientific packages used by the scripts:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install \
  pandas numpy scipy statsmodels scikit-learn xgboost shap \
  geopandas shapely pyproj matplotlib seaborn openpyxl pyarrow \
  adjustText Pillow joblib threadpoolctl
```

The repository does not currently include a `requirements.txt`, `pyproject.toml`, or environment lock file. Package versions and import availability are recorded in `artifacts/logs/env_manifest.json`.

The current audit records these important package states:

- Python: 3.12.3
- XGBoost was not installed when the environment audit was generated
- SHAP and GeoPandas were available
- The gate can report missing/broken packages explicitly instead of silently skipping them

## Running the analysis

Activate the environment, start in the repository root, and execute:

```bash
source .venv/bin/activate

python src/00_env_audit.py
python src/01_ingest_and_qc.py
python src/02_biometric_foundations.py
python src/03_ml_plant_geometry.py
python src/04_ml_yield_training.py
python src/05_ml_explainability.py
python src/06_hd_publication_figures.py
python src/08_col_linkage_and_treatment_detection.py
python src/09_treatment_anova.py
python src/07_reproducibility_and_pack.py --preflight
```

Run Stage 04 long enough for all permutation work to finish before using the reproducibility stage. Stage 07 also supports baseline and snapshot workflows:

```bash
# Write a metric baseline snapshot
python src/07_reproducibility_and_pack.py --snapshot artifacts/logs/baseline_metrics.json

# Compare a completed rerun with the saved snapshot
python src/07_reproducibility_and_pack.py --baseline artifacts/logs/baseline_metrics.json
```

Do not remove or rewrite gate JSON files manually. A stage should pass only after it has regenerated its outputs and validated them.

## Artifact guide

### Clean datasets

- `plants_primary.parquet`: 357 non-outlier architectural observations.
- `plants_all.parquet`: 358 architectural observations, including the Hs outlier.
- `harvest_rows.parquet`: the normalized 146-row standing-harvest census.
- `plot_primary.parquet`: one primary summary row per plot.
- `plot_sensitivity.parquet`: sensitivity summary rows.
- `matched_col_no_36.parquet`: the 36 random-sampled dimension columns linked to harvested columns.
- `mwendokasi_2023_clean.xlsx`: spreadsheet form of the cleaned study data.

### Tables

The `artifacts/tables/` directory contains paired CSV and LaTeX exports. Notable groups include:

- Tables 01: measurement and QC audits
- Tables 02-05: architecture, REML variance, harvest decomposition, and orientation diagnostics
- Tables 06-10: geometry/yield benchmarks, sensitivity, ablation, and explanation
- Tables 11-14: Col NO linkage and multiscale/tier analyses
- Tables 15-17: nitrogen ANOVA, Tukey pairwise comparisons, and nested mixed analyses

Table 08 contains the 1,000-permutation feature-ablation tests. Table 10 includes out-of-fold SHAP and residual diagnostics.

### Figures

`artifacts/figures/` contains eight core PNG/PDF figure pairs:

1. Morogoro study-area map
2. REML architecture and isotropy
3. Census harvest and yield trade-off
4. Plant-geometry benchmark
5. Yield benchmark and feature ablation
6. Predictive parity, uncertainty, and permutation output
7. OOF SHAP explainability
8. Col NO linkage/treatment detection

Stage 09 additionally writes `fig_08_nitrogen_anova.{png,pdf}`.

### Logs and gates

The JSON files under `artifacts/logs/` are machine-readable audit trails. A gate is designed to stop downstream stages when required counts, finite values, folds, package availability, or output completeness do not match expectations.

Current snapshot status:

- Stage 01: passed
- Stage 02: passed
- Stage 03: passed
- Stage 04: not complete; Stage 04 permutation work was still pending
- Stage 05: passed
- Stage 06: figure checks passed, but the overall gate remains false because of upstream Stage 04 status
- Stage 08: passed
- Stage 09: passed
- Stage 07: generated as a failed/incomplete reproducibility snapshot because a full rerun and active Stage 04 process requirement were not satisfied

`artifacts/logs/manuscript_results_pack.md` is explicitly labelled **PROVISIONAL, NOT PUBLICATION-READY** in the current snapshot.

## Validation and limitations

The study is scientifically useful as an exploratory phenomics and field-analysis dataset, but it has important constraints:

- There are only 12 independent plots at one site and in one standing-harvest campaign.
- OOF permutation and model-selection significance is not equivalent to independent external validation.
- Row orientation is not physically verified; direct and reversed linkage diagnostics do not establish the true alignment.
- The first harvest is standing load, not a complete season-total harvest.
- Derived canopy volume is mechanically related to canopy area and canopy depth; it is not an independent depth-sensor measurement.
- SHAP explanations describe model behavior and depend on feature perturbations that may break physical relationships.
- Singleton leave-one-plot-out test folds make certain task-B held-out permutation statistics undefined.
- The nitrogen/treatment tiers are partly detected from the data and should not be presented as externally verified treatment assignments.
- No result establishes individual-plant robot deployment, fruit visibility, or pre-harvest accuracy suitable for automation.

Future field campaigns should preserve plot/row/column identifiers, record row orientation at both ends, add independent sites and seasons, and validate calibrated RGB or depth sensors against independently harvested plots.

## Reusing the outputs

Use the CSV tables for tabular analysis and the PDF figures for vector publication output. Use the Parquet clean datasets for Python analysis. Use the JSON gate/log files to verify that a rerun reached the expected counts and checks.

When comparing reruns, confirm:

1. the package versions match or differ only within a declared tolerance;
2. no Stage 04 job is still running;
3. the permutation table is complete;
4. all CSV/LaTeX and PNG/PDF pairs exist;
5. canonical CSV metrics match the baseline snapshot.
