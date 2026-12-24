# Manuscript results pack — PROVISIONAL, NOT PUBLICATION-READY

The upstream gate and full-rerun requirements are not yet all satisfied. This is an automatically generated snapshot, not a verified final manuscript. Stage gates: 00: MISSING (passed=True), 01: MISSING (passed=True), 02: MISSING (passed=True), 03: MISSING (passed=True), 04: MISSING (passed=True), 04b: MISSING (passed=True), 04c: MISSING (passed=True), 05: MISSING (passed=True), 05b: MISSING (passed=True), 06: MISSING (passed=True), 08_treat: MISSING (passed=True).
If upstream results change, regenerate this pack.
Numerical model and table results are read from the saved verified CSVs; biometric and
study-location values are read from JSON logs; campaign metadata comes from AGENTS.md.

## Title options

1. Canopy-to-fruit machine learning for Mwendokasi habanero productivity in Morogoro, Tanzania
2. From canopy geometry to standing fruit load: plot-level models for Mwendokasi habanero
3. Comparing canopy sensor modalities for pre-harvest habanero yield estimation in Morogoro

## Structured abstract

**Background:** Canopy measurements may support pre-harvest productivity estimates without depth sensors. **Methods:** In Morogoro, Tanzania, 357 architectural observations and a census of 6,339 plants across 12 plots were analysed with nested leave-one-plot-out validation. **Results:** The best biomass model, PLSRegression using F2_Canopy2D, achieved R²=0.795443, RMSE=12.289962 g/plant, and permutation p empirical 0 (0/1000); plus-one 0.000999001. The best height-only and 3D models achieved R²=0.683222 and 0.721722, respectively. The best fruit-count model achieved R²=0.512155 (permutation p empirical 0.004 (4/1000); plus-one 0.004995); the best fruit-mass model achieved R²=0.273520 (permutation p empirical 0.021 (21/1000); plus-one 0.021978). **Conclusions:** Canopy-based plot estimates are exploratory; selection, site and harvest limitations preclude claims of validated robotic deployment.

Word count: 113.

## Materials and methods

### Site, sampling and quality control

The Mwendokasi *Capsicum chinense* trial was conducted in Morogoro Region, Tanzania
(-6.779281, 37.743257; EPSG:4326); verified GIS layers
provide regional boundaries but do not establish district or ward identity ([Figure 1](../figures/fig_01_morogoro_study_area_map.pdf)).
The October 2023 field campaign comprised 358 architectural records, including
1 flagged stem-height outlier, and 357 primary records.
The first standing harvest comprised 146 rows and 6,339 plants across
12 plots. Measurement digit preference and fruit-mass anomalies were audited
([Table 1](../tables/table_01_qc_audit.csv)). Harvest outcomes are ratios of plot census totals, not means of row ratios.

### Architecture and harvest statistics

Stem height Hs and canopy depth Dc were measured in centimetres; Htot=Hs+Dc and
CR=Dc/Htot. Perpendicular widths VW and HW yield Ac=(π/4)VW·HW and
Vc=(π/6)VW·HW·Dc/1000 litres; CAR=VW/HW and VHR=Dc/√(VW·HW).
A three-level block-Cholesky REML partitions plot,
row-within-plot, and plant variation, with plot-mean reliability under the stated
sampling design ([Table 3](../tables/table_03_reml_variance.csv)). Harvest log-variance was decomposed into fruit-count,
fruit-mass and twice-covariance components; the Mundlak mixed model separated
within- and between-plot effects ([Table 4](../tables/table_04_harvest_decomposition.csv)).

### Predictive modeling and explainability

Plant geometry models predicted Vc and Dc from VW, HW, Ac and CAR, and predicted
Ac from Hs, Dc, Htot and CR, using plot-disjoint outer folds and
5-fold
grouped inner tuning. Yield models used 12 outer leave-one-plot-out folds and
11 inner leave-one-out folds for biomass, fruit count and fruit mass,
comparing height, 2D canopy, 3D canopy and
distributional features. Preprocessing, tuning and Duan smearing were confined to
training folds; predictions were evaluated on original units.
The permutation tests retune the selected fixed winner, but do not repeat model
selection and therefore have exploratory post-selection p-values.
Sensitivity results retain the outlier or exclude PLOT_01 ([Table 9](../tables/table_09_sensitivity_eiv.csv)).
Out-of-fold SHAP used training-only backgrounds and held-out predictions; derived
features are dependent, and held-out Task B permutation importance is undefined
for singleton test folds ([Table 10](../tables/table_10_explainability_and_residuals.csv)).

## Results

- **Site, architecture and measurement QC.** The verified map locates the site in
  Morogoro Region ([Figure 1](../figures/fig_01_morogoro_study_area_map.pdf)). The audit flagged 7 extreme
  row-mean fruit masses ([Table 1](../tables/table_01_qc_audit.csv)). Primary architectural summaries appear in
  [Table 2](../tables/table_02_architecture_summary.csv). The paired diameter test gave p=0.881162,
  with median CAR=1. Canopy-area plot, row and plant
  variance shares were 33.75%, 14.78%
  and 51.46%, respectively ([Table 3](../tables/table_03_reml_variance.csv); [Figure 2](../figures/fig_02_architecture_reml_and_isotropy.pdf)).
- **Harvest and orientation.** Log biomass ICC was 0.704804. The total
  log-variance shares were 97.51%
  for count, 9.202% for fruit size,
  and -6.714% for twice the covariance.
  The within-plot Mundlak slope was -0.116708
  (p=0.000783965; [Table 4](../tables/table_04_harvest_decomposition.csv); [Figure 3](../figures/fig_03_census_harvest_and_tradeoff.pdf)). Direct and reversed
  orientation diagnostics gave correlations -0.0225715
  and 0.435372; neither establishes
  the true alignment ([Table 5](../tables/table_05_orientation_diagnostic.csv)).
- **Plant geometry.** Log-log power law had pooled OOF volume R²=0.891950,
  RMSE=11.844180 L, and MAE=7.953004 L
  ([Table 6](../tables/table_06_ml_plant_geometry.csv); [Figure 4](../figures/fig_04_ml_plant_geometry_n357.pdf)).
- **Yield and ablation.** The biomass winner used PLSRegression / F2_Canopy2D,
  with R²=0.795443, RMSE=12.289962 g/plant, and
  MAE=11.007626 g/plant ([Table 7](../tables/table_07_ml_yield_benchmark.csv); [Figure 5](../figures/fig_05_ml_yield_benchmark_heatmap_and_ablation.pdf)). Best within-modality
  R² values were height 0.683222, 2D
  0.795443, 3D
  0.721722, and distributional
  0.729620. The primary winner's exploratory
  permutation p was empirical 0 (0/1000); plus-one 0.000999001; secondary-target tests are empirical 0.004 (4/1000); plus-one 0.004995 and empirical 0.021 (21/1000); plus-one 0.021978
  ([Table 8](../tables/table_08_feature_ablation_permtest.csv); [Figure 6](../figures/fig_06_ml_parity_uncertainty_and_permutation.pdf)).
- **Sensitivity and explanations.** The area allometry's naive exponent was
  1.65082, versus reliability-adjusted 1.83948
  (bootstrap interval 1.16867–2.70959;
  [Table 9](../tables/table_09_sensitivity_eiv.csv)). The SHAP gate reported maximum additivity error
  1.59275e-05.
  For the selected biomass model, retaining all plants gave
  R²=0.785504; excluding PLOT_01 gave
  R²=0.722404
  ([Table 10](../tables/table_10_explainability_and_residuals.csv); [Figure 7](../figures/fig_07_oof_explainability_shap.pdf)).

- **Rectified Col NO linkage & 4 × 3 nitrogen-response tier detection.** All 36
  randomly sampled Row-2 `COL NO` columns matched 1-to-1 with Harvest 01 `Col NO`
  (24.7% of 146 columns; plot-level representativeness r=0.855,
  paired t p=0.9512; 36-column ln(Ac) vs ln(W) r=0.703;
  [Table 11](../tables/table_11_col_no_linkage_audit.csv)).
  Four-level variance decomposition showed 5.8%
  of between-plot ln(Ac) variance was absorbed by four balanced 3-replicate response tiers
  ([Table 3b](../tables/table_03b_four_level_tier_variance.csv);
  [Table 12](../tables/table_12_treatment_detection_4x3.csv); [Figure 8](../figures/fig_08_col_linkage_and_treatment_detection.pdf)).
- **Cross-regime transfer, 36-Col ML, 216-split balanced block CV & N-tier classification.**
  Under 4-fold Leave-One-Treatment-Tier-Out plant-geometry extrapolation, Log-log power law
  retained R²=0.8901 (ΔR²=-0.0019;
  [Table 6b](../tables/table_06b_plant_geometry_tier_transfer.csv)).
  Across all 216 exact replicate-balanced 3-fold splits of the 4 × 3 design,
  PLSRegression / F2_Canopy2D achieved mean R²=0.7640 ± 0.0603
  (RMSE=13.10 g/plant); plot-aggregated 36-Col LOPO reached
  R²=0.7271; pre-harvest N-tier classification (LDA / F4_CanopyDist)
  reached 25.0% exact accuracy and 33.3% within ±1 tier
  ([Table 13](../tables/table_13_multiscale_col36_and_tier_ml.csv);
  [Table 14](../tables/table_14_tier_shap_and_block_permimp.csv)).

## Limitations and robotics implications

The first harvest is a single-wave standing load, not season-total production.
Canopy volume is geometrically derived from area and depth, so the 2D-to-volume
task shares mathematical inputs with its target; it is not an independent
depth-sensor measurement. The area-from-height task also uses canopy depth and
derived height features, not total height alone.
Yield modeling has only 12 independent plots at one site; model selection
and reported significance are exploratory and need external validation.
The best tree model (RandomForest, R²=0.740366) outperformed
the best kernel (SVR_RBF, R²=0.684833) and outperformed
the best allometry (R²=0.652849); it was below the best overall model. These results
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
