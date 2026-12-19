# Stage 01 ingestion and QC

Gate: PASS

- Dimension records: 358 all; 357 primary.
- Hs outlier: PLOT_06_R01_P06, 55 cm; retained in sensitivity only.
- Harvest: 146 rows, 6339 plants, 47040 fruits, 374628 g.
- Plot summaries: 12 primary and 12 sensitivity plots.
- Harvest rows with mean fruit weight <4.5 or >12.0 g: 7; individual flags and values are in the QC table.

## Audit interpretation

- Heaping is assessed for measured RH/Hs, PH/Dc, VW and HW, not derived geometry, both pooled and per plot, for primary and sensitivity populations. Harvest fruit counts are assessed pooled and per plot.
- Each chi-square is a 1-df Pearson goodness-of-fit test of divisible versus not divisible against 20% (5) or 10% (10). Tests with an expected cell count below 5 are marked; their chi-square p-values are unreliable. Tests are unadjusted for multiplicity, and within-plot dependence can affect inference; results are descriptive screening, not proof of rounding.
- Extreme fruit-weight thresholds flag row-level means, not individual fruit measurements.
- Empty whole plant groups represent absent measurements; partially populated groups fail ingestion.
- Plot header annotations are excluded. Dimension COL NO is retained as row_sampled, but its orientation relative to harvest ROW NO is unverified; no row-level linkage was made. Plot means and census totals are joined only by plot_id.
- Plot harvest ratios are ratios of plot totals, not unweighted means of row ratios.
- Canopy SD uses ddof=1; CV is 100 times sample SD divided by the mean. Percentiles use linear interpolation and skewness is bias-corrected Fisher-Pearson.
- row_wpp_CV_% is the sample CV of the row-level weight-per-plant ratios, using their unweighted arithmetic mean; it is harvest-derived and must not be used as a pre-harvest predictor.
- Seed: 42.
